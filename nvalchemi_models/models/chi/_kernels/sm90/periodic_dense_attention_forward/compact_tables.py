# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr

F32 = Float32
I32 = Int32
BM = 128
CT = 32
EMPTY = -1.0e30
EMPTY_HALF = -5.0e29
SB_MAX = 1040
NB_MAX = 8 * 1024


@cute.jit
def _ldi(addr):
    return cute.make_tensor(
        cute.make_ptr(I32, addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,))
    )[0]


@cute.jit
def _ldf(addr):
    return cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,))
    )[0]


@cute.jit
def _sti(addr, v):
    cute.make_tensor(
        cute.make_ptr(I32, addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,))
    )[0] = v


@cute.jit
def _stf(addr, v):
    cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,))
    )[0] = v


@cute.jit
def _block_excl_scan(x, swsum, tidx):
    """Exclusive prefix of x over the 128 threads (thread order) and the total."""
    lane = tidx % 32
    warp = tidx // 32
    inc = x
    for d in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(inc, 1 << d)
        if lane >= (1 << d):
            inc = inc + y
    cute.arch.barrier()
    if lane == 31:
        swsum[warp] = inc
    cute.arch.barrier()
    pre = Int32(0)
    tot = Int32(0)
    for w in cutlass.range_constexpr(4):
        sw = swsum[w]
        if w < warp:
            pre = pre + sw
        tot = tot + sw
    return pre + inc - x, tot


@cute.kernel
def _cmask_kernel(
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mcnt: cute.Tensor,
    mcmask: cute.Tensor,
    mgrp: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    g, z, _ = cute.arch.block_idx()
    P = mcnt.shape[1]
    li = z // P
    pk = z % P
    lane = tidx % 32
    warp = tidx // 32
    smem = cutlass.utils.SmemAllocator()
    sm = smem.allocate_tensor(I32, cute.make_layout((4,)), 16)
    if g < mcnt[li, pk, 0]:
        lbrow = mlb.iterator.toint() + 4 * (
            Int64(li) * mlb.stride[0]
            + Int64(pk) * mlb.stride[1]
            + Int64(g) * mlb.stride[2]
            + Int64(tidx) * mlb.stride[3]
        )
        m = Int32(0)
        for c4 in cutlass.range_constexpr(8):
            v4 = cute.make_rmem_tensor((4,), F32)
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(F32, lbrow + 16 * c4, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((4,)),
                ),
                v4,
            )
            for c in cutlass.range_constexpr(4):
                bit = Int32(1) if v4[c] > EMPTY_HALF else Int32(0)
                m = m | (bit << (4 * c4 + c))
        lo = Int32(moff[li, pk, g])
        hi = Int32(moff[li, pk, g + 1])
        pbase = mpair.iterator.toint() + 4 * (
            Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1]
        )
        for e in cutlass.range(lo + tidx, hi, BM, unroll=1):
            pv = _ldi(pbase + 4 * Int64(e))
            m = m | (Int32(1) << (pv & 31))
            gr = pv >> 9
            gp = Int32(-1)
            if e > lo:
                gp = _ldi(pbase + 4 * Int64(e - 1)) >> 9
            if gr != gp:
                for k in cutlass.range(gp + 1, gr + 1, unroll=1):
                    mgrp[z, g, k] = e
        if tidx == 0:
            gl = Int32(-1)
            if hi > lo:
                gl = _ldi(pbase + 4 * Int64(hi - 1)) >> 9
            for k in cutlass.range(gl + 1, 9, unroll=1):
                mgrp[z, g, k] = hi
        for d in cutlass.range_constexpr(5):
            m = m | cute.arch.shuffle_sync_bfly(m, 1 << d)
        if lane == 0:
            sm[warp] = m
        cute.arch.barrier()
        if tidx == 0:
            mcmask[z, g] = sm[0] | sm[1] | sm[2] | sm[3]


@cute.jit
def _tile_of_slot(sbase, nk, s):
    """Index i of the kept tile holding slot s: the last i with sbase[i] <= s (sbase[nk] = total > s)."""
    a = Int32(0)
    b = nk + 1
    while a < b:
        mid = (a + b) // 2
        if sbase[mid] <= s:
            a = mid + 1
        else:
            b = mid
    return a - 1


@cute.jit
def _bucket_walk(
    sbase,
    nk,
    v,
    k,
    g0,
    z,
    mcmask,
    mgrp,
    pbase,
    tbase,
    bbase,
    vpbase,
    vtbase,
    vbbase,
    wpos,
    lane,
    WRITE: cutlass.Constexpr,
):
    """Entries of 16-row group k of virtual tile v (warp-cooperative, source order)."""
    s0 = 32 * v
    i = _tile_of_slot(sbase, nk, s0)
    cnt = Int32(0)
    lt_mask = (Int32(1) << lane) - 1
    while i < nk and sbase[i] < s0 + 32:
        g = g0 + i
        m = mcmask[z, g]
        lo = mgrp[z, g, k]
        hi = mgrp[z, g, k + 1]
        rlo = s0 - sbase[i]
        for e0 in cutlass.range(lo, hi, 32, unroll=1):
            e = e0 + lane
            keep = False
            pv = Int32(0)
            rk = Int32(0)
            if e < hi:
                pv = _ldi(pbase + 4 * Int64(e))
                c = pv & 31
                rk = cute.arch.popc(m & ((Int32(1) << c) - 1)) - rlo
                keep = rk >= 0 and rk < 32
            bal = cute.arch.vote_ballot_sync(keep)
            if const_expr(WRITE):
                if keep:
                    pos = Int64(wpos + cnt + cute.arch.popc(bal & lt_mask))
                    _sti(vpbase + 4 * pos, (pv >> 5) * 32 + rk)
                    _stf(vtbase + 4 * pos, _ldf(tbase + 4 * Int64(e)))
                    _stf(vbbase + 4 * pos, _ldf(bbase + 4 * Int64(e)))
            cnt = cnt + cute.arch.popc(bal)
        i = i + 1
    return cnt


@cute.jit
def _row_tile_of(mrp, li, pk, V):
    """Row tile a with rp[a] <= V < rp[a + 1] (binary search over the CSR row pointer)."""
    lo = Int32(0)
    hi = mrp.shape[2]
    while lo < hi:
        mid = (lo + hi) // 2
        if mrp[li, pk, mid] <= V:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@cute.jit
def _slot_prefix(mcmask, z, g0, nk, sbase, swsum, tidx):
    """sbase[i] = live keys of the kept tiles g0 .. g0 + i - 1 (i = 0 .. nk); returns the total."""
    ch = (nk + BM - 1) // BM
    i0 = tidx * ch
    i1 = i0 + ch
    i1 = i1 if i1 < nk else nk
    s = Int32(0)
    for i in cutlass.range(i0, i1, unroll=1):
        s = s + cute.arch.popc(mcmask[z, g0 + i])
    run, tot = _block_excl_scan(s, swsum, tidx)
    for i in cutlass.range(i0, i1, unroll=1):
        sbase[i] = run
        run = run + cute.arch.popc(mcmask[z, g0 + i])
    if tidx == 0:
        sbase[nk] = tot
    cute.arch.barrier()
    return tot


@cute.kernel
def _vtab_kernel(
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    mpair: cute.Tensor,
    mcnt: cute.Tensor,
    mcmask: cute.Tensor,
    mgrp: cute.Tensor,
    mvnv: cute.Tensor,
    mvkey: cute.Tensor,
    mvlb: cute.Tensor,
    mbcnt: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    V, z, _ = cute.arch.block_idx()
    P = mrp.shape[1]
    li = z // P
    pk = z % P
    lane = tidx % 32
    warp = tidx // 32
    smem = cutlass.utils.SmemAllocator()
    sbase = smem.allocate_tensor(I32, cute.make_layout((SB_MAX,)), 16)
    ssrc = smem.allocate_tensor(I32, cute.make_layout((CT,)), 16)
    swsum = smem.allocate_tensor(I32, cute.make_layout((8,)), 16)
    if V < mcnt[li, pk, 0]:
        a = _row_tile_of(mrp, li, pk, V)
        g0 = mrp[li, pk, a]
        nk = mrp[li, pk, a + 1] - g0
        v = V - g0
        L = _slot_prefix(mcmask, z, g0, nk, sbase, swsum, tidx)
        nv = (L + CT - 1) // CT
        if v == 0 and tidx == 0:
            mvnv[z, a] = nv
        if v < nv:
            if tidx < CT:
                sl = CT * v + tidx
                key = Int32(0)
                src = Int32(-1)
                if sl < L:
                    i = _tile_of_slot(sbase, nk, sl)
                    rk = sl - sbase[i]
                    m = mcmask[z, g0 + i]
                    c = Int32(0)
                    for cc in cutlass.range(CT, unroll=1):
                        if ((m >> cc) & 1) != 0:
                            if rk == 0:
                                c = cc
                            rk = rk - 1
                    key = mcols[li, pk, g0 + i] * CT + c
                    src = i * CT + c
                mvkey[z, V, tidx] = key
                ssrc[tidx] = src
            cute.arch.barrier()
            lbt0 = mlb.iterator.toint() + 4 * (
                Int64(li) * mlb.stride[0] + Int64(pk) * mlb.stride[1] + Int64(tidx) * mlb.stride[3]
            )
            vals = cute.make_rmem_tensor((CT,), F32)
            for c in cutlass.range_constexpr(CT):
                src = ssrc[c]
                val = F32(EMPTY)
                if src >= 0:
                    val = _ldf(lbt0 + 4 * (Int64(g0 + src // CT) * mlb.stride[2] + Int64(src % CT)))
                vals[c] = val
            dst = mvlb.iterator.toint() + 4 * (
                Int64(li) * mvlb.stride[0]
                + Int64(pk) * mvlb.stride[1]
                + Int64(V) * mvlb.stride[2]
                + Int64(tidx) * mvlb.stride[3]
            )
            for c4 in cutlass.range_constexpr(CT // 4):
                cute.autovec_copy(
                    cute.make_tensor(vals.iterator + 4 * c4, cute.make_layout((4,))),
                    cute.make_tensor(
                        cute.make_ptr(F32, dst + 16 * c4, cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((4,)),
                    ),
                )
            pbase = mpair.iterator.toint() + 4 * (
                Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1]
            )
            for kk in cutlass.range_constexpr(2):
                k = warp + 4 * kk
                c_ = _bucket_walk(
                    sbase,
                    nk,
                    v,
                    k,
                    g0,
                    z,
                    mcmask,
                    mgrp,
                    pbase,
                    pbase,
                    pbase,
                    pbase,
                    pbase,
                    pbase,
                    Int32(0),
                    lane,
                    False,
                )
                if lane == 0:
                    mbcnt[z, V, k] = c_


@cute.kernel
def _vent_kernel(
    mrp: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mcnt: cute.Tensor,
    mcmask: cute.Tensor,
    mgrp: cute.Tensor,
    mbcnt: cute.Tensor,
    mvpair: cute.Tensor,
    mvt: cute.Tensor,
    mvb: cute.Tensor,
    mvgrp: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    V, z, _ = cute.arch.block_idx()
    P = mrp.shape[1]
    li = z // P
    pk = z % P
    lane = tidx % 32
    warp = tidx // 32
    smem = cutlass.utils.SmemAllocator()
    sbase = smem.allocate_tensor(I32, cute.make_layout((SB_MAX,)), 16)
    soff = smem.allocate_tensor(I32, cute.make_layout((16,)), 16)
    swsum = smem.allocate_tensor(I32, cute.make_layout((8,)), 16)
    if V < mcnt[li, pk, 0]:
        a = _row_tile_of(mrp, li, pk, V)
        g0 = mrp[li, pk, a]
        nk = mrp[li, pk, a + 1] - g0
        v = V - g0
        L = _slot_prefix(mcmask, z, g0, nk, sbase, swsum, tidx)
        nv = (L + CT - 1) // CT
        if v < nv:
            s = Int32(0)
            for j in cutlass.range(tidx, 8 * v, BM, unroll=1):
                s = s + mbcnt[z, g0 + j // 8, j % 8]
            run, tot = _block_excl_scan(s, swsum, tidx)
            if tidx == 0:
                o = Int32(moff[li, pk, g0]) + tot
                for k in cutlass.range_constexpr(8):
                    soff[k] = o
                    mvgrp[z, V, k] = o
                    o = o + mbcnt[z, V, k]
                mvgrp[z, V, 8] = o
            cute.arch.barrier()
            pbase = mpair.iterator.toint() + 4 * (
                Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1]
            )
            tbase = mt.iterator.toint() + 4 * (Int64(li) * mt.stride[0] + Int64(pk) * mt.stride[1])
            bbase = mb.iterator.toint() + 4 * (Int64(li) * mb.stride[0] + Int64(pk) * mb.stride[1])
            vpbase = mvpair.iterator.toint() + 4 * (
                Int64(li) * mvpair.stride[0] + Int64(pk) * mvpair.stride[1]
            )
            vtbase = mvt.iterator.toint() + 4 * (
                Int64(li) * mvt.stride[0] + Int64(pk) * mvt.stride[1]
            )
            vbbase = mvb.iterator.toint() + 4 * (
                Int64(li) * mvb.stride[0] + Int64(pk) * mvb.stride[1]
            )
            for kk in cutlass.range_constexpr(2):
                k = warp + 4 * kk
                _bucket_walk(
                    sbase,
                    nk,
                    v,
                    k,
                    g0,
                    z,
                    mcmask,
                    mgrp,
                    pbase,
                    tbase,
                    bbase,
                    vpbase,
                    vtbase,
                    vbbase,
                    soff[k],
                    lane,
                    True,
                )
