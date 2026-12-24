# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
DH = 128
UM = 128
GROUP = 128
EPI_C = 16
NUM_SMS = 148
SMEM_MAX = 227 * 1024 - 2048


@cute.jit
def _ldv(t: cute.Tensor, off, n: cutlass.Constexpr, align: cutlass.Constexpr):
    src = cute.make_tensor(
        cute.make_ptr(F32, t.iterator.toint() + off * 4, t.memspace, assumed_align=align),
        cute.make_layout(n),
    )
    r = cute.make_rmem_tensor(cute.make_layout(n), F32)
    cute.autovec_copy(src, r)
    return r


U32 = cutlass.Uint32


@cute.jit
def _widen3(t: cute.Tensor, n: cutlass.Constexpr):
    hm = U32(4294901760)
    pu = cute.make_tensor(cute.recast_ptr(t.iterator, dtype=U32), cute.make_layout(n // 2))
    ux = cute.make_rmem_tensor(cute.make_layout(n), U32)
    for i in cutlass.range_constexpr(n // 2):
        ux[2 * i] = pu[i] << U32(16)
        ux[2 * i + 1] = pu[i] & hm
    return ux.load().bitcast(F32)


@cute.jit
def _split3(x, th: cute.Tensor, tm: cute.Tensor, tl: cute.Tensor, n: cutlass.Constexpr):
    cute.make_tensor(th.iterator, cute.make_layout(n)).store(x.to(BF16))
    r1 = x - _widen3(th, n)
    cute.make_tensor(tm.iterator, cute.make_layout(n)).store(r1.to(BF16))
    r2 = r1 - _widen3(tm, n)
    cute.make_tensor(tl.iterator, cute.make_layout(n)).store(r2.to(BF16))


@cute.jit
def _split8(
    r8: cute.Tensor,
    dh: cute.Tensor,
    dm: cute.Tensor,
    dl: cute.Tensor,
    th: cute.Tensor,
    tm: cute.Tensor,
    tl: cute.Tensor,
):
    _split3(cute.make_tensor(r8.iterator, cute.make_layout(8)).load(), th, tm, tl, 8)
    cute.autovec_copy(th, dh)
    cute.autovec_copy(tm, dm)
    cute.autovec_copy(tl, dl)


@cute.jit
def _act_load(
    ta: cute.CopyAtom,
    tAg: cute.Tensor,
    tAs: cute.Tensor,
    tb: cute.CopyAtom,
    tBg: cute.Tensor,
    tBs: cute.Tensor,
    tc: cute.CopyAtom,
    tCg: cute.Tensor,
    tUs: cute.Tensor,
    blk,
    si,
    bar,
    hq,
    GWB,
    BKR: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
):
    if cutlass.const_expr(PRO == 1):
        cute.copy(tb, tBg[None, blk, 0], tBs[None, si], tma_bar_ptr=bar)
    elif cutlass.const_expr(PRO == 2):
        n0 = blk * BKR
        jj = n0 // (2 * DH)
        cm = n0 % DH
        cute.copy(ta, tAg[None, (jj * 2 * DH + cm) // BKR, 0], tAs[None, si], tma_bar_ptr=bar)
        cute.copy(ta, tAg[None, (jj * 2 * DH + DH + cm) // BKR, 0], tUs[None, si], tma_bar_ptr=bar)
        cute.copy(tb, tBg[None, (jj * DH + cm) // BKR, 0], tBs[None, si], tma_bar_ptr=bar)
    else:
        n0 = blk * BKR
        b = n0 // DH
        cb = n0 % DH // BKR
        if b < hq:
            cute.copy(ta, tAg[None, cb, b], tAs[None, si], tma_bar_ptr=bar)
            cute.copy(tb, tBg[None, cb, b], tBs[None, si], tma_bar_ptr=bar)
        elif b < hq + GWB:
            cute.copy(tc, tCg[None, (b - hq) * (DH // BKR) + cb, 0], tBs[None, si], tma_bar_ptr=bar)
        elif b < 2 * hq + GWB:
            cute.copy(ta, tAg[None, cb, b - GWB], tAs[None, si], tma_bar_ptr=bar)
            cute.copy(tb, tBg[None, cb, b - GWB], tBs[None, si], tma_bar_ptr=bar)
        elif b < 3 * hq + GWB:
            cute.copy(tb, tBg[None, cb, b - GWB], tBs[None, si], tma_bar_ptr=bar)
        else:
            cute.copy(
                tc,
                tCg[None, (b - 3 * hq - GWB) * (DH // BKR) + cb, 1],
                tBs[None, si],
                tma_bar_ptr=bar,
            )


@cute.jit
def _stage_bytes(
    blk,
    hq,
    GWB,
    WB: cutlass.Constexpr,
    FB: cutlass.Constexpr,
    BKR: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
):
    nb = I32(WB + FB)
    if cutlass.const_expr(PRO == 2):
        nb = I32(WB + 3 * FB)
    elif cutlass.const_expr(PRO == 0):
        b = blk * BKR // DH
        if b < hq or (b >= hq + GWB and b < 2 * hq + GWB):
            nb = I32(WB + 2 * FB)
    return nb


@cute.jit
def _producer(
    tw: cute.CopyAtom,
    mw: cute.Tensor,
    sW: cute.Tensor,
    tiled_mma: cute.TiledMma,
    ktl,
    ta: cute.CopyAtom,
    tAg: cute.Tensor,
    tAs: cute.Tensor,
    tb: cute.CopyAtom,
    tBg: cute.Tensor,
    tBs: cute.Tensor,
    tc: cute.CopyAtom,
    tCg: cute.Tensor,
    tUs: cute.Tensor,
    mb,
    blk0,
    nj,
    hq,
    GWB,
    BKR: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    WB: cutlass.Constexpr,
    FB: cutlass.Constexpr,
    FULL: cutlass.Constexpr,
    EMPTY: cutlass.Constexpr,
    WT: cutlass.Constexpr = UM,
    WISB: cutlass.Constexpr = False,
):
    thr0 = tiled_mma.get_slice(0)
    if cutlass.const_expr(WISB):
        gW = thr0.partition_B(cute.local_tile(mw, (WT, BKR), (ktl, None)))
    else:
        gW = thr0.partition_A(cute.local_tile(mw, (WT, BKR), (ktl, None)))
    tWs, tWg = cpasync.tma_partition(
        tw, 0, cute.make_layout(1), cute.group_modes(sW, 0, 3), cute.group_modes(gW, 0, 3)
    )
    npre = nj
    if npre > NS:
        npre = NS
    for j in cutlass.range(npre):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                mb + FULL + j, _stage_bytes(blk0 + j, hq, GWB, WB, FB, BKR, PRO)
            )
        cute.copy(tw, tWg[None, blk0 + j], tWs[None, j], tma_bar_ptr=mb + FULL + j)
    cute.arch.griddepcontrol_wait()
    for j in cutlass.range(npre):
        _act_load(
            ta, tAg, tAs, tb, tBg, tBs, tc, tCg, tUs, blk0 + j, j, mb + FULL + j, hq, GWB, BKR, PRO
        )
    for j in cutlass.range(npre, nj):
        s = j % NS
        cute.arch.mbarrier_wait(mb + EMPTY + s, (j // NS - 1) % 2)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                mb + FULL + s, _stage_bytes(blk0 + j, hq, GWB, WB, FB, BKR, PRO)
            )
        cute.copy(tw, tWg[None, blk0 + j], tWs[None, s], tma_bar_ptr=mb + FULL + s)
        _act_load(
            ta, tAg, tAs, tb, tBg, tBs, tc, tCg, tUs, blk0 + j, s, mb + FULL + s, hq, GWB, BKR, PRO
        )


@cute.jit
def _cluster_reduce(
    red: cute.Tensor,
    out: cute.Tensor,
    rank,
    grp,
    k0,
    m0,
    tid,
    EW: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    CL: cutlass.Constexpr,
):
    M = out.shape[1]
    KO = out.shape[2]
    E4 = UM * BN // 4
    v0 = rank * E4 // CL
    v1 = (rank + 1) * E4 // CL
    base = red.iterator.toint()
    buf = cute.make_rmem_tensor(cute.make_layout((4, CL)), F32)
    acc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for v in cutlass.range(v0 + tid, v1, 32 * EW):
        f = v * 4
        cc = f // UM
        ll = f - cc * UM
        lp = cute.make_ptr(F32, base + f * 4, cute.AddressSpace.smem, assumed_align=16)
        for q in cutlass.range_constexpr(CL):
            rp = cute.arch.map_dsmem_ptr(lp, q)
            cute.autovec_copy(cute.make_tensor(rp, cute.make_layout(4)), buf[None, q])
        acc.store(buf[None, 0].load())
        for q in cutlass.range_constexpr(1, CL):
            acc.store(acc.load() + buf[None, q].load())
        mm = m0 + cc
        kk = k0 + ll
        if mm < M and kk < KO:
            off = I64(grp) * I64(out.stride[0]) + I64(mm) * I64(out.stride[1]) + I64(kk)
            dst = cute.make_tensor(
                cute.make_ptr(F32, out.iterator.toint() + off * 4, out.memspace, assumed_align=16),
                cute.make_layout(4),
            )
            cute.autovec_copy(acc, dst)


@cute.jit
def _store_tile(
    out: cute.Tensor,
    racc: cute.Tensor,
    tLd_c: cute.Tensor,
    z,
    m0,
    k0,
    half,
    NWG: cutlass.Constexpr,
    NCH: cutlass.Constexpr,
):
    M = out.shape[1]
    KO = out.shape[2]
    for jj in cutlass.range_constexpr(NCH):
        tc = tLd_c[None, None, NWG * jj + half]
        for e in cutlass.range_constexpr(cute.size(tc)):
            c = tc[e]
            kk = k0 + c[0]
            mm = m0 + c[1]
            if kk < KO and mm < M:
                out[z, mm, kk] = racc[e, jj]


@cute.kernel
def gemm_kernel(
    tiled_mma: cute.TiledMma,
    tw0: cute.CopyAtom,
    mw0: cute.Tensor,
    tw1: cute.CopyAtom,
    mw1: cute.Tensor,
    ta: cute.CopyAtom,
    ma: cute.Tensor,
    tb: cute.CopyAtom,
    mbt: cute.Tensor,
    tc: cute.CopyAtom,
    mc: cute.Tensor,
    mSt: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    nkt0: I32,
    nsplit: I32,
    nunits: I32,
    hq: I32,
    trig: I32,
    w_layout: cute.ComposedLayout,
    p_layout: cute.ComposedLayout,
    pw_layout: cute.ComposedLayout,
    f_layout: cute.ComposedLayout,
    BN: cutlass.Constexpr,
    BKR: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    EW: cutlass.Constexpr,
    SPW: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    CL: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
):
    GWB = I32(mc.shape[1] // DH)
    wi = cute.arch.warp_idx()
    wi = cute.arch.make_warp_uniform(wi)
    lane = cute.arch.lane_idx()
    tid, _, _ = cute.arch.thread_idx()
    kt, mt, z = cute.arch.block_idx()
    SPLIT0 = EW
    TMA_WARP = EW + SPW
    MMA_WARP = EW + SPW + 1
    G = GROUP // BKR
    KSTEPS = BKR // 16
    WB = UM * BKR * 2
    FB = BN * BKR * 4
    job = I32(0)
    ktl = kt
    if cutlass.const_expr(TWO):
        if kt >= nkt0:
            job = I32(1)
            ktl = kt - nkt0
    if wi == TMA_WARP:
        cpasync.prefetch_descriptor(tb)
        if cutlass.const_expr(PRO != 1):
            cpasync.prefetch_descriptor(ta)
        if cutlass.const_expr(PRO == 0):
            cpasync.prefetch_descriptor(tc)
        if job == 0:
            cpasync.prefetch_descriptor(tw0)
        elif cutlass.const_expr(TWO):
            cpasync.prefetch_descriptor(tw1)
    smem = cutlass.utils.SmemAllocator()
    rW = smem.allocate_tensor(BF16, w_layout.outer, byte_alignment=1024)
    sW = cute.make_tensor(cute.recast_ptr(rW.iterator, w_layout.inner, dtype=BF16), w_layout.outer)
    fB = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    fA = fB
    fC = fB
    if cutlass.const_expr(PRO != 1):
        fA = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    if cutlass.const_expr(PRO == 2):
        fC = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    rPh = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPm = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPl = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    NBAR = 2 * NS + 2 * NB + 4
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    FULL = 0
    EMPTY = NS
    B16_FULL = 2 * NS
    B16_EMPTY = 2 * NS + NB
    ACC_FULL = 2 * NS + 2 * NB
    ACC_EMPTY = ACC_FULL + 2
    mb = s_mb.iterator
    TMEM_COLS = 32
    while TMEM_COLS < 2 * BN:
        TMEM_COLS *= 2
    red = s_tm
    if cutlass.const_expr(CL > 1):
        red = smem.allocate_tensor(F32, cute.make_layout(UM * BN), byte_alignment=16)
    if wi == 0:
        cute.arch.alloc_tmem(TMEM_COLS, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(NS):
            cute.arch.mbarrier_init(mb + FULL + i, 1)
            cute.arch.mbarrier_init(mb + EMPTY + i, 1 + SPW)
        for i in cutlass.range_constexpr(NB):
            cute.arch.mbarrier_init(mb + B16_FULL + i, SPW)
            cute.arch.mbarrier_init(mb + B16_EMPTY + i, 1)
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, EW)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((UM, BN)))
    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    tAcc1 = cute.make_tensor(tmem_ptr + BN, acc_fake.layout)
    blk0 = z * nunits // nsplit
    nj = (z + 1) * nunits // nsplit - blk0
    ngrp = (nj + G - 1) // G
    if wi == TMA_WARP:
        gA = cute.local_tile(ma, (BN, BKR), (mt, None, None))
        gB = cute.local_tile(mbt, (BN, BKR), (mt, None, None))
        gC = cute.local_tile(mc, (BN, BKR), (mt, None, None))
        tAs, tAg = cpasync.tma_partition(
            ta, 0, cute.make_layout(1), cute.group_modes(fA, 0, 2), cute.group_modes(gA, 0, 2)
        )
        tUs, _u = cpasync.tma_partition(
            ta, 0, cute.make_layout(1), cute.group_modes(fC, 0, 2), cute.group_modes(gA, 0, 2)
        )
        tBs, tBg = cpasync.tma_partition(
            tb, 0, cute.make_layout(1), cute.group_modes(fB, 0, 2), cute.group_modes(gB, 0, 2)
        )
        _c, tCg = cpasync.tma_partition(
            tc, 0, cute.make_layout(1), cute.group_modes(fB, 0, 2), cute.group_modes(gC, 0, 2)
        )
        if job == 0:
            _producer(
                tw0,
                mw0,
                sW,
                tiled_mma,
                ktl,
                ta,
                tAg,
                tAs,
                tb,
                tBg,
                tBs,
                tc,
                tCg,
                tUs,
                mb,
                blk0,
                nj,
                hq,
                GWB,
                BKR,
                NS,
                PRO,
                WB,
                FB,
                FULL,
                EMPTY,
            )
        elif cutlass.const_expr(TWO):
            _producer(
                tw1,
                mw1,
                sW,
                tiled_mma,
                ktl,
                ta,
                tAg,
                tAs,
                tb,
                tBg,
                tBs,
                tc,
                tCg,
                tUs,
                mb,
                blk0,
                nj,
                hq,
                GWB,
                BKR,
                NS,
                PRO,
                WB,
                FB,
                FULL,
                EMPTY,
            )
    elif wi == MMA_WARP:
        sPh = cute.make_tensor(
            cute.recast_ptr(rPh.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPm = cute.make_tensor(
            cute.recast_ptr(rPm.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPl = cute.make_tensor(
            cute.recast_ptr(rPl.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        uW = tiled_mma.make_fragment_A(sW)
        uP = (
            tiled_mma.make_fragment_B(sPl),
            tiled_mma.make_fragment_B(sPm),
            tiled_mma.make_fragment_B(sPh),
        )
        for j in cutlass.range(nj):
            s = j % NS
            sb = j % NB
            g = j // G
            slot = g % 2
            accf = j % G != 0
            if j % G == 0 and g >= 2:
                cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, (g - 2) // 2 % 2)
            cute.arch.mbarrier_wait(mb + FULL + s, j // NS % 2)
            cute.arch.mbarrier_wait(mb + B16_FULL + sb, j // NB % 2)
            for pi in cutlass.range_constexpr(3):
                for q in cutlass.range_constexpr(KSTEPS):
                    if cutlass.const_expr(pi == 0 and q == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, accf)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    fa = uW[None, None, q, s]
                    fb = uP[pi][None, None, q, sb]
                    if slot == 0:
                        cute.gemm(tiled_mma, tAcc0, fa, fb, tAcc0)
                    else:
                        cute.gemm(tiled_mma, tAcc1, fa, fb, tAcc1)
            with cute.arch.elect_one():
                tcgen05.commit(mb + B16_EMPTY + sb)
                tcgen05.commit(mb + EMPTY + s)
            if j % G == G - 1 or j == nj - 1:
                with cute.arch.elect_one():
                    tcgen05.commit(mb + ACC_FULL + slot)
    elif wi >= SPLIT0:
        st = tid - 32 * SPLIT0
        wP = (
            cute.make_tensor(
                cute.recast_ptr(rPh.iterator, pw_layout.inner, dtype=BF16), pw_layout.outer
            ),
            cute.make_tensor(
                cute.recast_ptr(rPm.iterator, pw_layout.inner, dtype=BF16), pw_layout.outer
            ),
            cute.make_tensor(
                cute.recast_ptr(rPl.iterator, pw_layout.inner, dtype=BF16), pw_layout.outer
            ),
        )
        r8 = cute.make_rmem_tensor(cute.make_layout((1, 8)), F32)
        x8 = cute.make_rmem_tensor(cute.make_layout((1, 8)), F32)
        u8 = cute.make_rmem_tensor(cute.make_layout((1, 8)), F32)
        g8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        th = cute.make_rmem_tensor(cute.make_layout((1, 8)), BF16)
        tm = cute.make_rmem_tensor(cute.make_layout((1, 8)), BF16)
        tl = cute.make_rmem_tensor(cute.make_layout((1, 8)), BF16)
        NCHK = BN * BKR // 8
        NIT = (NCHK + 32 * SPW - 1) // (32 * SPW)
        rr0 = st % BN
        M = mbt.shape[0]
        cur_inv = F32(0.0)
        cur_tt = F32(0.0)
        nxt_inv = F32(0.0)
        nxt_tt = F32(0.0)
        srow = I64(0)
        if cutlass.const_expr(PRO == 0):
            cute.arch.griddepcontrol_wait()
            rowc = mt * BN + rr0
            if rowc >= M:
                rowc = M - 1
            srow = I64(rowc) * I64(2 * hq)
            bf = blk0 * BKR // DH
            hh = I32(0)
            if bf < hq:
                hh = bf
            elif bf >= hq + GWB and bf < 2 * hq + GWB:
                hh = bf - GWB
            sv = _ldv(mSt, (srow + I64(hh)) * 2, 2, 8)
            nxt_inv = sv[0]
            nxt_tt = sv[1]
        for j in cutlass.range(nj):
            s = j % NS
            sb = j % NB
            blk = blk0 + j
            n0 = blk * BKR
            b = n0 // DH
            c0 = n0 % DH
            if cutlass.const_expr(PRO == 0):
                if c0 == 0 or j == 0:
                    cur_inv = nxt_inv
                    cur_tt = nxt_tt
                    b1 = b + 1
                    hh1 = I32(0)
                    if b1 < hq:
                        hh1 = b1
                    elif b1 >= hq + GWB and b1 < 2 * hq + GWB:
                        hh1 = b1 - GWB
                    sv1 = _ldv(mSt, (srow + I64(hh1)) * 2, 2, 8)
                    nxt_inv = sv1[0]
                    nxt_tt = sv1[1]
            cute.arch.mbarrier_wait(mb + FULL + s, j // NS % 2)
            if j >= NB:
                cute.arch.mbarrier_wait(mb + B16_EMPTY + sb, (j // NB - 1) % 2)
            fBs = fB[None, None, s]
            fAs = fA[None, None, s]
            fCs = fC[None, None, s]
            is_up = n0 % (2 * DH) >= DH
            kind = I32(0)
            if b < hq:
                kind = I32(1)
            elif b >= hq + GWB and b < 2 * hq + GWB:
                kind = I32(2)
            ga = mGq.iterator.toint()
            if kind == 2:
                ga = mGk.iterator.toint()
            for it in cutlass.range_constexpr(NIT):
                c = st + it * 32 * SPW
                if c < NCHK:
                    rr = c % BN
                    kc = c // BN
                    cute.autovec_copy(cute.local_tile(fBs, (1, 8), (rr, kc)), r8)
                    if cutlass.const_expr(PRO == 2):
                        cute.autovec_copy(cute.local_tile(fAs, (1, 8), (rr, kc)), x8)
                        cute.autovec_copy(cute.local_tile(fCs, (1, 8), (rr, kc)), u8)
                        for i in cutlass.range_constexpr(8):
                            gg = x8[0, i]
                            sg = cute.arch.rcp_approx(
                                F32(1.0)
                                + cute.math.exp2(gg * F32(-1.4426950408889634), fastmath=True)
                            )
                            ts = r8[0, i] * sg
                            if is_up:
                                r8[0, i] = ts * gg
                            else:
                                r8[0, i] = ts * u8[0, i] * (F32(1.0) + gg * (F32(1.0) - sg))
                    if cutlass.const_expr(PRO == 0):
                        if kind != 0:
                            cute.autovec_copy(cute.local_tile(fAs, (1, 8), (rr, kc)), x8)
                            gco = I64(c0 + kc * 8)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        F32, ga + gco * 4, mGq.memspace, assumed_align=16
                                    ),
                                    cute.make_layout(8),
                                ),
                                g8,
                            )
                            for i in cutlass.range_constexpr(8):
                                r8[0, i] = cur_inv * (r8[0, i] * g8[i] - x8[0, i] * cur_tt)
                    _split8(
                        r8,
                        cute.local_tile(wP[0][None, None, sb], (1, 8), (rr, kc)),
                        cute.local_tile(wP[1][None, None, sb], (1, 8), (rr, kc)),
                        cute.local_tile(wP[2][None, None, sb], (1, 8), (rr, kc)),
                        th,
                        tm,
                        tl,
                    )
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + B16_FULL + sb)
                cute.arch.mbarrier_arrive(mb + EMPTY + s)
    else:
        NWG = EW // 4
        NCH = BN // EPI_C // NWG
        half = wi // 4
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI_C),)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((UM, BN))), epi_tiler
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        tLd_s0 = thr_ld.partition_S(cute.zipped_divide(tAcc0, epi_tiler))
        tLd_s1 = thr_ld.partition_S(cute.zipped_divide(tAcc1, epi_tiler))
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
        racc.fill(0.0)
        for g in cutlass.range(ngrp):
            slot = g % 2
            cute.arch.mbarrier_wait(mb + ACC_FULL + slot, g // 2 % 2)
            if slot == 0:
                for jj in cutlass.range_constexpr(NCH):
                    cute.copy(tld, tLd_s0[None, None, NWG * jj + half], vt)
                    for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                        racc[e, jj], racc[e + 1, jj] = cute.arch.add_packed_f32x2(
                            (racc[e, jj], racc[e + 1, jj]), (vt[e], vt[e + 1])
                        )
            else:
                for jj in cutlass.range_constexpr(NCH):
                    cute.copy(tld, tLd_s1[None, None, NWG * jj + half], vt)
                    for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                        racc[e, jj], racc[e + 1, jj] = cute.arch.add_packed_f32x2(
                            (racc[e, jj], racc[e + 1, jj]), (vt[e], vt[e + 1])
                        )
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + ACC_EMPTY + slot)
        if cutlass.const_expr(CL > 1):
            for jj in cutlass.range_constexpr(NCH):
                tcc = tLd_c[None, None, NWG * jj + half]
                for e in cutlass.range_constexpr(cute.size(tcc)):
                    c = tcc[e]
                    red[c[1] * UM + c[0]] = racc[e, jj]
        else:
            if trig != 0:
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            if job == 0:
                _store_tile(out0, racc, tLd_c, z, mt * BN, ktl * UM, half, NWG, NCH)
            elif cutlass.const_expr(TWO):
                _store_tile(out1, racc, tLd_c, z, mt * BN, ktl * UM, half, NWG, NCH)
    if cutlass.const_expr(CL > 1):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wi < EW:
            if trig != 0:
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            if job == 0:
                _cluster_reduce(red, out0, z % CL, z // CL, ktl * UM, mt * BN, tid, EW, BN, CL)
            elif cutlass.const_expr(TWO):
                _cluster_reduce(red, out1, z % CL, z // CL, ktl * UM, mt * BN, tid, EW, BN, CL)
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
    cute.arch.barrier()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)
    cute.arch.griddepcontrol_wait()


@cute.jit
def gemm_host(
    w0: cute.Tensor,
    w1: cute.Tensor,
    xa: cute.Tensor,
    xb: cute.Tensor,
    xc: cute.Tensor,
    st: cute.Tensor,
    gq: cute.Tensor,
    gk: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    nsplit: I32,
    hq: I32,
    trig: I32,
    stream,
    BN: cutlass.Constexpr,
    BKR: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    EW: cutlass.Constexpr,
    SPW: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    CL: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
):
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.MN, OperandMajorMode.K, F32, tcgen05.CtaGroup.ONE, (UM, BN)
    )
    tiler = (UM, BN, BKR)
    w_layout = sm100_utils.make_smem_layout_a(tiled_mma, tiler, BF16, NS)
    p_layout = sm100_utils.make_smem_layout_b(tiled_mma, tiler, BF16, NB)
    pw_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, BKR), BF16, NB)
    f_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, BKR), F32, NS)
    f_one = cute.slice_(
        sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, BKR), F32, 1), (None, None, 0)
    )
    w_one = cute.slice_(w_layout, (None, None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
    tw0, mw0 = cute.nvgpu.make_tiled_tma_atom_A(op, w0, w_one, tiler, tiled_mma)
    tw1, mw1 = cute.nvgpu.make_tiled_tma_atom_A(op, w1, w_one, tiler, tiled_mma)
    fop = cpasync.CopyBulkTensorTileG2SOp()
    ta, ma = cpasync.make_tiled_tma_atom(fop, xa, f_one, (BN, BKR))
    tb, mbt = cpasync.make_tiled_tma_atom(fop, xb, f_one, (BN, BKR))
    tc, mc = cpasync.make_tiled_tma_atom(fop, xc, f_one, (BN, BKR))
    K0 = w0.shape[0]
    N = w0.shape[1]
    M = xb.shape[0]
    nkt0 = (K0 + UM - 1) // UM
    nkt = nkt0
    if cutlass.const_expr(TWO):
        nkt = nkt0 + (w1.shape[0] + UM - 1) // UM
    nmt = (M + BN - 1) // BN
    nunits = N // BKR
    gemm_kernel(
        tiled_mma,
        tw0,
        mw0,
        tw1,
        mw1,
        ta,
        ma,
        tb,
        mbt,
        tc,
        mc,
        st,
        gq,
        gk,
        out0,
        out1,
        I32(nkt0),
        nsplit,
        I32(nunits),
        hq,
        trig,
        w_layout,
        p_layout,
        pw_layout,
        f_layout,
        BN,
        BKR,
        NS,
        NB,
        EW,
        SPW,
        TWO,
        CL,
        PRO,
    ).launch(
        grid=(nkt, nmt, nsplit),
        block=(32 * (EW + SPW + 2), 1, 1),
        cluster=(1, 1, CL),
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=1,
    )


RED_THR = 128


@cute.kernel
def reduce_kernel(
    ws0: cute.Tensor, y0: cute.Tensor, ws1: cute.Tensor, y1: cute.Tensor, v0: I32, v1: I32
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    S = ws0.shape[0]
    vi = bid * RED_THR + tid
    v = I64(vi)
    cute.arch.griddepcontrol_wait()
    acc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    if vi < v0:
        lds = I64(ws0.stride[0])
        acc.store(_ldv(ws0, v * 4, 4, 16).load())
        for q in cutlass.range(1, S):
            acc.store(acc.load() + _ldv(ws0, I64(q) * lds + v * 4, 4, 16).load())
        cute.autovec_copy(
            acc,
            cute.make_tensor(
                cute.make_ptr(F32, y0.iterator.toint() + v * 16, y0.memspace, assumed_align=16),
                cute.make_layout(4),
            ),
        )
    elif vi < v0 + v1:
        u = I64(vi - v0)
        lds = I64(ws1.stride[0])
        acc.store(_ldv(ws1, u * 4, 4, 16).load())
        for q in cutlass.range(1, S):
            acc.store(acc.load() + _ldv(ws1, I64(q) * lds + u * 4, 4, 16).load())
        cute.autovec_copy(
            acc,
            cute.make_tensor(
                cute.make_ptr(F32, y1.iterator.toint() + u * 16, y1.memspace, assumed_align=16),
                cute.make_layout(4),
            ),
        )
    cute.arch.griddepcontrol_wait()


@cute.jit
def reduce_host(
    ws0: cute.Tensor, y0: cute.Tensor, ws1: cute.Tensor, y1: cute.Tensor, v0: I32, v1: I32, stream
):
    tot = v0 + v1
    reduce_kernel(ws0, y0, ws1, y1, v0, v1).launch(
        grid=((tot + RED_THR - 1) // RED_THR, 1, 1),
        block=(RED_THR, 1, 1),
        stream=stream,
        use_pdl=True,
    )


_CACHE: dict = {}
_OPTS = "--enable-tvm-ffi"


def _sym(div=1):
    return cute.sym_int64(divisibility=div)


def _f32_3d():
    return make_fake_tensor(
        F32, (_sym(), _sym(), _sym()), stride=(_sym(4), 1, _sym(4)), assumed_align=16
    )


def _f32_1d():
    return make_fake_tensor(F32, (_sym(),), stride=(1,), assumed_align=16)


def _get_gemm(cfg, two: bool, cl: int, pdl: bool, pro: int):
    key = ("gemm", cfg, two, cl, pdl, pro)
    fn = _CACHE.get(key)
    if fn is None:
        BN, BKR, NS, NB, EW, SPW = cfg
        k, n = (_sym(), _sym(GROUP))
        fw0 = make_fake_tensor(BF16, (k, n), stride=(1, _sym(8)), assumed_align=16)
        fw1 = make_fake_tensor(BF16, (_sym(), n), stride=(1, _sym(8)), assumed_align=16)
        fo0 = make_fake_tensor(
            F32, (_sym(), _sym(), _sym()), stride=(_sym(4), _sym(4), 1), assumed_align=16
        )
        fo1 = make_fake_tensor(
            F32, (_sym(), _sym(), _sym()), stride=(_sym(4), _sym(4), 1), assumed_align=16
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            gemm_host,
            fw0,
            fw1,
            _f32_3d(),
            _f32_3d(),
            _f32_3d(),
            _f32_1d(),
            _f32_1d(),
            _f32_1d(),
            fo0,
            fo1,
            I32(1),
            I32(0),
            I32(0),
            stream,
            BN,
            BKR,
            NS,
            NB,
            EW,
            SPW,
            two,
            cl,
            pdl,
            pro,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


def _get_reduce():
    key = ("reduce",)
    fn = _CACHE.get(key)
    if fn is None:
        fw = make_fake_tensor(F32, (_sym(), _sym()), stride=(_sym(4), 1), assumed_align=16)
        fw1 = make_fake_tensor(F32, (_sym(), _sym()), stride=(_sym(4), 1), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            reduce_host, fw, _f32_1d(), fw1, _f32_1d(), I32(0), I32(0), stream, options=_OPTS
        )
        _CACHE[key] = fn
    return fn


def _smem_bytes(cfg, pro, cl=1):
    BN, BKR, NS, NB, EW, SPW = cfg
    nf = 1 if pro == 1 else 3 if pro == 2 else 2
    red = UM * BN * 4 if cl > 1 else 0
    return NS * (UM * BKR * 2 + nf * BN * BKR * 4) + NB * 3 * BN * BKR * 2 + red + 1024


def _cfg(pro, bn, cl=1):
    bkr = 64 if bn <= 32 else 32
    ew = 4 if bn <= 64 else 8
    spw = 4 if bn <= 32 else 8
    nb = 2
    ns = 2
    while ns < 12 and _smem_bytes((bn, bkr, ns + 1, nb, ew, spw), pro, cl) <= SMEM_MAX:
        ns += 1
    return (bn, bkr, ns, nb, ew, spw)


_CL_CAP = {1: NUM_SMS, 2: NUM_SMS - 4, 4: NUM_SMS * 7 // 8, 8: NUM_SMS * 3 // 4}


def _plan(m, k, k2, n, pro):
    bn = 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128
    if 64 < m <= 128 and (
        pro == 2 or (pro == 1 and k2 == 0 and (k <= 2048)) or (pro == 0 and n <= 8192)
    ):
        bn = 64
    cfg = _cfg(pro, bn)
    BKR = cfg[1]
    nkt = -(-k // UM) + -(-k2 // UM)
    nmt = -(-m // bn)
    tiles = nkt * nmt
    nblk = n // BKR
    nf = 1.0 if pro == 1 else 1.5 if pro == 2 else 1.6
    hbm = 2.0 * n * (k + k2) + 4.0 * nf * n * m
    l2 = 2.0 * n * (k + k2) * nmt + 4.0 * nf * n * bn * nmt * nkt
    clk = max(bn / 2.0, 24.0)
    best = None
    for cl in (1, 2, 4, 8):
        if cl > 1 and _cfg(pro, bn, cl)[2] < 3:
            continue
        for grp in range(1, max(1, nblk // (cl * 2)) + 1):
            s = cl * grp
            ctas = tiles * s
            if s > 1 and ctas > _CL_CAP[cl]:
                break
            waves = -(-ctas // NUM_SMS)
            t_mma = waves * -(-nblk // s) * BKR / 16 * 3 * clk / 1900.0
            act = min(ctas, NUM_SMS)
            t_mem = hbm / min(6500000.0, act * 50000.0) + l2 / (act * 200000.0)
            t_red = 0.0 if grp == 1 else 5.0 + (2 * grp + 1) * m * (k + k2) * 4.0 / 6000000.0
            t = max(t_mma, t_mem) + t_red + (0.3 if cl > 1 else 0.0)
            if best is None or t < best[0] - 1e-09:
                best = (t, cl, grp)
    return (_cfg(pro, bn, best[1]), best[1], best[2])


def gemm(pro, xa, xb, xc, st, gq, gk, w, w2, y, y2, m, hq, pdl):
    """y (M, K) [, y2 (M, K2)] = P @ w [, P @ w2]; xa / xb / xc the 3-D fp32 operand views."""
    n, k0 = w.shape
    two = w2 is not None
    k1 = w2.shape[1] if two else 0
    cfg, cl, grp = _plan(m, k0, k1, n, pro)
    nsplit = cl * grp
    fn = _get_gemm(cfg, two, cl, pdl, pro)
    wt0 = w.t()
    wt1 = w2.t() if two else wt0
    if grp == 1:
        out0 = y.view(1, m, k0)
        out1 = y2.view(1, m, k1) if two else out0
        fn(wt0, wt1, xa, xb, xc, st, gq, gk, out0, out1, nsplit, hq, 0)
        return
    dev = y.device
    ws0 = torch.empty((grp, m, k0), dtype=torch.float32, device=dev)
    ws1 = torch.empty((grp, m, k1), dtype=torch.float32, device=dev) if two else ws0
    v0 = m * k0 // 4
    v1 = m * k1 // 4 if two else 0
    _yc = y if y.is_contiguous() else torch.empty(y.shape, dtype=y.dtype, device=y.device)
    _y2c = (
        (y2 if y2.is_contiguous() else torch.empty(y2.shape, dtype=y2.dtype, device=y2.device))
        if two
        else None
    )
    yy1 = _y2c.view(-1) if two else _yc.view(-1)
    _r = _get_reduce()
    _a = (ws0.view(grp, -1), _yc.view(-1), ws1.view(grp, -1), yy1, v0, v1)
    fn(wt0, wt1, xa, xb, xc, st, gq, gk, ws0, ws1, nsplit, hq, 1)
    _r(*_a)
    if _yc is not y:
        y.copy_(_yc)
    if two and _y2c is not y2:
        y2.copy_(_y2c)


def _v3(t, rows, cols, nl, lstride):
    """(rows, cols, nl) view of a row-major fp32 buffer: element (r, c, l) at r * stride0 + c + l * lstride."""
    return torch.as_strided(t, (rows, cols, nl), (t.stride(0), 1, lstride))


def plain_bwd(dy, w, w2, y, y2, pdl):
    m = dy.shape[0]
    x = _v3(dy, m, dy.shape[1], 1, dy.numel())
    g = dy.view(-1)
    gemm(1, x, x, x, g, g, g, w, w2, y, y2, m, 0, pdl)
