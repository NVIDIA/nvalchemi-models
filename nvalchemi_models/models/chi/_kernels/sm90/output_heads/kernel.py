# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chi v3 post-layer head (MID M, packed batch) in CuTe DSL for sm_90a."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.utils import LayoutEnum

T_BM, T_BNI, T_BK, T_ST, T_WM, T_WN = 32, 32, 32, 3, 2, 4
T_NT = 32 * T_WM * T_WN
T_LDA = T_BK + 8
T_LDB = 2 * T_BNI + 4
G_BM, G_BN, G_BK, G_ST, G_WM, G_WN, G_WK = 64, 32, 32, 3, 2, 2, 2
G_NTG = 32 * G_WM * G_WN
G_NT = G_NTG * G_WK
G_LDK = G_BK + 8
ROW_NT = 128
ROWS_NT = 128
SAMP_NT = 128


def _align(n, a=256):
    return (n + a - 1) // a * a


@cute.jit
def _row_sum(v, red: cute.Tensor, lane: Int32, warp: Int32, NW: cutlass.Constexpr):
    """CTA-wide fp32 sum in a fixed order (butterfly per warp, then the NW warp sums in order), same in every thread."""
    v = cute.arch.warp_reduction_sum(v)
    if lane == 0:
        red[warp] = v
    cute.arch.barrier()
    t = red[0]
    for w in cutlass.range_constexpr(1, NW):
        t = t + red[w]
    return t


@cute.jit
def _prep_owner_build(
    sid: cute.Tensor,
    dsid: cute.Tensor,
    d2s: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    k: Int32,
    M: Int32,
    S: Int32,
    DS: Int32,
    K: cutlass.Constexpr,
    NT: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32
    smem = cutlass.utils.SmemAllocator()
    warps = smem.allocate_tensor(Int32, cute.make_layout((NT // 32,)), 16)
    base = Int32(0)
    for chunk in cutlass.range((M + NT - 1) // NT):
        row = chunk * NT + tidx
        match = False
        if row < M:
            sv = sid[row]
            ko = Int32(-1)
            dr = Int32(-1)
            if sv >= Int64(0) and sv < Int64(S):
                dv = dsid[Int32(sv)]
                if dv < Int64(0):
                    dv = Int64(0)
                if dv > Int64(DS - 1):
                    dv = Int64(DS - 1)
                dr = Int32(dv)
                kv = d2s[dr]
                if kv >= Int64(0) and kv < Int64(K):
                    ko = Int32(kv)
            match = ko == k
        votes = cute.arch.vote_ballot_sync(match)
        nwarp = Int32(cute.arch.popc(votes))
        if lane == 0:
            warps[warp] = nwarp
        cute.arch.barrier()
        preceding = Int32(0)
        batch = Int32(0)
        for w in cutlass.range_constexpr(NT // 32):
            c = warps[w]
            batch = batch + c
            if w < warp:
                preceding = preceding + c
        before = Int32(cute.arch.popc(votes & ((Int32(1) << lane) - 1)))
        if match:
            ids[k, base + preceding + before] = row
        base = base + batch
        cute.arch.barrier()
    if tidx == 0:
        counts[k] = base


@cute.jit
def _prep_pack_build(
    sid: cute.Tensor,
    pack_starts: cute.Tensor,
    sample: Int32,
    M: Int32,
    N: Int32,
    NT: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane, warp = tidx % 32, tidx // 32
    smem = cutlass.utils.SmemAllocator()
    firsts = smem.allocate_tensor(Int32, cute.make_layout((NT // 32,)), 16)
    first = M
    for row in cutlass.range(tidx, M, NT):
        if sid[row] == Int64(sample):
            if row < first:
                first = row
    first = -cute.arch.warp_reduction_max(-first)
    if lane == 0:
        firsts[warp] = first
    cute.arch.barrier()
    if tidx == 0:
        first = firsts[0]
        for w in cutlass.range_constexpr(1, NT // 32):
            f = firsts[w]
            if f < first:
                first = f
        begin = Int32(-1)
        if first < M:
            begin = (first // N) * N
        pack_starts[sample] = begin


@cute.kernel
def _prep_kernel(
    x: cute.Tensor,
    gf: cute.Tensor,
    sid: cute.Tensor,
    dsid: cute.Tensor,
    d2s: cute.Tensor,
    xh: cute.Tensor,
    xm: cute.Tensor,
    xl: cute.Tensor,
    rstd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    dedh: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pack_starts: cute.Tensor,
    M: Int32,
    S: Int32,
    DS: Int32,
    N: Int32,
    eps: Float64,
    D: cutlass.Constexpr,
    K: cutlass.Constexpr,
    ZD: cutlass.Constexpr,
    PACK: cutlass.Constexpr,
):
    NT = 256 if D % 256 == 0 else 128
    NV = D // NT
    tidx, _, _ = cute.arch.thread_idx()
    m, _, _ = cute.arch.block_idx()
    if m < M:
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float64, cute.make_layout((NT // 32,)), 16)
        xv = cute.make_rmem_tensor(cute.make_layout((NV,)), Float32)
        gv = cute.make_rmem_tensor(cute.make_layout((NV,)), Float32)
        acc = Float64(0.0)
        for j in cutlass.range_constexpr(NV):
            v = x[m, tidx + NT * j]
            xv[j] = v
            gv[j] = gf[tidx + NT * j]
            acc = cute.fma(Float64(v), Float64(v), acc)
        acc = _row_sum(acc, red, lane, warp, NT // 32)
        r = Float64(1.0) / cute.math.sqrt(acc / Float64(D) + Float64(eps))
        for j in cutlass.range_constexpr(NV):
            d = tidx + NT * j
            v = Float64(xv[j]) * r * Float64(gv[j])
            h = BFloat16(v)
            r1 = v - Float64(h)
            mi = BFloat16(r1)
            xh[m, d] = h
            xm[m, d] = mi
            r2 = r1 - Float64(mi)
            lo = BFloat16(r2)
            xl[m, d] = lo
            if cutlass.const_expr(ZD):
                dedh[m, d] = Float32(0.0)
        if tidx == 0:
            rstd[m] = Float32(r)
            sv = sid[m]
            ko = Int32(-1)
            dr = Int32(-1)
            if sv >= Int64(0) and sv < Int64(S):
                dv = dsid[Int32(sv)]
                if dv < Int64(0):
                    dv = Int64(0)
                if dv > Int64(DS - 1):
                    dv = Int64(DS - 1)
                dr = Int32(dv)
                kv = d2s[dr]
                if kv >= Int64(0) and kv < Int64(K):
                    ko = Int32(kv)
            kown[m] = ko
            dsr[m] = dr
    else:
        task = m - M
        owner_tasks = 0 if ZD else K
        if task < owner_tasks:
            if cutlass.const_expr(not ZD):
                _prep_owner_build(sid, dsid, d2s, ids, counts, task, M, S, DS, K, NT)
        else:
            if cutlass.const_expr(PACK):
                _prep_pack_build(sid, pack_starts, task - owner_tasks, M, N, NT)


W_BN, W_BK, W_ST, W_NT = 32, 32, 2, 128
W_LDW = 2 * W_BN + 4
W_LDE = W_BN + 4


@cute.jit
def _wg_mma(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    a: cute.Tensor,
    b: cute.Tensor,
    accumulate: cutlass.Constexpr,
):
    atom = cute.make_mma_atom(tiled_mma.op)
    atom.set(warpgroup.Field.ACCUMULATE, accumulate)
    cute.gemm(atom, acc, a, b, acc)


@cute.jit
def _n64_b_operand(
    fragment: cute.Tensor, row_half: cutlass.Constexpr, k_half: cutlass.Constexpr, stage: Int32
):
    b = fragment[None, row_half, k_half, stage]
    return cute.make_tensor(b.iterator, cute.append(b.layout, cute.make_layout(1)))


@cute.jit
def _fwd_core_direct_n64(
    mXh: cute.Tensor,
    mXm: cute.Tensor,
    mXl: cute.Tensor,
    atom_xh: cute.CopyAtom,
    atom_xm: cute.CopyAtom,
    atom_xl: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX_layout: cute.ComposedLayout,
    sW_layout: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
    bm: Int32,
    RW: cutlass.Constexpr = 0,
    KN: cutlass.Constexpr = 1,
):
    BN, BK, ST = W_BN, W_BK, W_ST
    NPO = (BM * OUT + W_NT - 1) // W_NT
    tidx, _, _ = cute.arch.thread_idx()
    bx_, bs, ks = cute.arch.block_idx()
    if cutlass.const_expr(RW > 0):
        bm = (ks // KN) * RW + bx_
        ks = ks % KN
    ca = tidx // 4
    kq = 2 * (tidx % 4)
    smem = cutlass.utils.SmemAllocator()
    x_raw_lay = cute.make_layout((cute.cosize(sX_layout.outer),))
    xhr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xmr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xlr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    sXh = cute.make_tensor(cute.recast_ptr(xhr.iterator, sX_layout.inner), sX_layout.outer)
    sXm = cute.make_tensor(cute.recast_ptr(xmr.iterator, sX_layout.inner), sX_layout.outer)
    sXl = cute.make_tensor(cute.recast_ptr(xlr.iterator, sX_layout.inner), sX_layout.outer)
    wne = cute.cosize(sW_layout.outer)
    raw_words = max(2 * wne, (BM - 1) * W_LDE + BN)
    sWraw = smem.allocate_tensor(Float32, cute.make_layout((raw_words,)), 1024)
    sWg = cute.make_tensor(cute.recast_ptr(sWraw.iterator, sW_layout.inner), sW_layout.outer)
    sWu = cute.make_tensor(cute.recast_ptr(sWraw.iterator + wne, sW_layout.inner), sW_layout.outer)
    wbytes_per_elem = Float32.width // 8
    wbyte_sw = cute.make_composed_layout(
        sW_layout.inner, 0, cute.make_layout((2 * wne * wbytes_per_elem,))
    )
    wbase0 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq, 0), sW_layout.outer)) // wbytes_per_elem
    )
    wbase1 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq + 1, 0), sW_layout.outer))
        // wbytes_per_elem
    )
    wptr0 = sWraw.iterator + wbase0
    wptr1 = sWraw.iterator + wbase1
    sE = cute.make_tensor(
        cute.recast_ptr(sWraw.iterator, dtype=Float32),
        cute.make_layout((BM, BN), stride=(W_LDE, 1)),
    )
    sWd = smem.allocate_tensor(Float32, cute.make_layout((BN, OUT), stride=(OUT, 1)), 16)
    active_warps = smem.allocate_tensor(Int32, cute.make_layout((W_NT // 32,)), 16)
    sKown = smem.allocate_tensor(Int32, cute.make_layout((BM,)), 16)
    xbars = smem.allocate_array(Int64, ST, byte_alignment=8)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp_idx == 0:
        cpasync.prefetch_descriptor(atom_xh)
        cpasync.prefetch_descriptor(atom_xm)
        cpasync.prefetch_descriptor(atom_xl)
        cpasync.prefetch_descriptor(atom_wg)
        cpasync.prefetch_descriptor(atom_wu)
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(ST):
                cute.arch.mbarrier_init(xbars + st, 1)
    cute.arch.mbarrier_init_fence()
    xbytes = 3 * cute.size_in_bytes(BFloat16, cute.slice_(sX_layout, (None, None, 0)))
    wbytes = 2 * cute.size_in_bytes(Float32, cute.slice_(sW_layout, (None, None, 0)))
    stage_bytes = xbytes + wbytes
    arow = bm * BM + tidx
    is_valid = False
    if tidx < BM:
        kw = Int32(-2)
        if arow < M:
            is_valid = dsr[arow] >= Int32(0)
            if cutlass.const_expr(GRAD):
                kw = kown[arow]
        sKown[tidx] = kw
    valid_votes = cute.arch.vote_ballot_sync(is_valid)
    if tidx % 32 == 0:
        active_warps[tidx // 32] = valid_votes
    cute.arch.barrier()
    active_bits = Int32(0)
    for aw in cutlass.range_constexpr(W_NT // 32):
        active_bits = active_bits | active_warps[aw]

    active_upper = Int32(0)
    for aw in cutlass.range_constexpr(W_NT // 32):
        if cutlass.const_expr(32 * aw >= BM // 2):
            active_upper = active_upper | active_warps[aw]
        elif cutlass.const_expr(32 * aw + 32 > BM // 2):
            upper_mask = (0xFFFFFFFF << (BM // 2 - 32 * aw)) & 0xFFFFFFFF
            if cutlass.const_expr(upper_mask >= 2**31):
                upper_mask = upper_mask - 2**32
            active_upper = active_upper | (active_warps[aw] & Int32(upper_mask))

    tXsXh, tXgXh = cpasync.tma_partition(
        atom_xh,
        0,
        cute.make_layout(1),
        cute.group_modes(sXh, 0, 2),
        cute.group_modes(cute.local_tile(mXh, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXm, tXgXm = cpasync.tma_partition(
        atom_xm,
        0,
        cute.make_layout(1),
        cute.group_modes(sXm, 0, 2),
        cute.group_modes(cute.local_tile(mXm, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXl, tXgXl = cpasync.tma_partition(
        atom_xl,
        0,
        cute.make_layout(1),
        cute.group_modes(sXl, 0, 2),
        cute.group_modes(cute.local_tile(mXl, (BM, BK), (bm, None)), 0, 2),
    )

    thr_mma = tiled_mma.get_slice(tidx)
    tCrXh = tiled_mma.make_fragment_B(thr_mma.partition_B(sXh))
    tCrXm = tiled_mma.make_fragment_B(thr_mma.partition_B(sXm))
    tCrXl = tiled_mma.make_fragment_B(thr_mma.partition_B(sXl))
    a_shape = thr_mma.partition_shape_A((2 * BN, 16))
    tCrAh = tiled_mma.make_fragment_A(a_shape)
    tCrAm = tiled_mma.make_fragment_A(a_shape)
    tCrAl = tiled_mma.make_fragment_A(a_shape)
    fAh = cute.make_tensor(tCrAh.iterator, cute.make_layout((8,)))
    fAm = cute.make_tensor(tCrAm.iterator, cute.make_layout((8,)))
    fAl = cute.make_tensor(tCrAl.iterator, cute.make_layout((8,)))
    fAhu = cute.recast_tensor(fAh, Uint32)
    fAmu = cute.recast_tensor(fAm, Uint32)
    _fAlu = cute.recast_tensor(fAl, Uint32)
    tCrA1h = tiled_mma.make_fragment_A(a_shape)
    tCrA1m = tiled_mma.make_fragment_A(a_shape)
    tCrA1l = tiled_mma.make_fragment_A(a_shape)
    fA1h = cute.make_tensor(tCrA1h.iterator, cute.make_layout((8,)))
    fA1m = cute.make_tensor(tCrA1m.iterator, cute.make_layout((8,)))
    fA1l = cute.make_tensor(tCrA1l.iterator, cute.make_layout((8,)))
    fA1hu = cute.recast_tensor(fA1h, Uint32)
    fA1mu = cute.recast_tensor(fA1m, Uint32)
    _fA1lu = cute.recast_tensor(fA1l, Uint32)
    c_master_shape = thr_mma.partition_shape_C((2 * BN, BM))
    c_shape = thr_mma.partition_shape_C((2 * BN, BM // 2))
    accM = cute.make_rmem_tensor(c_master_shape, Float32)
    accT = cute.make_rmem_tensor(c_shape, Float32)
    accP = cute.make_rmem_tensor(c_shape, Float32)
    fW = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
    fWf = cute.make_tensor(fW.iterator, cute.make_layout((8,)))
    _tCcC = thr_mma.partition_C(cute.make_identity_tensor((2 * BN, BM)))
    part = cute.make_rmem_tensor(cute.make_layout((NPO,)), Float32)
    part.fill(0.0)

    nk = D // BK
    if active_bits != Int32(0):
        for t in cutlass.range(TPS):
            bn = bs * TPS + t
            if bn < I // BN:
                tWsG, tWgG = cpasync.tma_partition(
                    atom_wg,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWg, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWg[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                tWsU, tWgU = cpasync.tma_partition(
                    atom_wu,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWu, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWu[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                accM.fill(0.0)
                accT.fill(0.0)
                for st in cutlass.range_constexpr(ST - 1):
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(xbars + st, stage_bytes)
                        cute.copy(
                            atom_xh, tXgXh[(None, st)], tXsXh[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xm, tXgXm[(None, st)], tXsXm[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xl, tXgXl[(None, st)], tXsXl[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wg, tWgG[(None, st)], tWsG[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wu, tWgU[(None, st)], tWsU[(None, st)], tma_bar_ptr=xbars + st
                        )
                for kt in cutlass.range(nk):
                    xphase = ((t * nk + kt) // ST) & 1
                    cute.arch.mbarrier_wait(xbars + kt % ST, xphase)
                    cute.arch.barrier()
                    nxt = kt + (ST - 1)
                    if nxt < nk:
                        wst = nxt % ST
                        if warp_idx == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(xbars + wst, stage_bytes)
                            cute.copy(
                                atom_xh,
                                tXgXh[(None, nxt)],
                                tXsXh[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xm,
                                tXgXm[(None, nxt)],
                                tXsXm[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xl,
                                tXgXl[(None, nxt)],
                                tXsXl[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wg,
                                tWgG[(None, nxt)],
                                tWsG[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wu,
                                tWgU[(None, nxt)],
                                tWsU[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                    rst = kt % ST
                    wstage = cute.crd2idx((0, 0, rst), sW_layout.outer)
                    rW0 = cute.make_tensor(wptr0 + wstage, cute.make_layout((2 * wne,)))
                    rW1 = cute.make_tensor(wptr1 + wstage, cute.make_layout((2 * wne,)))
                    if cutlass.const_expr(True):
                        for wi in cutlass.range_constexpr(8):
                            v0 = wi % 2
                            v1 = (wi // 2) % 2
                            j = wi // 4
                            woff = v1 * wne + cute.crd2idx((0, 0 * 16 + 8 * j, 0), sW_layout.outer)
                            if cutlass.const_expr(v0 == 0):
                                fWf[wi] = rW0[woff]
                            else:
                                fWf[wi] = rW1[woff]
                        fAh.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            hu = fAhu[wp]
                            h0 = (hu << Uint32(16)).bitcast(Float32)
                            h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        bXh0 = _n64_b_operand(tCrXh, 0, 0, rst)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, False)
                        fAm.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            mu = fAmu[wp]
                            m0 = (mu << Uint32(16)).bitcast(Float32)
                            m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - m0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                        fAl.store(fWf.load().to(BFloat16))
                        for wi in cutlass.range_constexpr(8):
                            v0 = wi % 2
                            v1 = (wi // 2) % 2
                            j = wi // 4
                            woff = v1 * wne + cute.crd2idx((0, 1 * 16 + 8 * j, 0), sW_layout.outer)
                            if cutlass.const_expr(v0 == 0):
                                fWf[wi] = rW0[woff]
                            else:
                                fWf[wi] = rW1[woff]
                        fA1h.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            hu = fA1hu[wp]
                            h0 = (hu << Uint32(16)).bitcast(Float32)
                            h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        bXh1 = _n64_b_operand(tCrXh, 0, 1, rst)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                        cute.nvgpu.warpgroup.commit_group()
                        fA1m.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            mu = fA1mu[wp]
                            m0 = (mu << Uint32(16)).bitcast(Float32)
                            m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - m0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                        fA1l.store(fWf.load().to(BFloat16))
                        bXm0 = _n64_b_operand(tCrXm, 0, 0, rst)
                        bXm1 = _n64_b_operand(tCrXm, 0, 1, rst)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accT, tCrAl[None, None, 0], bXh0, False)
                        _wg_mma(tiled_mma, accT, tCrAm[None, None, 0], bXm0, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrAh[None, None, 0],
                            _n64_b_operand(tCrXl, 0, 0, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(tiled_mma, accT, tCrAh[None, None, 0], bXm0, True)
                        _wg_mma(tiled_mma, accT, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(tiled_mma, accT, tCrA1m[None, None, 0], bXm1, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrA1h[None, None, 0],
                            _n64_b_operand(tCrXl, 0, 1, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(tiled_mma, accT, tCrA1h[None, None, 0], bXm1, True)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        for ci in cutlass.range_constexpr(BM // 4):
                            accM[ci] = accM[ci] + accP[ci]
                        if active_upper != Int32(0):
                            bXh0 = _n64_b_operand(tCrXh, 1, 0, rst)
                            bXh1 = _n64_b_operand(tCrXh, 1, 1, rst)
                            cute.nvgpu.warpgroup.fence()
                            _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, False)
                            _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                            cute.nvgpu.warpgroup.commit_group()
                            cute.nvgpu.warpgroup.wait_group(1)
                            for ci in cutlass.range_constexpr(BM // 4):
                                accM[ci] = accM[ci] + accT[ci]
                            bXm0 = _n64_b_operand(tCrXm, 1, 0, rst)
                            bXm1 = _n64_b_operand(tCrXm, 1, 1, rst)
                            cute.nvgpu.warpgroup.fence()
                            _wg_mma(tiled_mma, accT, tCrAl[None, None, 0], bXh0, False)
                            _wg_mma(tiled_mma, accT, tCrAm[None, None, 0], bXm0, True)
                            _wg_mma(
                                tiled_mma,
                                accT,
                                tCrAh[None, None, 0],
                                _n64_b_operand(tCrXl, 1, 0, rst),
                                True,
                            )
                            _wg_mma(tiled_mma, accT, tCrAm[None, None, 0], bXh0, True)
                            _wg_mma(tiled_mma, accT, tCrAh[None, None, 0], bXm0, True)
                            _wg_mma(tiled_mma, accT, tCrA1l[None, None, 0], bXh1, True)
                            _wg_mma(tiled_mma, accT, tCrA1m[None, None, 0], bXm1, True)
                            _wg_mma(
                                tiled_mma,
                                accT,
                                tCrA1h[None, None, 0],
                                _n64_b_operand(tCrXl, 1, 1, rst),
                                True,
                            )
                            _wg_mma(tiled_mma, accT, tCrA1m[None, None, 0], bXh1, True)
                            _wg_mma(tiled_mma, accT, tCrA1h[None, None, 0], bXm1, True)
                            cute.nvgpu.warpgroup.commit_group()
                            cute.nvgpu.warpgroup.wait_group(1)
                            for ci in cutlass.range_constexpr(BM // 4):
                                accM[BM // 4 + ci] = accM[BM // 4 + ci] + accP[ci]
                            cute.nvgpu.warpgroup.wait_group(0)
                            for ci in cutlass.range_constexpr(BM // 4):
                                accM[BM // 4 + ci] = accM[BM // 4 + ci] + accT[ci]
                        else:
                            cute.nvgpu.warpgroup.wait_group(0)
                            for ci in cutlass.range_constexpr(BM // 4):
                                accM[ci] = accM[ci] + accT[ci]

                cute.arch.barrier()

                for e in cutlass.range(tidx, BN * OUT, W_NT):
                    sWd[e // OUT, e % OUT] = wd[ks, bn * BN + e // OUT, e % OUT]
                w0 = Float64(0.0)
                if cutlass.const_expr(GRAD):
                    w0 = s_scale * Float64(wd[ks, bn * BN + ca, 0])
                for j in cutlass.range_constexpr(BM // 8):
                    for v0 in cutlass.range_constexpr(2):
                        i = v0 + 4 * j
                        r = kq + v0 + 8 * j
                        a32 = accM[i]
                        u32 = accM[i + 2]
                        sg32 = Float32(1.0) / (Float32(1.0) + cute.math.exp(-a32))
                        sa32 = a32 * sg32
                        sE[r, ca] = sa32 * u32
                        if cutlass.const_expr(GRAD):
                            m = bm * BM + r
                            if m < M:
                                ko = sKown[r]
                                col = bn * BN + ca
                                if ko == ks:
                                    ds_ = sg32 * (Float32(1.0) + a32 * (Float32(1.0) - sg32))
                                    dau[0, m, col] = Float32(w0 * Float64(u32 * ds_))
                                    dau[1, m, col] = Float32(w0 * Float64(sa32))
                                if ko == Int32(-1):
                                    if ks == 0:
                                        dau[0, m, col] = Float32(0.0)
                                        dau[1, m, col] = Float32(0.0)
                cute.arch.barrier()
                for j in cutlass.range_constexpr(NPO):
                    e2 = tidx + W_NT * j
                    if e2 < BM * OUT:
                        r = e2 // OUT
                        o = e2 % OUT
                        acc = Float32(0.0)
                        for c in cutlass.range_constexpr(BN):
                            acc = cute.fma(sE[r, c], sWd[c, o], acc)
                        part[j] = part[j] + acc
                cute.arch.barrier()
    for j in cutlass.range_constexpr(NPO):
        e2 = tidx + W_NT * j
        if e2 < BM * OUT:
            m = bm * BM + e2 // OUT
            if m < M:
                pp[ks, bs, m, e2 % OUT] = part[j]


@cute.jit
def _fwd_core_grad_n64(
    mXh: cute.Tensor,
    mXm: cute.Tensor,
    mXl: cute.Tensor,
    atom_xh: cute.CopyAtom,
    atom_xm: cute.CopyAtom,
    atom_xl: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX_layout: cute.ComposedLayout,
    sW_layout: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
    bm: Int32,
    RW: cutlass.Constexpr = 0,
    KN: cutlass.Constexpr = 1,
):
    BN, BK, ST = W_BN, W_BK, W_ST
    NPO = (BM * OUT + W_NT - 1) // W_NT
    tidx, _, _ = cute.arch.thread_idx()
    bx_, bs, ks = cute.arch.block_idx()
    if cutlass.const_expr(RW > 0):
        bm = (ks // KN) * RW + bx_
        ks = ks % KN
    ca = tidx // 4
    kq = 2 * (tidx % 4)
    smem = cutlass.utils.SmemAllocator()
    x_raw_lay = cute.make_layout((cute.cosize(sX_layout.outer),))
    xhr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xmr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xlr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    sXh = cute.make_tensor(cute.recast_ptr(xhr.iterator, sX_layout.inner), sX_layout.outer)
    sXm = cute.make_tensor(cute.recast_ptr(xmr.iterator, sX_layout.inner), sX_layout.outer)
    sXl = cute.make_tensor(cute.recast_ptr(xlr.iterator, sX_layout.inner), sX_layout.outer)
    wne = cute.cosize(sW_layout.outer)
    raw_words = max(2 * wne, (BM - 1) * W_LDE + BN)
    sWraw = smem.allocate_tensor(Float32, cute.make_layout((raw_words,)), 1024)
    sWg = cute.make_tensor(cute.recast_ptr(sWraw.iterator, sW_layout.inner), sW_layout.outer)
    sWu = cute.make_tensor(cute.recast_ptr(sWraw.iterator + wne, sW_layout.inner), sW_layout.outer)
    wbytes_per_elem = Float32.width // 8
    wbyte_sw = cute.make_composed_layout(
        sW_layout.inner, 0, cute.make_layout((2 * wne * wbytes_per_elem,))
    )
    wbase0 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq, 0), sW_layout.outer)) // wbytes_per_elem
    )
    wbase1 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq + 1, 0), sW_layout.outer))
        // wbytes_per_elem
    )
    wptr0 = sWraw.iterator + wbase0
    wptr1 = sWraw.iterator + wbase1
    sE = cute.make_tensor(
        cute.recast_ptr(sWraw.iterator, dtype=Float32),
        cute.make_layout((BM, BN), stride=(W_LDE, 1)),
    )
    sWd = smem.allocate_tensor(Float32, cute.make_layout((BN, OUT), stride=(OUT, 1)), 16)
    active_warps = smem.allocate_tensor(Int32, cute.make_layout((W_NT // 32,)), 16)
    sKown = smem.allocate_tensor(Int32, cute.make_layout((BM,)), 16)
    xbars = smem.allocate_array(Int64, ST, byte_alignment=8)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp_idx == 0:
        cpasync.prefetch_descriptor(atom_xh)
        cpasync.prefetch_descriptor(atom_xm)
        cpasync.prefetch_descriptor(atom_xl)
        cpasync.prefetch_descriptor(atom_wg)
        cpasync.prefetch_descriptor(atom_wu)
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(ST):
                cute.arch.mbarrier_init(xbars + st, 1)
    cute.arch.mbarrier_init_fence()
    xbytes = 3 * cute.size_in_bytes(BFloat16, cute.slice_(sX_layout, (None, None, 0)))
    wbytes = 2 * cute.size_in_bytes(Float32, cute.slice_(sW_layout, (None, None, 0)))
    stage_bytes = xbytes + wbytes
    arow = bm * BM + tidx
    is_valid = False
    if tidx < BM:
        kw = Int32(-2)
        if arow < M:
            is_valid = dsr[arow] >= Int32(0)
            if cutlass.const_expr(GRAD):
                kw = kown[arow]
        sKown[tidx] = kw
    valid_votes = cute.arch.vote_ballot_sync(is_valid)
    if tidx % 32 == 0:
        active_warps[tidx // 32] = valid_votes
    cute.arch.barrier()
    active_bits = Int32(0)
    for aw in cutlass.range_constexpr(W_NT // 32):
        active_bits = active_bits | active_warps[aw]

    tXsXh, tXgXh = cpasync.tma_partition(
        atom_xh,
        0,
        cute.make_layout(1),
        cute.group_modes(sXh, 0, 2),
        cute.group_modes(cute.local_tile(mXh, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXm, tXgXm = cpasync.tma_partition(
        atom_xm,
        0,
        cute.make_layout(1),
        cute.group_modes(sXm, 0, 2),
        cute.group_modes(cute.local_tile(mXm, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXl, tXgXl = cpasync.tma_partition(
        atom_xl,
        0,
        cute.make_layout(1),
        cute.group_modes(sXl, 0, 2),
        cute.group_modes(cute.local_tile(mXl, (BM, BK), (bm, None)), 0, 2),
    )

    thr_mma = tiled_mma.get_slice(tidx)
    tCrXh = tiled_mma.make_fragment_B(thr_mma.partition_B(sXh))
    tCrXm = tiled_mma.make_fragment_B(thr_mma.partition_B(sXm))
    tCrXl = tiled_mma.make_fragment_B(thr_mma.partition_B(sXl))
    a_shape = thr_mma.partition_shape_A((2 * BN, 16))
    tCrAh = tiled_mma.make_fragment_A(a_shape)
    tCrAm = tiled_mma.make_fragment_A(a_shape)
    tCrAl = tiled_mma.make_fragment_A(a_shape)
    fAh = cute.make_tensor(tCrAh.iterator, cute.make_layout((8,)))
    fAm = cute.make_tensor(tCrAm.iterator, cute.make_layout((8,)))
    fAl = cute.make_tensor(tCrAl.iterator, cute.make_layout((8,)))
    fAhu = cute.recast_tensor(fAh, Uint32)
    fAmu = cute.recast_tensor(fAm, Uint32)
    _fAlu = cute.recast_tensor(fAl, Uint32)
    tCrA1h = tiled_mma.make_fragment_A(a_shape)
    tCrA1m = tiled_mma.make_fragment_A(a_shape)
    tCrA1l = tiled_mma.make_fragment_A(a_shape)
    fA1h = cute.make_tensor(tCrA1h.iterator, cute.make_layout((8,)))
    fA1m = cute.make_tensor(tCrA1m.iterator, cute.make_layout((8,)))
    fA1l = cute.make_tensor(tCrA1l.iterator, cute.make_layout((8,)))
    fA1hu = cute.recast_tensor(fA1h, Uint32)
    fA1mu = cute.recast_tensor(fA1m, Uint32)
    _fA1lu = cute.recast_tensor(fA1l, Uint32)
    c_master_shape = thr_mma.partition_shape_C((2 * BN, BM))
    c_shape = thr_mma.partition_shape_C((2 * BN, BM // 2))
    accM = cute.make_rmem_tensor(c_master_shape, Float32)
    accT = cute.make_rmem_tensor(c_shape, Float32)
    accP = cute.make_rmem_tensor(c_shape, Float32)
    fW = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
    fWf = cute.make_tensor(fW.iterator, cute.make_layout((8,)))
    _tCcC = thr_mma.partition_C(cute.make_identity_tensor((2 * BN, BM)))
    part = cute.make_rmem_tensor(cute.make_layout((NPO,)), Float32)
    part.fill(0.0)

    nk = D // BK
    if active_bits != Int32(0):
        for t in cutlass.range(TPS):
            bn = bs * TPS + t
            if bn < I // BN:
                tWsG, tWgG = cpasync.tma_partition(
                    atom_wg,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWg, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWg[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                tWsU, tWgU = cpasync.tma_partition(
                    atom_wu,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWu, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWu[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                accM.fill(0.0)
                accT.fill(0.0)
                for st in cutlass.range_constexpr(ST - 1):
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(xbars + st, stage_bytes)
                        cute.copy(
                            atom_xh, tXgXh[(None, st)], tXsXh[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xm, tXgXm[(None, st)], tXsXm[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xl, tXgXl[(None, st)], tXsXl[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wg, tWgG[(None, st)], tWsG[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wu, tWgU[(None, st)], tWsU[(None, st)], tma_bar_ptr=xbars + st
                        )
                for kt in cutlass.range(nk):
                    xphase = ((t * nk + kt) // ST) & 1
                    cute.arch.mbarrier_wait(xbars + kt % ST, xphase)
                    nxt = kt + (ST - 1)
                    if nxt < nk:
                        wst = nxt % ST
                        if warp_idx == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(xbars + wst, stage_bytes)
                            cute.copy(
                                atom_xh,
                                tXgXh[(None, nxt)],
                                tXsXh[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xm,
                                tXgXm[(None, nxt)],
                                tXsXm[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xl,
                                tXgXl[(None, nxt)],
                                tXsXl[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wg,
                                tWgG[(None, nxt)],
                                tWsG[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wu,
                                tWgU[(None, nxt)],
                                tWsU[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                    rst = kt % ST
                    wstage = cute.crd2idx((0, 0, rst), sW_layout.outer)
                    rW0 = cute.make_tensor(wptr0 + wstage, cute.make_layout((2 * wne,)))
                    rW1 = cute.make_tensor(wptr1 + wstage, cute.make_layout((2 * wne,)))
                    if cutlass.const_expr(GRAD):
                        for wi in cutlass.range_constexpr(8):
                            v0 = wi % 2
                            v1 = (wi // 2) % 2
                            j = wi // 4
                            woff = v1 * wne + cute.crd2idx((0, 0 * 16 + 8 * j, 0), sW_layout.outer)
                            if cutlass.const_expr(v0 == 0):
                                fWf[wi] = rW0[woff]
                            else:
                                fWf[wi] = rW1[woff]
                        fAh.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            hu = fAhu[wp]
                            h0 = (hu << Uint32(16)).bitcast(Float32)
                            h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        bXh0 = _n64_b_operand(tCrXh, 0, 0, rst)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, False)
                        fAm.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            mu = fAmu[wp]
                            m0 = (mu << Uint32(16)).bitcast(Float32)
                            m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - m0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                        fAl.store(fWf.load().to(BFloat16))
                        for wi in cutlass.range_constexpr(8):
                            v0 = wi % 2
                            v1 = (wi // 2) % 2
                            j = wi // 4
                            woff = v1 * wne + cute.crd2idx((0, 1 * 16 + 8 * j, 0), sW_layout.outer)
                            if cutlass.const_expr(v0 == 0):
                                fWf[wi] = rW0[woff]
                            else:
                                fWf[wi] = rW1[woff]
                        fA1h.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            hu = fA1hu[wp]
                            h0 = (hu << Uint32(16)).bitcast(Float32)
                            h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        bXh1 = _n64_b_operand(tCrXh, 0, 1, rst)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                        cute.nvgpu.warpgroup.commit_group()
                        fA1m.store(fWf.load().to(BFloat16))
                        for wp in cutlass.range_constexpr(4):
                            mu = fA1mu[wp]
                            m0 = (mu << Uint32(16)).bitcast(Float32)
                            m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                            fWf[2 * wp] = fWf[2 * wp] - m0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                        fA1l.store(fWf.load().to(BFloat16))
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accT, tCrAl[None, None, 0], bXh0, False)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrAm[None, None, 0],
                            _n64_b_operand(tCrXm, 0, 0, rst),
                            True,
                        )
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrAh[None, None, 0],
                            _n64_b_operand(tCrXl, 0, 0, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrAh[None, None, 0],
                            _n64_b_operand(tCrXm, 0, 0, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrA1m[None, None, 0],
                            _n64_b_operand(tCrXm, 0, 1, rst),
                            True,
                        )
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrA1h[None, None, 0],
                            _n64_b_operand(tCrXl, 0, 1, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrA1h[None, None, 0],
                            _n64_b_operand(tCrXm, 0, 1, rst),
                            True,
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        for ci in cutlass.range_constexpr(BM // 4):
                            accM[ci] = accM[ci] + accP[ci]
                        bXh0 = _n64_b_operand(tCrXh, 1, 0, rst)
                        bXh1 = _n64_b_operand(tCrXh, 1, 1, rst)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, False)
                        _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        for ci in cutlass.range_constexpr(BM // 4):
                            accM[ci] = accM[ci] + accT[ci]
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accT, tCrAl[None, None, 0], bXh0, False)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrAm[None, None, 0],
                            _n64_b_operand(tCrXm, 1, 0, rst),
                            True,
                        )
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrAh[None, None, 0],
                            _n64_b_operand(tCrXl, 1, 0, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrAh[None, None, 0],
                            _n64_b_operand(tCrXm, 1, 0, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrA1m[None, None, 0],
                            _n64_b_operand(tCrXm, 1, 1, rst),
                            True,
                        )
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrA1h[None, None, 0],
                            _n64_b_operand(tCrXl, 1, 1, rst),
                            True,
                        )
                        _wg_mma(tiled_mma, accT, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma,
                            accT,
                            tCrA1h[None, None, 0],
                            _n64_b_operand(tCrXm, 1, 1, rst),
                            True,
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        for ci in cutlass.range_constexpr(BM // 4):
                            accM[BM // 4 + ci] = accM[BM // 4 + ci] + accP[ci]
                        cute.nvgpu.warpgroup.wait_group(0)
                        for ci in cutlass.range_constexpr(BM // 4):
                            accM[BM // 4 + ci] = accM[BM // 4 + ci] + accT[ci]

                cute.arch.barrier()

                for e in cutlass.range(tidx, BN * OUT, W_NT):
                    sWd[e // OUT, e % OUT] = wd[ks, bn * BN + e // OUT, e % OUT]
                w0 = Float64(0.0)
                if cutlass.const_expr(GRAD):
                    w0 = s_scale * Float64(wd[ks, bn * BN + ca, 0])
                for j in cutlass.range_constexpr(BM // 8):
                    for v0 in cutlass.range_constexpr(2):
                        i = v0 + 4 * j
                        r = kq + v0 + 8 * j
                        a32 = accM[i]
                        u32 = accM[i + 2]
                        if cutlass.const_expr(not GRAD):
                            a32 = a32 + accT[i]
                            u32 = u32 + accT[i + 2]
                        sg32 = Float32(1.0) / (Float32(1.0) + cute.math.exp(-a32))
                        sa32 = a32 * sg32
                        sE[r, ca] = sa32 * u32
                        if cutlass.const_expr(GRAD):
                            m = bm * BM + r
                            if m < M:
                                ko = sKown[r]
                                col = bn * BN + ca
                                if ko == ks:
                                    ds_ = sg32 * (Float32(1.0) + a32 * (Float32(1.0) - sg32))
                                    dau[0, m, col] = Float32(w0 * Float64(u32 * ds_))
                                    dau[1, m, col] = Float32(w0 * Float64(sa32))
                                if ko == Int32(-1):
                                    if ks == 0:
                                        dau[0, m, col] = Float32(0.0)
                                        dau[1, m, col] = Float32(0.0)
                cute.arch.barrier()
                for j in cutlass.range_constexpr(NPO):
                    e2 = tidx + W_NT * j
                    if e2 < BM * OUT:
                        r = e2 // OUT
                        o = e2 % OUT
                        acc = Float32(0.0)
                        for c in cutlass.range_constexpr(BN):
                            acc = cute.fma(sE[r, c], sWd[c, o], acc)
                        part[j] = part[j] + acc
                cute.arch.barrier()
    for j in cutlass.range_constexpr(NPO):
        e2 = tidx + W_NT * j
        if e2 < BM * OUT:
            m = bm * BM + e2 // OUT
            if m < M:
                pp[ks, bs, m, e2 % OUT] = part[j]


@cute.kernel
def _fwd_kernel_direct_n64(
    mXh: cute.Tensor,
    mXm: cute.Tensor,
    mXl: cute.Tensor,
    atom_xh: cute.CopyAtom,
    atom_xm: cute.CopyAtom,
    atom_xl: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX_layout: cute.ComposedLayout,
    sW_layout: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
    RW: cutlass.Constexpr = 0,
    KN: cutlass.Constexpr = 1,
):
    bm, _, _ = cute.arch.block_idx()
    _fwd_core_direct_n64(
        mXh,
        mXm,
        mXl,
        atom_xh,
        atom_xm,
        atom_xl,
        atom_wg,
        atom_wu,
        mWg,
        mWu,
        wd,
        kown,
        dsr,
        ids,
        counts,
        pp,
        dau,
        M,
        s_scale,
        tiled_mma,
        tiled_ld,
        sX_layout,
        sW_layout,
        D,
        I,
        OUT,
        GRAD,
        TPS,
        BM,
        bm,
        RW,
        KN,
    )


@cute.kernel
def _fwd_kernel_grad_n64(
    mXh: cute.Tensor,
    mXm: cute.Tensor,
    mXl: cute.Tensor,
    atom_xh: cute.CopyAtom,
    atom_xm: cute.CopyAtom,
    atom_xl: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX_layout: cute.ComposedLayout,
    sW_layout: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
    RW: cutlass.Constexpr = 0,
    KN: cutlass.Constexpr = 1,
):
    bm, _, _ = cute.arch.block_idx()
    _fwd_core_grad_n64(
        mXh,
        mXm,
        mXl,
        atom_xh,
        atom_xm,
        atom_xl,
        atom_wg,
        atom_wu,
        mWg,
        mWu,
        wd,
        kown,
        dsr,
        ids,
        counts,
        pp,
        dau,
        M,
        s_scale,
        tiled_mma,
        tiled_ld,
        sX_layout,
        sW_layout,
        D,
        I,
        OUT,
        GRAD,
        TPS,
        BM,
        bm,
        RW,
        KN,
    )


@cute.kernel
def _fwd_kernel_mixed_n64(
    mXh96: cute.Tensor,
    mXm96: cute.Tensor,
    mXl96: cute.Tensor,
    atom_xh96: cute.CopyAtom,
    atom_xm96: cute.CopyAtom,
    atom_xl96: cute.CopyAtom,
    mXh128: cute.Tensor,
    mXm128: cute.Tensor,
    mXl128: cute.Tensor,
    atom_xh128: cute.CopyAtom,
    atom_xm128: cute.CopyAtom,
    atom_xl128: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    mma48: cute.TiledMma,
    mma64: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX96: cute.ComposedLayout,
    sX128: cute.ComposedLayout,
    sW: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,  # noqa: E741
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    window = bx // 4
    slot = bx % 4
    base = window * 384
    select_smem = cutlass.utils.SmemAllocator()
    masks = select_smem.allocate_tensor(Uint32, cute.make_layout((12,)), 16)
    for part_i in cutlass.range_constexpr(3):
        row = base + 128 * part_i + tidx
        valid = False
        if row < M:
            valid = dsr[row] >= Int32(0)
        votes = cute.arch.vote_ballot_sync(valid)
        if tidx % 32 == 0:
            masks[4 * part_i + tidx // 32] = Uint32(votes)
    cute.arch.barrier()
    a128 = Int32(0)
    for t in cutlass.range_constexpr(3):
        a128 = a128 + Int32(
            (masks[4 * t] | masks[4 * t + 1] | masks[4 * t + 2] | masks[4 * t + 3]) != Uint32(0)
        )
    a96 = Int32(0)
    for t in cutlass.range_constexpr(4):
        a96 = a96 + Int32((masks[3 * t] | masks[3 * t + 1] | masks[3 * t + 2]) != Uint32(0))
    cute.arch.barrier()
    if a96 > Int32(0) and 96 * a96 < 128 * a128:
        if cutlass.const_expr(GRAD):
            _fwd_core_grad_n64(
                mXh96,
                mXm96,
                mXl96,
                atom_xh96,
                atom_xm96,
                atom_xl96,
                atom_wg,
                atom_wu,
                mWg,
                mWu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                mma48,
                tiled_ld,
                sX96,
                sW,
                D,
                I,
                OUT,
                GRAD,
                TPS,
                96,
                4 * window + slot,
            )
        else:
            _fwd_core_direct_n64(
                mXh96,
                mXm96,
                mXl96,
                atom_xh96,
                atom_xm96,
                atom_xl96,
                atom_wg,
                atom_wu,
                mWg,
                mWu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                mma48,
                tiled_ld,
                sX96,
                sW,
                D,
                I,
                OUT,
                GRAD,
                TPS,
                96,
                4 * window + slot,
            )
    else:
        if slot < Int32(3):
            if cutlass.const_expr(GRAD):
                _fwd_core_grad_n64(
                    mXh128,
                    mXm128,
                    mXl128,
                    atom_xh128,
                    atom_xm128,
                    atom_xl128,
                    atom_wg,
                    atom_wu,
                    mWg,
                    mWu,
                    wd,
                    kown,
                    dsr,
                    ids,
                    counts,
                    pp,
                    dau,
                    M,
                    s_scale,
                    mma64,
                    tiled_ld,
                    sX128,
                    sW,
                    D,
                    I,
                    OUT,
                    GRAD,
                    TPS,
                    128,
                    3 * window + slot,
                )
            else:
                _fwd_core_direct_n64(
                    mXh128,
                    mXm128,
                    mXl128,
                    atom_xh128,
                    atom_xm128,
                    atom_xl128,
                    atom_wg,
                    atom_wu,
                    mWg,
                    mWu,
                    wd,
                    kown,
                    dsr,
                    ids,
                    counts,
                    pp,
                    dau,
                    M,
                    s_scale,
                    mma64,
                    tiled_ld,
                    sX128,
                    sW,
                    D,
                    I,
                    OUT,
                    GRAD,
                    TPS,
                    128,
                    3 * window + slot,
                )


@cute.kernel
def _fwd_kernel(
    mXh: cute.Tensor,
    mXm: cute.Tensor,
    mXl: cute.Tensor,
    atom_xh: cute.CopyAtom,
    atom_xm: cute.CopyAtom,
    atom_xl: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX_layout: cute.ComposedLayout,
    sW_layout: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
):
    BN, BK, ST = W_BN, W_BK, W_ST
    NPO = (BM * OUT + W_NT - 1) // W_NT
    tidx, _, _ = cute.arch.thread_idx()
    bm, bs, ks = cute.arch.block_idx()
    ca = tidx // 4
    kq = 2 * (tidx % 4)
    smem = cutlass.utils.SmemAllocator()
    x_raw_lay = cute.make_layout((cute.cosize(sX_layout.outer),))
    xhr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xmr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xlr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    sXh = cute.make_tensor(cute.recast_ptr(xhr.iterator, sX_layout.inner), sX_layout.outer)
    sXm = cute.make_tensor(cute.recast_ptr(xmr.iterator, sX_layout.inner), sX_layout.outer)
    sXl = cute.make_tensor(cute.recast_ptr(xlr.iterator, sX_layout.inner), sX_layout.outer)
    wne = cute.cosize(sW_layout.outer)
    sWraw = smem.allocate_tensor(Float32, cute.make_layout((2 * wne,)), 1024)
    sWg = cute.make_tensor(cute.recast_ptr(sWraw.iterator, sW_layout.inner), sW_layout.outer)
    sWu = cute.make_tensor(cute.recast_ptr(sWraw.iterator + wne, sW_layout.inner), sW_layout.outer)
    wbytes_per_elem = Float32.width // 8
    wbyte_sw = cute.make_composed_layout(
        sW_layout.inner, 0, cute.make_layout((2 * wne * wbytes_per_elem,))
    )
    wbase0 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq, 0), sW_layout.outer)) // wbytes_per_elem
    )
    wbase1 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq + 1, 0), sW_layout.outer))
        // wbytes_per_elem
    )
    wptr0 = sWraw.iterator + wbase0
    wptr1 = sWraw.iterator + wbase1
    sE = smem.allocate_tensor(Float32, cute.make_layout((BM, BN), stride=(W_LDE, 1)), 16)
    sWd = smem.allocate_tensor(Float32, cute.make_layout((BN, OUT), stride=(OUT, 1)), 16)
    active_warps = smem.allocate_tensor(Int32, cute.make_layout((W_NT // 32,)), 16)
    sKown = smem.allocate_tensor(Int32, cute.make_layout((BM,)), 16)
    xbars = smem.allocate_array(Int64, ST, byte_alignment=8)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp_idx == 0:
        cpasync.prefetch_descriptor(atom_xh)
        cpasync.prefetch_descriptor(atom_xm)
        cpasync.prefetch_descriptor(atom_xl)
        cpasync.prefetch_descriptor(atom_wg)
        cpasync.prefetch_descriptor(atom_wu)
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(ST):
                cute.arch.mbarrier_init(xbars + st, 1)
    cute.arch.mbarrier_init_fence()
    xbytes = 3 * cute.size_in_bytes(BFloat16, cute.slice_(sX_layout, (None, None, 0)))
    wbytes = 2 * cute.size_in_bytes(Float32, cute.slice_(sW_layout, (None, None, 0)))
    stage_bytes = xbytes + wbytes
    arow = bm * BM + tidx
    is_valid = False
    if tidx < BM:
        kw = Int32(-2)
        if arow < M:
            is_valid = dsr[arow] >= Int32(0)
            if cutlass.const_expr(GRAD):
                kw = kown[arow]
        sKown[tidx] = kw
    valid_votes = cute.arch.vote_ballot_sync(is_valid)
    if tidx % 32 == 0:
        active_warps[tidx // 32] = valid_votes
    cute.arch.barrier()
    active_bits = Int32(0)
    for aw in cutlass.range_constexpr(W_NT // 32):
        active_bits = active_bits | active_warps[aw]

    tXsXh, tXgXh = cpasync.tma_partition(
        atom_xh,
        0,
        cute.make_layout(1),
        cute.group_modes(sXh, 0, 2),
        cute.group_modes(cute.local_tile(mXh, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXm, tXgXm = cpasync.tma_partition(
        atom_xm,
        0,
        cute.make_layout(1),
        cute.group_modes(sXm, 0, 2),
        cute.group_modes(cute.local_tile(mXm, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXl, tXgXl = cpasync.tma_partition(
        atom_xl,
        0,
        cute.make_layout(1),
        cute.group_modes(sXl, 0, 2),
        cute.group_modes(cute.local_tile(mXl, (BM, BK), (bm, None)), 0, 2),
    )

    thr_mma = tiled_mma.get_slice(tidx)
    tCrXh = tiled_mma.make_fragment_B(thr_mma.partition_B(sXh))
    tCrXm = tiled_mma.make_fragment_B(thr_mma.partition_B(sXm))
    tCrXl = tiled_mma.make_fragment_B(thr_mma.partition_B(sXl))
    a_shape = thr_mma.partition_shape_A((2 * BN, 16))
    tCrAh = tiled_mma.make_fragment_A(a_shape)
    tCrAm = tiled_mma.make_fragment_A(a_shape)
    tCrAl = tiled_mma.make_fragment_A(a_shape)
    fAh = cute.make_tensor(tCrAh.iterator, cute.make_layout((8,)))
    fAm = cute.make_tensor(tCrAm.iterator, cute.make_layout((8,)))
    fAl = cute.make_tensor(tCrAl.iterator, cute.make_layout((8,)))
    fAhu = cute.recast_tensor(fAh, Uint32)
    fAmu = cute.recast_tensor(fAm, Uint32)
    _fAlu = cute.recast_tensor(fAl, Uint32)
    tCrA1h = tiled_mma.make_fragment_A(a_shape)
    tCrA1m = tiled_mma.make_fragment_A(a_shape)
    tCrA1l = tiled_mma.make_fragment_A(a_shape)
    fA1h = cute.make_tensor(tCrA1h.iterator, cute.make_layout((8,)))
    fA1m = cute.make_tensor(tCrA1m.iterator, cute.make_layout((8,)))
    fA1l = cute.make_tensor(tCrA1l.iterator, cute.make_layout((8,)))
    fA1hu = cute.recast_tensor(fA1h, Uint32)
    fA1mu = cute.recast_tensor(fA1m, Uint32)
    _fA1lu = cute.recast_tensor(fA1l, Uint32)
    c_shape = thr_mma.partition_shape_C((2 * BN, BM))
    accM = cute.make_rmem_tensor(c_shape, Float32)
    accT = cute.make_rmem_tensor(c_shape, Float32)
    accP = cute.make_rmem_tensor(c_shape, Float32)
    fW = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
    fWf = cute.make_tensor(fW.iterator, cute.make_layout((8,)))
    _tCcC = thr_mma.partition_C(cute.make_identity_tensor((2 * BN, BM)))
    part = cute.make_rmem_tensor(cute.make_layout((NPO,)), Float32)
    part.fill(0.0)

    nk = D // BK
    if active_bits != Int32(0):
        for t in cutlass.range(TPS):
            bn = bs * TPS + t
            if bn < I // BN:
                tWsG, tWgG = cpasync.tma_partition(
                    atom_wg,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWg, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWg[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                tWsU, tWgU = cpasync.tma_partition(
                    atom_wu,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWu, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWu[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                accM.fill(0.0)
                accT.fill(0.0)
                for st in cutlass.range_constexpr(ST - 1):
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(xbars + st, stage_bytes)
                        cute.copy(
                            atom_xh, tXgXh[(None, st)], tXsXh[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xm, tXgXm[(None, st)], tXsXm[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xl, tXgXl[(None, st)], tXsXl[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wg, tWgG[(None, st)], tWsG[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wu, tWgU[(None, st)], tWsU[(None, st)], tma_bar_ptr=xbars + st
                        )
                for kt in cutlass.range(nk):
                    xphase = ((t * nk + kt) // ST) & 1
                    cute.arch.mbarrier_wait(xbars + kt % ST, xphase)
                    nxt = kt + (ST - 1)
                    if nxt < nk:
                        wst = nxt % ST
                        if warp_idx == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(xbars + wst, stage_bytes)
                            cute.copy(
                                atom_xh,
                                tXgXh[(None, nxt)],
                                tXsXh[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xm,
                                tXgXm[(None, nxt)],
                                tXsXm[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xl,
                                tXgXl[(None, nxt)],
                                tXsXl[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wg,
                                tWgG[(None, nxt)],
                                tWsG[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wu,
                                tWgU[(None, nxt)],
                                tWsU[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                    rst = kt % ST
                    wstage = cute.crd2idx((0, 0, rst), sW_layout.outer)
                    rW0 = cute.make_tensor(wptr0 + wstage, cute.make_layout((2 * wne,)))
                    rW1 = cute.make_tensor(wptr1 + wstage, cute.make_layout((2 * wne,)))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 0 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fAh.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fAhu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    bXh0 = tCrXh[None, None, 0, rst]
                    cute.nvgpu.warpgroup.fence()
                    _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, False)
                    fAm.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fAmu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fAl.store(fWf.load().to(BFloat16))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 1 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fA1h.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fA1hu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    bXh1 = tCrXh[None, None, 1, rst]
                    cute.nvgpu.warpgroup.fence()
                    _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                    cute.nvgpu.warpgroup.commit_group()
                    fA1m.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fA1mu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fA1l.store(fWf.load().to(BFloat16))
                    cute.nvgpu.warpgroup.fence()
                    if cutlass.const_expr(GRAD):
                        _wg_mma(tiled_mma, accT, tCrAl[None, None, 0], bXh0, False)
                        _wg_mma(
                            tiled_mma, accT, tCrAm[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accT, tCrAh[None, None, 0], tCrXl[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accT, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accT, tCrAh[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accT, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accT, tCrA1m[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accT, tCrA1h[None, None, 0], tCrXl[None, None, 1, rst], True
                        )
                        _wg_mma(tiled_mma, accT, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accT, tCrA1h[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        accM.store(accM.load() + accP.load())
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accT.load())
                    else:
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accP.load())
                        for wp in cutlass.range_constexpr(4):
                            fAhu[wp] = fAhu[wp] ^ Uint32(0x80008000)
                            fA1hu[wp] = fA1hu[wp] ^ Uint32(0x80008000)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                        _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, True)
                        _wg_mma(tiled_mma, accP, tCrAl[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accP, tCrAm[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accP, tCrAh[None, None, 0], tCrXl[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accP, tCrAh[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accP, tCrA1m[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accP, tCrA1h[None, None, 0], tCrXl[None, None, 1, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accP, tCrA1h[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        accT.store(accT.load() - accP.load())

                for e in cutlass.range(tidx, BN * OUT, W_NT):
                    sWd[e // OUT, e % OUT] = wd[ks, bn * BN + e // OUT, e % OUT]
                w0 = Float64(0.0)
                if cutlass.const_expr(GRAD):
                    w0 = s_scale * Float64(wd[ks, bn * BN + ca, 0])
                for j in cutlass.range_constexpr(BM // 8):
                    for v0 in cutlass.range_constexpr(2):
                        i = v0 + 4 * j
                        r = kq + v0 + 8 * j
                        a32 = accM[i]
                        u32 = accM[i + 2]
                        if cutlass.const_expr(not GRAD):
                            a32 = a32 + accT[i]
                            u32 = u32 + accT[i + 2]
                        sg32 = Float32(1.0) / (Float32(1.0) + cute.math.exp(-a32))
                        sa32 = a32 * sg32
                        sE[r, ca] = sa32 * u32
                        if cutlass.const_expr(GRAD):
                            m = bm * BM + r
                            if m < M:
                                ko = sKown[r]
                                col = bn * BN + ca
                                if ko == ks:
                                    ds_ = sg32 * (Float32(1.0) + a32 * (Float32(1.0) - sg32))
                                    dau[0, m, col] = Float32(w0 * Float64(u32 * ds_))
                                    dau[1, m, col] = Float32(w0 * Float64(sa32))
                                if ko == Int32(-1):
                                    if ks == 0:
                                        dau[0, m, col] = Float32(0.0)
                                        dau[1, m, col] = Float32(0.0)
                cute.arch.barrier()
                for j in cutlass.range_constexpr(NPO):
                    e2 = tidx + W_NT * j
                    if e2 < BM * OUT:
                        r = e2 // OUT
                        o = e2 % OUT
                        acc32 = Float32(0.0)
                        for c in cutlass.range_constexpr(BN):
                            acc32 = cute.fma(sE[r, c], sWd[c, o], acc32)
                        part[j] = part[j] + acc32
                cute.arch.barrier()
    for j in cutlass.range_constexpr(NPO):
        e2 = tidx + W_NT * j
        if e2 < BM * OUT:
            m = bm * BM + e2 // OUT
            if m < M:
                pp[ks, bs, m, e2 % OUT] = part[j]


@cute.kernel
def _fwd_kernel_direct(
    mXh: cute.Tensor,
    mXm: cute.Tensor,
    mXl: cute.Tensor,
    atom_xh: cute.CopyAtom,
    atom_xm: cute.CopyAtom,
    atom_xl: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX_layout: cute.ComposedLayout,
    sW_layout: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
):
    BN, BK, ST = W_BN, 64, W_ST
    NPO = (BM * OUT + W_NT - 1) // W_NT
    tidx, _, _ = cute.arch.thread_idx()
    bm, bs, ks = cute.arch.block_idx()
    ca = tidx // 4
    kq = 2 * (tidx % 4)
    smem = cutlass.utils.SmemAllocator()
    x_raw_lay = cute.make_layout((cute.cosize(sX_layout.outer),))
    xhr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xmr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xlr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    sXh = cute.make_tensor(cute.recast_ptr(xhr.iterator, sX_layout.inner), sX_layout.outer)
    sXm = cute.make_tensor(cute.recast_ptr(xmr.iterator, sX_layout.inner), sX_layout.outer)
    sXl = cute.make_tensor(cute.recast_ptr(xlr.iterator, sX_layout.inner), sX_layout.outer)
    wne = cute.cosize(sW_layout.outer)
    sWraw = smem.allocate_tensor(Float32, cute.make_layout((2 * wne,)), 1024)
    sWg = cute.make_tensor(cute.recast_ptr(sWraw.iterator, sW_layout.inner), sW_layout.outer)
    sWu = cute.make_tensor(cute.recast_ptr(sWraw.iterator + wne, sW_layout.inner), sW_layout.outer)
    wbytes_per_elem = Float32.width // 8
    wbyte_sw = cute.make_composed_layout(
        sW_layout.inner, 0, cute.make_layout((2 * wne * wbytes_per_elem,))
    )
    wbase0 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq, 0), sW_layout.outer)) // wbytes_per_elem
    )
    wbase1 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq + 1, 0), sW_layout.outer))
        // wbytes_per_elem
    )
    wptr0 = sWraw.iterator + wbase0
    wptr1 = sWraw.iterator + wbase1
    sE = cute.make_tensor(
        cute.recast_ptr(sWraw.iterator, dtype=Float32),
        cute.make_layout((BM, BN), stride=(W_LDE, 1)),
    )
    sWd = smem.allocate_tensor(Float32, cute.make_layout((BN, OUT), stride=(OUT, 1)), 16)
    active_warps = smem.allocate_tensor(Int32, cute.make_layout((W_NT // 32,)), 16)
    sKown = smem.allocate_tensor(Int32, cute.make_layout((BM,)), 16)
    xbars = smem.allocate_array(Int64, ST, byte_alignment=8)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp_idx == 0:
        cpasync.prefetch_descriptor(atom_xh)
        cpasync.prefetch_descriptor(atom_xm)
        cpasync.prefetch_descriptor(atom_xl)
        cpasync.prefetch_descriptor(atom_wg)
        cpasync.prefetch_descriptor(atom_wu)
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(ST):
                cute.arch.mbarrier_init(xbars + st, 1)
    cute.arch.mbarrier_init_fence()
    xbytes = 3 * cute.size_in_bytes(BFloat16, cute.slice_(sX_layout, (None, None, 0)))
    wbytes = 2 * cute.size_in_bytes(Float32, cute.slice_(sW_layout, (None, None, 0)))
    stage_bytes = xbytes + wbytes
    arow = bm * BM + tidx
    is_valid = False
    if tidx < BM:
        kw = Int32(-2)
        if arow < M:
            is_valid = dsr[arow] >= Int32(0)
            if cutlass.const_expr(GRAD):
                kw = kown[arow]
        sKown[tidx] = kw
    valid_votes = cute.arch.vote_ballot_sync(is_valid)
    if tidx % 32 == 0:
        active_warps[tidx // 32] = valid_votes
    cute.arch.barrier()
    active_bits = Int32(0)
    for aw in cutlass.range_constexpr(W_NT // 32):
        active_bits = active_bits | active_warps[aw]

    tXsXh, tXgXh = cpasync.tma_partition(
        atom_xh,
        0,
        cute.make_layout(1),
        cute.group_modes(sXh, 0, 2),
        cute.group_modes(cute.local_tile(mXh, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXm, tXgXm = cpasync.tma_partition(
        atom_xm,
        0,
        cute.make_layout(1),
        cute.group_modes(sXm, 0, 2),
        cute.group_modes(cute.local_tile(mXm, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXl, tXgXl = cpasync.tma_partition(
        atom_xl,
        0,
        cute.make_layout(1),
        cute.group_modes(sXl, 0, 2),
        cute.group_modes(cute.local_tile(mXl, (BM, BK), (bm, None)), 0, 2),
    )

    thr_mma = tiled_mma.get_slice(tidx)
    tCrXh = tiled_mma.make_fragment_B(thr_mma.partition_B(sXh))
    tCrXm = tiled_mma.make_fragment_B(thr_mma.partition_B(sXm))
    tCrXl = tiled_mma.make_fragment_B(thr_mma.partition_B(sXl))
    a_shape = thr_mma.partition_shape_A((2 * BN, 16))
    tCrAh = tiled_mma.make_fragment_A(a_shape)
    tCrAm = tiled_mma.make_fragment_A(a_shape)
    tCrAl = tiled_mma.make_fragment_A(a_shape)
    fAh = cute.make_tensor(tCrAh.iterator, cute.make_layout((8,)))
    fAm = cute.make_tensor(tCrAm.iterator, cute.make_layout((8,)))
    fAl = cute.make_tensor(tCrAl.iterator, cute.make_layout((8,)))
    fAhu = cute.recast_tensor(fAh, Uint32)
    fAmu = cute.recast_tensor(fAm, Uint32)
    _fAlu = cute.recast_tensor(fAl, Uint32)
    tCrA1h = tiled_mma.make_fragment_A(a_shape)
    tCrA1m = tiled_mma.make_fragment_A(a_shape)
    tCrA1l = tiled_mma.make_fragment_A(a_shape)
    fA1h = cute.make_tensor(tCrA1h.iterator, cute.make_layout((8,)))
    fA1m = cute.make_tensor(tCrA1m.iterator, cute.make_layout((8,)))
    fA1l = cute.make_tensor(tCrA1l.iterator, cute.make_layout((8,)))
    fA1hu = cute.recast_tensor(fA1h, Uint32)
    fA1mu = cute.recast_tensor(fA1m, Uint32)
    _fA1lu = cute.recast_tensor(fA1l, Uint32)
    tCrA2h = tiled_mma.make_fragment_A(a_shape)
    tCrA2m = tiled_mma.make_fragment_A(a_shape)
    tCrA2l = tiled_mma.make_fragment_A(a_shape)
    fA2h = cute.make_tensor(tCrA2h.iterator, cute.make_layout((8,)))
    fA2m = cute.make_tensor(tCrA2m.iterator, cute.make_layout((8,)))
    fA2l = cute.make_tensor(tCrA2l.iterator, cute.make_layout((8,)))
    fA2hu = cute.recast_tensor(fA2h, Uint32)
    fA2mu = cute.recast_tensor(fA2m, Uint32)
    _fA2lu = cute.recast_tensor(fA2l, Uint32)
    tCrA3h = tiled_mma.make_fragment_A(a_shape)
    tCrA3m = tiled_mma.make_fragment_A(a_shape)
    tCrA3l = tiled_mma.make_fragment_A(a_shape)
    fA3h = cute.make_tensor(tCrA3h.iterator, cute.make_layout((8,)))
    fA3m = cute.make_tensor(tCrA3m.iterator, cute.make_layout((8,)))
    fA3l = cute.make_tensor(tCrA3l.iterator, cute.make_layout((8,)))
    fA3hu = cute.recast_tensor(fA3h, Uint32)
    fA3mu = cute.recast_tensor(fA3m, Uint32)
    _fA3lu = cute.recast_tensor(fA3l, Uint32)
    c_shape = thr_mma.partition_shape_C((2 * BN, BM))
    accM = cute.make_rmem_tensor(c_shape, Float32)
    if cutlass.const_expr(not GRAD):
        accT = cute.make_rmem_tensor(c_shape, Float32)
    accP = cute.make_rmem_tensor(c_shape, Float32)
    accQ = cute.make_rmem_tensor(c_shape, Float32)
    fW = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
    fWf = cute.make_tensor(fW.iterator, cute.make_layout((8,)))
    _tCcC = thr_mma.partition_C(cute.make_identity_tensor((2 * BN, BM)))
    sPart = smem.allocate_tensor(Float32, cute.make_layout((BM * OUT,)), 16)
    for pj in cutlass.range_constexpr(NPO):
        pe = tidx + W_NT * pj
        if pe < BM * OUT:
            sPart[pe] = Float32(0.0)

    nk = D // BK
    if active_bits != Int32(0):
        for t in cutlass.range(TPS):
            bn = bs * TPS + t
            if bn < I // BN:
                tWsG, tWgG = cpasync.tma_partition(
                    atom_wg,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWg, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWg[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                tWsU, tWgU = cpasync.tma_partition(
                    atom_wu,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWu, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWu[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                accM.fill(0.0)
                if cutlass.const_expr(not GRAD):
                    accT.fill(0.0)
                for st in cutlass.range_constexpr(ST - 1):
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(xbars + st, stage_bytes)
                        cute.copy(
                            atom_xh, tXgXh[(None, st)], tXsXh[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xm, tXgXm[(None, st)], tXsXm[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xl, tXgXl[(None, st)], tXsXl[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wg, tWgG[(None, st)], tWsG[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wu, tWgU[(None, st)], tWsU[(None, st)], tma_bar_ptr=xbars + st
                        )
                for kt in cutlass.range(nk):
                    xphase = ((t * nk + kt) // ST) & 1
                    cute.arch.mbarrier_wait(xbars + kt % ST, xphase)
                    nxt = kt + (ST - 1)
                    if nxt < nk:
                        wst = nxt % ST
                        if warp_idx == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(xbars + wst, stage_bytes)
                            cute.copy(
                                atom_xh,
                                tXgXh[(None, nxt)],
                                tXsXh[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xm,
                                tXgXm[(None, nxt)],
                                tXsXm[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xl,
                                tXgXl[(None, nxt)],
                                tXsXl[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wg,
                                tWgG[(None, nxt)],
                                tWsG[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wu,
                                tWgU[(None, nxt)],
                                tWsU[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                    rst = kt % ST
                    wstage = cute.crd2idx((0, 0, rst), sW_layout.outer)
                    rW0 = cute.make_tensor(wptr0 + wstage, cute.make_layout((2 * wne,)))
                    rW1 = cute.make_tensor(wptr1 + wstage, cute.make_layout((2 * wne,)))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 0 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fAh.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fAhu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    bXh0 = tCrXh[None, None, 0, rst]
                    cute.nvgpu.warpgroup.fence()
                    _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, False)
                    fAm.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fAmu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fAl.store(fWf.load().to(BFloat16))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 1 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fA1h.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fA1hu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    bXh1 = tCrXh[None, None, 1, rst]
                    cute.nvgpu.warpgroup.fence()
                    _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                    cute.nvgpu.warpgroup.commit_group()
                    fA1m.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fA1mu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fA1l.store(fWf.load().to(BFloat16))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 2 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fA2h.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fA2hu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    fA2m.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fA2mu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fA2l.store(fWf.load().to(BFloat16))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 3 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fA3h.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fA3hu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    fA3m.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fA3mu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fA3l.store(fWf.load().to(BFloat16))
                    bXh2 = tCrXh[None, None, 2, rst]
                    bXh3 = tCrXh[None, None, 3, rst]
                    if cutlass.const_expr(GRAD):
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accQ, tCrAl[None, None, 0], bXh0, False)
                        _wg_mma(
                            tiled_mma, accQ, tCrAm[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrAh[None, None, 0], tCrXl[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrAh[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA1m[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA1h[None, None, 0], tCrXl[None, None, 1, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA1h[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accP.load())
                        accM.store(accM.load() + accQ.load())
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrA2h[None, None, 0], bXh2, False)
                        _wg_mma(tiled_mma, accP, tCrA3h[None, None, 0], bXh3, True)
                        _wg_mma(tiled_mma, accQ, tCrA2l[None, None, 0], bXh2, False)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2m[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXl[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA2m[None, None, 0], bXh2, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3l[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3m[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXl[None, None, 3, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3m[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accP.load())
                        accM.store(accM.load() + accQ.load())
                    else:
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accP.load())
                        for wp in cutlass.range_constexpr(4):
                            fAhu[wp] = fAhu[wp] ^ Uint32(0x80008000)
                            fA1hu[wp] = fA1hu[wp] ^ Uint32(0x80008000)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accQ, tCrA2h[None, None, 0], bXh2, False)
                        _wg_mma(tiled_mma, accQ, tCrA3h[None, None, 0], bXh3, True)
                        cute.nvgpu.warpgroup.commit_group()
                        _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                        _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, True)
                        _wg_mma(tiled_mma, accP, tCrAl[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accP, tCrAm[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accP, tCrAh[None, None, 0], tCrXl[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accP, tCrAh[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accP, tCrA1m[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accP, tCrA1h[None, None, 0], tCrXl[None, None, 1, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accP, tCrA1h[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        accM.store(accM.load() + accQ.load())
                        for wp in cutlass.range_constexpr(4):
                            fA2hu[wp] = fA2hu[wp] ^ Uint32(0x80008000)
                            fA3hu[wp] = fA3hu[wp] ^ Uint32(0x80008000)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accQ, tCrA3h[None, None, 0], bXh3, True)
                        _wg_mma(tiled_mma, accQ, tCrA2h[None, None, 0], bXh2, True)
                        _wg_mma(tiled_mma, accQ, tCrA2l[None, None, 0], bXh2, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2m[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXl[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA2m[None, None, 0], bXh2, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3l[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3m[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXl[None, None, 3, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3m[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        accT.store(accT.load() - accP.load())
                        cute.nvgpu.warpgroup.wait_group(0)
                        accT.store(accT.load() - accQ.load())
                cute.arch.barrier()

                for e in cutlass.range(tidx, BN * OUT, W_NT):
                    sWd[e // OUT, e % OUT] = wd[ks, bn * BN + e // OUT, e % OUT]
                w0 = Float64(0.0)
                if cutlass.const_expr(GRAD):
                    w0 = s_scale * Float64(wd[ks, bn * BN + ca, 0])
                for j in cutlass.range_constexpr(BM // 8):
                    for v0 in cutlass.range_constexpr(2):
                        i = v0 + 4 * j
                        r = kq + v0 + 8 * j
                        a32 = accM[i]
                        u32 = accM[i + 2]
                        if cutlass.const_expr(not GRAD):
                            a32 = a32 + accT[i]
                            u32 = u32 + accT[i + 2]
                        sg32 = Float32(1.0) / (Float32(1.0) + cute.math.exp(-a32))
                        sa32 = a32 * sg32
                        sE[r, ca] = sa32 * u32
                        if cutlass.const_expr(GRAD):
                            m = bm * BM + r
                            if m < M:
                                ko = sKown[r]
                                col = bn * BN + ca
                                if ko == ks:
                                    ds_ = sg32 * (Float32(1.0) + a32 * (Float32(1.0) - sg32))
                                    dau[0, m, col] = Float32(w0 * Float64(u32 * ds_))
                                    dau[1, m, col] = Float32(w0 * Float64(sa32))
                                if ko == Int32(-1):
                                    if ks == 0:
                                        dau[0, m, col] = Float32(0.0)
                                        dau[1, m, col] = Float32(0.0)
                cute.arch.barrier()
                for j in cutlass.range_constexpr(NPO):
                    e2 = tidx + W_NT * j
                    if e2 < BM * OUT:
                        r = e2 // OUT
                        o = e2 % OUT
                        acc32 = Float32(0.0)
                        for c in cutlass.range_constexpr(BN):
                            acc32 = cute.fma(sE[r, c], sWd[c, o], acc32)
                        sPart[e2] = sPart[e2] + acc32
                cute.arch.barrier()
    for j in cutlass.range_constexpr(NPO):
        e2 = tidx + W_NT * j
        if e2 < BM * OUT:
            m = bm * BM + e2 // OUT
            if m < M:
                pp[ks, bs, m, e2 % OUT] = sPart[e2]


@cute.jit
def _fwd_core_direct_mixed(
    mXh: cute.Tensor,
    mXm: cute.Tensor,
    mXl: cute.Tensor,
    atom_xh: cute.CopyAtom,
    atom_xm: cute.CopyAtom,
    atom_xl: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX_layout: cute.ComposedLayout,
    sW_layout: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
    bm: Int32,
):
    BN, BK, ST = W_BN, 64, W_ST
    NPO = (BM * OUT + W_NT - 1) // W_NT
    tidx, _, _ = cute.arch.thread_idx()
    _, bs, ks = cute.arch.block_idx()
    ca = tidx // 4
    kq = 2 * (tidx % 4)
    smem = cutlass.utils.SmemAllocator()
    x_raw_lay = cute.make_layout((cute.cosize(sX_layout.outer),))
    xhr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xmr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    xlr = smem.allocate_tensor(BFloat16, x_raw_lay, 1024)
    sXh = cute.make_tensor(cute.recast_ptr(xhr.iterator, sX_layout.inner), sX_layout.outer)
    sXm = cute.make_tensor(cute.recast_ptr(xmr.iterator, sX_layout.inner), sX_layout.outer)
    sXl = cute.make_tensor(cute.recast_ptr(xlr.iterator, sX_layout.inner), sX_layout.outer)
    wne = cute.cosize(sW_layout.outer)
    sWraw = smem.allocate_tensor(Float32, cute.make_layout((2 * wne,)), 1024)
    sWg = cute.make_tensor(cute.recast_ptr(sWraw.iterator, sW_layout.inner), sW_layout.outer)
    sWu = cute.make_tensor(cute.recast_ptr(sWraw.iterator + wne, sW_layout.inner), sW_layout.outer)
    wbytes_per_elem = Float32.width // 8
    wbyte_sw = cute.make_composed_layout(
        sW_layout.inner, 0, cute.make_layout((2 * wne * wbytes_per_elem,))
    )
    wbase0 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq, 0), sW_layout.outer)) // wbytes_per_elem
    )
    wbase1 = (
        wbyte_sw(wbytes_per_elem * cute.crd2idx((ca, kq + 1, 0), sW_layout.outer))
        // wbytes_per_elem
    )
    wptr0 = sWraw.iterator + wbase0
    wptr1 = sWraw.iterator + wbase1
    sE = cute.make_tensor(
        cute.recast_ptr(sWraw.iterator, dtype=Float32),
        cute.make_layout((BM, BN), stride=(W_LDE, 1)),
    )
    sWd = smem.allocate_tensor(Float32, cute.make_layout((BN, OUT), stride=(OUT, 1)), 16)
    active_warps = smem.allocate_tensor(Int32, cute.make_layout((W_NT // 32,)), 16)
    sKown = smem.allocate_tensor(Int32, cute.make_layout((BM,)), 16)
    xbars = smem.allocate_array(Int64, ST, byte_alignment=8)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp_idx == 0:
        cpasync.prefetch_descriptor(atom_xh)
        cpasync.prefetch_descriptor(atom_xm)
        cpasync.prefetch_descriptor(atom_xl)
        cpasync.prefetch_descriptor(atom_wg)
        cpasync.prefetch_descriptor(atom_wu)
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(ST):
                cute.arch.mbarrier_init(xbars + st, 1)
    cute.arch.mbarrier_init_fence()
    xbytes = 3 * cute.size_in_bytes(BFloat16, cute.slice_(sX_layout, (None, None, 0)))
    wbytes = 2 * cute.size_in_bytes(Float32, cute.slice_(sW_layout, (None, None, 0)))
    stage_bytes = xbytes + wbytes
    arow = bm * BM + tidx
    is_valid = False
    if tidx < BM:
        kw = Int32(-2)
        if arow < M:
            is_valid = dsr[arow] >= Int32(0)
            if cutlass.const_expr(GRAD):
                kw = kown[arow]
        sKown[tidx] = kw
    valid_votes = cute.arch.vote_ballot_sync(is_valid)
    if tidx % 32 == 0:
        active_warps[tidx // 32] = valid_votes
    cute.arch.barrier()
    active_bits = Int32(0)
    for aw in cutlass.range_constexpr(W_NT // 32):
        active_bits = active_bits | active_warps[aw]

    tXsXh, tXgXh = cpasync.tma_partition(
        atom_xh,
        0,
        cute.make_layout(1),
        cute.group_modes(sXh, 0, 2),
        cute.group_modes(cute.local_tile(mXh, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXm, tXgXm = cpasync.tma_partition(
        atom_xm,
        0,
        cute.make_layout(1),
        cute.group_modes(sXm, 0, 2),
        cute.group_modes(cute.local_tile(mXm, (BM, BK), (bm, None)), 0, 2),
    )
    tXsXl, tXgXl = cpasync.tma_partition(
        atom_xl,
        0,
        cute.make_layout(1),
        cute.group_modes(sXl, 0, 2),
        cute.group_modes(cute.local_tile(mXl, (BM, BK), (bm, None)), 0, 2),
    )

    thr_mma = tiled_mma.get_slice(tidx)
    tCrXh = tiled_mma.make_fragment_B(thr_mma.partition_B(sXh))
    tCrXm = tiled_mma.make_fragment_B(thr_mma.partition_B(sXm))
    tCrXl = tiled_mma.make_fragment_B(thr_mma.partition_B(sXl))
    a_shape = thr_mma.partition_shape_A((2 * BN, 16))
    tCrAh = tiled_mma.make_fragment_A(a_shape)
    tCrAm = tiled_mma.make_fragment_A(a_shape)
    tCrAl = tiled_mma.make_fragment_A(a_shape)
    fAh = cute.make_tensor(tCrAh.iterator, cute.make_layout((8,)))
    fAm = cute.make_tensor(tCrAm.iterator, cute.make_layout((8,)))
    fAl = cute.make_tensor(tCrAl.iterator, cute.make_layout((8,)))
    fAhu = cute.recast_tensor(fAh, Uint32)
    fAmu = cute.recast_tensor(fAm, Uint32)
    _fAlu = cute.recast_tensor(fAl, Uint32)
    tCrA1h = tiled_mma.make_fragment_A(a_shape)
    tCrA1m = tiled_mma.make_fragment_A(a_shape)
    tCrA1l = tiled_mma.make_fragment_A(a_shape)
    fA1h = cute.make_tensor(tCrA1h.iterator, cute.make_layout((8,)))
    fA1m = cute.make_tensor(tCrA1m.iterator, cute.make_layout((8,)))
    fA1l = cute.make_tensor(tCrA1l.iterator, cute.make_layout((8,)))
    fA1hu = cute.recast_tensor(fA1h, Uint32)
    fA1mu = cute.recast_tensor(fA1m, Uint32)
    _fA1lu = cute.recast_tensor(fA1l, Uint32)
    tCrA2h = tiled_mma.make_fragment_A(a_shape)
    tCrA2m = tiled_mma.make_fragment_A(a_shape)
    tCrA2l = tiled_mma.make_fragment_A(a_shape)
    fA2h = cute.make_tensor(tCrA2h.iterator, cute.make_layout((8,)))
    fA2m = cute.make_tensor(tCrA2m.iterator, cute.make_layout((8,)))
    fA2l = cute.make_tensor(tCrA2l.iterator, cute.make_layout((8,)))
    fA2hu = cute.recast_tensor(fA2h, Uint32)
    fA2mu = cute.recast_tensor(fA2m, Uint32)
    _fA2lu = cute.recast_tensor(fA2l, Uint32)
    tCrA3h = tiled_mma.make_fragment_A(a_shape)
    tCrA3m = tiled_mma.make_fragment_A(a_shape)
    tCrA3l = tiled_mma.make_fragment_A(a_shape)
    fA3h = cute.make_tensor(tCrA3h.iterator, cute.make_layout((8,)))
    fA3m = cute.make_tensor(tCrA3m.iterator, cute.make_layout((8,)))
    fA3l = cute.make_tensor(tCrA3l.iterator, cute.make_layout((8,)))
    fA3hu = cute.recast_tensor(fA3h, Uint32)
    fA3mu = cute.recast_tensor(fA3m, Uint32)
    _fA3lu = cute.recast_tensor(fA3l, Uint32)
    c_shape = thr_mma.partition_shape_C((2 * BN, BM))
    accM = cute.make_rmem_tensor(c_shape, Float32)
    if cutlass.const_expr(not GRAD):
        accT = cute.make_rmem_tensor(c_shape, Float32)
    accP = cute.make_rmem_tensor(c_shape, Float32)
    accQ = cute.make_rmem_tensor(c_shape, Float32)
    fW = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
    fWf = cute.make_tensor(fW.iterator, cute.make_layout((8,)))
    _tCcC = thr_mma.partition_C(cute.make_identity_tensor((2 * BN, BM)))
    sPart = smem.allocate_tensor(Float32, cute.make_layout((BM * OUT,)), 16)
    for pj in cutlass.range_constexpr(NPO):
        pe = tidx + W_NT * pj
        if pe < BM * OUT:
            sPart[pe] = Float32(0.0)

    nk = D // BK
    if active_bits != Int32(0):
        for t in cutlass.range(TPS):
            bn = bs * TPS + t
            if bn < I // BN:
                tWsG, tWgG = cpasync.tma_partition(
                    atom_wg,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWg, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWg[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                tWsU, tWgU = cpasync.tma_partition(
                    atom_wu,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sWu, 0, 2),
                    cute.group_modes(
                        cute.local_tile(mWu[None, None, ks], (BN, BK), (bn, None)), 0, 2
                    ),
                )
                accM.fill(0.0)
                if cutlass.const_expr(not GRAD):
                    accT.fill(0.0)
                for st in cutlass.range_constexpr(ST - 1):
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(xbars + st, stage_bytes)
                        cute.copy(
                            atom_xh, tXgXh[(None, st)], tXsXh[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xm, tXgXm[(None, st)], tXsXm[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_xl, tXgXl[(None, st)], tXsXl[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wg, tWgG[(None, st)], tWsG[(None, st)], tma_bar_ptr=xbars + st
                        )
                        cute.copy(
                            atom_wu, tWgU[(None, st)], tWsU[(None, st)], tma_bar_ptr=xbars + st
                        )
                for kt in cutlass.range(nk):
                    xphase = ((t * nk + kt) // ST) & 1
                    cute.arch.mbarrier_wait(xbars + kt % ST, xphase)
                    nxt = kt + (ST - 1)
                    if nxt < nk:
                        wst = nxt % ST
                        if warp_idx == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(xbars + wst, stage_bytes)
                            cute.copy(
                                atom_xh,
                                tXgXh[(None, nxt)],
                                tXsXh[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xm,
                                tXgXm[(None, nxt)],
                                tXsXm[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_xl,
                                tXgXl[(None, nxt)],
                                tXsXl[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wg,
                                tWgG[(None, nxt)],
                                tWsG[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                            cute.copy(
                                atom_wu,
                                tWgU[(None, nxt)],
                                tWsU[(None, wst)],
                                tma_bar_ptr=xbars + wst,
                            )
                    rst = kt % ST
                    wstage = cute.crd2idx((0, 0, rst), sW_layout.outer)
                    rW0 = cute.make_tensor(wptr0 + wstage, cute.make_layout((2 * wne,)))
                    rW1 = cute.make_tensor(wptr1 + wstage, cute.make_layout((2 * wne,)))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 0 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fAh.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fAhu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    bXh0 = tCrXh[None, None, 0, rst]
                    cute.nvgpu.warpgroup.fence()
                    _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, False)
                    fAm.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fAmu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fAl.store(fWf.load().to(BFloat16))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 1 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fA1h.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fA1hu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    bXh1 = tCrXh[None, None, 1, rst]
                    cute.nvgpu.warpgroup.fence()
                    _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                    cute.nvgpu.warpgroup.commit_group()
                    fA1m.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fA1mu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fA1l.store(fWf.load().to(BFloat16))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 2 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fA2h.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fA2hu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    fA2m.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fA2mu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fA2l.store(fWf.load().to(BFloat16))
                    for wi in cutlass.range_constexpr(8):
                        v0 = wi % 2
                        v1 = (wi // 2) % 2
                        j = wi // 4
                        woff = v1 * wne + cute.crd2idx((0, 3 * 16 + 8 * j, 0), sW_layout.outer)
                        if cutlass.const_expr(v0 == 0):
                            fWf[wi] = rW0[woff]
                        else:
                            fWf[wi] = rW1[woff]
                    wv = fWf.load()
                    fA3h.store(wv.to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        hu = fA3hu[wp]
                        h0 = (hu << Uint32(16)).bitcast(Float32)
                        h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                        if cutlass.const_expr(GRAD):
                            fWf[2 * wp] = fWf[2 * wp] - h0
                            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
                        else:
                            fWf[2 * wp] = h0 - fWf[2 * wp]
                            fWf[2 * wp + 1] = h1 - fWf[2 * wp + 1]
                    fA3m.store(fWf.load().to(BFloat16))
                    for wp in cutlass.range_constexpr(4):
                        mu = fA3mu[wp]
                        m0 = (mu << Uint32(16)).bitcast(Float32)
                        m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                        fWf[2 * wp] = fWf[2 * wp] - m0
                        fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
                    fA3l.store(fWf.load().to(BFloat16))
                    bXh2 = tCrXh[None, None, 2, rst]
                    bXh3 = tCrXh[None, None, 3, rst]
                    if cutlass.const_expr(GRAD):
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accQ, tCrAl[None, None, 0], bXh0, False)
                        _wg_mma(
                            tiled_mma, accQ, tCrAm[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrAh[None, None, 0], tCrXl[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrAh[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA1m[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA1h[None, None, 0], tCrXl[None, None, 1, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA1h[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accP.load())
                        accM.store(accM.load() + accQ.load())
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accP, tCrA2h[None, None, 0], bXh2, False)
                        _wg_mma(tiled_mma, accP, tCrA3h[None, None, 0], bXh3, True)
                        _wg_mma(tiled_mma, accQ, tCrA2l[None, None, 0], bXh2, False)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2m[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXl[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA2m[None, None, 0], bXh2, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3l[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3m[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXl[None, None, 3, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3m[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accP.load())
                        accM.store(accM.load() + accQ.load())
                    else:
                        cute.nvgpu.warpgroup.wait_group(0)
                        accM.store(accM.load() + accP.load())
                        for wp in cutlass.range_constexpr(4):
                            fAhu[wp] = fAhu[wp] ^ Uint32(0x80008000)
                            fA1hu[wp] = fA1hu[wp] ^ Uint32(0x80008000)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accQ, tCrA2h[None, None, 0], bXh2, False)
                        _wg_mma(tiled_mma, accQ, tCrA3h[None, None, 0], bXh3, True)
                        cute.nvgpu.warpgroup.commit_group()
                        _wg_mma(tiled_mma, accP, tCrA1h[None, None, 0], bXh1, True)
                        _wg_mma(tiled_mma, accP, tCrAh[None, None, 0], bXh0, True)
                        _wg_mma(tiled_mma, accP, tCrAl[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accP, tCrAm[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accP, tCrAh[None, None, 0], tCrXl[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrAm[None, None, 0], bXh0, True)
                        _wg_mma(
                            tiled_mma, accP, tCrAh[None, None, 0], tCrXm[None, None, 0, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrA1l[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accP, tCrA1m[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accP, tCrA1h[None, None, 0], tCrXl[None, None, 1, rst], True
                        )
                        _wg_mma(tiled_mma, accP, tCrA1m[None, None, 0], bXh1, True)
                        _wg_mma(
                            tiled_mma, accP, tCrA1h[None, None, 0], tCrXm[None, None, 1, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        accM.store(accM.load() + accQ.load())
                        for wp in cutlass.range_constexpr(4):
                            fA2hu[wp] = fA2hu[wp] ^ Uint32(0x80008000)
                            fA3hu[wp] = fA3hu[wp] ^ Uint32(0x80008000)
                        cute.nvgpu.warpgroup.fence()
                        _wg_mma(tiled_mma, accQ, tCrA3h[None, None, 0], bXh3, True)
                        _wg_mma(tiled_mma, accQ, tCrA2h[None, None, 0], bXh2, True)
                        _wg_mma(tiled_mma, accQ, tCrA2l[None, None, 0], bXh2, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2m[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXl[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA2m[None, None, 0], bXh2, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA2h[None, None, 0], tCrXm[None, None, 2, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3l[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3m[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXl[None, None, 3, rst], True
                        )
                        _wg_mma(tiled_mma, accQ, tCrA3m[None, None, 0], bXh3, True)
                        _wg_mma(
                            tiled_mma, accQ, tCrA3h[None, None, 0], tCrXm[None, None, 3, rst], True
                        )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(1)
                        accT.store(accT.load() - accP.load())
                        cute.nvgpu.warpgroup.wait_group(0)
                        accT.store(accT.load() - accQ.load())
                cute.arch.barrier()

                for e in cutlass.range(tidx, BN * OUT, W_NT):
                    sWd[e // OUT, e % OUT] = wd[ks, bn * BN + e // OUT, e % OUT]
                w0 = Float64(0.0)
                if cutlass.const_expr(GRAD):
                    w0 = s_scale * Float64(wd[ks, bn * BN + ca, 0])
                for j in cutlass.range_constexpr(BM // 8):
                    for v0 in cutlass.range_constexpr(2):
                        i = v0 + 4 * j
                        r = kq + v0 + 8 * j
                        a32 = accM[i]
                        u32 = accM[i + 2]
                        if cutlass.const_expr(not GRAD):
                            a32 = a32 + accT[i]
                            u32 = u32 + accT[i + 2]
                        sg32 = Float32(1.0) / (Float32(1.0) + cute.math.exp(-a32))
                        sa32 = a32 * sg32
                        sE[r, ca] = sa32 * u32
                        if cutlass.const_expr(GRAD):
                            m = bm * BM + r
                            if m < M:
                                ko = sKown[r]
                                col = bn * BN + ca
                                if ko == ks:
                                    ds_ = sg32 * (Float32(1.0) + a32 * (Float32(1.0) - sg32))
                                    dau[0, m, col] = Float32(w0 * Float64(u32 * ds_))
                                    dau[1, m, col] = Float32(w0 * Float64(sa32))
                                if ko == Int32(-1):
                                    if ks == 0:
                                        dau[0, m, col] = Float32(0.0)
                                        dau[1, m, col] = Float32(0.0)
                cute.arch.barrier()
                for j in cutlass.range_constexpr(NPO):
                    e2 = tidx + W_NT * j
                    if e2 < BM * OUT:
                        r = e2 // OUT
                        o = e2 % OUT
                        acc32 = Float32(0.0)
                        for c in cutlass.range_constexpr(BN):
                            acc32 = cute.fma(sE[r, c], sWd[c, o], acc32)
                        sPart[e2] = sPart[e2] + acc32
                cute.arch.barrier()
    for j in cutlass.range_constexpr(NPO):
        e2 = tidx + W_NT * j
        if e2 < BM * OUT:
            m = bm * BM + e2 // OUT
            if m < M:
                pp[ks, bs, m, e2 % OUT] = sPart[e2]


@cute.kernel
def _fwd_kernel_mixed_bm(
    mXh48: cute.Tensor,
    mXm48: cute.Tensor,
    mXl48: cute.Tensor,
    atom_xh48: cute.CopyAtom,
    atom_xm48: cute.CopyAtom,
    atom_xl48: cute.CopyAtom,
    mXh64: cute.Tensor,
    mXm64: cute.Tensor,
    mXl64: cute.Tensor,
    atom_xh64: cute.CopyAtom,
    atom_xm64: cute.CopyAtom,
    atom_xl64: cute.CopyAtom,
    atom_wg: cute.CopyAtom,
    atom_wu: cute.CopyAtom,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    pp: cute.Tensor,
    dau: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    mma48: cute.TiledMma,
    mma64: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    sX48: cute.ComposedLayout,
    sX64: cute.ComposedLayout,
    sW: cute.ComposedLayout,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,  # noqa: E741
    GRAD: cutlass.Constexpr,
    TPS: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    window = bx // 4
    slot = bx % 4
    base = window * 192
    select_smem = cutlass.utils.SmemAllocator()
    masks = select_smem.allocate_tensor(Uint32, cute.make_layout((6,)), 16)
    row0 = base + tidx
    valid0 = False
    if row0 < M:
        valid0 = dsr[row0] >= Int32(0)
    votes0 = cute.arch.vote_ballot_sync(valid0)
    if tidx % 32 == 0:
        masks[tidx // 32] = Uint32(votes0)
    row1 = base + 128 + tidx
    valid1 = False
    if tidx < 64:
        if row1 < M:
            valid1 = dsr[row1] >= Int32(0)
    votes1 = cute.arch.vote_ballot_sync(valid1)
    if tidx % 32 == 0 and tidx < 64:
        masks[4 + tidx // 32] = Uint32(votes1)
    cute.arch.barrier()
    v0, v1, v2 = masks[0], masks[1], masks[2]
    v3, v4, v5 = masks[3], masks[4], masks[5]
    a64 = (
        Int32((v0 | v1) != Uint32(0))
        + Int32((v2 | v3) != Uint32(0))
        + Int32((v4 | v5) != Uint32(0))
    )
    a48 = (
        Int32((v0 | (v1 & Uint32(0xFFFF))) != Uint32(0))
        + Int32(((v1 >> Uint32(16)) | v2) != Uint32(0))
        + Int32((v3 | (v4 & Uint32(0xFFFF))) != Uint32(0))
        + Int32(((v4 >> Uint32(16)) | v5) != Uint32(0))
    )
    if a48 > Int32(0) and a48 <= a64:
        _fwd_core_direct_mixed(
            mXh48,
            mXm48,
            mXl48,
            atom_xh48,
            atom_xm48,
            atom_xl48,
            atom_wg,
            atom_wu,
            mWg,
            mWu,
            wd,
            kown,
            dsr,
            ids,
            counts,
            pp,
            dau,
            M,
            s_scale,
            mma48,
            tiled_ld,
            sX48,
            sW,
            D,
            I,
            OUT,
            GRAD,
            TPS,
            48,
            4 * window + slot,
        )
    else:
        if slot < Int32(3):
            _fwd_core_direct_mixed(
                mXh64,
                mXm64,
                mXl64,
                atom_xh64,
                atom_xm64,
                atom_xl64,
                atom_wg,
                atom_wu,
                mWg,
                mWu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                mma64,
                tiled_ld,
                sX64,
                sW,
                D,
                I,
                OUT,
                GRAD,
                TPS,
                64,
                3 * window + slot,
            )


@cute.kernel
def _rows_kernel(
    pp: cute.Tensor,
    bd: cute.Tensor,
    e_mean: cute.Tensor,
    e_std: cute.Tensor,
    e_refs: cute.Tensor,
    f_mean: cute.Tensor,
    f_std: cute.Tensor,
    zt: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    e64: cute.Tensor,
    qbuf: cute.Tensor,
    gcoef: cute.Tensor,
    forces: cute.Tensor,
    M: Int32,
    s_scale: Float64,
    clampv: Float32,
    e_mode: Int32,
    f_mode: Int32,
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    NTI: cutlass.Constexpr,
    ZM: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    pair = block * (ROWS_NT // 32) + tidx // 32
    m = pair // K
    k = pair % K
    if m < M:
        acc = cute.make_rmem_tensor(cute.make_layout((OUT,)), Float64)
        acc.fill(0.0)
        for j in cutlass.range_constexpr((NTI + 31) // 32):
            t = lane + 32 * j
            if t < NTI:
                for o in cutlass.range_constexpr(OUT):
                    acc[o] = acc[o] + Float64(pp[k, t, m, o])
        dr = dsr[m]
        ko = kown[m]
        valid = dr >= 0
        z = Int32(zt[m])
        if z < 0:
            z = Int32(0)
        if z > ZM - 1:
            z = Int32(ZM - 1)
        drc = dr
        if drc < 0:
            drc = Int32(0)
        sig = e_std[k, drc]
        mu = e_mean[k, drc]
        ref = e_refs[k, drc, z]
        fs = Float64(0.0)
        fm = Float64(0.0)
        if cutlass.const_expr(OUT != 1):
            fs = f_std[k, drc]
            fm = f_mean[k, drc]
        outv = cute.make_rmem_tensor(cute.make_layout((OUT,)), Float64)
        for o in cutlass.range_constexpr(OUT):
            tot = cute.arch.warp_reduction_sum(acc[o])
            outv[o] = cute.fma(Float64(s_scale), tot, Float64(bd[k, o]))
        if lane == 0:
            cv = Float64(clampv)
            e = Float64(outv[0])
            per = Float64(0.0)
            if e_mode == 1:
                ec = e
                if ec > cv:
                    ec = cv
                if ec < -cv:
                    ec = -cv
                per = sig * cute.math.sinh(ec) + mu
            else:
                per = sig * e + mu
            per = per + ref
            if valid:
                e64[k, m] = per
            else:
                e64[k, m] = Float64(0.0)
            if cutlass.const_expr(OUT == 1):
                gval = Float32(0.0)
                if ko == k:
                    gg = sig
                    if e_mode == 1:
                        ae = e
                        if ae < Float64(0.0):
                            ae = -ae
                        gg = Float64(0.0)
                        if ae <= cv:
                            gg = sig * cute.math.cosh(e)
                    gval = Float32(gg)
                if ko == k or (ko < 0 and k == 0):
                    gcoef[m] = gval
                for c in cutlass.range_constexpr(3):
                    forces[m, k, c] = Float32(0.0)
            else:
                p0 = Float64(outv[1])
                p1 = Float64(outv[2])
                p2 = Float64(outv[3])
                f0 = Float64(0.0)
                f1 = Float64(0.0)
                f2 = Float64(0.0)
                if f_mode == 0:
                    f0 = p0 * fs + fm
                    f1 = p1 * fs + fm
                    f2 = p2 * fs + fm
                elif f_mode == 1:
                    f0 = cute.math.sinh(p0) * fs + fm
                    f1 = cute.math.sinh(p1) * fs + fm
                    f2 = cute.math.sinh(p2) * fs + fm
                else:
                    rr = cute.math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
                    sc = fs
                    if rr > Float64(1e-8):
                        sc = fs * cute.math.sinh(rr) / rr
                    f0 = p0 * sc
                    f1 = p1 * sc
                    f2 = p2 * sc
                if valid:
                    forces[m, k, 0] = Float32(f0)
                    forces[m, k, 1] = Float32(f1)
                    forces[m, k, 2] = Float32(f2)
                else:
                    forces[m, k, 0] = Float32(0.0)
                    forces[m, k, 1] = Float32(0.0)
                    forces[m, k, 2] = Float32(0.0)
                if cutlass.const_expr(OUT == 10):
                    for c in cutlass.range_constexpr(6):
                        if valid:
                            qbuf[k, m, c] = Float32(outv[4 + c])
                        else:
                            qbuf[k, m, c] = Float32(0.0)


@cute.kernel
def _samples_kernel(
    sid: cute.Tensor,
    dsid: cute.Tensor,
    e64: cute.Tensor,
    qbuf: cute.Tensor,
    s_mean: cute.Tensor,
    s_std: cute.Tensor,
    energy: cute.Tensor,
    stress: cute.Tensor,
    pack_starts: cute.Tensor,
    M: Int32,
    N: Int32,
    DS: Int32,
    s_mode: Int32,
    s_pool: Int32,
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    PACK: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    s, k, channel = cute.arch.block_idx()
    lane, warp = tidx % 32, tidx // 32
    smem = cutlass.utils.SmemAllocator()
    red = smem.allocate_tensor(Float64, cute.make_layout((SAMP_NT // 32,)), 16)
    counts = smem.allocate_tensor(Int32, cute.make_layout((SAMP_NT // 32,)), 16)
    acc = Float64(0.0)
    count = Int32(0)
    scan_begin = Int32(0)
    scan_end = M
    if cutlass.const_expr(PACK):
        scan_begin = pack_starts[s]
        scan_end = scan_begin + N
        if scan_begin < 0:
            scan_begin = Int32(0)
            scan_end = Int32(0)
    aligned_begin = (scan_begin // SAMP_NT) * SAMP_NT
    for m in cutlass.range(aligned_begin + tidx, scan_end, SAMP_NT):
        if m >= scan_begin and sid[m] == Int64(s):
            count = count + Int32(1)
            if channel == 0:
                acc = acc + e64[k, m]
            else:
                if cutlass.const_expr(OUT == 10):
                    acc = acc + Float64(qbuf[k, m, channel - 1])
    acc = cute.arch.warp_reduction_sum(acc)
    count = cute.arch.warp_reduction_sum(count)
    if lane == 0:
        red[warp] = acc
        counts[warp] = count
    cute.arch.barrier()
    if tidx == 0:
        total = Float64(0.0)
        cnt = Int32(0)
        for w in cutlass.range_constexpr(SAMP_NT // 32):
            total = total + red[w]
            cnt = cnt + counts[w]
        if channel == 0:
            ev = Float64(0.0)
            if cnt > 0:
                ev = total
            energy[s, k] = ev
        else:
            if cutlass.const_expr(OUT == 10):
                val = Float32(0.0)
                if cnt > 0:
                    dv = dsid[s]
                    if dv < Int64(0):
                        dv = Int64(0)
                    if dv > Int64(DS - 1):
                        dv = Int64(DS - 1)
                    di = Int32(dv)
                    q = total
                    if s_pool == 1:
                        q = q / Float64(cnt)
                    sst = s_std[k, di]
                    smu = s_mean[k, di]
                    r = Float64(0.0)
                    if s_mode == 1:
                        r = cute.math.sinh(q) * sst + smu
                    else:
                        r = q * sst + smu
                    val = Float32(r)
                stress[k, s, channel - 1] = val
    if cutlass.const_expr(OUT != 10):
        if tidx < 6:
            stress[k, s, tidx] = Float32(0.0)


@cute.jit
def _split3(v):
    h = v.to(BFloat16)
    r1 = v - h.to(Float32)
    mi = r1.to(BFloat16)
    return h, mi, (r1 - mi.to(Float32)).to(BFloat16)


WB_BM, WB_BN, WB_BK, WB_ST, WB_NT = 48, 64, 32, 2, 128
WB_LDK = WB_BK + 8


@cute.jit
def _wb_mma(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    a: cute.Tensor,
    b: cute.Tensor,
    accumulate: cutlass.Constexpr,
):
    atom = cute.make_mma_atom(tiled_mma.op)
    atom.set(warpgroup.Field.ACCUMULATE, accumulate)
    cute.gemm(atom, acc, a, b, acc)


@cute.jit
def _bwd_core(
    mDAU: cute.Tensor,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    dnp: cute.Tensor,
    ids: cute.Tensor,
    M: Int32,
    tiled_w: cute.TiledCopy,
    tiled_mma: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    seed_layout: cute.ComposedLayout,
    I: cutlass.Constexpr,  # noqa: E741
    KS: cutlass.Constexpr,  # noqa: E741
    BM: cutlass.Constexpr,
    row_base: Int32,
    bn: Int32,
    sp: Int32,
    rank: Int32,
    k: Int32,
    count: Int32,
):
    BN, BK, ST = WB_BN, WB_BK, WB_ST
    NKL = I // BK // KS
    RPR = BM // KS
    tidx, _, _ = cute.arch.thread_idx()
    kbase = rank * NKL
    smem = cutlass.utils.SmemAllocator()
    sSeed = smem.allocate_tensor(Float32, cute.make_layout(((BM * BN if KS > 1 else 4),)), 16)
    sW = smem.allocate_tensor(
        Float32, cute.make_layout((BN, BK, ST), stride=(WB_LDK, 1, BN * WB_LDK)), 16
    )
    seed_raw_lay = cute.make_layout((cute.cosize(seed_layout.outer),))
    shr = smem.allocate_tensor(BFloat16, seed_raw_lay, 1024)
    smr = smem.allocate_tensor(BFloat16, seed_raw_lay, 1024)
    slr = smem.allocate_tensor(BFloat16, seed_raw_lay, 1024)
    sSh = cute.make_tensor(cute.recast_ptr(shr.iterator, seed_layout.inner), seed_layout.outer)
    sSm = cute.make_tensor(cute.recast_ptr(smr.iterator, seed_layout.inner), seed_layout.outer)
    sSl = cute.make_tensor(cute.recast_ptr(slr.iterator, seed_layout.inner), seed_layout.outer)
    seed_u_layout = cute.recast_layout(32, 16, seed_layout.outer)
    sShu = cute.make_tensor(
        cute.recast_ptr(shr.iterator, seed_layout.inner, dtype=Uint32), seed_u_layout
    )
    sSmu = cute.make_tensor(
        cute.recast_ptr(smr.iterator, seed_layout.inner, dtype=Uint32), seed_u_layout
    )
    sSlu = cute.make_tensor(
        cute.recast_ptr(slr.iterator, seed_layout.inner, dtype=Uint32), seed_u_layout
    )
    fSv = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
    fSh = cute.make_rmem_tensor(cute.make_layout((4,)), BFloat16)
    fSm = cute.make_rmem_tensor(cute.make_layout((4,)), BFloat16)
    fSl = cute.make_rmem_tensor(cute.make_layout((4,)), BFloat16)
    fShu = cute.recast_tensor(fSh, Uint32)
    fSmu = cute.recast_tensor(fSm, Uint32)
    fSlu = cute.recast_tensor(fSl, Uint32)
    thr_w = tiled_w.get_slice(tidx)
    tWsW = thr_w.partition_D(sW)
    tWgG = thr_w.partition_S(cute.local_tile(mWg[None, None, k], (BN, BK), (bn, None)))
    tWgU = thr_w.partition_S(cute.local_tile(mWu[None, None, k], (BN, BK), (bn, None)))
    thr_mma = tiled_mma.get_slice(tidx)
    tCrSh = tiled_mma.make_fragment_B(thr_mma.partition_B(sSh))
    tCrSm = tiled_mma.make_fragment_B(thr_mma.partition_B(sSm))
    tCrSl = tiled_mma.make_fragment_B(thr_mma.partition_B(sSl))
    a_shape = thr_mma.partition_shape_A((BN, 16))
    tCrWh = tiled_mma.make_fragment_A(a_shape)
    tCrWm = tiled_mma.make_fragment_A(a_shape)
    tCrWl = tiled_mma.make_fragment_A(a_shape)
    fWh = cute.make_tensor(tCrWh.iterator, cute.make_layout((8,)))
    fWm = cute.make_tensor(tCrWm.iterator, cute.make_layout((8,)))
    fWl = cute.make_tensor(tCrWl.iterator, cute.make_layout((8,)))
    fWhu = cute.recast_tensor(fWh, Uint32)
    fWmu = cute.recast_tensor(fWm, Uint32)
    tCrW1h = tiled_mma.make_fragment_A(a_shape)
    tCrW1m = tiled_mma.make_fragment_A(a_shape)
    tCrW1l = tiled_mma.make_fragment_A(a_shape)
    fW1h = cute.make_tensor(tCrW1h.iterator, cute.make_layout((8,)))
    fW1m = cute.make_tensor(tCrW1m.iterator, cute.make_layout((8,)))
    fW1l = cute.make_tensor(tCrW1l.iterator, cute.make_layout((8,)))
    fW1hu = cute.recast_tensor(fW1h, Uint32)
    fW1mu = cute.recast_tensor(fW1m, Uint32)
    thr_ld = tiled_ld.get_slice(tidx)
    tLsW = thr_ld.partition_C(sW)
    fW = cute.make_rmem_tensor(tLsW[None, 0, 0, 0].shape, Float32)
    fWf = cute.make_tensor(fW.iterator, cute.make_layout((8,)))
    c_shape = thr_mma.partition_shape_C((BN, BM))
    acc0 = cute.make_rmem_tensor(c_shape, Float32)
    accP = cute.make_rmem_tensor(c_shape, Float32)
    accS = cute.make_rmem_tensor(c_shape, Float32)
    acc0.fill(0.0)
    tCcC = thr_mma.partition_C(cute.make_identity_tensor((BN, BM)))
    seed_bases = cute.make_rmem_tensor(cute.make_layout((BM * BK // (4 * WB_NT),)), Int32)
    seed_bases.fill(Int32(0))
    for q in cutlass.range_constexpr(BM * BK // (4 * WB_NT)):
        r = tidx // (BK // 4) + q * (WB_NT // (BK // 4))
        j = 4 * (tidx % (BK // 4))
        pos = row_base + r
        if pos < count:
            row = ids[k, pos]
            seed_bases[q] = sp * M * I + row * I + kbase * BK + j
    next_seed = cute.make_rmem_tensor(cute.make_layout((4, BM * BK // (4 * WB_NT))), Float32)
    next_seed.fill(0.0)
    for q in cutlass.range_constexpr(BM * BK // (4 * WB_NT)):
        r = tidx // (BK // 4) + q * (WB_NT // (BK // 4))
        if row_base + r < count:
            gs = cute.make_tensor(
                mDAU.iterator + cute.assume(seed_bases[q], divby=4), cute.make_layout((4,))
            )
            cute.autovec_copy(gs, next_seed[None, q])
    for st in cutlass.range_constexpr(ST - 1):
        if sp == 0:
            cute.copy(tiled_w, tWgG[None, None, None, kbase + st], tWsW[None, None, None, st])
        else:
            cute.copy(tiled_w, tWgU[None, None, None, kbase + st], tWsW[None, None, None, st])
        cute.arch.cp_async_commit_group()
    for kt in cutlass.range(NKL):
        nxt = kt + ST - 1
        if nxt < NKL:
            wst = nxt % ST
            if sp == 0:
                cute.copy(tiled_w, tWgG[None, None, None, kbase + nxt], tWsW[None, None, None, wst])
            else:
                cute.copy(tiled_w, tWgU[None, None, None, kbase + nxt], tWsW[None, None, None, wst])
        cute.arch.cp_async_commit_group()
        rst = kt % ST
        for q in cutlass.range_constexpr(BM * BK // (4 * WB_NT)):
            r = tidx // (BK // 4) + q * (WB_NT // (BK // 4))
            j = 4 * (tidx % (BK // 4))
            pos = row_base + r
            cute.autovec_copy(next_seed[None, q], fSv)
            fSh.store(fSv.load().to(BFloat16))
            for wp in cutlass.range_constexpr(2):
                hu = fShu[wp]
                h0 = (hu << Uint32(16)).bitcast(Float32)
                h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
                fSv[2 * wp] = fSv[2 * wp] - h0
                fSv[2 * wp + 1] = fSv[2 * wp + 1] - h1
            fSm.store(fSv.load().to(BFloat16))
            for wp in cutlass.range_constexpr(2):
                mu = fSmu[wp]
                m0 = (mu << Uint32(16)).bitcast(Float32)
                m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
                fSv[2 * wp] = fSv[2 * wp] - m0
                fSv[2 * wp + 1] = fSv[2 * wp + 1] - m1
            fSl.store(fSv.load().to(BFloat16))
            dh = cute.make_tensor(
                sShu.iterator + cute.assume(sShu.layout((r, j // 2, 0)), divby=2),
                cute.make_layout((2,)),
            )
            dm = cute.make_tensor(
                sSmu.iterator + cute.assume(sSmu.layout((r, j // 2, 0)), divby=2),
                cute.make_layout((2,)),
            )
            dl = cute.make_tensor(
                sSlu.iterator + cute.assume(sSlu.layout((r, j // 2, 0)), divby=2),
                cute.make_layout((2,)),
            )
            cute.autovec_copy(fShu, dh)
            cute.autovec_copy(fSmu, dm)
            cute.autovec_copy(fSlu, dl)
        if kt + 1 < NKL:
            for q in cutlass.range_constexpr(BM * BK // (4 * WB_NT)):
                r = tidx // (BK // 4) + q * (WB_NT // (BK // 4))
                if row_base + r < count:
                    gs = cute.make_tensor(
                        mDAU.iterator + cute.assume(seed_bases[q] + (kt + 1) * BK, divby=4),
                        cute.make_layout((4,)),
                    )
                    cute.autovec_copy(gs, next_seed[None, q])
        if nxt < NKL:
            cute.arch.cp_async_wait_group(ST - 1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        cute.autovec_copy(tLsW[None, 0, 0, rst], fW)
        fWh.store(fWf.load().to(BFloat16))
        for wp in cutlass.range_constexpr(4):
            hu = fWhu[wp]
            h0 = (hu << Uint32(16)).bitcast(Float32)
            h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
            fWf[2 * wp] = fWf[2 * wp] - h0
            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
        warpgroup.fence()
        _wb_mma(tiled_mma, accP, tCrWh[None, None, 0], tCrSh[None, None, 0, 0], False)
        warpgroup.commit_group()
        fWm.store(fWf.load().to(BFloat16))
        for wp in cutlass.range_constexpr(4):
            mu = fWmu[wp]
            m0 = (mu << Uint32(16)).bitcast(Float32)
            m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
            fWf[2 * wp] = fWf[2 * wp] - m0
            fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
        fWl.store(fWf.load().to(BFloat16))
        warpgroup.fence()
        _wb_mma(tiled_mma, accS, tCrWh[None, None, 0], tCrSl[None, None, 0, 0], False)
        _wb_mma(tiled_mma, accS, tCrWm[None, None, 0], tCrSm[None, None, 0, 0], True)
        warpgroup.commit_group()
        cute.autovec_copy(tLsW[None, 0, 1, rst], fW)
        fW1h.store(fWf.load().to(BFloat16))
        for wp in cutlass.range_constexpr(4):
            hu = fW1hu[wp]
            h0 = (hu << Uint32(16)).bitcast(Float32)
            h1 = (hu & Uint32(0xFFFF0000)).bitcast(Float32)
            fWf[2 * wp] = fWf[2 * wp] - h0
            fWf[2 * wp + 1] = fWf[2 * wp + 1] - h1
        warpgroup.fence()
        _wb_mma(tiled_mma, accP, tCrW1h[None, None, 0], tCrSh[None, None, 1, 0], True)
        warpgroup.commit_group()
        fW1m.store(fWf.load().to(BFloat16))
        for wp in cutlass.range_constexpr(4):
            mu = fW1mu[wp]
            m0 = (mu << Uint32(16)).bitcast(Float32)
            m1 = (mu & Uint32(0xFFFF0000)).bitcast(Float32)
            fWf[2 * wp] = fWf[2 * wp] - m0
            fWf[2 * wp + 1] = fWf[2 * wp + 1] - m1
        fW1l.store(fWf.load().to(BFloat16))
        warpgroup.fence()
        _wb_mma(tiled_mma, accS, tCrWl[None, None, 0], tCrSh[None, None, 0, 0], True)
        _wb_mma(tiled_mma, accS, tCrWh[None, None, 0], tCrSm[None, None, 0, 0], True)
        _wb_mma(tiled_mma, accS, tCrWm[None, None, 0], tCrSh[None, None, 0, 0], True)
        _wb_mma(tiled_mma, accS, tCrW1h[None, None, 0], tCrSl[None, None, 1, 0], True)
        _wb_mma(tiled_mma, accS, tCrW1m[None, None, 0], tCrSm[None, None, 1, 0], True)
        _wb_mma(tiled_mma, accS, tCrW1l[None, None, 0], tCrSh[None, None, 1, 0], True)
        _wb_mma(tiled_mma, accS, tCrW1h[None, None, 0], tCrSm[None, None, 1, 0], True)
        _wb_mma(tiled_mma, accS, tCrW1m[None, None, 0], tCrSh[None, None, 1, 0], True)
        warpgroup.commit_group()
        warpgroup.wait_group(1)
        acc0.store(acc0.load() + accP.load())
        warpgroup.wait_group(0)
        acc0.store(acc0.load() + accS.load())
    if cutlass.const_expr(KS == 1):
        cute.arch.cp_async_wait_group(0)
        for i in cutlass.range_constexpr(cute.size(acc0)):
            crd = tCcC[i]
            compact = row_base + crd[1]
            if compact < count:
                dnp[sp, ids[k, compact], bn * BN + crd[0]] = acc0[i]
    else:
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        sMail = cute.make_tensor(
            sSeed.iterator, cute.make_layout((KS, RPR, BN), stride=(RPR * BN, BN, 1))
        )
        mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        if tidx == 0:
            cute.arch.mbarrier_init(mbar, 1)
        cute.arch.mbarrier_init_fence()
        if tidx == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, KS * RPR * BN * 4)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        for i in cutlass.range_constexpr(cute.size(acc0)):
            crd = tCcC[i]
            r = crd[1]
            c = crd[0]
            owner = r // RPR
            off = (rank * RPR + r % RPR) * BN + c
            value = acc0[i]
            cute.arch.store_async_dsmem(
                sMail.iterator + off, value.bitcast(Int32), mbar, Int32(owner)
            )
        cute.arch.mbarrier_wait(mbar, 0)
        for j in cutlass.range_constexpr(RPR * BN // WB_NT):
            e = tidx + j * WB_NT
            rl = e // BN
            c = e % BN
            total = sMail[0, rl, c]
            for peer in cutlass.range_constexpr(1, KS):
                total = total + sMail[peer, rl, c]
            compact = row_base + rank * RPR + rl
            if compact < count:
                row = ids[k, compact]
                dnp[sp, row, bn * BN + c] = total
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()


@cute.jit
def _bwd_choose_wave96(
    counts: cute.Tensor, D: cutlass.Constexpr, K: cutlass.Constexpr, sm_count: Int32
):
    tiles48 = Int32(0)
    tiles96 = Int32(0)
    for owner in cutlass.range_constexpr(K):
        n = counts[owner]
        tiles48 = tiles48 + (n + 47) // 48
        tiles96 = tiles96 + (n + 95) // 96
    active48 = tiles48 * (D // WB_BN) * 2
    active96 = tiles96 * (D // WB_BN) * 2
    slots48 = 3 * sm_count
    slots96 = 2 * sm_count
    waves48 = (active48 + slots48 - 1) // slots48
    waves96 = (active96 + slots96 - 1) // slots96
    return 4 * waves96 < 3 * waves48


@cute.kernel
def _bwd_kernel(
    mDAU: cute.Tensor,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    dnp: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    M: Int32,
    tiled_w: cute.TiledCopy,
    mma16: cute.TiledMma,
    mma32: cute.TiledMma,
    mma48: cute.TiledMma,
    mma96: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    seed16: cute.ComposedLayout,
    seed32: cute.ComposedLayout,
    seed48: cute.ComposedLayout,
    seed96: cute.ComposedLayout,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    KS: cutlass.Constexpr,
    BBM: cutlass.Constexpr,
):
    bz, bn, tile = cute.arch.block_idx()
    sp = bz // KS
    rank = Int32(0)
    if cutlass.const_expr(KS > 1):
        rank = cute.arch.block_idx_in_cluster()
    remaining = tile
    bm = Int32(-1)
    k = Int32(0)
    count = Int32(0)
    for owner in cutlass.range_constexpr(K):
        owner_count = counts[owner]
        owner_tiles = (owner_count + BBM - 1) // BBM
        if remaining >= 0 and remaining < owner_tiles:
            bm = remaining
            k = Int32(owner)
            count = owner_count
        remaining = remaining - owner_tiles
    if bm >= 0:
        row_base = bm * BBM
        rows_left = count - row_base
        if cutlass.const_expr(BBM == 96):
            if rows_left <= 16:
                _bwd_core(
                    mDAU,
                    mWg,
                    mWu,
                    dnp,
                    ids,
                    M,
                    tiled_w,
                    mma16,
                    tiled_ld,
                    seed16,
                    I,
                    KS,
                    16,
                    row_base,
                    bn,
                    sp,
                    rank,
                    k,
                    count,
                )
            elif rows_left <= 32:
                _bwd_core(
                    mDAU,
                    mWg,
                    mWu,
                    dnp,
                    ids,
                    M,
                    tiled_w,
                    mma32,
                    tiled_ld,
                    seed32,
                    I,
                    KS,
                    32,
                    row_base,
                    bn,
                    sp,
                    rank,
                    k,
                    count,
                )
            elif rows_left <= 48:
                _bwd_core(
                    mDAU,
                    mWg,
                    mWu,
                    dnp,
                    ids,
                    M,
                    tiled_w,
                    mma48,
                    tiled_ld,
                    seed48,
                    I,
                    KS,
                    48,
                    row_base,
                    bn,
                    sp,
                    rank,
                    k,
                    count,
                )
            else:
                _bwd_core(
                    mDAU,
                    mWg,
                    mWu,
                    dnp,
                    ids,
                    M,
                    tiled_w,
                    mma96,
                    tiled_ld,
                    seed96,
                    I,
                    KS,
                    96,
                    row_base,
                    bn,
                    sp,
                    rank,
                    k,
                    count,
                )
        else:
            if rows_left <= 16:
                _bwd_core(
                    mDAU,
                    mWg,
                    mWu,
                    dnp,
                    ids,
                    M,
                    tiled_w,
                    mma16,
                    tiled_ld,
                    seed16,
                    I,
                    KS,
                    16,
                    row_base,
                    bn,
                    sp,
                    rank,
                    k,
                    count,
                )
            elif rows_left <= 32:
                _bwd_core(
                    mDAU,
                    mWg,
                    mWu,
                    dnp,
                    ids,
                    M,
                    tiled_w,
                    mma32,
                    tiled_ld,
                    seed32,
                    I,
                    KS,
                    32,
                    row_base,
                    bn,
                    sp,
                    rank,
                    k,
                    count,
                )
            else:
                _bwd_core(
                    mDAU,
                    mWg,
                    mWu,
                    dnp,
                    ids,
                    M,
                    tiled_w,
                    mma48,
                    tiled_ld,
                    seed48,
                    I,
                    KS,
                    48,
                    row_base,
                    bn,
                    sp,
                    rank,
                    k,
                    count,
                )


@cute.kernel
def _bwd_kernel_wave48(
    mDAU: cute.Tensor,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    dnp: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    M: Int32,
    tiled_w: cute.TiledCopy,
    mma16: cute.TiledMma,
    mma32: cute.TiledMma,
    mma48: cute.TiledMma,
    mma96: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    seed16: cute.ComposedLayout,
    seed32: cute.ComposedLayout,
    seed48: cute.ComposedLayout,
    seed96: cute.ComposedLayout,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    KS: cutlass.Constexpr,
    BBM: cutlass.Constexpr,
    D: cutlass.Constexpr,
    sm_count: Int32,
):
    take96 = _bwd_choose_wave96(counts, D, K, sm_count)
    if not take96:
        bz, bn, tile = cute.arch.block_idx()
        sp = bz // KS
        rank = Int32(0)
        if cutlass.const_expr(KS > 1):
            rank = cute.arch.block_idx_in_cluster()
        remaining = tile
        bm = Int32(-1)
        k = Int32(0)
        count = Int32(0)
        for owner in cutlass.range_constexpr(K):
            owner_count = counts[owner]
            owner_tiles = (owner_count + BBM - 1) // BBM
            if remaining >= 0 and remaining < owner_tiles:
                bm = remaining
                k = Int32(owner)
                count = owner_count
            remaining = remaining - owner_tiles
        if bm >= 0:
            row_base = bm * BBM
            rows_left = count - row_base
            if cutlass.const_expr(BBM == 96):
                if rows_left <= 16:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma16,
                        tiled_ld,
                        seed16,
                        I,
                        KS,
                        16,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                elif rows_left <= 32:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma32,
                        tiled_ld,
                        seed32,
                        I,
                        KS,
                        32,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                elif rows_left <= 48:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma48,
                        tiled_ld,
                        seed48,
                        I,
                        KS,
                        48,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                else:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma96,
                        tiled_ld,
                        seed96,
                        I,
                        KS,
                        96,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
            else:
                if rows_left <= 16:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma16,
                        tiled_ld,
                        seed16,
                        I,
                        KS,
                        16,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                elif rows_left <= 32:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma32,
                        tiled_ld,
                        seed32,
                        I,
                        KS,
                        32,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                else:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma48,
                        tiled_ld,
                        seed48,
                        I,
                        KS,
                        48,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )


@cute.kernel
def _bwd_kernel_wave96(
    mDAU: cute.Tensor,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    dnp: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    M: Int32,
    tiled_w: cute.TiledCopy,
    mma16: cute.TiledMma,
    mma32: cute.TiledMma,
    mma48: cute.TiledMma,
    mma96: cute.TiledMma,
    tiled_ld: cute.TiledMma,
    seed16: cute.ComposedLayout,
    seed32: cute.ComposedLayout,
    seed48: cute.ComposedLayout,
    seed96: cute.ComposedLayout,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    KS: cutlass.Constexpr,
    BBM: cutlass.Constexpr,
    D: cutlass.Constexpr,
    sm_count: Int32,
):
    take96 = _bwd_choose_wave96(counts, D, K, sm_count)
    if take96:
        bz, bn, tile = cute.arch.block_idx()
        sp = bz // KS
        rank = Int32(0)
        if cutlass.const_expr(KS > 1):
            rank = cute.arch.block_idx_in_cluster()
        remaining = tile
        bm = Int32(-1)
        k = Int32(0)
        count = Int32(0)
        for owner in cutlass.range_constexpr(K):
            owner_count = counts[owner]
            owner_tiles = (owner_count + BBM - 1) // BBM
            if remaining >= 0 and remaining < owner_tiles:
                bm = remaining
                k = Int32(owner)
                count = owner_count
            remaining = remaining - owner_tiles
        if bm >= 0:
            row_base = bm * BBM
            rows_left = count - row_base
            if cutlass.const_expr(BBM == 96):
                if rows_left <= 16:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma16,
                        tiled_ld,
                        seed16,
                        I,
                        KS,
                        16,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                elif rows_left <= 32:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma32,
                        tiled_ld,
                        seed32,
                        I,
                        KS,
                        32,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                elif rows_left <= 48:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma48,
                        tiled_ld,
                        seed48,
                        I,
                        KS,
                        48,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                else:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma96,
                        tiled_ld,
                        seed96,
                        I,
                        KS,
                        96,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
            else:
                if rows_left <= 16:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma16,
                        tiled_ld,
                        seed16,
                        I,
                        KS,
                        16,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                elif rows_left <= 32:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma32,
                        tiled_ld,
                        seed32,
                        I,
                        KS,
                        32,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )
                else:
                    _bwd_core(
                        mDAU,
                        mWg,
                        mWu,
                        dnp,
                        ids,
                        M,
                        tiled_w,
                        mma48,
                        tiled_ld,
                        seed48,
                        I,
                        KS,
                        48,
                        row_base,
                        bn,
                        sp,
                        rank,
                        k,
                        count,
                    )


@cute.jit
def _samples_role(
    sid: cute.Tensor,
    dsid: cute.Tensor,
    e64: cute.Tensor,
    qbuf: cute.Tensor,
    s_mean: cute.Tensor,
    s_std: cute.Tensor,
    energy: cute.Tensor,
    stress: cute.Tensor,
    pack_starts: cute.Tensor,
    M: Int32,
    N: Int32,
    DS: Int32,
    s_mode: Int32,
    s_pool: Int32,
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    PACK: cutlass.Constexpr,
    s: Int32,
    k: Int32,
    channel: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane, warp = tidx % 32, tidx // 32
    smem = cutlass.utils.SmemAllocator()
    red = smem.allocate_tensor(Float64, cute.make_layout((SAMP_NT // 32,)), 16)
    counts = smem.allocate_tensor(Int32, cute.make_layout((SAMP_NT // 32,)), 16)
    acc = Float64(0.0)
    count = Int32(0)
    scan_begin = Int32(0)
    scan_end = M
    if cutlass.const_expr(PACK):
        scan_begin = pack_starts[s]
        scan_end = scan_begin + N
        if scan_begin < 0:
            scan_begin = Int32(0)
            scan_end = Int32(0)
    aligned_begin = (scan_begin // SAMP_NT) * SAMP_NT
    if tidx < SAMP_NT:
        for m in cutlass.range(aligned_begin + tidx, scan_end, SAMP_NT):
            if m >= scan_begin and sid[m] == Int64(s):
                count = count + Int32(1)
                if channel == 0:
                    acc = acc + e64[k, m]
                else:
                    if cutlass.const_expr(OUT == 10):
                        acc = acc + Float64(qbuf[k, m, channel - 1])
    acc = cute.arch.warp_reduction_sum(acc)
    count = cute.arch.warp_reduction_sum(count)
    if lane == 0 and tidx < SAMP_NT:
        red[warp] = acc
        counts[warp] = count
    cute.arch.barrier()
    if tidx == 0:
        total = Float64(0.0)
        cnt = Int32(0)
        for w in cutlass.range_constexpr(SAMP_NT // 32):
            total = total + red[w]
            cnt = cnt + counts[w]
        if channel == 0:
            ev = Float64(0.0)
            if cnt > 0:
                ev = total
            energy[s, k] = ev
        else:
            if cutlass.const_expr(OUT == 10):
                val = Float32(0.0)
                if cnt > 0:
                    dv = dsid[s]
                    if dv < Int64(0):
                        dv = Int64(0)
                    if dv > Int64(DS - 1):
                        dv = Int64(DS - 1)
                    di = Int32(dv)
                    q = total
                    if s_pool == 1:
                        q = q / Float64(cnt)
                    sst = s_std[k, di]
                    smu = s_mean[k, di]
                    r = Float64(0.0)
                    if s_mode == 1:
                        r = cute.math.sinh(q) * sst + smu
                    else:
                        r = q * sst + smu
                    val = Float32(r)
                stress[k, s, channel - 1] = val
    if cutlass.const_expr(OUT != 10):
        if tidx < 6:
            stress[k, s, tidx] = Float32(0.0)


@cute.jit
def _nbwd_role(
    x: cute.Tensor,
    gf: cute.Tensor,
    dnp: cute.Tensor,
    gcoef: cute.Tensor,
    rstd: cute.Tensor,
    kown: cute.Tensor,
    dedh: cute.Tensor,
    M: Int32,
    D: cutlass.Constexpr,
    m: Int32,
):
    NT = 256 if D % 256 == 0 else 128
    NV = D // NT
    tidx, _, _ = cute.arch.thread_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout((NT // 32,)), 16)
    gc = gcoef[m]
    own = kown[m] >= 0
    r = rstd[m]
    if own:
        gdn = cute.make_rmem_tensor(cute.make_layout((NV,)), Float32)
        xv = cute.make_rmem_tensor(cute.make_layout((NV,)), Float32)
        acc = Float32(0.0)
        for j in cutlass.range_constexpr(NV):
            d = tidx + NT * j
            dn = gc * (dnp[0, m, d] + dnp[1, m, d])
            g = gf[d] * dn
            gdn[j] = g
            xv[j] = x[m, d]
            acc = cute.fma(xv[j], g, acc)
        acc = _row_sum(acc, red, lane, warp, NT // 32)
        cc = acc / Float32(D) * r * r
        for j in cutlass.range_constexpr(NV):
            d = tidx + NT * j
            v = r * (gdn[j] - xv[j] * cc)
            if own:
                dedh[m, d] = v
            else:
                dedh[m, d] = Float32(0.0)

    else:
        for j in cutlass.range_constexpr(NV):
            dedh[m, tidx + NT * j] = Float32(0.0)


@cute.kernel
def _samples_nbwd_kernel(
    x: cute.Tensor,
    gf: cute.Tensor,
    dnp: cute.Tensor,
    gcoef: cute.Tensor,
    rstd: cute.Tensor,
    kown: cute.Tensor,
    dedh: cute.Tensor,
    sid: cute.Tensor,
    dsid: cute.Tensor,
    e64: cute.Tensor,
    qbuf: cute.Tensor,
    s_mean: cute.Tensor,
    s_std: cute.Tensor,
    energy: cute.Tensor,
    stress: cute.Tensor,
    pack_starts: cute.Tensor,
    M: Int32,
    N: Int32,
    DS: Int32,
    s_mode: Int32,
    s_pool: Int32,
    K: cutlass.Constexpr,
    D: cutlass.Constexpr,
    PACK: cutlass.Constexpr,
):
    task, _, _ = cute.arch.block_idx()
    if task < M:
        _nbwd_role(x, gf, dnp, gcoef, rstd, kown, dedh, M, D, task)
    else:
        sample_task = task - M
        s = sample_task // K
        k = sample_task % K
        _samples_role(
            sid,
            dsid,
            e64,
            qbuf,
            s_mean,
            s_std,
            energy,
            stress,
            pack_starts,
            M,
            N,
            DS,
            s_mode,
            s_pool,
            K,
            1,
            PACK,
            s,
            k,
            Int32(0),
        )


def _grouping(D, I, K, OUT):  # noqa: E741
    tile_count = I // T_BNI
    partial_bytes = 2 * D + 224 * K + (8 * I if OUT != 1 else 0)
    cap = max(1, partial_bytes // (8 * K * OUT))
    group_tiles = (tile_count + cap - 1) // cap
    nti = (tile_count + group_tiles - 1) // group_tiles
    return group_tiles, nti


def _plan(M, D, I, K, OUT):  # noqa: E741
    grad = OUT == 1
    _, nti = _grouping(D, I, K, OUT)
    lay = {"xp": 0}
    norm_end = _align(6 * D * M)
    ppb = 8 * K * nti * M * OUT
    lay["pp"] = norm_end
    off = _align(norm_end + ppb)
    if grad:
        off = max(_align(8 * D * M), off)
        lay["dau"] = off
        off = _align(off + 8 * I * M)
    lay["e64"] = off
    off = _align(off + 8 * K * M)
    lay["q"] = off
    if OUT == 10:
        off = _align(off + 24 * K * M)
    for n in ("rstd", "gc", "kown", "dsr"):
        lay[n] = off
        off = _align(off + 4 * M)
    if grad:
        lay["ids"] = off
        off = _align(off + 4 * K * M)
        lay["counts"] = off
        off = _align(off + 4 * K)
    budget = M * (8 * D + 8 * I + 256 * K + 512)
    if off > budget:
        raise RuntimeError("workspace too small for the head layout")
    lay["pack_start"] = off
    lay["pack_capacity"] = (budget - off) // 4
    return nti, lay


def _mk(t, shape, stride):
    return cute.make_tensor(t.iterator, cute.make_layout(shape, stride=stride))


@cute.jit
def _launch_prep(
    x: cute.Tensor,
    gf: cute.Tensor,
    sid: cute.Tensor,
    dsid: cute.Tensor,
    d2s: cute.Tensor,
    xp_f: cute.Tensor,
    rstd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    dedh: cute.Tensor,
    ids_f: cute.Tensor,
    counts: cute.Tensor,
    pack_starts: cute.Tensor,
    Mi: Int32,
    S: Int32,
    DS: Int32,
    N: Int32,
    eps: Float64,
    D: cutlass.Constexpr,
    K: cutlass.Constexpr,
    ZD: cutlass.Constexpr,
    PACK: cutlass.Constexpr,
    stream,
):
    M = cute.assume(Mi, divby=16)
    xh = _mk(xp_f, (M, D), (D, 1))
    xm = cute.make_tensor(xp_f.iterator + M * D, cute.make_layout((M, D), stride=(D, 1)))
    xl = cute.make_tensor(xp_f.iterator + 2 * M * D, cute.make_layout((M, D), stride=(D, 1)))
    ids = _mk(ids_f, (K, M), (M, 1))
    _prep_kernel(
        x,
        gf,
        sid,
        dsid,
        d2s,
        xh,
        xm,
        xl,
        rstd,
        kown,
        dsr,
        dedh,
        ids,
        counts,
        pack_starts,
        M,
        S,
        DS,
        N,
        eps,
        D,
        K,
        ZD,
        PACK,
    ).launch(
        grid=[M + (0 if ZD else K) + (S if PACK else 0), 1, 1],
        block=[256 if D % 256 == 0 else 128, 1, 1],
        stream=stream,
    )


@cute.jit
def _launch_fwd(
    xp_f: cute.Tensor,
    wg: cute.Tensor,
    wu: cute.Tensor,
    wd: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    ids_f: cute.Tensor,
    counts: cute.Tensor,
    pp_f: cute.Tensor,
    dau_f: cute.Tensor,
    Mi: Int32,
    s_scale: Float64,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,  # noqa: E741
    GROUP_TILES: cutlass.Constexpr,
    NTI: cutlass.Constexpr,
    BM: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    USE_N64: cutlass.Constexpr,
    USE_N64_DIRECT: cutlass.Constexpr,
    MIXN64: cutlass.Constexpr,
    RWR: cutlass.Constexpr,
    stream,
):
    M = cute.assume(Mi, divby=16)
    mXh = _mk(xp_f, (M, D), (D, 1))
    mXm = cute.make_tensor(xp_f.iterator + M * D, cute.make_layout((M, D), stride=(D, 1)))
    mXl = cute.make_tensor(xp_f.iterator + 2 * M * D, cute.make_layout((M, D), stride=(D, 1)))
    mWg = _mk(wg, (I, D, K), (1, I, D * I))
    mWu = _mk(wu, (I, D, K), (1, I, D * I))
    pp = _mk(pp_f, (K, NTI, M, OUT), (NTI * M * OUT, M * OUT, OUT, 1))
    dau = _mk(dau_f, (2, M, I), (I * M, I, 1))
    ids = _mk(ids_f, (K, M), (M, 1))
    tiled_mma = sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        tiler_mn=(2 * W_BN, BM),
        a_source=warpgroup.OperandSource.RMEM,
    )
    tiled_ld = sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        tiler_mn=(2 * W_BN, 16),
    )
    sX_layout = sm90_utils.make_smem_layout_b(
        LayoutEnum.ROW_MAJOR, (2 * W_BN, BM, BK), BFloat16, W_ST
    )
    x_stage_layout = cute.slice_(sX_layout, (None, None, 0))
    atom_xh, tma_xh = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mXh, x_stage_layout, (BM, BK)
    )
    atom_xm, tma_xm = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mXm, x_stage_layout, (BM, BK)
    )
    atom_xl, tma_xl = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mXl, x_stage_layout, (BM, BK)
    )
    sW_layout = sm90_utils.make_smem_layout_a(LayoutEnum.COL_MAJOR, (W_BN, BM, BK), Float32, W_ST)
    w_stage_layout = cute.slice_(sW_layout, (None, None, 0))
    atom_wg, tma_wg = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mWg, w_stage_layout, (W_BN, BK)
    )
    atom_wu, tma_wu = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mWu, w_stage_layout, (W_BN, BK)
    )
    if cutlass.const_expr(MIXN64):
        mma48 = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (1, 1, 1),
            tiler_mn=(2 * W_BN, 48),
            a_source=warpgroup.OperandSource.RMEM,
        )
        mma64 = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            warpgroup.OperandMajorMode.K,
            warpgroup.OperandMajorMode.K,
            Float32,
            (1, 1, 1),
            tiler_mn=(2 * W_BN, 64),
            a_source=warpgroup.OperandSource.RMEM,
        )
        sX96 = sm90_utils.make_smem_layout_b(
            LayoutEnum.ROW_MAJOR, (2 * W_BN, 96, BK), BFloat16, W_ST
        )
        sX128 = sm90_utils.make_smem_layout_b(
            LayoutEnum.ROW_MAJOR, (2 * W_BN, 128, BK), BFloat16, W_ST
        )
        x96 = cute.slice_(sX96, (None, None, 0))
        x128 = cute.slice_(sX128, (None, None, 0))
        atom_xh96, tma_xh96 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mXh, x96, (96, BK)
        )
        atom_xm96, tma_xm96 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mXm, x96, (96, BK)
        )
        atom_xl96, tma_xl96 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mXl, x96, (96, BK)
        )
        atom_xh128, tma_xh128 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mXh, x128, (128, BK)
        )
        atom_xm128, tma_xm128 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mXm, x128, (128, BK)
        )
        atom_xl128, tma_xl128 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mXl, x128, (128, BK)
        )
        _fwd_kernel_mixed_n64(
            tma_xh96,
            tma_xm96,
            tma_xl96,
            atom_xh96,
            atom_xm96,
            atom_xl96,
            tma_xh128,
            tma_xm128,
            tma_xl128,
            atom_xh128,
            atom_xm128,
            atom_xl128,
            atom_wg,
            atom_wu,
            tma_wg,
            tma_wu,
            wd,
            kown,
            dsr,
            ids,
            counts,
            pp,
            dau,
            M,
            s_scale,
            mma48,
            mma64,
            tiled_ld,
            sX96,
            sX128,
            sW_layout,
            D,
            I,
            OUT,
            OUT == 1,
            GROUP_TILES,
        ).launch(
            grid=[4 * ((M + 383) // 384), NTI, K],
            block=[W_NT, 1, 1],
            smem_merge_branch_allocs=True,
            stream=stream,
        )
    elif cutlass.const_expr(BK == 32):
        if cutlass.const_expr(OUT == 1 and USE_N64):
            mma_n64 = sm90_utils.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                warpgroup.OperandMajorMode.K,
                warpgroup.OperandMajorMode.K,
                Float32,
                (1, 1, 1),
                tiler_mn=(2 * W_BN, BM // 2),
                a_source=warpgroup.OperandSource.RMEM,
            )
            _fwd_kernel_grad_n64(
                tma_xh,
                tma_xm,
                tma_xl,
                atom_xh,
                atom_xm,
                atom_xl,
                atom_wg,
                atom_wu,
                tma_wg,
                tma_wu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                mma_n64,
                tiled_ld,
                sX_layout,
                sW_layout,
                D,
                I,
                OUT,
                True,
                GROUP_TILES,
                BM,
                RWR // BM,
                K,
            ).launch(
                grid=[
                    RWR // BM if RWR > 0 else (M + BM - 1) // BM,
                    NTI,
                    K * (((M + BM - 1) // BM + RWR // BM - 1) // (RWR // BM)) if RWR > 0 else K,
                ],
                block=[W_NT, 1, 1],
                stream=stream,
            )
        elif cutlass.const_expr(OUT != 1 and USE_N64_DIRECT):
            mma_n64 = sm90_utils.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                warpgroup.OperandMajorMode.K,
                warpgroup.OperandMajorMode.K,
                Float32,
                (1, 1, 1),
                tiler_mn=(2 * W_BN, BM // 2),
                a_source=warpgroup.OperandSource.RMEM,
            )
            _fwd_kernel_direct_n64(
                tma_xh,
                tma_xm,
                tma_xl,
                atom_xh,
                atom_xm,
                atom_xl,
                atom_wg,
                atom_wu,
                tma_wg,
                tma_wu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                mma_n64,
                tiled_ld,
                sX_layout,
                sW_layout,
                D,
                I,
                OUT,
                False,
                GROUP_TILES,
                BM,
                RWR // BM,
                K,
            ).launch(
                grid=[
                    RWR // BM if RWR > 0 else (M + BM - 1) // BM,
                    NTI,
                    K * (((M + BM - 1) // BM + RWR // BM - 1) // (RWR // BM)) if RWR > 0 else K,
                ],
                block=[W_NT, 1, 1],
                stream=stream,
            )
        else:
            _fwd_kernel(
                tma_xh,
                tma_xm,
                tma_xl,
                atom_xh,
                atom_xm,
                atom_xl,
                atom_wg,
                atom_wu,
                tma_wg,
                tma_wu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                tiled_mma,
                tiled_ld,
                sX_layout,
                sW_layout,
                D,
                I,
                OUT,
                OUT == 1,
                GROUP_TILES,
                BM,
            ).launch(grid=[(M + BM - 1) // BM, NTI, K], block=[W_NT, 1, 1], stream=stream)
    else:
        if cutlass.const_expr(BM == 48):
            mma64 = sm90_utils.make_trivial_tiled_mma(
                BFloat16,
                BFloat16,
                warpgroup.OperandMajorMode.K,
                warpgroup.OperandMajorMode.K,
                Float32,
                (1, 1, 1),
                tiler_mn=(2 * W_BN, 64),
                a_source=warpgroup.OperandSource.RMEM,
            )
            sX64 = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (2 * W_BN, 64, BK), BFloat16, W_ST
            )
            x_stage64 = cute.slice_(sX64, (None, None, 0))
            atom_xh64, tma_xh64 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mXh, x_stage64, (64, BK)
            )
            atom_xm64, tma_xm64 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mXm, x_stage64, (64, BK)
            )
            atom_xl64, tma_xl64 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mXl, x_stage64, (64, BK)
            )
            _fwd_kernel_mixed_bm(
                tma_xh,
                tma_xm,
                tma_xl,
                atom_xh,
                atom_xm,
                atom_xl,
                tma_xh64,
                tma_xm64,
                tma_xl64,
                atom_xh64,
                atom_xm64,
                atom_xl64,
                atom_wg,
                atom_wu,
                tma_wg,
                tma_wu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                tiled_mma,
                mma64,
                tiled_ld,
                sX_layout,
                sX64,
                sW_layout,
                D,
                I,
                OUT,
                OUT == 1,
                GROUP_TILES,
            ).launch(
                grid=[4 * ((M + 191) // 192), NTI, K],
                block=[W_NT, 1, 1],
                smem_merge_branch_allocs=True,
                stream=stream,
            )
        else:
            _fwd_kernel_direct(
                tma_xh,
                tma_xm,
                tma_xl,
                atom_xh,
                atom_xm,
                atom_xl,
                atom_wg,
                atom_wu,
                tma_wg,
                tma_wu,
                wd,
                kown,
                dsr,
                ids,
                counts,
                pp,
                dau,
                M,
                s_scale,
                tiled_mma,
                tiled_ld,
                sX_layout,
                sW_layout,
                D,
                I,
                OUT,
                OUT == 1,
                GROUP_TILES,
                BM,
            ).launch(grid=[(M + BM - 1) // BM, NTI, K], block=[W_NT, 1, 1], stream=stream)


@cute.jit
def _launch_rows(
    pp_f: cute.Tensor,
    bd: cute.Tensor,
    e_mean: cute.Tensor,
    e_std: cute.Tensor,
    refs_f: cute.Tensor,
    f_mean: cute.Tensor,
    f_std: cute.Tensor,
    zt: cute.Tensor,
    kown: cute.Tensor,
    dsr: cute.Tensor,
    e64_f: cute.Tensor,
    q_f: cute.Tensor,
    gcoef: cute.Tensor,
    forces: cute.Tensor,
    Mi: Int32,
    DS: Int32,
    s_scale: Float64,
    clampv: Float32,
    e_mode: Int32,
    f_mode: Int32,
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    NTI: cutlass.Constexpr,
    ZM: cutlass.Constexpr,
    stream,
):
    M = cute.assume(Mi, divby=16)
    pp = _mk(pp_f, (K, NTI, M, OUT), (NTI * M * OUT, M * OUT, OUT, 1))
    refs = _mk(refs_f, (K, DS, ZM), (DS * ZM, ZM, 1))
    e64 = _mk(e64_f, (K, M), (M, 1))
    qb = _mk(q_f, (K, M, 6), (M * 6, 6, 1))
    _rows_kernel(
        pp,
        bd,
        e_mean,
        e_std,
        refs,
        f_mean,
        f_std,
        zt,
        kown,
        dsr,
        e64,
        qb,
        gcoef,
        forces,
        M,
        s_scale,
        clampv,
        e_mode,
        f_mode,
        K,
        OUT,
        NTI,
        ZM,
    ).launch(
        grid=[(M * K + ROWS_NT // 32 - 1) // (ROWS_NT // 32), 1, 1],
        block=[ROWS_NT, 1, 1],
        stream=stream,
    )


@cute.jit
def _launch_samples(
    sid: cute.Tensor,
    dsid: cute.Tensor,
    e64_f: cute.Tensor,
    q_f: cute.Tensor,
    s_mean: cute.Tensor,
    s_std: cute.Tensor,
    energy: cute.Tensor,
    stress_f: cute.Tensor,
    pack_starts: cute.Tensor,
    Mi: Int32,
    S: Int32,
    N: Int32,
    DS: Int32,
    s_mode: Int32,
    s_pool: Int32,
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    PACK: cutlass.Constexpr,
    stream,
):
    M = cute.assume(Mi, divby=16)
    e64 = _mk(e64_f, (K, M), (M, 1))
    qb = _mk(q_f, (K, M, 6), (M * 6, 6, 1))
    stress = _mk(stress_f, (K, S, 6), (S * 6, 6, 1))
    _samples_kernel(
        sid,
        dsid,
        e64,
        qb,
        s_mean,
        s_std,
        energy,
        stress,
        pack_starts,
        M,
        N,
        DS,
        s_mode,
        s_pool,
        K,
        OUT,
        PACK,
    ).launch(grid=[S, K, 7 if OUT == 10 else 1], block=[SAMP_NT, 1, 1], stream=stream)


@cute.jit
def _launch_bwd(
    dau_f: cute.Tensor,
    ids_f: cute.Tensor,
    counts: cute.Tensor,
    wg: cute.Tensor,
    wu: cute.Tensor,
    kown: cute.Tensor,
    dnp_f: cute.Tensor,
    Mi: Int32,
    sm_count: Int32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    KS: cutlass.Constexpr,
    BBM: cutlass.Constexpr,
    stream,
):  # noqa: E741
    M = cute.assume(Mi, divby=16)
    mDAU = _mk(dau_f, (2, M, I), (I * M, I, 1))
    mWg = _mk(wg, (D, I, K), (I, 1, D * I))
    mWu = _mk(wu, (D, I, K), (I, 1, D * I))
    dnp = _mk(dnp_f, (2, M, D), (M * D, D, 1))
    ids = _mk(ids_f, (K, M), (M, 1))
    atom_w = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=128)
    tiled_w = cute.make_tiled_copy_tv(
        atom_w,
        cute.make_layout((WB_NT // (WB_BK // 4), WB_BK // 4), stride=(WB_BK // 4, 1)),
        cute.make_layout((1, 4)),
    )
    mma16 = sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        tiler_mn=(WB_BN, 16),
        a_source=warpgroup.OperandSource.RMEM,
    )
    mma32 = sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        tiler_mn=(WB_BN, 32),
        a_source=warpgroup.OperandSource.RMEM,
    )
    mma48 = sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        tiler_mn=(WB_BN, 48),
        a_source=warpgroup.OperandSource.RMEM,
    )
    mma96 = sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        tiler_mn=(WB_BN, 96),
        a_source=warpgroup.OperandSource.RMEM,
    )
    tiled_ld = sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        tiler_mn=(WB_BN, 16),
    )
    seed16 = sm90_utils.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (WB_BN, 16, WB_BK), BFloat16, 1)
    seed32 = sm90_utils.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (WB_BN, 32, WB_BK), BFloat16, 1)
    seed48 = sm90_utils.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (WB_BN, 48, WB_BK), BFloat16, 1)
    seed96 = sm90_utils.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (WB_BN, 96, WB_BK), BFloat16, 1)
    if cutlass.const_expr(BBM == 96):
        _bwd_kernel_wave48(
            mDAU,
            mWg,
            mWu,
            dnp,
            ids,
            counts,
            M,
            tiled_w,
            mma16,
            mma32,
            mma48,
            mma96,
            tiled_ld,
            seed16,
            seed32,
            seed48,
            seed96,
            I,
            K,
            1,
            48,
            D,
            sm_count,
        ).launch(
            grid=[2, D // WB_BN, (M + 47) // 48 + K - 1],
            block=[WB_NT, 1, 1],
            smem_merge_branch_allocs=True,
            stream=stream,
        )
        _bwd_kernel_wave96(
            mDAU,
            mWg,
            mWu,
            dnp,
            ids,
            counts,
            M,
            tiled_w,
            mma16,
            mma32,
            mma48,
            mma96,
            tiled_ld,
            seed16,
            seed32,
            seed48,
            seed96,
            I,
            K,
            1,
            96,
            D,
            sm_count,
        ).launch(
            grid=[2, D // WB_BN, (M + 95) // 96 + K - 1],
            block=[WB_NT, 1, 1],
            smem_merge_branch_allocs=True,
            stream=stream,
        )
    else:
        grid = [2 * KS, D // WB_BN, (M + BBM - 1) // BBM + K - 1]
        if cutlass.const_expr(KS == 1):
            _bwd_kernel(
                mDAU,
                mWg,
                mWu,
                dnp,
                ids,
                counts,
                M,
                tiled_w,
                mma16,
                mma32,
                mma48,
                mma96,
                tiled_ld,
                seed16,
                seed32,
                seed48,
                seed96,
                I,
                K,
                KS,
                BBM,
            ).launch(grid=grid, block=[WB_NT, 1, 1], smem_merge_branch_allocs=True, stream=stream)
        else:
            _bwd_kernel(
                mDAU,
                mWg,
                mWu,
                dnp,
                ids,
                counts,
                M,
                tiled_w,
                mma16,
                mma32,
                mma48,
                mma96,
                tiled_ld,
                seed16,
                seed32,
                seed48,
                seed96,
                I,
                K,
                KS,
                BBM,
            ).launch(
                grid=grid,
                block=[WB_NT, 1, 1],
                cluster=[KS, 1, 1],
                smem_merge_branch_allocs=True,
                stream=stream,
            )


@cute.jit
def _launch_samples_nbwd(
    x: cute.Tensor,
    gf: cute.Tensor,
    dnp_f: cute.Tensor,
    gcoef: cute.Tensor,
    rstd: cute.Tensor,
    kown: cute.Tensor,
    dedh: cute.Tensor,
    sid: cute.Tensor,
    dsid: cute.Tensor,
    e64_f: cute.Tensor,
    q_f: cute.Tensor,
    s_mean: cute.Tensor,
    s_std: cute.Tensor,
    energy: cute.Tensor,
    stress_f: cute.Tensor,
    pack_starts: cute.Tensor,
    Mi: Int32,
    S: Int32,
    N: Int32,
    DS: Int32,
    s_mode: Int32,
    s_pool: Int32,
    K: cutlass.Constexpr,
    D: cutlass.Constexpr,
    PACK: cutlass.Constexpr,
    stream,
):
    M = cute.assume(Mi, divby=16)
    dnp = _mk(dnp_f, (2, M, D), (M * D, D, 1))
    e64 = _mk(e64_f, (K, M), (M, 1))
    qb = _mk(q_f, (K, M, 6), (M * 6, 6, 1))
    stress = _mk(stress_f, (K, S, 6), (S * 6, 6, 1))
    _samples_nbwd_kernel(
        x,
        gf,
        dnp,
        gcoef,
        rstd,
        kown,
        dedh,
        sid,
        dsid,
        e64,
        qb,
        s_mean,
        s_std,
        energy,
        stress,
        pack_starts,
        M,
        N,
        DS,
        s_mode,
        s_pool,
        K,
        D,
        PACK,
    ).launch(grid=[M + S * K, 1, 1], block=[256 if D % 256 == 0 else 128, 1, 1], stream=stream)


_COMPILED = {}


def _sym():
    return cute.sym_int()


def _ft(dtype, shape, stride, align=16):
    return make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _flat(dtype, align=16):
    return make_fake_tensor(dtype, (cute.sym_int(),), stride=(1,), assumed_align=align)


def _fwd_cfg(M, D, nti, K, OUT, sm_count):
    """Keep existing sparse/one-wave paths and allow device-selected row tiling only in the bounded moderate-grid geometry class."""
    rows64 = ((M + 63) // 64) * 64
    g64 = (rows64 // 64) * nti * K
    if 2 * g64 < 3 * sm_count:
        return 32, 64
    if g64 <= 3 * sm_count:
        return 64, 32
    rows48 = ((M + 47) // 48) * 48
    if g64 <= 6 * sm_count and 8 * rows48 <= 9 * rows64:
        return 48, 64
    rows80 = (M + 79) // 80
    rows128 = (M + 127) // 128
    dense_bm = 80 if 16 * rows80 <= 27 * rows128 else 128
    return (
        (64, 64)
        if OUT == 10
        or (
            OUT == 4
            and (
                rows128 <= 2
                or (D // 64 <= 16 and (dense_bm != 80 or 5 * ((M + 63) // 64) <= 6 * rows80))
            )
        )
        else (dense_bm, 32)
    )


def _use_direct_n64(M, D, nti, K, OUT, sm_count, BM, BK):
    """Use N64 where BM128 fills the device without a weak second wave."""
    g64 = ((M + 63) // 64) * nti * K
    if g64 <= 3 * sm_count:
        return False
    if OUT != 4 and OUT != 10:
        return False
    g128 = ((M + 127) // 128) * nti * K
    return (
        g128 <= 3 * sm_count
        or (OUT == 10 and g128 <= 4 * sm_count)
        or g128 >= 5 * sm_count
        or (D <= 768 and g128 >= 4 * sm_count)
    )


def _use_mixed_n64(M, nti, K, OUT, sm_count):
    """Runtime-selected BM96/BM128 N-half cores for short grids."""
    if M <= 64 or M > (256 if OUT == 1 else 1024):
        return False
    ctas = ((M + 127) // 128) * nti * K
    slots = 3 * sm_count
    waves = (ctas + slots - 1) // slots
    return 10 * ctas >= 7 * waves * slots


def _bwd_bm(M, D, K, sm_count):
    """Use native96 after its grid spans two waves at two resident CTAs."""
    base96 = ((M + 95) // 96 + K - 1) * (D // WB_BN) * 2
    return 96 if base96 >= 4 * sm_count else 48


def _bwd_ks(M, D, I, K, sm_count, BBM):  # noqa: E741
    """Use the smallest split covering four resident CTAs per device SM."""
    base = ((M + BBM - 1) // BBM + K - 1) * (D // WB_BN) * 2
    for ks in (1, 2, 4):
        if base * ks >= 4 * sm_count:
            return ks
    return 8 if (I // WB_BK) % 8 == 0 else 4


def _compile(D, I, K, OUT, ZM, nti, BM, BK, USE_N64, USE_N64_DIRECT, MIXN64, KS, BBM, PACK, RWR):  # noqa: E741
    group_tiles, _ = _grouping(D, I, K, OUT)
    Ms, Ss, DSs = _sym(), _sym(), _sym()
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    opts = "--enable-tvm-ffi"
    c = {}
    x = _ft(Float32, (Ms, D), (D, 1))
    gf = _ft(Float32, (D,), (1,))
    sid = _ft(Int64, (Ms,), (1,), 8)
    zt = _ft(Int64, (Ms,), (1,), 8)
    dsid = _ft(Int64, (Ss,), (1,), 8)
    d2s = _ft(Int64, (DSs,), (1,), 8)
    rstd = _ft(Float32, (Ms,), (1,))
    gc = _ft(Float32, (Ms,), (1,))
    kown = _ft(Int32, (Ms,), (1,))
    dsr = _ft(Int32, (Ms,), (1,))
    i16, f1 = Int32(16), Float64(1.0)
    dedh = _ft(Float32, (Ms, D), (D, 1))
    c["prep"] = cute.compile(
        _launch_prep,
        x,
        gf,
        sid,
        dsid,
        d2s,
        _flat(BFloat16),
        rstd,
        kown,
        dsr,
        dedh,
        _flat(Int32),
        _flat(Int32),
        _flat(Int32),
        i16,
        i16,
        i16,
        i16,
        f1,
        D,
        K,
        OUT != 1,
        PACK,
        stream,
        options=opts,
    )
    wg = _ft(Float32, (K, D, I), (D * I, I, 1))
    wd = _ft(Float32, (K, I, OUT), (I * OUT, OUT, 1), 4)
    c["fwd"] = cute.compile(
        _launch_fwd,
        _flat(BFloat16),
        wg,
        wg,
        wd,
        kown,
        _flat(Int32),
        _flat(Int32),
        _flat(Int32),
        _flat(Float32),
        _flat(Float32),
        i16,
        f1,
        D,
        I,
        K,
        OUT,
        group_tiles,
        nti,
        BM,
        BK,
        USE_N64,
        USE_N64_DIRECT,
        MIXN64,
        RWR,
        stream,
        options=opts,
    )
    bd = _ft(Float32, (K, OUT), (OUT, 1), 4)
    tab = _ft(Float64, (K, DSs), (DSs, 1), 8)
    forces = _ft(Float32, (Ms, K, 3), (K * 3, 3, 1), 4)
    c["rows"] = cute.compile(
        _launch_rows,
        _flat(Float32),
        bd,
        tab,
        tab,
        _flat(Float64, 8),
        tab,
        tab,
        zt,
        kown,
        dsr,
        _flat(Float64, 8),
        _flat(Float32),
        gc,
        forces,
        i16,
        i16,
        f1,
        Float32(1.0),
        i16,
        i16,
        K,
        OUT,
        nti,
        ZM,
        stream,
        options=opts,
    )
    energy = _ft(Float64, (Ss, K), (K, 1), 8)
    if OUT != 1:
        c["samples"] = cute.compile(
            _launch_samples,
            sid,
            dsid,
            _flat(Float64, 8),
            _flat(Float32),
            tab,
            tab,
            energy,
            _flat(Float32, 4),
            _flat(Int32),
            i16,
            i16,
            i16,
            i16,
            i16,
            i16,
            K,
            OUT,
            PACK,
            stream,
            options=opts,
        )
    if OUT == 1:
        c["bwd"] = cute.compile(
            _launch_bwd,
            _flat(Float32),
            _flat(Int32),
            _flat(Int32),
            wg,
            wg,
            kown,
            _flat(Float32),
            i16,
            i16,
            D,
            I,
            K,
            KS,
            BBM,
            stream,
            options=opts,
        )
        c["samples_nbwd"] = cute.compile(
            _launch_samples_nbwd,
            x,
            gf,
            _flat(Float32),
            gc,
            rstd,
            kown,
            dedh,
            sid,
            dsid,
            _flat(Float64, 8),
            _flat(Float32),
            tab,
            tab,
            energy,
            _flat(Float32, 4),
            _flat(Int32),
            i16,
            i16,
            i16,
            i16,
            i16,
            i16,
            K,
            D,
            PACK,
            stream,
            options=opts,
        )
    return c


def run(
    x,
    g_final,
    w_gate,
    w_up,
    w_down,
    b_down,
    e_mean,
    e_std,
    e_refs,
    f_mean,
    f_std,
    s_mean,
    s_std,
    dataset_to_slot,
    Z,
    sid,
    dataset_id,
    workspace,
    eps,
    down_scale,
    atom_clamp,
    e_mode,
    f_mode,
    s_mode,
    s_pool,
    energy,
    forces,
    stress,
    dEdh,
):
    M, D = int(x.shape[0]), int(x.shape[1])
    K, I_ = int(w_gate.shape[0]), int(w_gate.shape[2])
    OUT = int(w_down.shape[2])
    S = int(dataset_id.shape[0])
    DS = int(e_refs.shape[1])
    ZM = int(e_refs.shape[2])
    nti, lay = _plan(M, D, I_, K, OUT)
    N = int(sid.shape[1])
    PACK = N < M and S <= lay["pack_capacity"]
    sm_count = int(torch.cuda.get_device_properties(x.device).multi_processor_count)
    BM, BK = _fwd_cfg(M, D, nti, K, OUT, sm_count)
    USE_N64 = OUT == 1 and BM == 80 and BK == 32
    USE_N64_DIRECT = _use_direct_n64(M, D, nti, K, OUT, sm_count, BM, BK)
    if USE_N64_DIRECT:
        BK = 32
    MIXN64 = not (USE_N64 or USE_N64_DIRECT) and _use_mixed_n64(M, nti, K, OUT, sm_count)
    if MIXN64:
        BM, BK, USE_N64, USE_N64_DIRECT = 128, 32, False, False
    BBM = _bwd_bm(M, D, K, sm_count) if OUT == 1 else 48
    KS = _bwd_ks(M, D, I_, K, sm_count, BBM) if OUT == 1 else 1
    if OUT == 1 and BBM == 48:
        active = ((M + 47) // 48) * (D // WB_BN) * 2
        while KS > 2 and 4 * active * KS > 15 * sm_count:
            KS //= 2
    RWR = 4096 if ((USE_N64 or USE_N64_DIRECT) and M >= 8192) else 0
    key = (D, I_, K, OUT, ZM, nti, BM, BK, USE_N64, USE_N64_DIRECT, MIXN64, KS, BBM, PACK, RWR)
    c = _COMPILED.get(key)
    if c is None:
        c = _COMPILED[key] = _compile(
            D, I_, K, OUT, ZM, nti, BM, BK, USE_N64, USE_N64_DIRECT, MIXN64, KS, BBM, PACK, RWR
        )
    ws = workspace

    def f32(name, n):
        o = lay[name]
        return ws[o : o + 4 * n].view(torch.float32)

    def f64(name, n):
        o = lay[name]
        return ws[o : o + 8 * n].view(torch.float64)

    def i32(name, n):
        o = lay[name]
        return ws[o : o + 4 * n].view(torch.int32)

    grad = OUT == 1
    xp = ws[lay["xp"] : lay["xp"] + 6 * D * M].view(torch.bfloat16)
    dnp = f32("xp", 2 * D * M) if grad else None
    pp = f32("pp", K * nti * M * OUT)
    e64 = f64("e64", K * M)
    qb = f32("q", K * M * 6) if OUT == 10 else pp.view(torch.float32)
    dau = f32("dau", 2 * I_ * M) if grad else pp.view(torch.float32)
    rstd, gc = f32("rstd", M), f32("gc", M)
    kown, dsr = i32("kown", M), i32("dsr", M)
    sidf = sid.reshape(M)
    zf = Z.reshape(M)
    Mi, Si, DSi, Ni = Int32(M), Int32(S), Int32(DS), Int32(N)
    pack_starts = i32("pack_start", S) if PACK else kown
    s_sc = Float64(float(down_scale))
    c["prep"](
        x,
        g_final,
        sidf,
        dataset_id,
        dataset_to_slot,
        xp,
        rstd,
        kown,
        dsr,
        dEdh,
        i32("ids", K * M) if grad else kown,
        i32("counts", K) if grad else kown,
        pack_starts,
        Mi,
        Si,
        DSi,
        Ni,
        Float64(float(eps)),
    )
    c["fwd"](
        xp,
        w_gate,
        w_up,
        w_down,
        kown,
        dsr,
        i32("ids", K * M) if grad else kown,
        i32("counts", K) if grad else kown,
        pp,
        dau,
        Mi,
        s_sc,
    )
    c["rows"](
        pp,
        b_down,
        e_mean,
        e_std,
        e_refs.reshape(-1),
        f_mean,
        f_std,
        zf,
        kown,
        dsr,
        e64,
        qb,
        gc,
        forces.view(M, K, 3),
        Mi,
        DSi,
        s_sc,
        Float32(float(atom_clamp)),
        Int32(int(e_mode)),
        Int32(int(f_mode)),
    )
    if grad:
        c["bwd"](
            dau, i32("ids", K * M), i32("counts", K), w_gate, w_up, kown, dnp, Mi, Int32(sm_count)
        )
        c["samples_nbwd"](
            x,
            g_final,
            dnp,
            gc,
            rstd,
            kown,
            dEdh,
            sidf,
            dataset_id,
            e64,
            qb,
            s_mean,
            s_std,
            energy,
            stress.reshape(-1),
            pack_starts,
            Mi,
            Si,
            Ni,
            DSi,
            Int32(int(s_mode)),
            Int32(int(s_pool)),
        )
    else:
        c["samples"](
            sidf,
            dataset_id,
            e64,
            qb,
            s_mean,
            s_std,
            energy,
            stress.reshape(-1),
            pack_starts,
            Mi,
            Si,
            Ni,
            DSi,
            Int32(int(s_mode)),
            Int32(int(s_pool)),
        )
