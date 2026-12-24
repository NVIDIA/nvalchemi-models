# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int16, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp
from list_fwd_general import (
    CD_,
    CM_DELTA_IDX,
    DH_,
    LN2,
    LOG2E,
    NB_,
    NCH_,
    _dense_bias2x2,
    _mn_view,
    _monos,
    _pow_nonneg_fast,
    _smem_atom_bf16_128,
    _warp_incl_scan,
    cut_cap2,
    cut_taper2,
    gate_soft,
)

ATTN_CUTOFF_SMOOTH = True

TT_M = 32
TT_W = 16
TT_THREADS = 32 * TT_W
TT_CP = 256
TT_NMAX = 256
TT_CMAX = 160
if not (16 * TT_NMAX // 2 + 2 * 16 * 8 <= 16 * TT_CMAX):
    raise AssertionError()
GKL = NB_ + 2


@cute.jit
def _tt_env(d: Float32, rc: Float32, alpha: Float32, beta: Float32) -> Float32:
    """The envelope (max(1 - (d / c)^alpha, 0))^beta for d < c (else 0), d / c through the hoisted rc = 1 / c."""
    x = d * rc
    env = Float32(0.0)
    if x < Float32(1.0):
        p = _pow_nonneg_fast(x, alpha)
        v = cute.math.max(Float32(1.0) - p, Float32(0.0))
        env = _pow_nonneg_fast(v, beta)
    return env


@cute.jit
def _tt_divmod(idx: Int32, C: Int32, rC: Float32):
    """(idx // C, idx % C) for 0 <= idx < 2^22 through the fp32 reciprocal plus one correction step each way."""
    q = (idx.to(Float32) * rC).to(Int32)
    r = idx - q * C
    if r >= C:
        q = q + 1
        r = r - C
    if r < Int32(0):
        q = q - 1
        r = r + C
    return q, r


@cute.jit
def _tt_load_rows(atom_cp, thr_cp, sX, mX, base: Int64, rstride: Int64, n: Int32, tidx: Int32):
    tXs = thr_cp.partition_D(sX)
    c8 = Int64((tidx % 16) * 8)
    rr = tidx // 16
    for m in cutlass.range_constexpr(cute.size(tXs.shape[1])):
        row = cute.math.min(rr + 16 * m, n - 1)
        off = base + Int64(row) * rstride + c8
        src = cute.make_tensor(
            mX.iterator + cute.assume(off, divby=8),
            cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
        )
        cute.copy(atom_cp, src, tXs[None, m, None])


@cute.jit
def _tt_attn(
    is_list: cutlass.Constexpr,
    tm: cutlass.Constexpr,
    tidx: Int32,
    r0: Int32,
    N: Int32,
    b: Int32,
    h: Int32,
    H: cutlass.Constexpr,
    nk: cutlass.Constexpr,
    nwn: cutlass.Constexpr,
    sQ,
    sK,
    sV,
    sP,
    sPl,
    sW,
    sT,
    sGR,
    sGC,
    sRow,
    sSt,
    tiled_mma,
    mO,
    mO32,
    mLSE,
    sHm,
    scale: Float32,
    em: Float32,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
    cm_ta: Float32,
    cm_tb: Float32,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    rk: cutlass.Constexpr,
    iend: Int32,
):
    """Warps 0-3 (2 row halves x 2 interleaved column halves): S = Q K^T over all nk staged columns, the smooth score epilogue (list: T cap(x) + log max(W, e^m) on pairs, -inf elsewhere; dense: t(d) cap(x) + bias), an exact softmax (row max / sum of the two column halves exchanged through smem, a fixed order), P to smem, O = P V, the o / o32 / lse stores."""
    thr_mma = tiled_mma.get_slice(tidx)
    tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
    sVt = cute.composition(sV, cute.make_ordered_layout((DH_, nk), order=(1, 0)))
    tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))
    tOrP = thr_mma.make_fragment_A(thr_mma.partition_A(sP))
    ldsm = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
    )
    ldsm_t = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
    )
    s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(tidx)
    s_thr_K = cute.make_tiled_copy_B(ldsm, tiled_mma).get_slice(tidx)
    s_thr_V = cute.make_tiled_copy_B(ldsm_t, tiled_mma).get_slice(tidx)
    tSsQ = s_thr_Q.partition_S(sQ)
    tSsK = s_thr_K.partition_S(sK)
    tOsVt = s_thr_V.partition_S(sVt)
    tOsP = s_thr_Q.partition_S(sP)
    tOsPl = s_thr_Q.partition_S(sPl)
    tSrQ_v = s_thr_Q.retile(tSrQ)
    tSrK_v = s_thr_K.retile(tSrK)
    tOrVt_v = s_thr_V.retile(tOrVt)
    tOrP_v = s_thr_Q.retile(tOrP)
    acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((tm, nk)), Float32)
    acc_S.fill(0.0)
    NKS = cute.size(tSsQ.shape[2])
    cute.copy(s_thr_Q, tSsQ[None, None, 0], tSrQ_v[None, None, 0])
    cute.copy(s_thr_K, tSsK[None, None, 0], tSrK_v[None, None, 0])
    for kk in cutlass.range_constexpr(NKS):
        if kk < NKS - 1:
            cute.copy(s_thr_Q, tSsQ[None, None, kk + 1], tSrQ_v[None, None, kk + 1])
            cute.copy(s_thr_K, tSsK[None, None, kk + 1], tSrK_v[None, None, kk + 1])
        cute.gemm(tiled_mma, acc_S, tSrQ[None, None, kk], tSrK[None, None, kk], acc_S)
    if const_expr(rk and is_list and 32 * (tm // 16) * nwn < TT_THREADS):
        cute.arch.barrier_arrive(barrier_id=3, number_of_threads=TT_THREADS, aligned=False)
    cute.arch.barrier(barrier_id=5, number_of_threads=32 * (tm // 16) * nwn)
    tScS = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((tm, nk))))
    acc_S_mn = _mn_view(acc_S)
    NR = cute.size(acc_S_mn, mode=[0])
    NCS = cute.size(acc_S_mn, mode=[1])
    NWN = nwn
    NMT = 32 * (tm // 16) * nwn
    wn = (tScS[0, 0][1] // 8) % NWN
    scale2 = scale * Float32(LOG2E)
    anchor = Float32(32.0)
    zero = Float32(0.0)
    for r in cutlass.range_constexpr(NR):
        row = tScS[r, 0][0]
        ps = Float32(0.0)
        if const_expr(not is_list):
            rg = cute.make_tensor(
                sGR.iterator + cute.assume(row * 4, divby=4), cute.make_layout(4)
            ).load()
        for c2 in cutlass.range_constexpr(NCS // 2):
            col = tScS[r, 2 * c2][1]
            pv = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            pv.fill(0.0)
            if const_expr(is_list):
                w2 = cute.make_tensor(
                    sW.iterator + cute.assume(row * nk + col, divby=2), cute.make_layout(2)
                ).load()
                live = (w2[0] > zero) | (w2[1] > zero)
                if cute.arch.vote_ballot_sync(live) != Int32(0):
                    t2 = cute.make_tensor(
                        sT.iterator + cute.assume(row * nk + col, divby=2), cute.make_layout(2)
                    ).load()
                    for u in cutlass.range_constexpr(2):
                        x2 = acc_S_mn[r, 2 * c2 + u] * scale2
                        z = t2[u] * cut_cap2(x2) + cute.math.log2(
                            cute.arch.fmax(w2[u], em), fastmath=True
                        )
                        pz = cute.math.exp2(z - anchor, fastmath=True)
                        pv[u] = pz if w2[u] > zero else zero
            else:
                ks = cute.make_tensor(
                    sGC.iterator + cute.assume(3 * nk + col, divby=2), cute.make_layout(2)
                ).load()
                live = (rg[3].bitcast(Int32) >= Int32(0)) & (
                    (ks[0].bitcast(Int32) == rg[3].bitcast(Int32))
                    | (ks[1].bitcast(Int32) == rg[3].bitcast(Int32))
                )
                if cute.arch.vote_ballot_sync(live) != Int32(0):
                    kx = cute.make_tensor(
                        sGC.iterator + cute.assume(col, divby=2), cute.make_layout(2)
                    ).load()
                    ky = cute.make_tensor(
                        sGC.iterator + cute.assume(nk + col, divby=2), cute.make_layout(2)
                    ).load()
                    kz = cute.make_tensor(
                        sGC.iterator + cute.assume(2 * nk + col, divby=2), cute.make_layout(2)
                    ).load()
                    bva, bvb, tva, tvb = _dense_bias2x2(
                        rg[0], rg[1], rg[2], rg[3], kx, ky, kz, ks, ha1, be1, m2, cm_ta, cm_tb
                    )
                    xa = acc_S_mn[r, 2 * c2] * scale2
                    xb = acc_S_mn[r, 2 * c2 + 1] * scale2
                    pv[0] = cute.math.exp2(tva * cut_cap2(xa) + bva - anchor, fastmath=True)
                    pv[1] = cute.math.exp2(tvb * cut_cap2(xb) + bvb - anchor, fastmath=True)
            ps = ps + pv[0]
            ps = ps + pv[1]
            ph = pv[0].to(cutlass.BFloat16)
            sP[row, col] = ph
            sPl[row, col] = (pv[0] - ph.to(Float32)).to(cutlass.BFloat16)
            ph = pv[1].to(cutlass.BFloat16)
            sP[row, col + 1] = ph
            sPl[row, col + 1] = (pv[1] - ph.to(Float32)).to(cutlass.BFloat16)
            if const_expr(is_list):
                cute.make_tensor(
                    sT.iterator + cute.assume(row * nk + col, divby=2), cute.make_layout(2)
                ).store(pv.load())
        ps = ps + cute.arch.shuffle_sync_bfly(ps, offset=1)
        ps = ps + cute.arch.shuffle_sync_bfly(ps, offset=2)
        if tidx % 4 == 0:
            sSt[row * NWN + wn] = ps
    cute.arch.barrier(barrier_id=1, number_of_threads=NMT)
    row_inv = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
    row_lse = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
    for r in cutlass.range_constexpr(NR):
        row = tScS[r, 0][0]
        ps = sSt[row * NWN]
        for q in cutlass.range_constexpr(1, NWN):
            ps = ps + sSt[row * NWN + q]
        inv = Float32(0.0)
        lse = Float32(0.0)
        if ps > Float32(0.0):
            inv = cute.arch.rcp_approx(ps)
            lse = (anchor + cute.math.log2(ps)) * Float32(LN2)
        row_inv[r] = inv
        row_lse[r] = lse
        if const_expr(is_list):
            if (tidx % 4 == 0) & (wn == 0):
                sRow[row] = inv
    if const_expr(H >= 16 and NMT < TT_THREADS):
        cute.arch.barrier_arrive(barrier_id=2, number_of_threads=TT_THREADS, aligned=False)
    acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((tm, DH_)), Float32)
    acc_O.fill(0.0)
    NKP = cute.size(tOsP.shape[2])
    cute.copy(s_thr_Q, tOsP[None, None, 0], tOrP_v[None, None, 0])
    cute.copy(s_thr_V, tOsVt[None, None, 0], tOrVt_v[None, None, 0])
    for kk in cutlass.range_constexpr(NKP):
        if kk < NKP - 1:
            cute.copy(s_thr_Q, tOsP[None, None, kk + 1], tOrP_v[None, None, kk + 1])
            cute.copy(s_thr_V, tOsVt[None, None, kk + 1], tOrVt_v[None, None, kk + 1])
        cute.gemm(tiled_mma, acc_O, tOrP[None, None, kk], tOrVt[None, None, kk], acc_O)
        cute.copy(s_thr_Q, tOsPl[None, None, kk], tOrP_v[None, None, kk])
        cute.gemm(tiled_mma, acc_O, tOrP[None, None, kk], tOrVt[None, None, kk], acc_O)
    acc_O_mn = _mn_view(acc_O)
    tOcO = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((tm, DH_))))
    NCO = cute.size(acc_O_mn, mode=[1])
    bN64 = Int64(b) * Int64(N)
    for r in cutlass.range_constexpr(NR):
        i = r0 + tOcO[r, 0][0]
        if i < iend:
            hm = sHm[tOcO[r, 0][0]]
            sc = row_inv[r] * hm
            o32b = ((bN64 + i) * H + h) * DH_
            obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH
            for c2 in cutlass.range_constexpr(NCO // 2):
                col = tOcO[r, 2 * c2][1]
                ov = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                ov[0] = acc_O_mn[r, 2 * c2] * sc
                ov[1] = acc_O_mn[r, 2 * c2 + 1] * sc
                ob = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                ob.store(ov.load().to(cutlass.BFloat16))
                cute.make_tensor(
                    mO32.iterator + cute.assume(o32b + col, divby=2), cute.make_layout(2)
                ).store(ov.load())
                cute.make_tensor(
                    mO.iterator + cute.assume(obb + col, divby=2), cute.make_layout(2)
                ).store(ob.load())
            if (tidx % 4 == 0) & (wn == 0):
                mLSE[(Int64(b) * H + h) * Int64(N) + i] = row_lse[r] * hm


@cute.jit
def _tt_zero_rows(
    tidx: Int32,
    r0: Int32,
    nrow: Int32,
    N: Int32,
    b: Int32,
    h: Int32,
    H: cutlass.Constexpr,
    mO,
    mO32,
    mLSE,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
):
    """Exact zeros for rows [r0, r0 + nrow) of head h (o, o32, lse): a row range without dense column tiles."""
    bN64 = Int64(b) * Int64(N)
    for e in cutlass.range((TT_M * (DH_ // 4) + TT_THREADS - 1) // TT_THREADS, unroll=1):
        ee = e * TT_THREADS + tidx
        rl = ee // (DH_ // 4)
        c4 = (ee - rl * (DH_ // 4)) * 4
        if rl < nrow:
            i = r0 + rl
            zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zf.fill(0.0)
            zb = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
            zb.store(zf.load().to(cutlass.BFloat16))
            o32b = ((bN64 + i) * H + h) * DH_ + c4
            obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + c4
            cute.make_tensor(mO32.iterator + cute.assume(o32b, divby=4), cute.make_layout(4)).store(
                zf.load()
            )
            cute.make_tensor(mO.iterator + cute.assume(obb, divby=4), cute.make_layout(4)).store(
                zb.load()
            )
    if tidx < nrow:
        mLSE[(Int64(b) * H + h) * Int64(N) + r0 + tidx] = Float32(0.0)


@cute.kernel
def _tiny_kernel(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mParams: cute.Tensor,
    mHm: cute.Tensor,
    mRP: cute.Tensor,
    mO: cute.Tensor,
    mO32: cute.Tensor,
    mD: cute.Tensor,
    mLSE: cute.Tensor,
    scale: Float32,
    far: Float32,
    sw: Float32,
    sinv: Float32,
    cubic: Float32,
    N: Int32,
    C: Int32,
    P: Int32,
    q_sP: Int64,
    q_sH: Int64,
    q_sN: Int64,
    k_sP: Int64,
    k_sH: Int64,
    k_sN: Int64,
    v_sP: Int64,
    v_sH: Int64,
    v_sN: Int64,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    sP_layout: cute.ComposedLayout,
    tiled_mma: cute.TiledMma,
    tcopy: cute.TiledCopy,
    atom_cp: cute.CopyAtom,
    Smem: cutlass.Constexpr,
    H: cutlass.Constexpr,
    HL: cutlass.Constexpr,
    nk: cutlass.Constexpr,
    tm: cutlass.Constexpr,
    ccap: cutlass.Constexpr,
    nwn: cutlass.Constexpr,
    part: cutlass.Constexpr,
    rk: cutlass.Constexpr,
    rt: cutlass.Constexpr,
    recyc: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    lin, _, _ = cute.arch.block_idx()
    if const_expr(part == 1):
        cute.arch.griddepcontrol_launch_dependents()
    wid = tidx // 32
    lane = tidx % 32
    HD = H - HL
    NQT = (N + rt - 1) // rt
    nl = P * NQT * HL
    if const_expr(part == 2):
        lin = lin + nl
    if const_expr(part == 1):
        is_list = True
    elif const_expr(part == 2):
        is_list = False
    else:
        is_list = lin < nl
    h = Int32(0)
    t = Int32(0)
    if is_list:
        t = lin // HL
        h = lin - t * HL
    else:
        dl = lin - nl
        t = dl // HD
        h = HL + (dl - t * HD)
    b, qt = _tt_divmod(t, NQT, cute.arch.rcp_approx(NQT.to(Float32)))
    r0 = qt * rt
    nrow = cute.math.min(N - r0, Int32(rt))
    if const_expr(recyc):
        rpt0 = b * ((N + 127) // 128 + 1) + r0 // 128
        if mRP[rpt0 + 1] == mRP[rpt0]:
            zh = h
            if is_list:
                zh = h + HL
            else:
                h = h - HL
                r0 = r0 + tm // 2
            nrow = cute.math.max(cute.math.min(N - r0, Int32(tm // 2)), Int32(0))
            r0 = cute.math.min(r0, N - 1)
            _tt_zero_rows(tidx, r0, nrow, N, b, zh, H, mO, mO32, mLSE, o_sP, o_sN, o_sH)
            is_list = nrow >= Int32(0)
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Smem)
    sQ = st.sQ.get_tensor(sQ_layout)
    sPl = st.sQ.get_tensor(sP_layout, dtype=cutlass.BFloat16)
    sK = st.sK.get_tensor(sK_layout)
    sV = st.sV.get_tensor(sK_layout)
    sU = st.sU.get_tensor(cute.make_layout(2 * tm * nk))
    sW = cute.make_tensor(sU.iterator, cute.make_layout((tm, nk), stride=(nk, 1)))
    sT = cute.make_tensor(sU.iterator + tm * nk, cute.make_layout((tm, nk), stride=(nk, 1)))
    sGq = st.sU.get_tensor(cute.make_layout((tm, NB_), stride=(NB_, 1)))
    sGk_bf = st.sU.get_tensor(cute.make_layout(2 * tm * NB_ + nk * GKL), dtype=cutlass.BFloat16)
    sGk = cute.make_tensor(
        sGk_bf.iterator + 2 * tm * NB_, cute.make_layout((nk, GKL), stride=(GKL, 1))
    )
    sDt = st.sDt.get_tensor(cute.make_layout(tm * ccap))
    sWi = st.sWi.get_tensor(cute.make_layout(tm * ccap))
    sJ = st.sJ.get_tensor(cute.make_layout(tm * ccap))
    if const_expr(rk):
        sRv = st.sK.get_tensor(cute.make_layout(3 * tm * ccap), dtype=Float32)
    else:
        sRv = st.sRv.get_tensor(cute.make_layout(3 * tm * ccap))
    sGR = st.sGR.get_tensor(cute.make_layout(tm * 4))
    sGC = st.sGC.get_tensor(cute.make_layout(4 * nk))
    sRow = st.sRow.get_tensor(cute.make_layout(tm))
    sLive = st.sLive.get_tensor(cute.make_layout(tm))
    sHm = st.sHm.get_tensor(cute.make_layout(tm))
    sP = st.sDt.get_tensor(sP_layout, dtype=cutlass.BFloat16)
    sSt = cute.make_tensor(sDt.iterator + tm * nk // 2, cute.make_layout(2 * tm * nwn))
    thr_cp = tcopy.get_slice(tidx % TT_CP)
    bN64 = Int64(b) * Int64(N)
    hmv = Float32(0.0)
    if tidx < tm:
        if r0 + tidx < N:
            hmv = mHm[(bN64 + r0 + tidx) * H + h]
    rpn = Int32(0)
    if not is_list:
        rpt = b * ((N + 127) // 128 + 1) + r0 // 128
        rpn = mRP[rpt + 1] - mRP[rpt]
    c0 = mParams[0]
    a0 = mParams[1]
    be0 = mParams[2]
    mm = mParams[3]
    dl_ = mParams[CM_DELTA_IDX]
    dc1 = mParams[4]
    pa1 = mParams[5]
    be1 = mParams[6]
    pm1 = mParams[7]
    gbase = (bN64 + Int64(r0)) * Int64(ccap)
    nslot = nrow * ccap
    if is_list:
        NSU = tm * ccap // TT_THREADS
        dv = cute.make_rmem_tensor(cute.make_layout(NSU), Float32)
        for u in cutlass.range_constexpr(NSU):
            idx = u * TT_THREADS + tidx
            dv[u] = far
            if idx < nslot:
                dv[u] = mDist[gbase + idx]
        gqs = []
        for it in cutlass.range_constexpr((tm * 8 + TT_THREADS - 1) // TT_THREADS):
            e = it * TT_THREADS + tidx
            gv = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            gv.fill(0.0)
            if e < tm * 8:
                rl = e // 8
                q8 = e - rl * 8
                if rl < nrow:
                    off = (
                        Int64(b) * gq_sP + Int64(r0 + rl) * gq_sN + Int64(h) * gq_sH + Int64(q8 * 8)
                    )
                    gv.store(
                        cute.make_tensor(
                            mGq.iterator + cute.assume(off, divby=8), cute.make_layout(8)
                        ).load()
                    )
            gqs.append(gv)
        gks = []
        for it in cutlass.range_constexpr((nk * 8 + TT_THREADS - 1) // TT_THREADS):
            e = it * TT_THREADS + tidx
            gv = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            gv.fill(0.0)
            if e < nk * 8:
                jl = e // 8
                q8 = e - jl * 8
                if jl < N:
                    off = Int64(b) * gk_sP + Int64(jl) * gk_sN + Int64(h) * gk_sH + Int64(q8 * 8)
                    gv.store(
                        cute.make_tensor(
                            mGk.iterator + cute.assume(off, divby=8), cute.make_layout(8)
                        ).load()
                    )
            gks.append(gv)
        if tidx < TT_CP:
            _tt_load_rows(
                atom_cp,
                thr_cp,
                sQ,
                mQ,
                Int64(b) * q_sP + Int64(h) * q_sH + Int64(r0) * q_sN,
                q_sN,
                cute.math.max(nrow, Int32(1)),
                tidx,
            )
            _tt_load_rows(atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx)
        else:
            _tt_load_rows(
                atom_cp, thr_cp, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx - TT_CP
            )
        cute.arch.cp_async_commit_group()
        jv = cute.make_rmem_tensor(cute.make_layout(NSU), Int32)
        rv = cute.make_rmem_tensor(
            cute.make_layout((3, NSU if const_expr(not rk) else 1), stride=(1, 3)), Float32
        )
        for u in cutlass.range_constexpr(NSU):
            idx = u * TT_THREADS + tidx
            jv[u] = Int32(-1)
            if dv[u] < far:
                jv[u] = mCol[gbase + idx]
                if const_expr(not rk):
                    for e in cutlass.range_constexpr(3):
                        rv[e, u] = mDisp[(gbase + idx) * 3 + e]
        for it in cutlass.range_constexpr((tm * 8 + TT_THREADS - 1) // TT_THREADS):
            e = it * TT_THREADS + tidx
            if e < tm * 8:
                rl = e // 8
                q8 = e - rl * 8
                for u in cutlass.range_constexpr(8):
                    sGq[rl, q8 * 8 + u] = gqs[it][u].to(Float32)
        for it in cutlass.range_constexpr((nk * 8 + TT_THREADS - 1) // TT_THREADS):
            e = it * TT_THREADS + tidx
            if e < nk * 8:
                jl = e // 8
                q8 = e - jl * 8
                for u in cutlass.range_constexpr(8):
                    sGk[jl, q8 * 8 + u] = gks[it][u]
        for u in cutlass.range_constexpr(NSU):
            idx = u * TT_THREADS + tidx
            if idx < nslot:
                sDt[idx] = dv[u]
                sJ[idx] = cute.math.max(cute.math.min(jv[u], N - 1), Int32(-1)).to(Int16)
                if const_expr(not rk):
                    for e in cutlass.range_constexpr(3):
                        sRv[idx * 3 + e] = rv[e, u]
    else:
        if tidx < TT_CP:
            _tt_load_rows(
                atom_cp,
                thr_cp,
                sQ,
                mQ,
                Int64(b) * q_sP + Int64(h) * q_sH + Int64(r0) * q_sN,
                q_sN,
                cute.math.max(nrow, Int32(1)),
                tidx,
            )
            _tt_load_rows(atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx)
        else:
            _tt_load_rows(
                atom_cp, thr_cp, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx - TT_CP
            )
        cute.arch.cp_async_commit_group()
        if tidx < tm:
            i = r0 + tidx
            ic = cute.math.min(i, N - 1)
            sv = Int32(-2).bitcast(Float32)
            if i < N:
                si = mSid[bN64 + ic]
                if (mAmask[bN64 + ic] != 0) & (si >= 0):
                    sv = si.bitcast(Float32)
            pr = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            for e in cutlass.range_constexpr(3):
                pr[e] = mPos[(bN64 + ic) * 3 + e]
            ic1d = Float32(1.0) / dc1
            for e in cutlass.range_constexpr(3):
                sGR[tidx * 4 + e] = pr[e] * ic1d
            sGR[tidx * 4 + 3] = sv
        j = tidx - tm
        if (j >= 0) & (j < nk):
            jc = cute.math.min(j, N - 1)
            sv = Int32(-1).bitcast(Float32)
            if j < N:
                sj = mSid[bN64 + jc]
                if (mAmask[bN64 + jc] != 0) & (sj >= 0):
                    sv = sj.bitcast(Float32)
            pc = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            for e in cutlass.range_constexpr(3):
                pc[e] = mPos[(bN64 + jc) * 3 + e]
            ic1d = Float32(1.0) / dc1
            for e in cutlass.range_constexpr(3):
                sGC[e * nk + j] = pc[e] * ic1d
            sGC[3 * nk + j] = sv
    if const_expr(nk > 128):
        rdl = cute.arch.rcp_approx(dl_)
        tb0 = Float32(1.0) - c0 * rdl
        rc0 = Float32(1.0) / c0
        em = cute.math.exp2(mm * Float32(LOG2E), fastmath=True)
        ha1 = pa1 * Float32(0.5)
        m2 = pm1 * Float32(LOG2E)
        cm_ta = dc1 * cute.arch.rcp_approx(dl_)
        cm_tb = Float32(1.0) - cm_ta
        if tidx < tm:
            sHm[tidx] = hmv
    cute.arch.barrier()
    if is_list:
        for rr in cutlass.range(tm // TT_W, unroll=1):
            rl = wid + TT_W * rr
            nlv = Int32(0)
            if rl < nrow:
                for cb in cutlass.range_constexpr(ccap // 32):
                    c = cb * 32 + lane
                    lv = Int32(0)
                    if sJ[rl * ccap + c].to(Int32) >= Int32(0):
                        lv = Int32(1)
                    nlv = nlv + cute.arch.popc(cute.arch.vote_ballot_sync(lv != 0))
            if lane == 0:
                sLive[rl] = nlv
    cute.arch.barrier()
    if is_list:
        if const_expr(H >= 16):
            nlr = Int32(0)
            if lane < tm:
                nlr = sLive[lane]
            nchr = (nlr + 63) // 64
            incl = _warp_incl_scan(nchr, lane)
            excl = incl - nchr
            tot = cute.arch.shuffle_sync(incl, 31)
            for qq in cutlass.range((tot - wid + TT_W - 1) // TT_W, unroll=1):
                rl, idx0, v0, v1 = _tt_chunk2(wid + qq * TT_W, tot, excl, incl, nlr, lane, ccap, tm)
                idx1 = idx0 + 32
                j0 = Int32(-1)
                j1 = Int32(-1)
                d0 = Float32(1.0)
                d1 = Float32(1.0)
                if v0:
                    j0 = sJ[idx0].to(Int32)
                    d0 = sDt[idx0]
                if v1:
                    j1 = sJ[idx1].to(Int32)
                    d1 = sDt[idx1]
                rx0 = Float32(0.0)
                ry0 = Float32(0.0)
                rz0 = Float32(0.0)
                rx1 = Float32(0.0)
                ry1 = Float32(0.0)
                rz1 = Float32(0.0)
                if j0 >= Int32(0):
                    if const_expr(rk):
                        rx0 = mDisp[(gbase + idx0) * 3]
                        ry0 = mDisp[(gbase + idx0) * 3 + 1]
                        rz0 = mDisp[(gbase + idx0) * 3 + 2]
                    else:
                        rx0 = sRv[idx0 * 3]
                        ry0 = sRv[idx0 * 3 + 1]
                        rz0 = sRv[idx0 * 3 + 2]
                if j1 >= Int32(0):
                    if const_expr(rk):
                        rx1 = mDisp[(gbase + idx1) * 3]
                        ry1 = mDisp[(gbase + idx1) * 3 + 1]
                        rz1 = mDisp[(gbase + idx1) * 3 + 2]
                    else:
                        rx1 = sRv[idx1 * 3]
                        ry1 = sRv[idx1 * 3 + 1]
                        rz1 = sRv[idx1 * 3 + 2]
                env0 = _tt_env(d0, rc0, a0, be0)
                env1 = _tt_env(d1, rc0, a0, be0)
                ok0 = (j0 >= Int32(0)) & (env0 > Float32(0.0))
                ok1 = (j1 >= Int32(0)) & (env1 > Float32(0.0))
                if ok0 | ok1:
                    tt0 = cut_taper2(d0, rdl, tb0)
                    tt1 = cut_taper2(d1, rdl, tb0)
                    sh0 = _tt_sh(
                        rx0, ry0, rz0, cute.arch.rcp_approx(cute.arch.fmax(d0, Float32(1e-6)))
                    )
                    sh1 = _tt_sh(
                        rx1, ry1, rz1, cute.arch.rcp_approx(cute.arch.fmax(d1, Float32(1e-6)))
                    )
                    jc0 = cute.math.max(j0, Int32(0))
                    jc1 = cute.math.max(j1, Int32(0))
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    for ms in cutlass.range_constexpr(4):
                        cen = sw * Float32(0.5 + ms)
                        za = (d0 - cen) * sinv
                        zb = (d1 - cen) * sinv
                        shl0 = cute.math.exp2(Float32(-0.5 * LOG2E) * za * za, fastmath=True)
                        shl1 = cute.math.exp2(Float32(-0.5 * LOG2E) * zb * zb, fastmath=True)
                        pa0 = Float32(0.0)
                        pb0 = Float32(0.0)
                        pa1 = Float32(0.0)
                        pb1 = Float32(0.0)
                        for a2 in cutlass.range_constexpr(8):
                            qv2 = cute.make_tensor(
                                sGq.iterator + cute.assume(rl * NB_ + 16 * ms + 2 * a2, divby=2),
                                cute.make_layout(2),
                            ).load()
                            kv0 = (
                                cute.make_tensor(
                                    sGk.iterator
                                    + cute.assume(jc0 * GKL + 16 * ms + 2 * a2, divby=2),
                                    cute.make_layout(2),
                                )
                                .load()
                                .to(Float32)
                            )
                            kv1 = (
                                cute.make_tensor(
                                    sGk.iterator
                                    + cute.assume(jc1 * GKL + 16 * ms + 2 * a2, divby=2),
                                    cute.make_layout(2),
                                )
                                .load()
                                .to(Float32)
                            )
                            t0, t1 = cute.arch.mul_packed_f32x2((qv2[0], qv2[1]), (kv0[0], kv0[1]))
                            u0, u1 = cute.arch.mul_packed_f32x2((qv2[0], qv2[1]), (kv1[0], kv1[1]))
                            pa0, pb0 = cute.arch.fma_packed_f32x2(
                                (t0, t1), (sh0[2 * a2], sh0[2 * a2 + 1]), (pa0, pb0)
                            )
                            pa1, pb1 = cute.arch.fma_packed_f32x2(
                                (u0, u1), (sh1[2 * a2], sh1[2 * a2 + 1]), (pa1, pb1)
                            )
                        acc0 = acc0 + shl0 * (pa0 + pb0)
                        acc1 = acc1 + shl1 * (pa1 + pb1)
                    sg0 = gate_soft(acc0)
                    sg1 = gate_soft(acc1)
                    w0 = cute.math.exp2(
                        (mm * (Float32(1.0) - env0) + tt0 * sg0) * Float32(LOG2E), fastmath=True
                    )
                    w1 = cute.math.exp2(
                        (mm * (Float32(1.0) - env1) + tt1 * sg1) * Float32(LOG2E), fastmath=True
                    )
                    if v0:
                        sWi[idx0] = w0 if ok0 else Float32(-1.0)
                        sDt[idx0] = tt0 if ok0 else Float32(0.0)
                    if v1:
                        sWi[idx1] = w1 if ok1 else Float32(-1.0)
                        sDt[idx1] = tt1 if ok1 else Float32(0.0)
                else:
                    if v0:
                        sWi[idx0] = Float32(-1.0)
                        sDt[idx0] = Float32(0.0)
                    if v1:
                        sWi[idx1] = Float32(-1.0)
                        sDt[idx1] = Float32(0.0)
        else:
            nlr = Int32(0)
            if lane < tm:
                nlr = sLive[lane]
            nchr = (nlr + 31) // 32
            incl = _warp_incl_scan(nchr, lane)
            excl = incl - nchr
            tot = cute.arch.shuffle_sync(incl, 31)
            rc, idc, vc = _tt_chunk(wid, tot, excl, incl, nlr, lane, ccap)
            px = Float32(0.0)
            py = Float32(0.0)
            pz = Float32(0.0)
            if const_expr(rk):
                if vc:
                    px = mDisp[(gbase + idc) * 3]
                    py = mDisp[(gbase + idc) * 3 + 1]
                    pz = mDisp[(gbase + idc) * 3 + 2]
            for qq in cutlass.range((tot - wid + TT_W - 1) // TT_W, unroll=1):
                rl = rc
                idx = idc
                valid = vc
                rx = px
                ry = py
                rz = pz
                rc, idc, vc = _tt_chunk(wid + (qq + 1) * TT_W, tot, excl, incl, nlr, lane, ccap)
                if const_expr(rk):
                    if vc:
                        px = mDisp[(gbase + idc) * 3]
                        py = mDisp[(gbase + idc) * 3 + 1]
                        pz = mDisp[(gbase + idc) * 3 + 2]
                if valid:
                    wv = Float32(-1.0)
                    tt = Float32(0.0)
                    jj = sJ[idx].to(Int32)
                    if jj >= Int32(0):
                        d = sDt[idx]
                        env = _tt_env(d, rc0, a0, be0)
                        if env > Float32(0.0):
                            tt = cut_taper2(d, rdl, tb0)
                            rdd = cute.arch.rcp_approx(cute.arch.fmax(d, Float32(1e-6)))
                            if const_expr(not rk):
                                rx = sRv[idx * 3]
                                ry = sRv[idx * 3 + 1]
                                rz = sRv[idx * 3 + 2]
                            ux = -rx * rdd
                            uy = -ry * rdd
                            uz = -rz * rdd
                            x2, y2, z2 = ux * ux, uy * uy, uz * uz
                            sh = (
                                Float32(1.0),
                                ux,
                                uy,
                                uz,
                                ux * uy,
                                uy * uz,
                                Float32(2.0) * z2 - x2 - y2,
                                ux * uz,
                                x2 - y2,
                                uy * (Float32(3.0) * x2 - y2),
                                ux * uy * uz,
                                uy * (Float32(4.0) * z2 - x2 - y2),
                                uz * (Float32(2.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2),
                                ux * (Float32(4.0) * z2 - x2 - y2),
                                uz * (x2 - y2),
                                ux * (x2 - Float32(3.0) * y2),
                            )
                            acc = Float32(0.0)
                            for ms in cutlass.range_constexpr(4):
                                cen = sw * Float32(0.5 + ms)
                                zr = (d - cen) * sinv
                                shl = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, fastmath=True)
                                pa = Float32(0.0)
                                pb = Float32(0.0)
                                for a2 in cutlass.range_constexpr(8):
                                    qv2 = cute.make_tensor(
                                        sGq.iterator
                                        + cute.assume(rl * NB_ + 16 * ms + 2 * a2, divby=2),
                                        cute.make_layout(2),
                                    ).load()
                                    kv2 = (
                                        cute.make_tensor(
                                            sGk.iterator
                                            + cute.assume(jj * GKL + 16 * ms + 2 * a2, divby=2),
                                            cute.make_layout(2),
                                        )
                                        .load()
                                        .to(Float32)
                                    )
                                    t0, t1 = cute.arch.mul_packed_f32x2(
                                        (qv2[0], qv2[1]), (kv2[0], kv2[1])
                                    )
                                    pa, pb = cute.arch.fma_packed_f32x2(
                                        (t0, t1), (sh[2 * a2], sh[2 * a2 + 1]), (pa, pb)
                                    )
                                acc = acc + shl * (pa + pb)
                            sg = gate_soft(acc)
                            wv = cute.math.exp2(
                                (mm * (Float32(1.0) - env) + tt * sg) * Float32(LOG2E),
                                fastmath=True,
                            )
                    sWi[idx] = wv
                    sDt[idx] = tt
    cute.arch.barrier()
    if is_list:
        zv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        zv4.fill(0.0)
        for e in cutlass.range((2 * tm * nk // 4 + TT_THREADS - 1) // TT_THREADS, unroll=1):
            ee = e * TT_THREADS + tidx
            if ee < 2 * tm * nk // 4:
                cute.make_tensor(
                    sU.iterator + cute.assume(ee * 4, divby=4), cute.make_layout(4)
                ).store(zv4.load())
    cute.arch.barrier()
    if is_list:
        for rr in cutlass.range(tm // TT_W, unroll=1):
            rl = wid + TT_W * rr
            if rl < nrow:
                nlv = sLive[rl]
                for cb in cutlass.range((nlv + 31) // 32, unroll=1):
                    c = cb * 32 + lane
                    key = Int32(-1) - lane
                    w = Float32(0.0)
                    tv = Float32(0.0)
                    if c < nlv:
                        key = sJ[rl * ccap + c].to(Int32)
                        wi = sWi[rl * ccap + c]
                        if wi >= Float32(0.0):
                            w = wi
                            tv = sDt[rl * ccap + c]
                    kp = cute.arch.shuffle_sync_up(key, offset=1)
                    head = Int32(1)
                    if (lane > 0) & (kp == key):
                        head = Int32(0)
                    mono = cute.arch.vote_all_sync((lane == 0) | (c >= nlv) | (key >= kp))
                    f = head
                    for o in cutlass.range_constexpr(5):
                        wn = cute.arch.shuffle_sync_up(w, offset=1 << o)
                        tn = cute.arch.shuffle_sync_up(tv, offset=1 << o)
                        fn = cute.arch.shuffle_sync_up(f, offset=1 << o)
                        if (lane >= (1 << o)) & (f == Int32(0)):
                            w = w + wn
                            tv = cute.arch.fmax(tv, tn)
                            f = f | fn
                    kn = cute.arch.shuffle_sync_down(key, offset=1)
                    tail = (lane == 31) | (kn != key)
                    flush = tail & (c < nlv) & (key >= Int32(0))
                    if mono:
                        if flush:
                            sW[rl, key] = sW[rl, key] + w
                            sT[rl, key] = cute.arch.fmax(sT[rl, key], tv)
                    else:
                        for l2 in cutlass.range(32, unroll=1):
                            if flush & (lane == l2):
                                sW[rl, key] = sW[rl, key] + w
                                sT[rl, key] = cute.arch.fmax(sT[rl, key], tv)
                            cute.arch.sync_warp()
                    cute.arch.sync_warp()
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()
    if tidx < 32 * (tm // 16) * nwn:
        if is_list:
            _tt_attn(
                True,
                tm,
                tidx,
                r0,
                N,
                b,
                h,
                H,
                nk,
                nwn,
                sQ,
                sK,
                sV,
                sP,
                sPl,
                sW,
                sT,
                sGR,
                sGC,
                sRow,
                sSt,
                tiled_mma,
                mO,
                mO32,
                mLSE,
                sHm,
                scale,
                em,
                ha1,
                be1,
                m2,
                cm_ta,
                cm_tb,
                o_sP,
                o_sN,
                o_sH,
                rk,
                r0 + nrow,
            )
        else:
            dense_on = rpn > 0
            if dense_on:
                _tt_attn(
                    False,
                    tm,
                    tidx,
                    r0,
                    N,
                    b,
                    h,
                    H,
                    nk,
                    nwn,
                    sQ,
                    sK,
                    sV,
                    sP,
                    sPl,
                    sW,
                    sT,
                    sGR,
                    sGC,
                    sRow,
                    sSt,
                    tiled_mma,
                    mO,
                    mO32,
                    mLSE,
                    sHm,
                    scale,
                    em,
                    ha1,
                    be1,
                    m2,
                    cm_ta,
                    cm_tb,
                    o_sP,
                    o_sN,
                    o_sH,
                    rk,
                    r0 + nrow,
                )
            else:
                nth = 32 * (tm // 16) * nwn
                for e in cutlass.range((tm * DH_ // 2 + nth - 1) // nth, unroll=1):
                    ee = e * nth + tidx
                    rl = ee // (DH_ // 2)
                    c2 = ee - rl * (DH_ // 2)
                    i = r0 + rl
                    if (rl < tm) & (rl < nrow):
                        zf = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        zf.fill(0.0)
                        zb = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                        zb.store(zf.load().to(cutlass.BFloat16))
                        o32b = ((bN64 + i) * H + h) * DH_ + c2 * 2
                        obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + c2 * 2
                        cute.make_tensor(
                            mO32.iterator + cute.assume(o32b, divby=2), cute.make_layout(2)
                        ).store(zf.load())
                        cute.make_tensor(
                            mO.iterator + cute.assume(obb, divby=2), cute.make_layout(2)
                        ).store(zb.load())
                if tidx < tm:
                    if tidx < nrow:
                        mLSE[(Int64(b) * H + h) * Int64(N) + r0 + tidx] = Float32(0.0)
                if const_expr(H >= 16 and 32 * (tm // 16) * nwn < TT_THREADS):
                    cute.arch.barrier_arrive(
                        barrier_id=2, number_of_threads=TT_THREADS, aligned=False
                    )
    if const_expr(H >= 16 and 32 * (tm // 16) * nwn < TT_THREADS):
        if tidx >= 32 * (tm // 16) * nwn:
            if const_expr(rk):
                if is_list:
                    nwd = TT_W - (tm // 16) * nwn
                    rpw = (tm + nwd - 1) // nwd
                    lpr = 32 // rpw
                    rls = (wid - (tm // 16) * nwn) * rpw + lane // lpr
                    nls = Int32(0)
                    if rls < nrow:
                        nls = sLive[rls]
                    cute.arch.barrier(barrier_id=3, number_of_threads=TT_THREADS)
                    _tt_stage_r(sRv, mDisp, gbase, rls, nls, lane % lpr, lpr, ccap)
                    cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=2, number_of_threads=TT_THREADS)
            if is_list:
                _tt_dpass(
                    tm,
                    TT_W - (tm // 16) * nwn,
                    wid - (tm // 16) * nwn,
                    lane,
                    nrow,
                    r0,
                    bN64,
                    h,
                    ccap,
                    cubic,
                    HL,
                    sLive,
                    sRow,
                    sWi,
                    sJ,
                    sT,
                    sW,
                    sRv,
                    sHm,
                    mD,
                )
    else:
        if const_expr(rk and 32 * (tm // 16) * nwn < TT_THREADS):
            if tidx >= 32 * (tm // 16) * nwn:
                if is_list:
                    nwd = TT_W - (tm // 16) * nwn
                    rpw = (tm + nwd - 1) // nwd
                    lpr = 32 // rpw
                    rls = (wid - (tm // 16) * nwn) * rpw + lane // lpr
                    nls = Int32(0)
                    if rls < nrow:
                        nls = sLive[rls]
                    cute.arch.barrier(barrier_id=3, number_of_threads=TT_THREADS)
                    _tt_stage_r(sRv, mDisp, gbase, rls, nls, lane % lpr, lpr, ccap)
        cute.arch.barrier()
        if is_list:
            RPW = tm // TT_W
            LPR = 32 // RPW
            rl = wid * RPW + lane // LPR
            sub = lane % LPR
            i = r0 + rl
            dacc = cute.make_rmem_tensor(cute.make_layout(NCH_), Float32)
            dacc.fill(0.0)
            nlv = Int32(0)
            inv = Float32(0.0)
            if rl < nrow:
                nlv = sLive[rl]
                inv = sRow[rl]
            if const_expr(rk and 32 * (tm // 16) * nwn >= TT_THREADS):
                _tt_stage_r(sRv, mDisp, gbase, rl, nlv, sub, LPR, ccap)
                cute.arch.sync_warp()
            ng = (nlv + LPR - 1) // LPR
            ph = Int32(0)
            if ng > 0:
                ph = (lane // LPR) % ng
            for k in cutlass.range(ng, unroll=1):
                kk = k + ph
                if kk >= ng:
                    kk = kk - ng
                c = kk * LPR + sub
                wi = Float32(-1.0)
                if c < nlv:
                    wi = sWi[rl * ccap + c]
                if wi >= Float32(0.0):
                    j = sJ[rl * ccap + c].to(Int32)
                    u = sT[rl, j] * inv * wi * cute.arch.rcp_approx(sW[rl, j])
                    fv = _monos(
                        -sRv[(rl * ccap + c) * 3],
                        -sRv[(rl * ccap + c) * 3 + 1],
                        -sRv[(rl * ccap + c) * 3 + 2],
                        cubic,
                    )
                    for e in cutlass.range_constexpr(NCH_):
                        dacc[e] = dacc[e] + u * fv[e]
            dvals = []
            for e in cutlass.range_constexpr(32):
                if const_expr(e < NCH_):
                    dvals.append(dacc[e])
                else:
                    dvals.append(Float32(0.0))
            for lev in cutlass.range_constexpr(LPR.bit_length() - 1):
                ofs = (LPR // 2) >> lev
                half = 16 >> lev
                up = (sub & ofs) != 0
                nv = []
                for kq in cutlass.range_constexpr(half):
                    lo = dvals[kq]
                    hi = dvals[kq + half]
                    snd = lo if up else hi
                    kp = hi if up else lo
                    nv.append(kp + cute.arch.shuffle_sync_bfly(snd, offset=ofs))
                dvals = nv
            if rl < nrow:
                hm = sHm[rl]
                dbase = ((bN64 + i) * HL + h) * CD_
                for kq in cutlass.range_constexpr(32 // LPR):
                    e = sub * (32 // LPR) + kq
                    if e < CD_:
                        mD[dbase + e] = dvals[kq] * hm
    cute.arch.griddepcontrol_wait()


@cute.jit
def _tt_chunk(q: Int32, tot: Int32, excl: Int32, incl: Int32, nlr: Int32, lane: Int32, ccap):
    """Live-slot chunk q of the tile (warp-uniform): its row (the lanes' row chunk prefix sums excl / incl), the lane's slot index and whether that slot is live."""
    r = cute.arch.popc(cute.arch.vote_ballot_sync(incl <= q))
    rs = cute.math.min(r, Int32(31))
    exr = cute.arch.shuffle_sync(excl, rs)
    nl = cute.arch.shuffle_sync(nlr, rs)
    c = (q - exr) * 32 + lane
    return rs, rs * ccap + c, (q < tot) & (c < nl)


@cute.jit
def _tt_chunk2(
    q: Int32,
    tot: Int32,
    excl: Int32,
    incl: Int32,
    nlr: Int32,
    lane: Int32,
    ccap,
    tm: cutlass.Constexpr,
):
    """Live-slot chunk q (64 slots of one row, warp-uniform): its row, the lane's first slot index and whether the lane's slots c and c + 32 are live."""
    r = cute.arch.popc(cute.arch.vote_ballot_sync(incl <= q))
    rs = cute.math.min(r, Int32(tm - 1))
    exr = cute.arch.shuffle_sync(excl, rs)
    nl = cute.arch.shuffle_sync(nlr, rs)
    c = (q - exr) * 64 + lane
    inq = q < tot
    return rs, rs * ccap + c, inq & (c < nl), inq & (c + 32 < nl)


@cute.jit
def _tt_sh(rx: Float32, ry: Float32, rz: Float32, rdd: Float32):
    """The 16 real solid harmonics (reference order) of the unit vector -r / max(d, 1e-6)."""
    ux = -rx * rdd
    uy = -ry * rdd
    uz = -rz * rdd
    x2, y2, z2 = ux * ux, uy * uy, uz * uz
    return (
        Float32(1.0),
        ux,
        uy,
        uz,
        ux * uy,
        uy * uz,
        Float32(2.0) * z2 - x2 - y2,
        ux * uz,
        x2 - y2,
        uy * (Float32(3.0) * x2 - y2),
        ux * uy * uz,
        uy * (Float32(4.0) * z2 - x2 - y2),
        uz * (Float32(2.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2),
        ux * (Float32(4.0) * z2 - x2 - y2),
        uz * (x2 - y2),
        ux * (x2 - Float32(3.0) * y2),
    )


@cute.jit
def _tt_stage_r(
    sRv,
    mDisp,
    gbase: Int64,
    rl: Int32,
    nlv: Int32,
    sub: Int32,
    lpr: cutlass.Constexpr,
    ccap: cutlass.Constexpr,
):
    """Stage the live slots' displacements of row rl (xyz interleaved, as in nbr_disp) into sRv: every load of the lane is issued before its first store (one L2 round trip), the row's lanes then sync_warp."""
    NE = (3 * ccap + lpr - 1) // lpr
    buf = cute.make_rmem_tensor(cute.make_layout(NE), Float32)
    n3 = 3 * nlv
    rb = (gbase + Int64(rl * ccap)) * Int64(3)
    for u in cutlass.range_constexpr(NE):
        e = u * lpr + sub
        buf[u] = Float32(0.0)
        if e < n3:
            buf[u] = mDisp[rb + e]
    for u in cutlass.range_constexpr(NE):
        e = u * lpr + sub
        if e < n3:
            sRv[rl * (3 * ccap) + e] = buf[u]


@cute.jit
def _tt_dpass(
    tm: cutlass.Constexpr,
    nwd: cutlass.Constexpr,
    wid: Int32,
    lane: Int32,
    nrow: Int32,
    r0: Int32,
    bN64: Int64,
    h: Int32,
    ccap: cutlass.Constexpr,
    cubic: Float32,
    HL: cutlass.Constexpr,
    sLive,
    sRow,
    sWi,
    sJ,
    sT,
    sW,
    sRv,
    sHm,
    mD,
):
    RPW = (tm + nwd - 1) // nwd
    LPR = 32 // RPW
    rl = wid * RPW + lane // LPR
    sub = lane % LPR
    i = r0 + rl
    dacc = cute.make_rmem_tensor(cute.make_layout(NCH_), Float32)
    dacc.fill(0.0)
    nlv = Int32(0)
    inv = Float32(0.0)
    if rl < nrow:
        nlv = sLive[rl]
        inv = sRow[rl]
    ng = (nlv + LPR - 1) // LPR
    ph = Int32(0)
    if ng > 0:
        ph = (lane // LPR) % ng
    for k in cutlass.range(ng, unroll=1):
        kk = k + ph
        if kk >= ng:
            kk = kk - ng
        c = kk * LPR + sub
        wi = Float32(-1.0)
        if c < nlv:
            wi = sWi[rl * ccap + c]
        if wi >= Float32(0.0):
            j = sJ[rl * ccap + c].to(Int32)
            u = sT[rl, j] * inv * wi * cute.arch.rcp_approx(sW[rl, j])
            fv = _monos(
                -sRv[(rl * ccap + c) * 3],
                -sRv[(rl * ccap + c) * 3 + 1],
                -sRv[(rl * ccap + c) * 3 + 2],
                cubic,
            )
            for e in cutlass.range_constexpr(NCH_):
                dacc[e] = dacc[e] + u * fv[e]
    dvals = []
    for e in cutlass.range_constexpr(32):
        if const_expr(e < NCH_):
            dvals.append(dacc[e])
        else:
            dvals.append(Float32(0.0))
    for lev in cutlass.range_constexpr(LPR.bit_length() - 1):
        ofs = (LPR // 2) >> lev
        half = 16 >> lev
        up = (sub & ofs) != 0
        nv = []
        for kq in cutlass.range_constexpr(half):
            lo = dvals[kq]
            hi = dvals[kq + half]
            snd = lo if up else hi
            kp = hi if up else lo
            nv.append(kp + cute.arch.shuffle_sync_bfly(snd, offset=ofs))
        dvals = nv
    if rl < nrow:
        hm = sHm[rl]
        dbase = ((bN64 + i) * HL + h) * CD_
        for kq in cutlass.range_constexpr(32 // LPR):
            e = sub * (32 // LPR) + kq
            if e < CD_:
                mD[dbase + e] = dvals[kq] * hm


_tcache = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _tiny_compile(H, HL, nk, tm, ccap, part=0, rt=16, recyc=False):
    nwn = min(nk // 8, 8) if tm == 16 else min(nk // 8, TT_W // (tm // 16))
    lp = part != 2
    rk = lp and _tt_smem(nk, tm, ccap, nwn, True) > _smem_cap()
    key = (H, HL, nk, tm, ccap, nwn, part, rk, rt, recyc)
    fn = _tcache.get(key)
    if fn is not None:
        return fn
    f32, i32, bf16 = Float32, Int32, cutlass.BFloat16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    @cute.jit
    def tiny_host(
        mQ,
        mK,
        mV,
        mDisp,
        mDist,
        mCol,
        mGq,
        mGk,
        mPos,
        mAmask,
        mSid,
        mParams,
        mHm,
        mRP,
        mO,
        mO32,
        mD,
        mLSE,
        scale: Float32,
        far: Float32,
        sw: Float32,
        sinv: Float32,
        cubic: Float32,
        N: Int32,
        C: Int32,
        P: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        stream,
    ):
        atom = _smem_atom_bf16_128()
        sQ_layout = cute.tile_to_shape(atom, (tm, DH_), (0, 1))
        sK_layout = cute.tile_to_shape(atom, (nk, DH_), (0, 1))
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(bf16, Float32, (16, 8, 16)),
            (tm // 16, nwn, 1),
            permutation_mnk=(tm, 8 * nwn, 16),
        )
        sP_layout = cute.tile_to_shape(atom, (tm, nk), (0, 1))
        atom_cp = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), bf16, num_bits_per_copy=128
        )
        tcopy = cute.make_tiled_copy_tv(
            atom_cp,
            cute.make_ordered_layout((TT_CP // 16, 16), order=(1, 0)),
            cute.make_layout((1, 8)),
        )

        @cute.struct
        class SmemT:
            sQ: cute.struct.Align[
                cute.struct.MemRange[bf16, max(cute.cosize(sQ_layout), cute.cosize(sP_layout))],
                1024,
            ]
            sK: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sK_layout)], 1024]
            sU: cute.struct.Align[
                cute.struct.MemRange[
                    Float32, max(2 * tm * nk, tm * NB_ + (nk * GKL) // 2 + 4) if lp else 4
                ],
                16,
            ]
            sDt: cute.struct.Align[
                cute.struct.MemRange[
                    Float32, max(tm * ccap if lp else 0, tm * nk // 2 + 2 * tm * nwn)
                ],
                1024,
            ]
            sWi: cute.struct.Align[cute.struct.MemRange[Float32, tm * ccap if lp else 4], 16]
            sJ: cute.struct.Align[cute.struct.MemRange[Int16, tm * ccap if lp else 8], 16]
            sRv: cute.struct.Align[
                cute.struct.MemRange[Float32, 3 * tm * ccap if (lp and not rk) else 4], 16
            ]
            sGR: cute.struct.Align[cute.struct.MemRange[Float32, tm * 4], 16]
            sGC: cute.struct.Align[cute.struct.MemRange[Float32, 4 * nk], 16]
            sRow: cute.struct.Align[cute.struct.MemRange[Float32, tm], 16]
            sLive: cute.struct.Align[cute.struct.MemRange[Int32, tm], 16]
            sHm: cute.struct.Align[cute.struct.MemRange[Float32, tm], 16]

        NQT = (N + rt - 1) // rt
        _tiny_kernel(
            mQ,
            mK,
            mV,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mPos,
            mAmask,
            mSid,
            mParams,
            mHm,
            mRP,
            mO,
            mO32,
            mD,
            mLSE,
            scale,
            far,
            sw,
            sinv,
            cubic,
            N,
            C,
            P,
            q_sP,
            q_sH,
            q_sN,
            k_sP,
            k_sH,
            k_sN,
            v_sP,
            v_sH,
            v_sN,
            gq_sP,
            gq_sN,
            gq_sH,
            gk_sP,
            gk_sN,
            gk_sH,
            o_sP,
            o_sN,
            o_sH,
            sQ_layout,
            sK_layout,
            sP_layout,
            tiled_mma,
            tcopy,
            atom_cp,
            SmemT,
            H,
            HL,
            nk,
            tm,
            ccap,
            nwn,
            part,
            rk,
            rt,
            recyc,
        ).launch(
            grid=[P * NQT * (H if part == 0 else (HL if part == 1 else H - HL)), 1, 1],
            block=[TT_THREADS, 1, 1],
            smem=SmemT.size_in_bytes(),
            stream=stream,
            use_pdl=part == 2,
        )

    I64 = Int64(1)
    fn = cute.compile(
        tiny_host,
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(i32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(f32),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Int32(1),
        Int32(32),
        Int32(1),
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        stream,
        options="--enable-tvm-ffi",
    )
    _tcache[key] = fn
    return fn


_SMEM_CAP = {}


def _smem_cap():
    """Opt-in dynamic shared memory per CTA of the current device (queried once per device)."""
    d = torch.cuda.current_device()
    v = _SMEM_CAP.get(d)
    if v is None:
        v = _SMEM_CAP[d] = int(torch.cuda.get_device_properties(d).shared_memory_per_block_optin)
    return v


TT_GRID_WAVES = 6


def _tt_smem(nk, tm, ccap, nwn, rplane=False):
    """Bytes of SmemT (_tiny_compile, list planes on): the fields in order with their alignments, padded to 1024."""

    def al(x, a):
        return (x + a - 1) // a * a

    fields = (
        (2 * tm * max(DH_, nk), 1024),
        (2 * nk * DH_, 1024),
        (2 * nk * DH_, 1024),
        (4 * max(2 * tm * nk, tm * NB_ + (nk * GKL) // 2 + 4), 16),
        (4 * max(tm * ccap, tm * nk // 2 + 2 * tm * nwn), 1024),
        (4 * tm * ccap, 16),
        (2 * tm * ccap, 16),
        (12 * tm * ccap if rplane else 16, 16),
        (16 * tm, 16),
        (16 * nk, 16),
        (4 * tm, 16),
        (4 * tm, 16),
        (4 * tm, 16),
    )
    off = 0
    for sz, a in fields:
        off = al(off, a) + sz
    return al(off, 1024)


def _tt_fit(nk, tm, ccap):
    nwn = min(nk // 8, 8) if tm == 16 else min(nk // 8, TT_W // (tm // 16))
    return _tt_smem(nk, tm, ccap, nwn, True) <= _smem_cap() or (
        _tt_smem(nk, tm, ccap, nwn) <= _smem_cap() and 3 * tm * ccap <= nk * DH_ // 2
    )


def tiny_ok(P, N, NR, C, row0, H, nsm):
    nk = 32 if N <= 32 else (64 if N <= 64 else (128 if N <= 128 else 256))
    return (
        N <= TT_NMAX
        and NR == N
        and row0 == 0
        and P * ((N + 15) // 16) * H <= TT_GRID_WAVES * nsm
        and _tt_fit(nk, 16, 32 * ((C + 31) // 32))
    )


def run_tiny(
    qv,
    kv,
    vv,
    disp,
    dist,
    col,
    gqv,
    gkv,
    posf,
    am,
    sd,
    prm,
    hm,
    rpf,
    ov,
    o32f,
    Df,
    lsef,
    q,
    k,
    v,
    gq,
    gk,
    o,
    H,
    HL,
    P,
    N,
    C,
    scale,
    list_cutoff,
    cubic,
    nsm,
):
    nk = 32 if N <= 32 else (64 if N <= 64 else (128 if N <= 128 else 256))
    tm = 16
    ccap = 32 * ((C + 31) // 32)
    split = P * ((N + 15) // 16) * H > 2 * nsm
    rt = tm
    if N <= 128 and P * ((N + 15) // 16) * H < nsm and nsm // (P * H) >= 1:
        rt = min(tm, -(-N // (nsm // (P * H))))
    recyc = (
        N > 128 and not split and rt == tm and H == 2 * HL and P * ((N + tm - 1) // tm) * H <= nsm
    )
    fn = _tiny_compile(H, HL, nk, tm, ccap, 1 if split else 0, rt, recyc)
    lc = float(list_cutoff)
    sw = lc / 4.0
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), o.stride()
    gqs, gks = gq.stride(), gk.stride()
    args = (
        qv,
        kv,
        vv,
        disp,
        dist,
        col,
        gqv,
        gkv,
        posf,
        am,
        sd,
        prm,
        hm,
        rpf,
        ov,
        o32f,
        Df,
        lsef,
        float(scale),
        2.0 * lc,
        sw,
        2.0 / sw,
        float(cubic),
        N,
        C,
        P,
        qs[0],
        qs[1],
        qs[2],
        ks[0],
        ks[1],
        ks[2],
        vs[0],
        vs[1],
        vs[2],
        gqs[0],
        gqs[1],
        gqs[2],
        gks[0],
        gks[1],
        gks[2],
        os_[0],
        os_[1],
        os_[2],
    )
    fn(*args)
    if split:
        _tiny_compile(H, HL, nk, TT_M, ccap, 2, TT_M)(*args)
