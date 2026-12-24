# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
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
    cut_cap2,
    cut_taper2,
    gate_soft,
)

ATTN_CUTOFF_SMOOTH = True

TT_M = 32
TT_W = 8
TT_THREADS = 32 * TT_W
TT_CP = 256
TT_NMAX = 128
TT_CMAX = 512
if not (16 * TT_NMAX // 2 + 2 * 16 * 16 <= 16 * TT_CMAX):
    raise AssertionError()
GKL = NB_ + 2
GQL_NATIVE = NB_ + 4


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
    nrow: Int32,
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
    nth: cutlass.Constexpr,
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
    cute.arch.barrier(barrier_id=5, number_of_threads=32 * (tm // 16) * nwn)
    tScS = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((tm, nk))))
    acc_S_mn = _mn_view(acc_S)
    NR = cute.size(acc_S_mn, mode=[0])
    NCS = cute.size(acc_S_mn, mode=[1])
    NWN = nwn
    NMT = 32 * (tm // 16) * nwn
    wn = (tScS[0, 0][1] // 8) % NWN
    scale2 = scale * Float32(LOG2E)
    ninf = Float32(float("-inf"))
    for r in cutlass.range_constexpr(NR):
        row = tScS[r, 0][0]
        if const_expr(is_list):
            for c in cutlass.range_constexpr(NCS):
                col = tScS[r, c][1]
                wv = sW[row, col]
                tv = sT[row, col]
                x2 = acc_S_mn[r, c] * scale2
                z = tv * cut_cap2(x2) + cute.math.log2(cute.arch.fmax(wv, em), fastmath=True)
                acc_S_mn[r, c] = z if wv > Float32(0.0) else ninf
        else:
            rg = cute.make_tensor(
                sGR.iterator + cute.assume(row * 4, divby=4), cute.make_layout(4)
            ).load()
            for c2 in cutlass.range_constexpr(NCS // 2):
                col = tScS[r, 2 * c2][1]
                kx = cute.make_tensor(
                    sGC.iterator + cute.assume(col, divby=2), cute.make_layout(2)
                ).load()
                ky = cute.make_tensor(
                    sGC.iterator + cute.assume(nk + col, divby=2), cute.make_layout(2)
                ).load()
                kz = cute.make_tensor(
                    sGC.iterator + cute.assume(2 * nk + col, divby=2), cute.make_layout(2)
                ).load()
                ks = cute.make_tensor(
                    sGC.iterator + cute.assume(3 * nk + col, divby=2), cute.make_layout(2)
                ).load()
                bva, bvb, tva, tvb = _dense_bias2x2(
                    rg[0], rg[1], rg[2], rg[3], kx, ky, kz, ks, ha1, be1, m2, cm_ta, cm_tb
                )
                xa = acc_S_mn[r, 2 * c2] * scale2
                xb = acc_S_mn[r, 2 * c2 + 1] * scale2
                acc_S_mn[r, 2 * c2] = tva * cut_cap2(xa) + bva
                acc_S_mn[r, 2 * c2 + 1] = tvb * cut_cap2(xb) + bvb
    anchor = Float32(32.0)
    for r in cutlass.range_constexpr(NR):
        row = tScS[r, 0][0]
        ps = Float32(0.0)
        for c in cutlass.range_constexpr(NCS):
            p = cute.math.exp2(acc_S_mn[r, c] - anchor, fastmath=True)
            ps = ps + p
            col = tScS[r, c][1]
            ph = p.to(cutlass.BFloat16)
            sP[row, col] = ph
            sPl[row, col] = (p - ph.to(Float32)).to(cutlass.BFloat16)
            if const_expr(is_list):
                sT[row, col] = p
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
    if const_expr(NMT < nth):
        cute.arch.barrier_arrive(barrier_id=2, number_of_threads=nth, aligned=False)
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
        rr = tOcO[r, 0][0]
        i = r0 + rr
        if rr < nrow:
            hm = sHm[rr]
            sc = row_inv[r] * hm
            o32b = ((bN64 + i) * H + h) * DH_
            obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH
            for c2 in cutlass.range_constexpr(NCO // 2):
                col = tOcO[r, 2 * c2][1]
                ov = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                ov[0] = acc_O_mn[r, 2 * c2] * sc if hm != Float32(0.0) else Float32(0.0)
                ov[1] = acc_O_mn[r, 2 * c2 + 1] * sc if hm != Float32(0.0) else Float32(0.0)
                ob = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                ob.store(ov.load().to(cutlass.BFloat16))
                cute.make_tensor(
                    mO32.iterator + cute.assume(o32b + col, divby=2), cute.make_layout(2)
                ).store(ov.load())
                cute.make_tensor(
                    mO.iterator + cute.assume(obb + col, divby=2), cute.make_layout(2)
                ).store(ob.load())
            if (tidx % 4 == 0) & (wn == 0):
                mLSE[(Int64(b) * H + h) * Int64(N) + i] = (
                    row_lse[r] * hm if hm != Float32(0.0) else Float32(0.0)
                )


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
    rt: cutlass.Constexpr,
    nth: cutlass.Constexpr,
    nwn: cutlass.Constexpr,
    ccap: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    lin, _, _ = cute.arch.block_idx()
    nw = nth // 32
    wid = tidx // 32
    lane = tidx % 32
    HD = H - HL
    NQT = (N + rt - 1) // rt
    nl = P * NQT * HL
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
    b = t // NQT
    r0 = (t - b * NQT) * rt
    nrow = cute.math.min(N - r0, Int32(rt))
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Smem)
    sQ = st.sQ.get_tensor(sQ_layout)
    sPl = st.sQ.get_tensor(sP_layout, dtype=cutlass.BFloat16)
    sK = st.sK.get_tensor(sK_layout)
    sV = st.sV.get_tensor(sK_layout)
    sepg = tm == 16
    goff = 2 * tm * nk if sepg else 0
    sU = st.sU.get_tensor(cute.make_layout(2 * tm * nk))
    sW = cute.make_tensor(sU.iterator, cute.make_layout((tm, nk), stride=(nk, 1)))
    sT = cute.make_tensor(sU.iterator + tm * nk, cute.make_layout((tm, nk), stride=(nk, 1)))
    if const_expr(sepg and nwn <= 4):
        sGb = st.sU.get_tensor(
            cute.make_layout(2 * goff + 2 * tm * NB_ + nk * GKL), dtype=cutlass.BFloat16
        )
        sGq = cute.make_tensor(
            sGb.iterator + 2 * goff, cute.make_layout((tm, GQL_NATIVE), stride=(GQL_NATIVE, 1))
        )
        sGk = cute.make_tensor(
            sGb.iterator + 2 * goff + 2 * tm * NB_, cute.make_layout((nk, GKL), stride=(GKL, 1))
        )
    else:
        sGq = cute.make_tensor(sU.iterator + goff, cute.make_layout((tm, NB_), stride=(NB_, 1)))
        if const_expr(sepg):
            sGk = cute.make_tensor(
                sU.iterator + goff + tm * NB_, cute.make_layout((nk, GKL), stride=(GKL, 1))
            )
        else:
            sGk = st.sU.get_tensor(
                cute.make_layout(2 * tm * NB_ + nk * GKL), dtype=cutlass.BFloat16
            )
            sGk = cute.make_tensor(
                sGk.iterator + 2 * tm * NB_, cute.make_layout((nk, GKL), stride=(GKL, 1))
            )
    sDt = st.sDt.get_tensor(cute.make_layout(tm * ccap))
    sWi = st.sWi.get_tensor(cute.make_layout(tm * ccap))
    sJ = st.sJ.get_tensor(cute.make_layout(tm * ccap))
    sRv = st.sRv.get_tensor(cute.make_layout((3, tm * ccap), stride=(tm * ccap, 1)))
    sGR = st.sGR.get_tensor(cute.make_layout(tm * 4))
    sGC = st.sGC.get_tensor(cute.make_layout(4 * nk))
    sRow = st.sRow.get_tensor(cute.make_layout(tm))
    sLive = st.sLive.get_tensor(cute.make_layout(tm))
    sHm = st.sHm.get_tensor(cute.make_layout(tm))
    sP = st.sDt.get_tensor(sP_layout, dtype=cutlass.BFloat16)
    sSt = cute.make_tensor(sDt.iterator + tm * nk // 2, cute.make_layout(2 * tm * nwn))
    thr_cp = tcopy.get_slice(tidx % TT_CP)
    bN64 = Int64(b) * Int64(N)
    if tidx < TT_CP:
        _tt_load_rows(
            atom_cp,
            thr_cp,
            sQ,
            mQ,
            Int64(b) * q_sP + Int64(h) * q_sH + Int64(r0) * q_sN,
            q_sN,
            nrow,
            tidx,
        )
        _tt_load_rows(atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx)
        _tt_load_rows(atom_cp, thr_cp, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx)
    cute.arch.cp_async_commit_group()
    hmv = Float32(0.0)
    if tidx < tm:
        if r0 + tidx < N:
            hmv = mHm[(bN64 + r0 + tidx) * H + h]
    rpn = Int32(0)
    if not is_list:
        rpn = mRP[b * 2 + 1] - mRP[b * 2]
    c0 = mParams[0]
    a0 = mParams[1]
    be0 = mParams[2]
    mm = mParams[3]
    dl_ = mParams[CM_DELTA_IDX]
    dc1 = mParams[4]
    pa1 = mParams[5]
    be1 = mParams[6]
    pm1 = mParams[7]
    gbase = (bN64 + Int64(r0)) * Int64(C)
    nslot = nrow * C
    if is_list:
        dv = cute.make_rmem_tensor(cute.make_layout(tm * ccap // nth), Float32)
        for u in cutlass.range_constexpr(tm * ccap // nth):
            idx = u * nth + tidx
            dv[u] = far
            if idx < nslot:
                dv[u] = mDist[gbase + idx]
        gqs = []
        for it in cutlass.range_constexpr((tm * 8 + nth - 1) // nth):
            e = it * nth + tidx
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
        for it in cutlass.range_constexpr((nk * 8 + nth - 1) // nth):
            e = it * nth + tidx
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
        jv = cute.make_rmem_tensor(cute.make_layout(tm * ccap // nth), Int32)
        rv = cute.make_rmem_tensor(
            cute.make_layout((3, (tm * ccap // nth)), stride=(1, 3)), Float32
        )
        for u in cutlass.range_constexpr(tm * ccap // nth):
            idx = u * nth + tidx
            jv[u] = Int32(-1)
            if dv[u] < far:
                jv[u] = mCol[gbase + idx]
                for e in cutlass.range_constexpr(3):
                    rv[e, u] = mDisp[(gbase + idx) * 3 + e]
        for it in cutlass.range_constexpr((tm * 8 + nth - 1) // nth):
            e = it * nth + tidx
            if e < tm * 8:
                rl = e // 8
                q8 = e - rl * 8
                for u in cutlass.range_constexpr(8):
                    if const_expr(sepg and nwn <= 4):
                        sGq[rl, q8 * 8 + u] = gqs[it][u]
                    else:
                        sGq[rl, q8 * 8 + u] = gqs[it][u].to(Float32)
        for it in cutlass.range_constexpr((nk * 8 + nth - 1) // nth):
            e = it * nth + tidx
            if e < nk * 8:
                jl = e // 8
                q8 = e - jl * 8
                for u in cutlass.range_constexpr(8):
                    sGk[jl, q8 * 8 + u] = gks[it][u].to(sGk.element_type)
        for u in cutlass.range_constexpr(tm * ccap // nth):
            idx = u * nth + tidx
            if idx < nslot:
                sDt[idx] = dv[u]
                sJ[idx] = cute.math.max(cute.math.min(jv[u], N - 1), Int32(-1))
                for e in cutlass.range_constexpr(3):
                    sRv[e, idx] = rv[e, u]
        if const_expr(sepg):
            zv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zv4.fill(0.0)
            for e in cutlass.range((2 * tm * nk // 4 + nth - 1) // nth, unroll=1):
                ee = e * nth + tidx
                if ee < 2 * tm * nk // 4:
                    cute.make_tensor(
                        sU.iterator + cute.assume(ee * 4, divby=4), cute.make_layout(4)
                    ).store(zv4.load())
    else:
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
            ic1 = Float32(1.0) / dc1
            for e in cutlass.range_constexpr(3):
                sGR[tidx * 4 + e] = pr[e] * ic1
            sGR[tidx * 4 + 3] = sv
        if tidx < 32:
            hlv = Int32(0)
            if tidx < tm:
                if r0 + tidx < N:
                    if mHm[(bN64 + r0 + tidx) * H + h] != Float32(0.0):
                        hlv = Int32(1)
            anyl = cute.arch.vote_any_sync(hlv != 0)
            if tidx == 0:
                sLive[0] = Int32(1) if anyl else Int32(0)
        if (tidx >= tm) & (tidx < tm + nk):
            j = tidx - tm
            jc = cute.math.min(j, N - 1)
            sv = Int32(-1).bitcast(Float32)
            if j < N:
                sj = mSid[bN64 + jc]
                if (mAmask[bN64 + jc] != 0) & (sj >= 0):
                    sv = sj.bitcast(Float32)
            pc = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            for e in cutlass.range_constexpr(3):
                pc[e] = mPos[(bN64 + jc) * 3 + e]
            ic1 = Float32(1.0) / dc1
            for e in cutlass.range_constexpr(3):
                sGC[e * nk + j] = pc[e] * ic1
            sGC[3 * nk + j] = sv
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
        for rr in cutlass.range(tm // nw, unroll=1):
            rl = wid + nw * rr
            nlv = Int32(0)
            if rl < nrow:
                for cb in cutlass.range((C + 31) // 32, unroll=1):
                    c = cb * 32 + lane
                    lv = Int32(0)
                    if c < C:
                        if sJ[rl * C + c] >= Int32(0):
                            lv = c + Int32(1)
                    nlv = cute.math.max(nlv, cute.arch.warp_redux_sync(lv, "max"))
            if lane == 0:
                sLive[rl] = nlv
        for it in cutlass.range((nslot + nth - 1) // nth, unroll=1):
            idx = it * nth + tidx
            if idx < nslot:
                rl = idx // ccap
                wv = Float32(-1.0)
                tt = Float32(0.0)
                jj = sJ[idx]
                if jj >= Int32(0):
                    d = sDt[idx]
                    env = _tt_env(d, rc0, a0, be0)
                    if env > Float32(0.0):
                        tt = cut_taper2(d, rdl, tb0)
                        rdd = cute.arch.rcp_approx(cute.arch.fmax(d, Float32(1e-6)))
                        ux = -sRv[0, idx] * rdd
                        uy = -sRv[1, idx] * rdd
                        uz = -sRv[2, idx] * rdd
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
                                if const_expr(sepg and nwn <= 4):
                                    qv2 = cute.make_tensor(
                                        sGq.iterator
                                        + cute.assume(rl * GQL_NATIVE + 16 * ms + 2 * a2, divby=2),
                                        cute.make_layout(2),
                                    ).load()
                                    kv2 = cute.make_tensor(
                                        sGk.iterator
                                        + cute.assume(jj * GKL + 16 * ms + 2 * a2, divby=2),
                                        cute.make_layout(2),
                                    ).load()
                                    t0 = cute.math.fma(
                                        qv2[0].to(Float32), kv2[0].to(Float32), Float32(0.0)
                                    )
                                    t1 = cute.math.fma(
                                        qv2[1].to(Float32), kv2[1].to(Float32), Float32(0.0)
                                    )
                                else:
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
                            (mm * (Float32(1.0) - env) + tt * sg) * Float32(LOG2E), fastmath=True
                        )
                sWi[idx] = wv
                sDt[idx] = tt
    cute.arch.barrier()
    if const_expr(not sepg):
        if is_list:
            zv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zv4.fill(0.0)
            for e in cutlass.range((2 * tm * nk // 4 + nth - 1) // nth, unroll=1):
                ee = e * nth + tidx
                if ee < 2 * tm * nk // 4:
                    cute.make_tensor(
                        sU.iterator + cute.assume(ee * 4, divby=4), cute.make_layout(4)
                    ).store(zv4.load())
        cute.arch.barrier()
    if is_list:
        for rr in cutlass.range(tm // nw, unroll=1):
            rl = wid + nw * rr
            if rl < nrow:
                nlv = sLive[rl]
                for cb in cutlass.range((nlv + 31) // 32, unroll=1):
                    c = cb * 32 + lane
                    key = Int32(-1) - lane
                    w = Float32(0.0)
                    tv = Float32(0.0)
                    if c < nlv:
                        key = sJ[rl * C + c]
                        wi = sWi[rl * C + c]
                        if wi >= Float32(0.0):
                            w = wi
                            tv = sDt[rl * C + c]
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
                nrow,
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
                nth,
            )
        else:
            dense_on = (rpn > 0) & (sLive[0] != 0)
            if dense_on:
                _tt_attn(
                    False,
                    tm,
                    tidx,
                    r0,
                    nrow,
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
                    nth,
                )
            else:
                nzt = 32 * (tm // 16) * nwn
                for e in cutlass.range((tm * DH_ // 2 + nzt - 1) // nzt, unroll=1):
                    ee = e * nzt + tidx
                    rl = ee // (DH_ // 2)
                    c2 = ee - rl * (DH_ // 2)
                    i = r0 + rl
                    if rl < nrow:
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
                if tidx < nrow:
                    if r0 + tidx < N:
                        mLSE[(Int64(b) * H + h) * Int64(N) + r0 + tidx] = Float32(0.0)
                if const_expr(32 * (tm // 16) * nwn < nth):
                    cute.arch.barrier_arrive(barrier_id=2, number_of_threads=nth, aligned=False)
    if const_expr(32 * (tm // 16) * nwn < nth):
        if tidx >= 32 * (tm // 16) * nwn:
            cute.arch.barrier(barrier_id=2, number_of_threads=nth)
            if is_list:
                _tt_dpass(
                    tm,
                    nw - (tm // 16) * nwn,
                    wid - (tm // 16) * nwn,
                    lane,
                    nrow,
                    r0,
                    bN64,
                    h,
                    C,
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
        cute.arch.barrier()
        if is_list:
            _tt_dpass(
                tm,
                nw,
                wid,
                lane,
                nrow,
                r0,
                bN64,
                h,
                C,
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
    C: Int32,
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
            wi = sWi[rl * C + c]
        if wi >= Float32(0.0):
            j = sJ[rl * C + c]
            u = sT[rl, j] * inv * wi * cute.arch.rcp_approx(sW[rl, j])
            fv = _monos(-sRv[0, rl * C + c], -sRv[1, rl * C + c], -sRv[2, rl * C + c], cubic)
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
                mD[dbase + e] = dvals[kq] * hm if hm != Float32(0.0) else Float32(0.0)


_tcache = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _tiny_compile(H, HL, nk, tm, rt, nth, ccap):
    nwn = _tt_nwn(nk, tm, nth, H)
    key = (H, HL, nk, tm, rt, nth, nwn, ccap)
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
        if const_expr(nk >= 64):
            sP_layout = cute.tile_to_shape(atom, (tm, nk), (0, 1))
        else:
            sb = 1 if nk == 16 else 2
            sP_layout = cute.tile_to_shape(
                cute.make_composed_layout(
                    cute.make_swizzle(sb, 3, 3), 0, cute.make_ordered_layout((8, nk), order=(1, 0))
                ),
                (tm, nk),
                (0, 1),
            )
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
                    Float32,
                    (2 * tm * nk + tm * NB_ + nk * GKL + 4)
                    if tm == 16
                    else max(2 * tm * nk, tm * NB_ + (nk * GKL) // 2 + 4),
                ],
                16,
            ]
            sDt: cute.struct.Align[
                cute.struct.MemRange[Float32, max(tm * ccap, tm * nk // 2 + 2 * tm * nwn)], 1024
            ]
            sWi: cute.struct.Align[cute.struct.MemRange[Float32, tm * ccap], 16]
            sJ: cute.struct.Align[cute.struct.MemRange[Int32, tm * ccap], 16]
            sRv: cute.struct.Align[cute.struct.MemRange[Float32, 3 * tm * ccap], 16]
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
            rt,
            nth,
            nwn,
            ccap,
        ).launch(
            grid=[P * NQT * H, 1, 1],
            block=[nth, 1, 1],
            smem=SmemT.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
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


def _tt_nk(N):
    return 16 if N <= 16 else (32 if N <= 32 else (64 if N <= 64 else 128))


def _tt_nwn(nk, tm, nth, H):
    return (
        (2 if nk == 16 else (8 if (nk == 128 and H >= 16) else 4))
        if tm == 16
        else min(nk // 8, (nth // 32) // (tm // 16), 4)
    )


def _tt_smem(nk, tm, ccap, nwn):
    """Bytes of SmemT (_tiny_compile): the fields in order with their alignments, the struct padded to 1024."""

    def al(x, a):
        return (x + a - 1) // a * a

    su = (
        (2 * tm * nk + tm * NB_ + nk * GKL + 4)
        if tm == 16
        else max(2 * tm * nk, tm * NB_ + (nk * GKL) // 2 + 4)
    )
    fields = (
        (2 * tm * max(DH_, nk), 1024),
        (2 * nk * DH_, 1024),
        (2 * nk * DH_, 1024),
        (4 * su, 16),
        (4 * max(tm * ccap, tm * nk // 2 + 2 * tm * nwn), 1024),
        (4 * tm * ccap, 16),
        (4 * tm * ccap, 16),
        (12 * tm * ccap, 16),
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


def _tt_tm(P, N, C, H, nsm):
    """Row-tile height: 16 when the 16-row grid fits two waves or the 32-row tile's slot planes overflow shared memory."""
    nk = _tt_nk(N)
    ccap = 32 * ((C + 31) // 32)
    tm = 16 if P * ((N + 15) // 16) * H <= 2 * nsm else TT_M
    if tm == TT_M and _tt_smem(nk, tm, ccap, _tt_nwn(nk, tm, 512, H)) > _smem_cap():
        tm = 16
    return tm


def tiny_ok(P, N, NR, C, row0, H, nsm):
    if not (
        N <= TT_NMAX
        and NR == N
        and row0 == 0
        and C <= TT_CMAX
        and P * ((N + TT_M - 1) // TT_M) * H <= (2 if P <= 1 else 4) * nsm
    ):
        return False
    nk = _tt_nk(N)
    tm = _tt_tm(P, N, C, H, nsm)
    return _tt_smem(nk, tm, 32 * ((C + 31) // 32), _tt_nwn(nk, tm, 512, H)) <= _smem_cap()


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
    nk = _tt_nk(N)
    tm = _tt_tm(P, N, C, H, nsm)
    nth = 512
    ccap = min(TT_CMAX, 32 * ((C + 31) // 32))
    rt = tm
    if P <= 1 and (N <= 24 or (N <= 64 and H <= 24) or (N <= 128 and H <= 8)):
        target_tiles = max(1, nsm // H)
        rt = min(tm, max(1, (N + target_tiles - 1) // target_tiles))
    fn = _tiny_compile(H, HL, nk, tm, rt, nth, ccap)
    lc = float(list_cutoff)
    sw = lc / 4.0
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), o.stride()
    gqs, gks = gq.stride(), gk.stride()
    fn(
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
