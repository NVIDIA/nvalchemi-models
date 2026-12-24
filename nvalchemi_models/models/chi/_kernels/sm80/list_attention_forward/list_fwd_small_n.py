# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as _cuda_driver
from cuda.bindings import runtime as _cuda_runtime
from cutlass import Float32, Int16, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp
from list_fwd_general import (
    CD_,
    CM_DELTA_IDX,
    DH_,
    HARD,
    LN2,
    LOG2E,
    NB_,
    NCH_,
    _dense_bias2x2,
    _dense_bias2x2v,
    _mn_view,
    _monos,
    _pow_nonneg_fast,
    _sm80_fma2,
    _sm80_mul2,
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
TT_NMAX = 256
TT_CMAX_128 = 192
TT_CMAX = 288
if not (16 * TT_NMAX // 2 + 2 * 16 * 16 <= 16 * TT_CMAX):
    raise AssertionError()
GKL = NB_ + 8
TT_SMEM_MAX = 166912
TT_PLO = False


def _tt_stage_rv(nk, tm, ccap, lean, nth, tmd):
    """Stage the live displacements in shared memory (the original narrow-plane classes) when the staged plane fits the per-CTA shared-memory limit; wider slot planes reload them from global memory."""
    base = ((nk < 128) or ((nk == 128) and (ccap <= 96))) and (not lean)
    return base and _tt_smem_bytes(nk, tm, nth, ccap, tmd, lean, True) <= TT_SMEM_MAX


def _tt_smem_bytes(nk, tm, nth, ccap, tmd, lean, stage=None):
    """Host mirror of the tiny kernel's SmemT layout (bytes, alignment padding included)."""
    nwn, nwnd = _tiny_nwn(nk, tm, nth, tmd)

    def al(x, a):
        return (x + a - 1) // a * a

    fields = []
    fields.append((tm * DH_ * 2, 1024))
    fields.append((nk * DH_ * 2, 1024))
    fields.append(
        (
            (nk * DH_ * 2) if (nk <= 128 and not lean) else 16,
            1024 if (nk <= 128 and not lean) else 16,
        )
    )
    su = max(
        (2 * tm * (nk + 8) + (tm * NB_ + nk * GKL) // 2)
        if (tm == 16 and nk <= 128 and not lean)
        else max(2 * tm * (nk + 8), (tm * NB_ + nk * GKL) // 2),
        ((tmd * DH_ + tmd * nk) // 2 + 2 * tmd * nwnd) if tmd != tm else 0,
    )
    fields.append((4 * su, 1024))
    fields.append((4 * max(tm * ccap, tm * nk + 2 * tm * nwn, tmd * nk // 2), 1024))
    fields.append((4 * max(tm * ccap, 4 * nk + 4 * max(tm, tmd)), 16))
    fields.append((2 * tm * ccap, 16))
    fields.append((2 * tm * ccap, 16))
    if stage is None:
        stage = _tt_stage_rv(nk, tm, ccap, lean, nth, tmd)
    fields.append((4 * (3 * tm * ccap if stage else 1), 16))
    fields.extend((4 * max(tm, tmd), 16) for _ in range(3))
    fields.append((16, 16))
    off = 0
    for sz, a in fields:
        off = al(off, a) + sz
    return al(off, 1024)


@cute.jit
def _tt_pow(v: Float32, e: Float32, precise) -> Float32:
    r = Float32(0.0)
    if v > Float32(0.0):
        if precise:
            r = cute.math.exp2(e * cute.math.log2(v))
        else:
            r = _pow_nonneg_fast(v, e)
    else:
        if e == Float32(0.0):
            r = Float32(1.0)
        else:
            if e < Float32(0.0):
                r = Float32(float("inf"))
    return r


@cute.jit
def _tt_env(d: Float32, rc: Float32, alpha: Float32, beta: Float32, precise) -> Float32:
    """The envelope (max(1 - (d / c)^alpha, 0))^beta for d < c (else 0), d / c through the hoisted rc = 1 / c."""
    x = d * rc
    env = Float32(0.0)
    if x < Float32(1.0):
        p = _tt_pow(x, alpha, False)
        v = cute.math.max(Float32(1.0) - p, Float32(0.0))
        env = _tt_pow(v, beta, precise)
    return env


@cute.jit
def _tt_bf4(pk, w: Int32):
    """Load four staged BF16 gate values and unpack each packed pair to exact FP32 with one shift and one mask."""
    kw = cute.make_tensor(pk + cute.assume(w, divby=2), cute.make_layout(2)).load()
    kf = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    kf[0] = kw[0] << 16
    kf[1] = kw[0] & Int32(-65536)
    kf[2] = kw[1] << 16
    kf[3] = kw[1] & Int32(-65536)
    return cute.recast_tensor(kf, Float32).load()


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
def _tt_load_rows_split(
    atom_cp,
    thr_cp,
    sX,
    mX,
    base: Int64,
    rstride: Int64,
    n: Int32,
    tidx: Int32,
    nth: cutlass.Constexpr,
):
    """_tt_load_rows over every thread of the CTA: thread t takes the copy partition of t % TT_CP and the row groups m of its half (nth // TT_CP groups of threads share the TT_CP-thread tiled copy)."""
    tXs = thr_cp.partition_D(sX)
    c8 = Int64((tidx % 16) * 8)
    rr = (tidx % TT_CP) // 16
    part = tidx // TT_CP
    NPART = nth // TT_CP
    for m in cutlass.range_constexpr(cute.size(tXs.shape[1])):
        if (m % NPART) == part:
            row = cute.math.min(rr + 16 * m, n - 1)
            off = base + Int64(row) * rstride + c8
            src = cute.make_tensor(
                mX.iterator + cute.assume(off, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            cute.copy(atom_cp, src, tXs[None, m, None])


@cute.jit
def _tt_qk(tidx: Int32, sQ, sK, tiled_mma, acc_S):
    """S = Q K^T over all staged columns into acc_S (the MMA role's fragment of the tile)."""
    thr_mma = tiled_mma.get_slice(tidx)
    tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
    ldsm = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
    )
    s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(tidx)
    s_thr_K = cute.make_tiled_copy_B(ldsm, tiled_mma).get_slice(tidx)
    tSsQ = s_thr_Q.partition_S(sQ)
    tSsK = s_thr_K.partition_S(sK)
    tSrQ_v = s_thr_Q.retile(tSrQ)
    tSrK_v = s_thr_K.retile(tSrK)
    acc_S.fill(0.0)
    NKS = cute.size(tSsQ.shape[2])
    cute.copy(s_thr_Q, tSsQ[None, None, 0], tSrQ_v[None, None, 0])
    cute.copy(s_thr_K, tSsK[None, None, 0], tSrK_v[None, None, 0])
    for kk in cutlass.range_constexpr(NKS):
        if kk < NKS - 1:
            cute.copy(s_thr_Q, tSsQ[None, None, kk + 1], tSrQ_v[None, None, kk + 1])
            cute.copy(s_thr_K, tSsK[None, None, kk + 1], tSrK_v[None, None, kk + 1])
        cute.gemm(tiled_mma, acc_S, tSrQ[None, None, kk], tSrK[None, None, kk], acc_S)


@cute.jit
def _tt_dense_pre(
    tidx: Int32,
    tm: cutlass.Constexpr,
    nk: cutlass.Constexpr,
    tiled_mma,
    sGR,
    sGC,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
    cm_ta: Float32,
    cm_tb: Float32,
    dBias,
    dTap,
):
    """The head-independent dense bias m (1 - env1(d)) / HARD / -inf and taper t1(d) of every score element this thread owns in the MMA fragment of S (the score epilogue's own element order), computed before S = Q K^T."""
    thr_mma = tiled_mma.get_slice(tidx)
    tScS = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((tm, nk))))
    b_mn = _mn_view(dBias)
    t_mn = _mn_view(dTap)
    tq = cute.arch.fmax(Float32(1.0) - cute.arch.rcp_approx(cm_ta), Float32(0.0))
    tthr = tq * tq * Float32(0.99)
    NR = cute.size(b_mn, mode=[0])
    NCS = cute.size(b_mn, mode=[1])
    for r in cutlass.range_constexpr(NR):
        row = tScS[r, 0][0]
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
            bva, bvb, tva, tvb = _dense_bias2x2v(
                rg[0], rg[1], rg[2], rg[3], kx, ky, kz, ks, ha1, be1, m2, cm_ta, cm_tb, tthr
            )
            b_mn[r, 2 * c2] = bva
            b_mn[r, 2 * c2 + 1] = bvb
            t_mn[r, 2 * c2] = tva
            t_mn[r, 2 * c2 + 1] = tvb


PV_KG = 2


@cute.jit
def _tt_pv_split(
    tidx: Int32,
    tm: cutlass.Constexpr,
    nk: cutlass.Constexpr,
    NMT: cutlass.Constexpr,
    tiled_mma_pv,
    sP,
    sP2,
    sV,
    sRedBase,
    sHm,
    nrow: Int32,
    r0: Int32,
    b: Int32,
    h: Int32,
    H: Int32,
    N: Int32,
    mO,
    mO32,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    sLv=None,
):
    """O = P_hi V + P_lo V over the key groups (warp group kg owns keys [kg nk / PV_KG, (kg + 1) nk / PV_KG)), then the group partials through shared memory (fixed group order) and coalesced o32 / o stores (times head_mask)."""
    NPV = NMT // PV_KG
    kg = tidx // NPV
    t2 = tidx % NPV
    thr = tiled_mma_pv.get_slice(t2)
    atom = _smem_atom_bf16_128()
    nks = nk // PV_KG
    sVt = cute.composition(sV, cute.make_ordered_layout((DH_, nk), order=(1, 0)))
    sP_sub = cute.make_tensor(sP.iterator, cute.tile_to_shape(atom, (tm, nks), (0, 1)))
    sV_sub = cute.make_tensor(sV.iterator, cute.tile_to_shape(atom, (nks, DH_), (0, 1)))
    sVt_sub = cute.composition(sV_sub, cute.make_ordered_layout((DH_, nks), order=(1, 0)))
    tOrPh = thr.make_fragment_A(thr.partition_A(sP_sub))
    tOrPl = thr.make_fragment_A(thr.partition_A(sP_sub))
    tOrVt = thr.make_fragment_B(thr.partition_B(sVt_sub))
    ldsm = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
    )
    ldsm_t = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
    )
    s_thr_P = cute.make_tiled_copy_A(ldsm, tiled_mma_pv).get_slice(t2)
    s_thr_V = cute.make_tiled_copy_B(ldsm_t, tiled_mma_pv).get_slice(t2)
    tOsPh = s_thr_P.partition_S(sP)
    tOsPl = s_thr_P.partition_S(sP2)
    tOsVt = s_thr_V.partition_S(sVt)
    tOrPh_v = s_thr_P.retile(tOrPh)
    tOrPl_v = s_thr_P.retile(tOrPl)
    tOrVt_v = s_thr_V.retile(tOrVt)
    acc_O = cute.make_rmem_tensor(thr.partition_shape_C((tm, DH_)), Float32)
    acc_O.fill(0.0)
    NKG = cute.size(tOrPh.shape[2])
    if const_expr(sLv is None):
        for g in cutlass.range_constexpr(PV_KG):
            if kg == g:
                k0 = g * NKG
                cute.copy(s_thr_P, tOsPh[None, None, k0], tOrPh_v[None, None, 0])
                if const_expr(TT_PLO):
                    cute.copy(s_thr_P, tOsPl[None, None, k0], tOrPl_v[None, None, 0])
                cute.copy(s_thr_V, tOsVt[None, None, k0], tOrVt_v[None, None, 0])
                for kk in cutlass.range_constexpr(NKG):
                    if kk < NKG - 1:
                        cute.copy(
                            s_thr_P, tOsPh[None, None, k0 + kk + 1], tOrPh_v[None, None, kk + 1]
                        )
                        if const_expr(TT_PLO):
                            cute.copy(
                                s_thr_P, tOsPl[None, None, k0 + kk + 1], tOrPl_v[None, None, kk + 1]
                            )
                        cute.copy(
                            s_thr_V, tOsVt[None, None, k0 + kk + 1], tOrVt_v[None, None, kk + 1]
                        )
                    cute.gemm(
                        tiled_mma_pv, acc_O, tOrPh[None, None, kk], tOrVt[None, None, kk], acc_O
                    )
                    if const_expr(TT_PLO):
                        cute.gemm(
                            tiled_mma_pv, acc_O, tOrPl[None, None, kk], tOrVt[None, None, kk], acc_O
                        )
    else:
        NB8 = nk // 8
        rhp = _mn_view(thr.partition_C(cute.make_identity_tensor((tm, DH_))))[0, 0][0] // 16
        lvk = cute.make_rmem_tensor(cute.make_layout(NKG), Int32)
        for g in cutlass.range_constexpr(PV_KG):
            if kg == g:
                k0 = g * NKG
                for kk in cutlass.range_constexpr(NKG):
                    lvk[kk] = sLv[rhp * NB8 + 2 * (k0 + kk)] | sLv[rhp * NB8 + 2 * (k0 + kk) + 1]
                for kk in cutlass.range_constexpr(NKG):
                    if lvk[kk] != 0:
                        cute.copy(s_thr_P, tOsPh[None, None, k0 + kk], tOrPh_v[None, None, kk])
                        if const_expr(TT_PLO):
                            cute.copy(s_thr_P, tOsPl[None, None, k0 + kk], tOrPl_v[None, None, kk])
                        cute.copy(s_thr_V, tOsVt[None, None, k0 + kk], tOrVt_v[None, None, kk])
                        cute.gemm(
                            tiled_mma_pv, acc_O, tOrPh[None, None, kk], tOrVt[None, None, kk], acc_O
                        )
                        if const_expr(TT_PLO):
                            cute.gemm(
                                tiled_mma_pv,
                                acc_O,
                                tOrPl[None, None, kk],
                                tOrVt[None, None, kk],
                                acc_O,
                            )
    cute.arch.barrier(barrier_id=1, number_of_threads=NMT)
    tOcO = _mn_view(thr.partition_C(cute.make_identity_tensor((tm, DH_))))
    acc_mn = _mn_view(acc_O)
    NRO = cute.size(acc_mn, mode=[0])
    NCO = cute.size(acc_mn, mode=[1])
    for r in cutlass.range_constexpr(NRO):
        row = tOcO[r, 0][0]
        for c2 in cutlass.range_constexpr(NCO // 2):
            col = tOcO[r, 2 * c2][1]
            off = (kg * tm + row) * DH_ + (col ^ ((row & 7) << 3))
            v2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            v2[0] = acc_mn[r, 2 * c2]
            v2[1] = acc_mn[r, 2 * c2 + 1]
            cute.make_tensor(sRedBase + cute.assume(off, divby=2), cute.make_layout(2)).store(
                v2.load()
            )
    cute.arch.barrier(barrier_id=1, number_of_threads=NMT)
    bN64 = Int64(b) * Int64(N)
    for it in cutlass.range_constexpr((tm * (DH_ // 4) + NMT - 1) // NMT):
        e = it * NMT + tidx
        row = e // (DH_ // 4)
        c4 = (e % (DH_ // 4)) * 4
        if (row < nrow) & (e < tm * (DH_ // 4)):
            sc = sHm[row]
            cs = c4 ^ ((row & 7) << 3)
            a4 = cute.make_tensor(
                sRedBase + cute.assume(row * DH_ + cs, divby=4), cute.make_layout(4)
            ).load()
            for g in cutlass.range_constexpr(1, PV_KG):
                a4 = (
                    a4
                    + cute.make_tensor(
                        sRedBase + cute.assume((g * tm + row) * DH_ + cs, divby=4),
                        cute.make_layout(4),
                    ).load()
                )
            ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            ov.store(a4 * sc)
            i = r0 + row
            o32b = ((bN64 + i) * H + h) * DH_ + c4
            obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + c4
            cute.make_tensor(mO32.iterator + cute.assume(o32b, divby=4), cute.make_layout(4)).store(
                ov.load()
            )
            ob = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
            ob.store(ov.load().to(cutlass.BFloat16))
            cute.make_tensor(mO.iterator + cute.assume(obb, divby=2), cute.make_layout(2)).store(
                cute.make_tensor(ob.iterator, cute.make_layout(2)).load()
            )
            cute.make_tensor(
                mO.iterator + cute.assume(obb + 2, divby=2), cute.make_layout(2)
            ).store(cute.make_tensor(ob.iterator + 2, cute.make_layout(2)).load())


@cute.jit
def _tt_attn(
    is_list: cutlass.Constexpr,
    tm: cutlass.Constexpr,
    tidx: Int32,
    r0: Int32,
    nrow: Int32,
    N: Int32,
    C: Int32,
    b: Int32,
    h: Int32,
    H: Int32,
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
    mV,
    vbase: Int64,
    v_sN: Int64,
    tcopy,
    atom_cp,
    alias_kv: cutlass.Constexpr,
    pre_qk: cutlass.Constexpr = False,
    acc_pre=None,
    dbias=None,
    dtap=None,
    pvs: cutlass.Constexpr = False,
    tiled_mma_pv=None,
    sRedBase=None,
    vdef: cutlass.Constexpr = False,
):
    """Warps 0-3 (2 row halves x 2 interleaved column halves): S = Q K^T over all nk staged columns, the smooth score epilogue (list: T cap(x) + log max(W, e^m) on pairs, -inf elsewhere; dense: t(d) cap(x) + bias), an exact softmax (row max / sum of the two column halves exchanged through smem, a fixed order), P to smem, O = P V, the o / o32 / lse stores."""
    NMT = 32 * (tm // 16) * nwn
    thr_mma = tiled_mma.get_slice(tidx)
    tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
    sVt = cute.composition(sV, cute.make_ordered_layout((DH_, nk), order=(1, 0)))
    tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))
    tOrP = thr_mma.make_fragment_A(thr_mma.partition_A(sP))
    tOrPl = thr_mma.make_fragment_A(thr_mma.partition_A(sPl))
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
    tOrPl_v = s_thr_Q.retile(tOrPl)
    if const_expr(pre_qk):
        acc_S = acc_pre
    else:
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
        if const_expr(alias_kv):
            cute.arch.barrier(barrier_id=1, number_of_threads=NMT)
            thr_v = tcopy.get_slice(tidx % TT_CP)
            if const_expr(NMT > TT_CP):
                if tidx < TT_CP:
                    _tt_load_rows(atom_cp, thr_v, sV, mV, vbase, v_sN, N, tidx)
            else:
                _tt_load_rows(atom_cp, thr_v, sV, mV, vbase, v_sN, N, tidx)
            cute.arch.cp_async_commit_group()
    tScS = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((tm, nk))))
    acc_S_mn = _mn_view(acc_S)
    NR = cute.size(acc_S_mn, mode=[0])
    NCS = cute.size(acc_S_mn, mode=[1])
    NWN = nwn
    NMT = 32 * (tm // 16) * nwn
    wn = (tScS[0, 0][1] // 8) % NWN
    scale2 = scale * Float32(LOG2E)
    ninf = Float32(float("-inf"))
    DSK = (not is_list) and (dbias is not None)
    ZSK = is_list or DSK
    NB8 = nk // 8
    lvm = cute.make_rmem_tensor(cute.make_layout(NCS // 2), Int32)
    sLv = None
    if const_expr(ZSK):
        sLv = cute.make_tensor(
            cute.recast_ptr(sSt.iterator + tm * NWN, dtype=Int32),
            cute.make_layout((tm // 16) * NB8),
        )
    if const_expr(is_list):
        LDW = nk + 8
        for c2 in cutlass.range_constexpr(NCS // 2):
            fl_ = Int32(0)
            for r in cutlass.range_constexpr(NR):
                row = tScS[r, 0][0]
                col = tScS[r, 2 * c2][1]
                wv2 = cute.make_tensor(
                    sW.iterator + cute.assume(row * LDW + col, divby=2), cute.make_layout(2)
                ).load()
                if (wv2[0] > Float32(0.0)) | (wv2[1] > Float32(0.0)):
                    fl_ = Int32(1)
            lvm[c2] = Int32(1) if cute.arch.vote_any_sync(fl_ != Int32(0)) else Int32(0)
            if tidx % 32 == 0:
                sLv[(tScS[0, 0][0] // 16) * NB8 + tScS[0, 2 * c2][1] // 8] = lvm[c2]
    for r in cutlass.range_constexpr(NR):
        row = tScS[r, 0][0]
        if const_expr(is_list):
            LDW = nk + 8
            for c2 in cutlass.range_constexpr(NCS // 2):
                col = tScS[r, 2 * c2][1]
                wv2 = cute.make_tensor(
                    sW.iterator + cute.assume(row * LDW + col, divby=2), cute.make_layout(2)
                ).load()
                tv2 = cute.make_tensor(
                    sT.iterator + cute.assume(row * LDW + col, divby=2), cute.make_layout(2)
                ).load()
                pvl = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                for e in cutlass.range_constexpr(2):
                    x2 = acc_S_mn[r, 2 * c2 + e] * scale2
                    z = tv2[e] * cut_cap2(x2)
                    zs = z if wv2[e] > Float32(0.0) else ninf
                    pl = Float32(0.0)
                    if lvm[c2] != Int32(0):
                        pl = cute.math.exp2(zs - Float32(32.0), fastmath=True) * cute.arch.fmax(
                            wv2[e], em
                        )
                    acc_S_mn[r, 2 * c2 + e] = pl
                    pvl[e] = pl
                cute.make_tensor(
                    sT.iterator + cute.assume(row * LDW + col, divby=2), cute.make_layout(2)
                ).store(pvl.load())
        else:
            if const_expr(dbias is not None):
                b_mn = _mn_view(dbias)
                t_mn = _mn_view(dtap)
                for c2 in cutlass.range_constexpr(NCS // 2):
                    col = tScS[r, 2 * c2][1]
                    xa = acc_S_mn[r, 2 * c2] * scale2
                    xb = acc_S_mn[r, 2 * c2 + 1] * scale2
                    acc_S_mn[r, 2 * c2] = t_mn[r, 2 * c2] * cut_cap2(xa) + b_mn[r, 2 * c2]
                    acc_S_mn[r, 2 * c2 + 1] = (
                        t_mn[r, 2 * c2 + 1] * cut_cap2(xb) + b_mn[r, 2 * c2 + 1]
                    )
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
    if const_expr(DSK):
        bmv = _mn_view(dbias)
        hard2 = Float32(HARD * LOG2E)
        for c2 in cutlass.range_constexpr(NCS // 2):
            fl_ = Int32(0)
            for r in cutlass.range_constexpr(NR):
                if (bmv[r, 2 * c2] > hard2) | (bmv[r, 2 * c2 + 1] > hard2):
                    fl_ = Int32(1)
            lvm[c2] = Int32(1) if cute.arch.vote_any_sync(fl_ != Int32(0)) else Int32(0)
            if tidx % 32 == 0:
                sLv[(tScS[0, 0][0] // 16) * NB8 + tScS[0, 2 * c2][1] // 8] = lvm[c2]
    anchor = Float32(32.0)
    for r in cutlass.range_constexpr(NR):
        row = tScS[r, 0][0]
        ps = Float32(0.0)
        for c2 in cutlass.range_constexpr(NCS // 2):
            for e in cutlass.range_constexpr(2):
                p = Float32(0.0)
                if const_expr(is_list):
                    p = acc_S_mn[r, 2 * c2 + e]
                elif const_expr(DSK):
                    if lvm[c2] != 0:
                        p = cute.math.exp2(acc_S_mn[r, 2 * c2 + e] - anchor, fastmath=True)
                else:
                    p = cute.math.exp2(acc_S_mn[r, 2 * c2 + e] - anchor, fastmath=True)
                ps = ps + p
                acc_S_mn[r, 2 * c2 + e] = p
        ps = ps + cute.arch.shuffle_sync_bfly(ps, offset=1)
        ps = ps + cute.arch.shuffle_sync_bfly(ps, offset=2)
        if tidx % 4 == 0:
            sSt[row * NWN + wn] = ps
    if const_expr(is_list and alias_kv and pre_qk):
        cute.arch.cp_async_wait_group(0)
    cute.arch.barrier(barrier_id=1, number_of_threads=NMT)
    sP32 = cute.recast_tensor(sP, Int32)
    sPl32 = cute.recast_tensor(sPl, Int32)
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
        if (row < nrow) & (tidx % 4 == 0) & (wn == 0):
            mLSE[(Int64(b) * H + h) * Int64(N) + r0 + row] = lse * sHm[row]
        if const_expr(is_list):
            if (tidx % 4 == 0) & (wn == 0):
                sRow[row] = inv
        for c2 in cutlass.range_constexpr(NCS // 2):
            col = tScS[r, 2 * c2][1]
            phi = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
            plo = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
            for e in cutlass.range_constexpr(2):
                pn = acc_S_mn[r, 2 * c2 + e] * inv
                ph = pn.to(cutlass.BFloat16)
                phi[e] = ph
                if const_expr(TT_PLO):
                    plo[e] = (pn - ph.to(Float32)).to(cutlass.BFloat16)
            sP32[row, col // 2] = cute.recast_tensor(phi, Int32)[0]
            if const_expr(TT_PLO):
                sPl32[row, col // 2] = cute.recast_tensor(plo, Int32)[0]
    cute.arch.barrier(barrier_id=1, number_of_threads=NMT)
    if const_expr(alias_kv and not pre_qk):
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier(barrier_id=1, number_of_threads=NMT)
    if const_expr(NMT < nth):
        cute.arch.barrier_arrive(barrier_id=2, number_of_threads=nth, aligned=False)
    if const_expr(vdef):
        cute.arch.barrier(barrier_id=6, number_of_threads=nth)
    if const_expr(pvs):
        _tt_pv_split(
            tidx,
            tm,
            nk,
            NMT,
            tiled_mma_pv,
            sP,
            sPl,
            sV,
            sRedBase,
            sHm,
            nrow,
            r0,
            b,
            h,
            H,
            N,
            mO,
            mO32,
            o_sP,
            o_sN,
            o_sH,
            sLv,
        )
    else:
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((tm, DH_)), Float32)
        acc_O.fill(0.0)
        NKP = cute.size(tOsP.shape[2])
        if const_expr(ZSK):
            rh_ = tScS[0, 0][0] // 16
            for kk in cutlass.range_constexpr(NKP):
                if (sLv[rh_ * NB8 + 2 * kk] | sLv[rh_ * NB8 + 2 * kk + 1]) != Int32(0):
                    cute.copy(s_thr_Q, tOsP[None, None, kk], tOrP_v[None, None, kk])
                    if const_expr(TT_PLO):
                        cute.copy(s_thr_Q, tOsPl[None, None, kk], tOrPl_v[None, None, kk])
                    cute.copy(s_thr_V, tOsVt[None, None, kk], tOrVt_v[None, None, kk])
                    cute.gemm(tiled_mma, acc_O, tOrP[None, None, kk], tOrVt[None, None, kk], acc_O)
                    if const_expr(TT_PLO):
                        cute.gemm(
                            tiled_mma, acc_O, tOrPl[None, None, kk], tOrVt[None, None, kk], acc_O
                        )
        else:
            cute.copy(s_thr_Q, tOsP[None, None, 0], tOrP_v[None, None, 0])
            if const_expr(TT_PLO):
                cute.copy(s_thr_Q, tOsPl[None, None, 0], tOrPl_v[None, None, 0])
            cute.copy(s_thr_V, tOsVt[None, None, 0], tOrVt_v[None, None, 0])
            for kk in cutlass.range_constexpr(NKP):
                if kk < NKP - 1:
                    cute.copy(s_thr_Q, tOsP[None, None, kk + 1], tOrP_v[None, None, kk + 1])
                    if const_expr(TT_PLO):
                        cute.copy(s_thr_Q, tOsPl[None, None, kk + 1], tOrPl_v[None, None, kk + 1])
                    cute.copy(s_thr_V, tOsVt[None, None, kk + 1], tOrVt_v[None, None, kk + 1])
                cute.gemm(tiled_mma, acc_O, tOrP[None, None, kk], tOrVt[None, None, kk], acc_O)
                if const_expr(TT_PLO):
                    cute.gemm(tiled_mma, acc_O, tOrPl[None, None, kk], tOrVt[None, None, kk], acc_O)
        acc_O_mn = _mn_view(acc_O)
        tOcO = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((tm, DH_))))
        NCO = cute.size(acc_O_mn, mode=[1])
        bN64 = Int64(b) * Int64(N)
        for r in cutlass.range_constexpr(NR):
            rr = tOcO[r, 0][0]
            i = r0 + rr
            if rr < nrow:
                hm = sHm[rr]
                sc = hm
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


@cute.kernel
def _tiny_kernel(
    N: Int32,
    C: Int32,
    P: Int32,
    H: Int32,
    HL: Int32,
    rt: Int32,
    NQT: Int32,
    rHL: Float32,
    rNQT: Float32,
    far: Float32,
    q_sP: Int64,
    q_sH: Int64,
    q_sN: Int64,
    pQ: cute.Pointer,
    pDist: cute.Pointer,
    pHm: cute.Pointer,
    pParams: cute.Pointer,
    pCol: cute.Pointer,
    pGq: cute.Pointer,
    pGk: cute.Pointer,
    pK: cute.Pointer,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    k_sP: Int64,
    k_sH: Int64,
    k_sN: Int64,
    pV: cute.Pointer,
    v_sP: Int64,
    v_sH: Int64,
    v_sN: Int64,
    pDisp: cute.Pointer,
    rtd: Int32,
    NQTD: Int32,
    rHD: Float32,
    rNQTD: Float32,
    pRP: cute.Pointer,
    pSid: cute.Pointer,
    pAmask: cute.Pointer,
    pPos: cute.Pointer,
    pO: cute.Pointer,
    pO32: cute.Pointer,
    pD: cute.Pointer,
    pLSE: cute.Pointer,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    scale: Float32,
    sw: Float32,
    sinv: Float32,
    cubic: Float32,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    sP_layout: cute.ComposedLayout,
    tiled_mma: cute.TiledMma,
    sQd_layout: cute.ComposedLayout,
    sPd_layout: cute.ComposedLayout,
    tiled_mma_d: cute.TiledMma,
    tiled_mma_pv: cute.TiledMma,
    tiled_mma_pvd: cute.TiledMma,
    tcopy: cute.TiledCopy,
    atom_cp: cute.CopyAtom,
    Smem: cutlass.Constexpr,
    nk: cutlass.Constexpr,
    tm: cutlass.Constexpr,
    nth: cutlass.Constexpr,
    nwn: cutlass.Constexpr,
    ccap: cutlass.Constexpr,
    tmd: cutlass.Constexpr,
    nwnd: cutlass.Constexpr,
    lean: cutlass.Constexpr = False,
    qkf: cutlass.Constexpr = False,
    qkfrow: cutlass.Constexpr = False,
    ovl: cutlass.Constexpr = False,
    pvs: cutlass.Constexpr = False,
    precise_env: cutlass.Constexpr = False,
):
    mQ = cute.make_tensor(pQ, cute.make_layout(1 << 30))
    mDist = cute.make_tensor(pDist, cute.make_layout(1 << 30))
    mHm = cute.make_tensor(pHm, cute.make_layout(1 << 30))
    mParams = cute.make_tensor(pParams, cute.make_layout(1 << 30))
    mCol = cute.make_tensor(pCol, cute.make_layout(1 << 30))
    mGq = cute.make_tensor(pGq, cute.make_layout(1 << 30))
    mGk = cute.make_tensor(pGk, cute.make_layout(1 << 30))
    mK = cute.make_tensor(pK, cute.make_layout(1 << 30))
    mV = cute.make_tensor(pV, cute.make_layout(1 << 30))
    mDisp = cute.make_tensor(pDisp, cute.make_layout(1 << 30))
    mRP = cute.make_tensor(pRP, cute.make_layout(1 << 30))
    mSid = cute.make_tensor(pSid, cute.make_layout(1 << 30))
    mAmask = cute.make_tensor(pAmask, cute.make_layout(1 << 30))
    mPos = cute.make_tensor(pPos, cute.make_layout(1 << 30))
    mO = cute.make_tensor(pO, cute.make_layout(1 << 30))
    mO32 = cute.make_tensor(pO32, cute.make_layout(1 << 30))
    mD = cute.make_tensor(pD, cute.make_layout(1 << 30))
    mLSE = cute.make_tensor(pLSE, cute.make_layout(1 << 30))
    tidx, _, _ = cute.arch.thread_idx()
    lin, _, _ = cute.arch.block_idx()
    nw = nth // 32
    wid = tidx // 32
    lane = tidx % 32
    HD = H - HL
    nl = P * NQT * HL
    is_list = lin < nl
    h = Int32(0)
    t = Int32(0)
    b = Int32(0)
    r0 = Int32(0)
    nrow = Int32(0)
    if is_list:
        t, h = _tt_divmod(lin, HL, rHL)
        b, tq = _tt_divmod(t, NQT, rNQT)
        r0 = tq * rt
        nrow = cute.math.min(N - r0, rt)
    else:
        dl = lin - nl
        t, hd = _tt_divmod(dl, HD, rHD)
        h = HL + hd
        b, tq = _tt_divmod(t, NQTD, rNQTD)
        r0 = tq * rtd
        nrow = cute.math.min(N - r0, rtd)
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Smem)
    sQ = st.sQ.get_tensor(sQ_layout)
    sK = st.sK.get_tensor(sK_layout)
    alias_kv = (nk > 128) or lean
    if const_expr(alias_kv):
        sV = sK
    else:
        sV = st.sV.get_tensor(sK_layout)
    sepg = (tm == 16) and (nk <= 128) and (not lean)
    LDW = nk + 8
    goff = 2 * tm * LDW if sepg else 0
    sU = st.sU.get_tensor(cute.make_layout(2 * tm * LDW))
    sW = cute.make_tensor(sU.iterator, cute.make_layout((tm, nk), stride=(LDW, 1)))
    sT = cute.make_tensor(sU.iterator + tm * LDW, cute.make_layout((tm, nk), stride=(LDW, 1)))
    pGb = cute.recast_ptr(sU.iterator + goff, dtype=cutlass.BFloat16)
    sGq = cute.make_tensor(pGb, cute.make_layout((tm, NB_), stride=(NB_, 1)))
    sGk = cute.make_tensor(pGb + tm * NB_, cute.make_layout((nk, GKL), stride=(GKL, 1)))
    pGq = cute.recast_ptr(sGq.iterator, dtype=Int32)
    pGk = cute.recast_ptr(sGk.iterator, dtype=Int32)
    sDt = st.sDt.get_tensor(cute.make_layout(tm * ccap))
    sWi = st.sWi.get_tensor(cute.make_layout(tm * ccap))
    sJ = st.sJ.get_tensor(cute.make_layout(tm * ccap))
    sCs = st.sCs.get_tensor(cute.make_layout(tm * ccap))
    stage_rv = _tt_stage_rv(nk, tm, ccap, lean, nth, tmd)
    NMT0 = 32 * (tm // 16) * nwn
    QKF_ROW0 = qkfrow and (tm == 16) and (2 * NMT0 == nth) and (nw == tm)
    PFD = (not stage_rv) and (tm == nw) and QKF_ROW0
    _roww0 = sepg and (not qkf) and (not ovl)
    _rowwl0 = lean and (not qkf) and (not ovl) and (NMT0 == nth)
    _rowweigh0 = _roww0 or _rowwl0 or ((nk > 128) and (ccap <= 128))
    KMMA = alias_kv and (not _rowweigh0) and (NMT0 == TT_CP) and (not qkf)
    VDEF = (not alias_kv) and (nk >= 128) and (NMT0 < nth) and (nth - NMT0 >= TT_CP)
    if const_expr(stage_rv):
        sRv = st.sRv.get_tensor(cute.make_layout((3, tm * ccap), stride=(tm * ccap, 1)))
    else:
        sRv = st.sRv.get_tensor(cute.make_layout((3, 1), stride=(0, 1)))
    sGC = cute.make_tensor(sWi.iterator, cute.make_layout(4 * nk))
    sGR = cute.make_tensor(sWi.iterator + 4 * nk, cute.make_layout(max(tm, tmd) * 4))
    sRow = st.sRow.get_tensor(cute.make_layout(tm))
    sLive = st.sLive.get_tensor(cute.make_layout(tm))
    sHm = st.sHm.get_tensor(cute.make_layout(max(tm, tmd)))
    _sFlag = st.sFlag.get_tensor(cute.make_layout(4))
    sP = st.sDt.get_tensor(sP_layout, dtype=cutlass.BFloat16)
    pPl = cute.recast_ptr(sDt.iterator, dtype=cutlass.BFloat16) + tm * nk
    sPl = cute.make_tensor(pPl, sP_layout)
    sSt = cute.make_tensor(sDt.iterator + tm * nk, cute.make_layout(2 * tm * nwn))
    if const_expr(tmd != tm):
        pUb = cute.recast_ptr(sU.iterator, dtype=cutlass.BFloat16)
        sQd = cute.make_tensor(pUb, sQd_layout)
        sPd = cute.make_tensor(pUb + tmd * DH_, sPd_layout)
        sPld = st.sDt.get_tensor(sPd_layout, dtype=cutlass.BFloat16)
        sStd = cute.make_tensor(
            cute.recast_ptr(pUb + tmd * DH_ + tmd * nk, dtype=Float32),
            cute.make_layout(2 * tmd * nwnd),
        )
    else:
        sQd = sQ
        sPd = sP
        sPld = sPl
        sStd = sSt
    thr_cp = tcopy.get_slice(tidx % TT_CP)
    bN64 = Int64(b) * Int64(N)
    hlw = Float32(0.0)
    if lane < nrow:
        hlw = mHm[(bN64 + r0 + lane) * H + h]
    gbase = (bN64 + Int64(r0)) * Int64(C)
    NCB = ccap // 32
    dv = cute.make_rmem_tensor(cute.make_layout(tm * ccap // nth), Float32)
    if is_list:
        for u in cutlass.range_constexpr(tm * ccap // nth):
            rl = wid + nw * (u // NCB)
            c = 32 * (u % NCB) + lane
            idx = rl * C + c
            dv[u] = far
            if (rl < nrow) & (c < C):
                dv[u] = mDist[gbase + idx]
    alive = cute.arch.vote_any_sync(hlw != Float32(0.0))
    if alive:
        if tidx < TT_CP:
            if const_expr(tmd != tm):
                if is_list:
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
                else:
                    _tt_load_rows(
                        atom_cp,
                        thr_cp,
                        sQd,
                        mQ,
                        Int64(b) * q_sP + Int64(h) * q_sH + Int64(r0) * q_sN,
                        q_sN,
                        nrow,
                        tidx,
                    )
            else:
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
        cute.arch.cp_async_commit_group()
        hmv = Float32(0.0)
        if tidx < max(tm, tmd):
            if r0 + tidx < N:
                hmv = mHm[(bN64 + r0 + tidx) * H + h]
        rp0 = Int32(0)
        rp1 = Int32(0)
        if not is_list:
            rpt = b * ((N + 127) // 128 + 1) + r0 // 128
            rp1 = mRP[rpt + 1]
            rp0 = mRP[rpt]
        c0 = mParams[0]
        a0 = mParams[1]
        be0 = mParams[2]
        mm = mParams[3]
        dl_ = mParams[CM_DELTA_IDX]
        dc1 = mParams[4]
        pa1 = mParams[5]
        be1 = mParams[6]
        pm1 = mParams[7]
        _nslot = nrow * C
        _rC = Float32(1.0) / C.to(Float32)
        pfx = Float32(0.0)
        pfy = Float32(0.0)
        pfz = Float32(0.0)
        if is_list:
            for it in cutlass.range_constexpr((tm * 8 + nth - 1) // nth):
                e = it * nth + tidx
                if e < tm * 8:
                    rl = e // 8
                    q8 = e - rl * 8
                    if rl < nrow:
                        off = (
                            Int64(b) * gq_sP
                            + Int64(r0 + rl) * gq_sN
                            + Int64(h) * gq_sH
                            + Int64(q8 * 8)
                        )
                        cute.copy(
                            atom_cp,
                            cute.make_tensor(
                                mGq.iterator + cute.assume(off, divby=8),
                                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                            ),
                            cute.make_tensor(
                                sGq.iterator + cute.assume(rl * NB_ + q8 * 8, divby=8),
                                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                            ),
                        )
            for it in cutlass.range_constexpr((nk * 8 + nth - 1) // nth):
                e = it * nth + tidx
                if e < nk * 8:
                    jl = e // 8
                    q8 = e - jl * 8
                    if jl < N:
                        off = (
                            Int64(b) * gk_sP + Int64(jl) * gk_sN + Int64(h) * gk_sH + Int64(q8 * 8)
                        )
                        cute.copy(
                            atom_cp,
                            cute.make_tensor(
                                mGk.iterator + cute.assume(off, divby=8),
                                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                            ),
                            cute.make_tensor(
                                sGk.iterator + cute.assume(jl * GKL + q8 * 8, divby=8),
                                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                            ),
                        )
            cute.arch.cp_async_commit_group()
            jv = cute.make_rmem_tensor(cute.make_layout(tm * ccap // nth), Int32)
            rv = cute.make_rmem_tensor(
                cute.make_layout((3, (tm * ccap // nth)), stride=(1, 3)), Float32
            )
            for u in cutlass.range_constexpr(tm * ccap // nth):
                rl = wid + nw * (u // NCB)
                c = 32 * (u % NCB) + lane
                idx = rl * C + c
                jv[u] = Int32(-1)
                if dv[u] < far:
                    jv[u] = mCol[gbase + idx]
                    if const_expr(stage_rv):
                        for e in cutlass.range_constexpr(3):
                            rv[e, u] = mDisp[(gbase + idx) * 3 + e]
            if const_expr(KMMA):
                if tidx < TT_CP:
                    _tt_load_rows(
                        atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx
                    )
            else:
                _tt_load_rows_split(
                    atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx, nth
                )
            if const_expr((not alias_kv) and (not VDEF)):
                _tt_load_rows_split(
                    atom_cp, thr_cp, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx, nth
                )
            cute.arch.cp_async_commit_group()
            rc0s = Float32(1.0) / c0
            evv = cute.make_rmem_tensor(cute.make_layout(tm * ccap // nth), Float32)
            for u in cutlass.range_constexpr(tm * ccap // nth):
                evv[u] = Float32(0.0)
                if dv[u] < far:
                    evv[u] = _tt_env(dv[u], rc0s, a0, be0, precise_env)
            if const_expr(stage_rv):
                for u in cutlass.range_constexpr(tm * ccap // nth):
                    rl = wid + nw * (u // NCB)
                    c = 32 * (u % NCB) + lane
                    if dv[u] < far:
                        for e in cutlass.range_constexpr(3):
                            sRv[e, rl * C + c] = rv[e, u]
            for rr in cutlass.range_constexpr(tm // nw):
                rl = wid + nw * rr
                nin = Int32(0)
                for u in cutlass.range_constexpr(NCB):
                    ui = rr * NCB + u
                    jr = cute.math.max(cute.math.min(jv[ui], N - 1), Int32(-1))
                    f = (jr >= Int32(0)) & (evv[ui] > Float32(0.0))
                    msk = cute.arch.vote_ballot_sync(f)
                    if f:
                        pk = rl * C + nin + cute.arch.popc(msk & cute.arch.lanemask_lt())
                        sJ[pk] = jr.to(Int16)
                        sDt[pk] = dv[ui]
                        sWi[pk] = evv[ui]
                        sCs[pk] = Int32(u * 32 + lane).to(Int16)
                    nin = nin + cute.arch.popc(msk)
                if lane == 0:
                    sLive[rl] = nin
            if const_expr(PFD):
                cute.arch.sync_warp()
                if (wid < nrow) & (lane < nin):
                    pfx, pfy, pfz = _tt_disp3(wid * C + lane, wid, gbase, C, sCs, mDisp)
            if const_expr(sepg):
                z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                z4.fill(0.0)
                for e in cutlass.range((2 * tm * LDW // 4 + nth - 1) // nth, unroll=1):
                    ee = e * nth + tidx
                    if ee < 2 * tm * LDW // 4:
                        cute.make_tensor(
                            sU.iterator + cute.assume(4 * ee, divby=4), cute.make_layout(4)
                        ).store(z4.load())
            cute.arch.cp_async_wait_group(1)
        else:
            ic1 = Float32(1.0) / dc1
            if tidx < tmd:
                i = r0 + tidx
                ic = cute.math.min(i, N - 1)
                sv = Int32(-2).bitcast(Float32)
                if i < N:
                    si = mSid[bN64 + ic]
                    if (mAmask[bN64 + ic] != 0) & (si >= 0):
                        sv = si.bitcast(Float32)
                for e in cutlass.range_constexpr(3):
                    sGR[tidx * 4 + e] = mPos[(bN64 + ic) * 3 + e] * ic1
                sGR[tidx * 4 + 3] = sv
            if (tidx >= tmd) & (tidx < tmd + nk):
                j = tidx - tmd
                jc = cute.math.min(j, N - 1)
                sv = Int32(-1).bitcast(Float32)
                if j < N:
                    sj = mSid[bN64 + jc]
                    if (mAmask[bN64 + jc] != 0) & (sj >= 0):
                        sv = sj.bitcast(Float32)
                for e in cutlass.range_constexpr(3):
                    sGC[e * nk + j] = mPos[(bN64 + jc) * 3 + e] * ic1
                sGC[3 * nk + j] = sv
            if const_expr(nth >= 2 * TT_CP):
                if tidx >= TT_CP:
                    if (rp1 - rp0) > Int32(0):
                        thr_k = tcopy.get_slice(tidx - TT_CP)
                        _tt_load_rows(
                            atom_cp,
                            thr_k,
                            sK,
                            mK,
                            Int64(b) * k_sP + Int64(h) * k_sH,
                            k_sN,
                            N,
                            tidx - TT_CP,
                        )
                        if const_expr(not alias_kv):
                            _tt_load_rows(
                                atom_cp,
                                thr_k,
                                sV,
                                mV,
                                Int64(b) * v_sP + Int64(h) * v_sH,
                                v_sN,
                                N,
                                tidx - TT_CP,
                            )
                cute.arch.cp_async_commit_group()
        cute.arch.barrier()
        if tidx < max(tm, tmd):
            sHm[tidx] = hmv
        rpn = rp1 - rp0
        rdl = cute.arch.rcp_approx(dl_)
        tb0 = Float32(1.0) - c0 * rdl
        _rc0 = Float32(1.0) / c0
        em = cute.math.exp2(mm * Float32(LOG2E), fastmath=True)
        ha1 = pa1 * Float32(0.5)
        m2 = pm1 * Float32(LOG2E)
        cm_ta = dc1 * rdl
        cm_tb = Float32(1.0) - cm_ta
        NMT = 32 * (tm // 16) * nwn
        NMTD = 32 * (tmd // 16) * nwnd
        OVL = ovl
        QKF = qkf
        QKF_ROW = qkfrow and (tm == 16) and (2 * NMT == nth) and (nw == tm)
        VOFF = QKF_ROW and (nth - NMT >= TT_CP)
        ROWW = sepg and (not QKF) and (not OVL)
        ROWW_L = lean and (not QKF) and (not OVL) and (NMT == nth)
        ROWW_W = ROWW or ROWW_L
        ROWWEIGH = ROWW_W or ((nk > 128) and (ccap <= 128))
        NNT = nth - NMT
        PS_W0 = NMT // 32 if OVL else 0
        PS_WS = NNT // 32 if OVL else nw
        PS_NR = (tm + PS_WS - 1) // PS_WS if OVL else tm // nw
        accS = cute.make_rmem_tensor(tiled_mma.get_slice(tidx).partition_shape_C((tm, nk)), Float32)
        fl = Int32(0)
        fd = Int32(0)
        if is_list:
            fl = Int32(1)
        else:
            if rpn > 0:
                fd = Int32(1)
        if const_expr(nth < 2 * TT_CP):
            if fd != 0:
                if tidx < TT_CP:
                    _tt_load_rows(
                        atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx
                    )
                    if const_expr(not alias_kv):
                        _tt_load_rows(
                            atom_cp,
                            thr_cp,
                            sV,
                            mV,
                            Int64(b) * v_sP + Int64(h) * v_sH,
                            v_sN,
                            N,
                            tidx,
                        )
                cute.arch.cp_async_commit_group()
        if fl != 0:
            for rr in cutlass.range(tm // nw, unroll=1):
                rl = wid + nw * rr
                nin = sLive[rl]
                if rl < nrow:
                    if const_expr(ROWWEIGH):
                        cute.arch.sync_warp()
                        for it in cutlass.range((nin + 31) // 32, unroll=1):
                            c = it * 32 + lane
                            if c < nin:
                                _tt_weigh_img(
                                    rl * C + c,
                                    rl,
                                    gbase,
                                    C,
                                    sCs,
                                    sJ,
                                    sDt,
                                    sWi,
                                    sRv,
                                    mDisp,
                                    stage_rv,
                                    lean,
                                    ccap > 96,
                                    rdl,
                                    tb0,
                                    sw,
                                    sinv,
                                    pGq,
                                    pGk,
                                    mm,
                                )
                        cute.arch.sync_warp()
                    if const_expr(ROWW):
                        _tt_fold_row(rl, nin, lane, C, sJ, sWi, sDt, sW, sT)
            if const_expr(not KMMA):
                cute.arch.cp_async_wait_group(0)
        if const_expr(not ROWW_W):
            cute.arch.barrier()
        if fl != 0:
            if const_expr(QKF):
                if tidx < NMT:
                    if const_expr(KMMA):
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier(barrier_id=3, number_of_threads=NMT)
                    _tt_qk(tidx, sQ, sK, tiled_mma, accS)
                    if const_expr(alias_kv):
                        if const_expr(VOFF):
                            cute.arch.barrier_arrive(
                                barrier_id=4, number_of_threads=nth, aligned=False
                            )
                        else:
                            cute.arch.barrier(barrier_id=3, number_of_threads=NMT)
                            thr_v = tcopy.get_slice(tidx % TT_CP)
                            if tidx < TT_CP:
                                _tt_load_rows(
                                    atom_cp,
                                    thr_v,
                                    sV,
                                    mV,
                                    Int64(b) * v_sP + Int64(h) * v_sH,
                                    v_sN,
                                    N,
                                    tidx,
                                )
                            cute.arch.cp_async_commit_group()
            qrl = wid
            if const_expr(QKF_ROW):
                if qrl < nrow:
                    nin = sLive[qrl]
                    if const_expr(PFD):
                        if lane < nin:
                            _tt_weigh_img(
                                qrl * C + lane,
                                qrl,
                                gbase,
                                C,
                                sCs,
                                sJ,
                                sDt,
                                sWi,
                                sRv,
                                mDisp,
                                stage_rv,
                                lean,
                                ccap > 96,
                                rdl,
                                tb0,
                                sw,
                                sinv,
                                pGq,
                                pGk,
                                mm,
                                True,
                                pfx,
                                pfy,
                                pfz,
                            )
                        for it in cutlass.range(1, (nin + 31) // 32, unroll=1):
                            c = it * 32 + lane
                            if c < nin:
                                _tt_weigh_img(
                                    qrl * C + c,
                                    qrl,
                                    gbase,
                                    C,
                                    sCs,
                                    sJ,
                                    sDt,
                                    sWi,
                                    sRv,
                                    mDisp,
                                    stage_rv,
                                    lean,
                                    ccap > 96,
                                    rdl,
                                    tb0,
                                    sw,
                                    sinv,
                                    pGq,
                                    pGk,
                                    mm,
                                )
                    else:
                        for it in cutlass.range((nin + 31) // 32, unroll=1):
                            c = it * 32 + lane
                            if c < nin:
                                _tt_weigh_img(
                                    qrl * C + c,
                                    qrl,
                                    gbase,
                                    C,
                                    sCs,
                                    sJ,
                                    sDt,
                                    sWi,
                                    sRv,
                                    mDisp,
                                    stage_rv,
                                    lean,
                                    ccap > 96,
                                    rdl,
                                    tb0,
                                    sw,
                                    sinv,
                                    pGq,
                                    pGk,
                                    mm,
                                )
            if const_expr((not ROWWEIGH) and (not QKF_ROW)):
                lv = Int32(0)
                if lane < tm:
                    lv = sLive[lane]
                incl = lv
                for o in cutlass.range_constexpr(5):
                    nb = cute.arch.shuffle_sync_up(incl, offset=1 << o)
                    if lane >= (1 << o):
                        incl = incl + nb
                excl = incl - lv
                tot = cute.arch.shuffle_sync(incl, tm - 1)
                for it in cutlass.range((tot + nth - 1) // nth, unroll=1):
                    e = it * nth + tidx
                    ec = cute.math.min(e, tot - 1)
                    rl = Int32(0)
                    for sb in cutlass.range_constexpr((tm - 1).bit_length()):
                        cand = rl + Int32((tm // 2) >> sb)
                        if cute.arch.shuffle_sync(excl, cand) <= ec:
                            rl = cand
                    base = cute.arch.shuffle_sync(excl, rl)
                    if e < tot:
                        pk = rl * C + (e - base)
                        _tt_weigh_img(
                            pk,
                            rl,
                            gbase,
                            C,
                            sCs,
                            sJ,
                            sDt,
                            sWi,
                            sRv,
                            mDisp,
                            stage_rv,
                            lean,
                            ccap > 96,
                            rdl,
                            tb0,
                            sw,
                            sinv,
                            pGq,
                            pGk,
                            mm,
                        )
            if const_expr(QKF and alias_kv and VOFF):
                if tidx >= NMT:
                    cute.arch.barrier(barrier_id=4, number_of_threads=nth)
                    thr_v = tcopy.get_slice((tidx - NMT) % TT_CP)
                    if tidx - NMT < TT_CP:
                        _tt_load_rows(
                            atom_cp,
                            thr_v,
                            sV,
                            mV,
                            Int64(b) * v_sP + Int64(h) * v_sH,
                            v_sN,
                            N,
                            tidx - NMT,
                        )
                    cute.arch.cp_async_commit_group()
            if const_expr(alias_kv and not OVL and not QKF):
                if tidx < NMT:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier(barrier_id=3, number_of_threads=NMT)
                    _tt_qk(tidx, sQ, sK, tiled_mma, accS)
                    cute.arch.barrier(barrier_id=3, number_of_threads=NMT)
                    thr_v = tcopy.get_slice(tidx % TT_CP)
                    if tidx < TT_CP:
                        _tt_load_rows(
                            atom_cp, thr_v, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx
                        )
                    cute.arch.cp_async_commit_group()
        if const_expr(not ROWW):
            cute.arch.barrier()
        if fl != 0:
            if const_expr(OVL):
                if tidx < NMT:
                    _tt_qk(tidx, sQ, sK, tiled_mma, accS)
                    cute.arch.barrier(barrier_id=3, number_of_threads=NMT)
                    thr_v = tcopy.get_slice(tidx % TT_CP)
                    if tidx < TT_CP:
                        _tt_load_rows(
                            atom_cp, thr_v, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx
                        )
                    cute.arch.cp_async_commit_group()
                else:
                    if const_expr(not sepg):
                        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        z4.fill(0.0)
                        for e in cutlass.range((2 * tm * LDW // 4 + NNT - 1) // NNT, unroll=1):
                            q4 = e * NNT + (tidx - NMT)
                            if q4 < 2 * tm * LDW // 4:
                                cute.make_tensor(
                                    sU.iterator + cute.assume(q4 * 4, divby=4), cute.make_layout(4)
                                ).store(z4.load())
                        cute.arch.barrier(barrier_id=5, number_of_threads=NNT)
            ps_on = (tidx >= NMT) if const_expr(OVL) else (tidx >= Int32(0))
            if const_expr(ROWW):
                ps_on = tidx < Int32(0)
            if ps_on:
                for rr in cutlass.range(PS_NR, unroll=1):
                    rl = (wid - PS_W0) + PS_WS * rr
                    if const_expr((not OVL) and (not sepg)):
                        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        z4.fill(0.0)
                        for e in cutlass.range_constexpr((LDW // 4 + 31) // 32):
                            q4 = e * 32 + lane
                            if q4 < LDW // 4:
                                cute.make_tensor(
                                    sW.iterator + cute.assume(rl * LDW + 4 * q4, divby=4),
                                    cute.make_layout(4),
                                ).store(z4.load())
                                cute.make_tensor(
                                    sT.iterator + cute.assume(rl * LDW + 4 * q4, divby=4),
                                    cute.make_layout(4),
                                ).store(z4.load())
                        cute.arch.sync_warp()
                    if rl < nrow:
                        _tt_fold_row(rl, sLive[rl], lane, C, sJ, sWi, sDt, sW, sT)
        dsh = tiled_mma_d.get_slice(tidx).partition_shape_C((tmd, nk))
        dBias = cute.make_rmem_tensor(dsh, Float32)
        dTap = cute.make_rmem_tensor(dsh, Float32)
        if not is_list:
            if fd != 0:
                if tidx < NMTD:
                    _tt_dense_pre(
                        tidx,
                        tmd,
                        nk,
                        tiled_mma_d,
                        sGR,
                        sGC,
                        ha1,
                        be1,
                        m2,
                        cm_ta,
                        cm_tb,
                        dBias,
                        dTap,
                    )
        if const_expr(alias_kv):
            if is_list:
                if fl == 0:
                    cute.arch.cp_async_wait_group(0)
                else:
                    if const_expr(QKF and VOFF):
                        if tidx >= NMT:
                            cute.arch.cp_async_wait_group(0)
            else:
                cute.arch.cp_async_wait_group(0)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if is_list:
            if fl != 0:
                if tidx < NMT:
                    _tt_attn(
                        True,
                        tm,
                        tidx,
                        r0,
                        nrow,
                        N,
                        C,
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
                        mV,
                        Int64(b) * v_sP + Int64(h) * v_sH,
                        v_sN,
                        tcopy,
                        atom_cp,
                        alias_kv,
                        alias_kv or QKF,
                        accS,
                        pvs=pvs,
                        tiled_mma_pv=tiled_mma_pv,
                        sRedBase=cute.recast_ptr(sK.iterator, dtype=Float32),
                        vdef=VDEF,
                    )
                if const_expr(NMT < nth):
                    if tidx >= NMT:
                        if const_expr(VDEF):
                            thr_v = tcopy.get_slice((tidx - NMT) % TT_CP)
                            if tidx - NMT < TT_CP:
                                _tt_load_rows(
                                    atom_cp,
                                    thr_v,
                                    sV,
                                    mV,
                                    Int64(b) * v_sP + Int64(h) * v_sH,
                                    v_sN,
                                    N,
                                    tidx - NMT,
                                )
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.barrier_arrive(
                                barrier_id=6, number_of_threads=nth, aligned=False
                            )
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
                            sCs,
                            sJ,
                            sT,
                            sW,
                            sRv,
                            sHm,
                            mD,
                            mDisp,
                            gbase,
                            stage_rv,
                            nth,
                        )
                else:
                    cute.arch.barrier()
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
                        sCs,
                        sJ,
                        sT,
                        sW,
                        sRv,
                        sHm,
                        mD,
                        mDisp,
                        gbase,
                        stage_rv,
                    )
            else:
                _tt_zero_rows(
                    tidx,
                    nth,
                    nrow,
                    r0,
                    b,
                    bN64,
                    h,
                    H,
                    HL,
                    N,
                    mO,
                    mO32,
                    mLSE,
                    mD,
                    o_sP,
                    o_sN,
                    o_sH,
                    True,
                    tm,
                )
        else:
            if tidx < NMTD:
                dense_on = fd != 0
                if dense_on:
                    _tt_attn(
                        False,
                        tmd,
                        tidx,
                        r0,
                        nrow,
                        N,
                        C,
                        b,
                        h,
                        H,
                        nk,
                        nwnd,
                        sQd,
                        sK,
                        sV,
                        sPd,
                        sPld,
                        sW,
                        sT,
                        sGR,
                        sGC,
                        sRow,
                        sStd,
                        tiled_mma_d,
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
                        mV,
                        Int64(b) * v_sP + Int64(h) * v_sH,
                        v_sN,
                        tcopy,
                        atom_cp,
                        alias_kv,
                        dbias=dBias,
                        dtap=dTap,
                        pvs=pvs,
                        tiled_mma_pv=tiled_mma_pvd,
                        sRedBase=cute.recast_ptr(sK.iterator, dtype=Float32),
                    )
                else:
                    nzt = NMTD
                    for e in cutlass.range((tmd * DH_ // 2 + nzt - 1) // nzt, unroll=1):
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
                    if const_expr(NMTD < nth):
                        cute.arch.barrier_arrive(barrier_id=2, number_of_threads=nth, aligned=False)
            if const_expr(NMTD < nth):
                if tidx >= NMTD:
                    cute.arch.barrier(barrier_id=2, number_of_threads=nth)
    else:
        if is_list:
            _tt_zero_rows(
                tidx,
                nth,
                nrow,
                r0,
                b,
                bN64,
                h,
                H,
                HL,
                N,
                mO,
                mO32,
                mLSE,
                mD,
                o_sP,
                o_sN,
                o_sH,
                True,
                tm,
            )
        else:
            _tt_zero_rows(
                tidx,
                nth,
                nrow,
                r0,
                b,
                bN64,
                h,
                H,
                HL,
                N,
                mO,
                mO32,
                mLSE,
                mD,
                o_sP,
                o_sN,
                o_sH,
                False,
                tmd,
            )


@cute.jit
def _tt_disp3(pk: Int32, rl: Int32, gbase: Int64, C: Int32, sCs, mDisp):
    """The (unstaged) displacement of the compacted image at pk of row rl."""
    cs_ = sCs[pk].to(Int32)
    rb = (gbase + rl * C + cs_) * 3
    return mDisp[rb], mDisp[rb + 1], mDisp[rb + 2]


@cute.jit
def _tt_weigh_img(
    pk: Int32,
    rl: Int32,
    gbase: Int64,
    C: Int32,
    sCs,
    sJ,
    sDt,
    sWi,
    sRv,
    mDisp,
    stage_rv: cutlass.Constexpr,
    precise_dir: cutlass.Constexpr,
    wide_ilp: cutlass.Constexpr,
    rdl: Float32,
    tb0: Float32,
    sw: Float32,
    sinv: Float32,
    pGq,
    pGk,
    mm: Float32,
    pre: cutlass.Constexpr = False,
    px: Float32 = None,
    py: Float32 = None,
    pz: Float32 = None,
):
    """Weigh the compacted in-window image at pk of row rl: w_L = exp(m (1 - env) + t(d) sat(gq ."""
    jj = sJ[pk].to(Int32)
    d = sDt[pk]
    env = sWi[pk]
    cx = Float32(0.0)
    cy = Float32(0.0)
    cz = Float32(0.0)
    if const_expr(pre):
        cx = px
        cy = py
        cz = pz
    elif const_expr(stage_rv):
        cs_ = sCs[pk].to(Int32)
        cx = sRv[0, rl * C + cs_]
        cy = sRv[1, rl * C + cs_]
        cz = sRv[2, rl * C + cs_]
    else:
        cs_ = sCs[pk].to(Int32)
        rb = (gbase + rl * C + cs_) * 3
        cx = mDisp[rb]
        cy = mDisp[rb + 1]
        cz = mDisp[rb + 2]
    tt = cut_taper2(d, rdl, tb0)
    dd = cute.arch.fmax(d, Float32(1e-6))
    rdd = Float32(1.0) / dd if const_expr(precise_dir) else cute.arch.rcp_approx(dd)
    ux = -cx * rdd
    uy = -cy * rdd
    uz = -cz * rdd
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
        if const_expr(wide_ilp):
            pa0 = Float32(0.0)
            pb0 = Float32(0.0)
            pa1 = Float32(0.0)
            pb1 = Float32(0.0)
            for a4 in cutlass.range_constexpr(4):
                qv4 = _tt_bf4(pGq, rl * (NB_ // 2) + 8 * ms + 2 * a4)
                kv4 = _tt_bf4(pGk, jj * (GKL // 2) + 8 * ms + 2 * a4)
                for h2 in cutlass.range_constexpr(2):
                    a2 = 2 * a4 + h2
                    t0, t1 = _sm80_mul2(
                        (qv4[2 * h2], qv4[2 * h2 + 1]), (kv4[2 * h2], kv4[2 * h2 + 1])
                    )
                    if const_expr(a4 % 2 == 0):
                        pa0, pb0 = _sm80_fma2((t0, t1), (sh[2 * a2], sh[2 * a2 + 1]), (pa0, pb0))
                    else:
                        pa1, pb1 = _sm80_fma2((t0, t1), (sh[2 * a2], sh[2 * a2 + 1]), (pa1, pb1))
            acc = cute.fma(shl, (pa0 + pb0) + (pa1 + pb1), acc)
        elif C > Int32(NB_):
            sa = Float32(0.0)
            for a4 in cutlass.range_constexpr(4):
                qv4 = _tt_bf4(pGq, rl * (NB_ // 2) + 8 * ms + 2 * a4)
                kv4 = _tt_bf4(pGk, jj * (GKL // 2) + 8 * ms + 2 * a4)
                for a in cutlass.range_constexpr(4):
                    sa = cute.fma(qv4[a] * kv4[a], sh[4 * a4 + a], sa)
            acc = cute.fma(shl, sa, acc)
        else:
            pa = Float32(0.0)
            pb = Float32(0.0)
            for a4 in cutlass.range_constexpr(4):
                qv4 = _tt_bf4(pGq, rl * (NB_ // 2) + 8 * ms + 2 * a4)
                kv4 = _tt_bf4(pGk, jj * (GKL // 2) + 8 * ms + 2 * a4)
                for h2 in cutlass.range_constexpr(2):
                    a2 = 2 * a4 + h2
                    t0, t1 = _sm80_mul2(
                        (qv4[2 * h2], qv4[2 * h2 + 1]), (kv4[2 * h2], kv4[2 * h2 + 1])
                    )
                    pa, pb = _sm80_fma2((t0, t1), (sh[2 * a2], sh[2 * a2 + 1]), (pa, pb))
            acc = acc + shl * (pa + pb)
    sg = gate_soft(acc)
    wv = cute.math.exp2((mm * (Float32(1.0) - env) + tt * sg) * Float32(LOG2E), fastmath=True)
    sWi[pk] = wv
    sDt[pk] = tt


@cute.jit
def _tt_fold_row(rl: Int32, nlv: Int32, lane: Int32, C: Int32, sJ, sWi, sDt, sW, sT):
    """Pair sums W and pair tapers T = max_L t(d_L) of row rl (its warp): 32 compacted images at a time, a segmented scan over the runs of one column (tree order), each run added onto its pair by the run's last lane (in lane order when a chunk revisits a column)."""
    for cb in cutlass.range((nlv + 31) // 32, unroll=1):
        c = cb * 32 + lane
        key = Int32(-1) - lane
        w = Float32(0.0)
        tv = Float32(0.0)
        if c < nlv:
            key = sJ[rl * C + c].to(Int32)
            w = sWi[rl * C + c]
            tv = sDt[rl * C + c]
        kp = cute.arch.shuffle_sync_up(key, offset=1)
        head = Int32(1)
        if (lane > 0) & (kp == key):
            head = Int32(0)
        hmask = cute.arch.vote_ballot_sync(head != 0)
        hle = hmask & (cute.arch.lanemask_lt() | (Int32(1) << lane))
        if hmask != Int32(-1):
            for o in cutlass.range_constexpr(5):
                wn = cute.arch.shuffle_sync_up(w, offset=1 << o)
                tn = cute.arch.shuffle_sync_up(tv, offset=1 << o)
                if lane >= (1 << o):
                    if (hle >> (lane - (1 << o) + 1)) == Int32(0):
                        w = w + wn
                        tv = cute.arch.fmax(tv, tn)
        tail = (lane == 31) | (
            ((hmask >> cute.math.min(lane + 1, Int32(31))) & Int32(1)) != Int32(0)
        )
        flush = tail & (c < nlv) & (key >= Int32(0))
        if flush:
            sW[rl, key] = sW[rl, key] + w
            sT[rl, key] = cute.arch.fmax(sT[rl, key], tv)
        cute.arch.sync_warp()


@cute.jit
def _tt_zero_rows(
    tidx: Int32,
    nz: cutlass.Constexpr,
    nrow: Int32,
    r0: Int32,
    b: Int32,
    bN64: Int64,
    h: Int32,
    H: Int32,
    HL: Int32,
    N: Int32,
    mO,
    mO32,
    mLSE,
    mD,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    with_d: cutlass.Constexpr,
    tmr: cutlass.Constexpr,
):
    """Exact zeros for the tile's rows of head h (o / o32 / lse, and D for a list head)."""
    for e in cutlass.range((tmr * DH_ // 2 + nz - 1) // nz, unroll=1):
        ee = e * nz + tidx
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
            cute.make_tensor(mO32.iterator + cute.assume(o32b, divby=2), cute.make_layout(2)).store(
                zf.load()
            )
            cute.make_tensor(mO.iterator + cute.assume(obb, divby=2), cute.make_layout(2)).store(
                zb.load()
            )
    if tidx < nrow:
        mLSE[(Int64(b) * H + h) * Int64(N) + r0 + tidx] = Float32(0.0)
    if const_expr(with_d):
        for e in cutlass.range((tmr * CD_ + nz - 1) // nz, unroll=1):
            ee = e * nz + tidx
            rl = ee // CD_
            cc = ee - rl * CD_
            if rl < nrow:
                mD[((bN64 + r0 + rl) * HL + h) * CD_ + cc] = Float32(0.0)


@cute.jit
def _dp_load(
    k0: Int32,
    ng: Int32,
    ph: Int32,
    LPR: cutlass.Constexpr,
    sub: Int32,
    rl: Int32,
    C: Int32,
    nlv: Int32,
    sWi,
    sCs,
    sRv,
    mDisp,
    gbase: Int64,
    stage_rv: cutlass.Constexpr,
    wis,
    cs,
    rvv,
):
    """D-pass chunk k0: the lane's DPF slots (weights, slots, -r) with every displacement load in flight at once."""
    for q in cutlass.range_constexpr(4):
        k = k0 * 4 + q
        kk = k + ph
        if kk >= ng:
            kk = kk - ng
        c = kk * LPR + sub
        wi = Float32(-1.0)
        if (k < ng) & (c < nlv):
            wi = sWi[rl * C + c]
        wis[q] = wi
        cs[q] = c
        rvv[0, q] = Float32(0.0)
        rvv[1, q] = Float32(0.0)
        rvv[2, q] = Float32(0.0)
        if wi >= Float32(0.0):
            sl = sCs[rl * C + c].to(Int32)
            if const_expr(stage_rv):
                rvv[0, q] = -sRv[0, rl * C + sl]
                rvv[1, q] = -sRv[1, rl * C + sl]
                rvv[2, q] = -sRv[2, rl * C + sl]
            else:
                rb = (gbase + rl * C + sl) * 3
                rvv[0, q] = -mDisp[rb]
                rvv[1, q] = -mDisp[rb + 1]
                rvv[2, q] = -mDisp[rb + 2]


@cute.jit
def _dp_acc(rl: Int32, C: Int32, inv: Float32, cubic: Float32, sJ, sT, sW, wis, cs, rvv, dacc):
    for q in cutlass.range_constexpr(4):
        wi = wis[q]
        if wi >= Float32(0.0):
            c = cs[q]
            j = sJ[rl * C + c].to(Int32)
            u = sT[rl, j] * inv * wi * cute.arch.rcp_approx(sW[rl, j])
            fv = _monos(rvv[0, q], rvv[1, q], rvv[2, q], cubic)
            for e in cutlass.range_constexpr(NCH_):
                dacc[e] = dacc[e] + u * fv[e]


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
    HL: Int32,
    sLive,
    sRow,
    sWi,
    sCs,
    sJ,
    sT,
    sW,
    sRv,
    sHm,
    mD,
    mDisp,
    gbase: Int64,
    stage_rv: cutlass.Constexpr,
    bar_nth: cutlass.Constexpr = 0,
):
    RPW = (tm + nwd - 1) // nwd
    LPR = 32 // RPW
    rl = wid * RPW + lane // LPR
    sub = lane % LPR
    i = r0 + rl
    dacc = cute.make_rmem_tensor(cute.make_layout(NCH_), Float32)
    dacc.fill(0.0)
    nlv = Int32(0)
    if rl < nrow:
        nlv = sLive[rl]
    ng = (nlv + LPR - 1) // LPR
    ph = Int32(0)
    if ng > 0:
        ph = (lane // LPR) % ng
    wis = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cs = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rvv = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(1, 3)), Float32)
    nch = (ng + 3) // 4
    k_start = Int32(0)
    if const_expr(bar_nth > 0):
        _dp_load(
            Int32(0),
            ng,
            ph,
            LPR,
            sub,
            rl,
            C,
            nlv,
            sWi,
            sCs,
            sRv,
            mDisp,
            gbase,
            stage_rv,
            wis,
            cs,
            rvv,
        )
        cute.arch.barrier(barrier_id=2, number_of_threads=bar_nth)
    inv = Float32(0.0)
    if rl < nrow:
        inv = sRow[rl]
    if const_expr(bar_nth > 0):
        _dp_acc(rl, C, inv, cubic, sJ, sT, sW, wis, cs, rvv, dacc)
        k_start = Int32(1)
    for k0 in cutlass.range(k_start, nch, unroll=1):
        _dp_load(
            k0, ng, ph, LPR, sub, rl, C, nlv, sWi, sCs, sRv, mDisp, gbase, stage_rv, wis, cs, rvv
        )
        _dp_acc(rl, C, inv, cubic, sJ, sT, sW, wis, cs, rvv, dacc)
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
_tocc = {}
_tsmem = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _tiny_nwn(nk, tm, nth, tmd):
    nwn = (
        (2 if nk == 16 else (8 if nk >= 128 else 4))
        if tm == 16
        else min(nk // 8, (nth // 32) // (tm // 16))
    )
    nwnd = min(nk // 8, (nth // 32) // (tmd // 16)) if tmd != tm else nwn
    return nwn, nwnd


def _tiny_occupancy(fn, dev, block_threads):
    """Return the driver's actual resident CTAs/SM for this compiled specialization."""
    did = 0 if dev.index is None else int(dev.index)
    key = (id(fn), did, block_threads)
    hit = _tocc.get(key)
    if hit is not None:
        return hit
    fn.to(did)
    symbols = tuple(fn.kernel_info)
    if len(symbols) != 1:
        raise RuntimeError(f"tiny: expected one compiled kernel, got {len(symbols)}")
    err, kernel = _cuda_runtime.cudaLibraryGetKernel(fn.library, symbols[0].encode())
    if err != _cuda_runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"tiny: kernel lookup failed: {err}")
    err, kfn = _cuda_driver.cuKernelGetFunction(_cuda_driver.CUkernel(int(kernel)))
    if err != _cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"tiny: kernel-function query failed: {err}")
    dyn_smem = _tsmem.get(id(fn))
    if dyn_smem is None:
        raise RuntimeError("tiny: compiled launch SMEM metadata is missing")
    err, occ = _cuda_driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        kfn, block_threads, dyn_smem
    )
    if err != _cuda_driver.CUresult.CUDA_SUCCESS or int(occ) < 1:
        raise RuntimeError(f"tiny: occupancy query failed: {err}, occupancy={occ}")
    _tocc[key] = int(occ)
    return int(occ)


def _tiny_compile(H, nk, tm, nth, ccap, tmd, lean=False, minb=1):
    nwn, nwnd = _tiny_nwn(nk, tm, nth, tmd)
    qkf = (
        nk > 128 and 32 * (tm // 16) * nwn < nth and (ccap > 192 or (128 < ccap < 192 and H != 16))
    )
    qkfrow = qkf and 128 < ccap < 192 and H >= 24
    ovl = nk > 128 and ccap <= 128 and H <= 16
    pvs = (
        nk >= 256
        and not lean
        and nwn % PV_KG == 0
        and nwnd % PV_KG == 0
        and PV_KG * max(tm, tmd) * DH_ * 4 <= nk * DH_ * 2
    )
    precise_env = H >= 24
    key = (nk, tm, nth, nwn, ccap, tmd, lean, minb, qkf, qkfrow, ovl, pvs, precise_env, PV_KG)
    fn = _tcache.get(key)
    if fn is not None:
        return fn
    f32, i32, bf16 = Float32, Int32, cutlass.BFloat16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    smem_bytes = []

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
        H: Int32,
        HL: Int32,
        rt: Int32,
        rtd: Int32,
        NQT: Int32,
        NQTD: Int32,
        rHL: Float32,
        rHD: Float32,
        rNQT: Float32,
        rNQTD: Float32,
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
        if const_expr(tmd != tm):
            sQd_layout = cute.tile_to_shape(atom, (tmd, DH_), (0, 1))
            sPd_layout = cute.tile_to_shape(atom, (tmd, nk), (0, 1))
            tiled_mma_d = cute.make_tiled_mma(
                warp.MmaF16BF16Op(bf16, Float32, (16, 8, 16)),
                (tmd // 16, nwnd, 1),
                permutation_mnk=(tmd, 8 * nwnd, 16),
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
        if const_expr(tmd == tm):
            sQd_layout = sQ_layout
            sPd_layout = sP_layout
            tiled_mma_d = tiled_mma
        ngl = nwn // PV_KG if pvs else nwn
        ngd = nwnd // PV_KG if pvs else nwnd
        tiled_mma_pv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(bf16, Float32, (16, 8, 16)),
            (tm // 16, ngl, 1),
            permutation_mnk=(tm, 8 * ngl, 16),
        )
        tiled_mma_pvd = cute.make_tiled_mma(
            warp.MmaF16BF16Op(bf16, Float32, (16, 8, 16)),
            (tmd // 16, ngd, 1),
            permutation_mnk=(tmd, 8 * ngd, 16),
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
            sQ: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sQ_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[
                cute.struct.MemRange[
                    bf16, cute.cosize(sK_layout) if (nk <= 128 and not lean) else 8
                ],
                1024 if (nk <= 128 and not lean) else 16,
            ]
            sU: cute.struct.Align[
                cute.struct.MemRange[
                    Float32,
                    max(
                        (2 * tm * (nk + 8) + (tm * NB_ + nk * GKL) // 2)
                        if (tm == 16 and nk <= 128 and not lean)
                        else max(2 * tm * (nk + 8), (tm * NB_ + nk * GKL) // 2),
                        ((tmd * DH_ + tmd * nk) // 2 + 2 * tmd * nwnd) if tmd != tm else 0,
                    ),
                ],
                1024,
            ]
            sDt: cute.struct.Align[
                cute.struct.MemRange[
                    Float32, max(tm * ccap, tm * nk + 2 * tm * nwn, tmd * nk // 2)
                ],
                1024,
            ]
            sWi: cute.struct.Align[
                cute.struct.MemRange[Float32, max(tm * ccap, 4 * nk + 4 * max(tm, tmd))], 16
            ]
            sCs: cute.struct.Align[cute.struct.MemRange[Int16, tm * ccap], 16]
            sJ: cute.struct.Align[cute.struct.MemRange[Int16, tm * ccap], 16]
            sRv: cute.struct.Align[
                cute.struct.MemRange[
                    Float32, 3 * tm * ccap if _tt_stage_rv(nk, tm, ccap, lean, nth, tmd) else 1
                ],
                16,
            ]
            sRow: cute.struct.Align[cute.struct.MemRange[Float32, max(tm, tmd)], 16]
            sLive: cute.struct.Align[cute.struct.MemRange[Int32, max(tm, tmd)], 16]
            sHm: cute.struct.Align[cute.struct.MemRange[Float32, max(tm, tmd)], 16]
            sFlag: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

        smem_bytes.append(SmemT.size_in_bytes())

        _tiny_kernel(
            N,
            C,
            P,
            H,
            HL,
            rt,
            NQT,
            rHL,
            rNQT,
            far,
            q_sP,
            q_sH,
            q_sN,
            mQ.iterator,
            mDist.iterator,
            mHm.iterator,
            mParams.iterator,
            mCol.iterator,
            mGq.iterator,
            mGk.iterator,
            mK.iterator,
            gq_sP,
            gq_sN,
            gq_sH,
            gk_sP,
            gk_sN,
            gk_sH,
            k_sP,
            k_sH,
            k_sN,
            mV.iterator,
            v_sP,
            v_sH,
            v_sN,
            mDisp.iterator,
            rtd,
            NQTD,
            rHD,
            rNQTD,
            mRP.iterator,
            mSid.iterator,
            mAmask.iterator,
            mPos.iterator,
            mO.iterator,
            mO32.iterator,
            mD.iterator,
            mLSE.iterator,
            o_sP,
            o_sN,
            o_sH,
            scale,
            sw,
            sinv,
            cubic,
            sQ_layout,
            sK_layout,
            sP_layout,
            tiled_mma,
            sQd_layout,
            sPd_layout,
            tiled_mma_d,
            tiled_mma_pv,
            tiled_mma_pvd,
            tcopy,
            atom_cp,
            SmemT,
            nk,
            tm,
            nth,
            nwn,
            ccap,
            tmd,
            nwnd,
            lean,
            qkf,
            qkfrow,
            ovl,
            pvs,
            precise_env,
        ).launch(
            grid=[P * NQT * HL + P * NQTD * (H - HL), 1, 1],
            block=[nth, 1, 1],
            smem=SmemT.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=minb,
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
        Int32(8),
        Int32(4),
        Int32(16),
        Int32(32),
        Int32(1),
        Int32(1),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        stream,
    )
    if not smem_bytes:
        raise RuntimeError("tiny: compile did not record its launch SMEM size")
    _tsmem[id(fn)] = int(smem_bytes[-1])
    _tcache[key] = fn
    return fn


def _tt_nk(N):
    return 16 if N <= 16 else (32 if N <= 32 else (64 if N <= 64 else (128 if N <= 128 else 256)))


def tiny_ok(P, N, NR, C, row0, H, nsm):
    if not (N <= TT_NMAX and NR == N and row0 == 0):
        return False
    nk = _tt_nk(N)
    ccap = 32 * ((C + 31) // 32)
    tmd = 32 if nk >= 64 else 16
    if _tt_smem_bytes(nk, 16, 512, ccap, tmd, False) > TT_SMEM_MAX:
        return False
    if N <= 64:
        return True
    n256_cap = 20.0 if H >= 24 else 15.0
    n256_base = 7.0 if H <= 16 else 6.5
    n256_waves = min(n256_cap, n256_base + max(0.0, (C - 128) * (n256_cap - n256_base) / 32.0))
    if N > 128:
        return P * ((N + 15) // 16) * H <= n256_waves * nsm
    return (2 * P * H * C <= 3 * nsm * TT_CMAX_128) or P * ((N + 15) // 16) * H <= n256_waves * nsm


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
    nk = 16 if N <= 16 else (32 if N <= 32 else (64 if N <= 64 else (128 if N <= 128 else 256)))
    tm = 16 if N > 64 or P * ((N + 15) // 16) * H <= 2 * nsm else TT_M
    if tm != 16 and _tt_smem_bytes(nk, tm, 512, 32 * ((C + 31) // 32), tm, False) > TT_SMEM_MAX:
        tm = 16
    nth = 512
    cr = 32 * ((C + 31) // 32)
    ccap = cr
    rt = tm
    tmd = 32 if (tm == 16 and nk >= 64) else tm
    lean = False
    minb = 1
    bpm = 1
    fn = None
    if tm == 16 and nk == 128 and P * ((N + 15) // 16) * H >= 2 * nsm:
        lean_fn = _tiny_compile(H, nk, tm, 256, ccap, tmd, True, 2)
        b2 = _tiny_occupancy(lean_fn, q.device, 256)
        if b2 >= 2:
            lean, nth, minb, bpm = True, 256, 2, b2
            fn = lean_fn
    cap = nsm * bpm
    if P <= 1 and (N <= 24 or (24 < N <= 64 and H <= 8)):
        target_tiles = max(1, nsm // H)
        rt = min(tm, max(1, (N + target_tiles - 1) // target_tiles))
    elif tmd != tm:
        nd = P * ((N + tmd - 1) // tmd) * (H - HL)
        if P * ((N + tm - 1) // tm) * HL + nd <= cap:
            free = cap - nd
            r = 6
            while r < tm and P * ((N + r - 1) // r) * HL > free:
                r += 1
            rt = r
    rtd = tmd if tmd != tm else rt
    if fn is None:
        fn = _tiny_compile(H, nk, tm, nth, ccap, tmd, lean, minb)
    nqt = (N + rt - 1) // rt
    nqtd = (N + rtd - 1) // rtd
    lc = float(list_cutoff)
    sw = lc / 4.0
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), o.stride()
    gqs, gks = gq.stride(), gk.stride()
    stream = _cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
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
        H,
        HL,
        rt,
        rtd,
        nqt,
        nqtd,
        1.0 / HL,
        1.0 / (H - HL),
        1.0 / nqt,
        1.0 / nqtd,
        stream,
    )
