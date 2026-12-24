# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

F32 = cutlass.Float32
F64 = cutlass.Float64
I32 = cutlass.Int32
I64 = cutlass.Int64
U32 = cutlass.Uint32
BF16 = cutlass.BFloat16
GM = cute.AddressSpace.gmem

BM = 64
STAGES = 2
NTHR = 128
BM2 = 16
BKB = 64
STB = 4
NTHR_BWD = 256
BN2 = 64
ZMAX = 110
MASK_HI = 0xFFFF0000
PROMO = 2


def _split3(x):
    """x (fp32) = hi + mid + lo exactly; each piece is a bf16 value held in the high half of a u32."""
    xb = x.bitcast(U32)
    hb = xb & U32(MASK_HI)
    r1 = x - hb.bitcast(F32)
    mb = r1.bitcast(U32) & U32(MASK_HI)
    r2 = r1 - mb.bitcast(F32)
    lb = r2.bitcast(U32)
    return hb, mb, lb


def _split_frag(src, xf, d0, d1, d2):
    """Native RN split with each BF16 pair retained as a 32-bit word."""
    for i in range(cute.size(xf)):
        xf[i] = src[i]
    N = cute.size(xf)
    xv = xf.load().reshape((2, N // 2))
    h = xv.to(BF16)
    d0.store(h)
    hp = h.bitcast(U32)
    rlo = xv[0, None] - hp.apply_op(operator.lshift, U32(16)).bitcast(F32)
    rhi = xv[1, None] - (hp & U32(MASK_HI)).bitcast(F32)
    for i in range(N // 2):
        xf[2 * i] = rlo[i]
        xf[2 * i + 1] = rhi[i]
    r1 = xf.load().reshape((2, N // 2))
    md = r1.to(BF16)
    d1.store(md)
    mp = md.bitcast(U32)
    rlo = r1[0, None] - mp.apply_op(operator.lshift, U32(16)).bitcast(F32)
    rhi = r1[1, None] - (mp & U32(MASK_HI)).bitcast(F32)
    for i in range(N // 2):
        xf[2 * i] = rlo[i]
        xf[2 * i + 1] = rhi[i]
    d2.store(xf.load().to(BF16))


def _split_issue_first(src, xf, dst):
    """Retain the original RN conversion, delaying residual reconstruction."""
    for i in range(cute.size(xf)):
        xf[i] = src[i]
    h = xf.load().reshape((2, cute.size(xf) // 2)).to(BF16)
    dst.store(h)
    return h


def _split_issue_next(xf, previous, dst):
    """One exact residual and the next RN piece, matching _split_frag."""
    N = cute.size(xf)
    x = xf.load().reshape((2, N // 2))
    bits = previous.bitcast(U32)
    lo = x[0, None] - bits.apply_op(operator.lshift, U32(16)).bitcast(F32)
    hi = x[1, None] - (bits & U32(MASK_HI)).bitcast(F32)
    for i in range(N // 2):
        xf[2 * i] = lo[i]
        xf[2 * i + 1] = hi[i]
    nxt = xf.load().reshape((2, N // 2)).to(BF16)
    dst.store(nxt)
    return nxt


def _mma_issue_product(tiled_mma, accum, afrag, bfrag, mlist, nlist):
    for mi in mlist:
        for ni in nlist:
            dst = _r3(accum[None, mi, ni])
            cute.gemm(tiled_mma, dst, _r3(afrag[mi]), _r3(bfrag[ni]), dst)


def _wsum(v):
    """Fixed-order pairwise sum of a list of per-warp partials ((v0 + v1) + (v2 + v3) for four warps)."""
    v = list(v)
    while len(v) > 1:
        nv = [v[i] + v[i + 1] for i in range(0, len(v) - 1, 2)]
        if len(v) % 2 == 1:
            nv.append(v[-1])
        v = nv
    return v[0]


def _pack2(e0, e1):
    return ((e0 >> U32(16)) | e1).bitcast(I32)


@cute.jit
def _rcp(d: F32) -> F32:
    """1 / d to fp32 accuracy: MUFU reciprocal + one Newton step."""
    r0 = cute.arch.rcp_approx(d)
    e = F32(1.0) - d * r0
    return r0 + r0 * e


@cute.jit
def _sigmoid(a: F32) -> F32:
    """sigmoid(a) to fp32 accuracy over the whole range (exp of -|a| only, never overflows)."""
    aa = a
    if aa > F32(0.0):
        aa = F32(0.0) - aa
    ex = cute.math.exp(aa)
    rr = _rcp(F32(1.0) + ex)
    sg = rr
    if a < F32(0.0):
        sg = ex * rr
    return sg


@cute.jit
def _top2_keys(a1: I32, a2: I32, b1: I32, b2: I32):
    """Top two of {a1 > a2} u {b1 > b2} (distinct int keys)."""
    n1 = a1
    lo = b1
    if b1 > a1:
        n1 = b1
        lo = a1
    n2 = a2
    if b2 > n2:
        n2 = b2
    if lo > n2:
        n2 = lo
    return n1, n2


def _quad_sum_f32(v):
    v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=2)
    return v


def _warp_sum_f64(v):
    for sh in range(5):
        b = v.bitcast(I64)
        lo = (b & I64(0xFFFFFFFF)).to(I32)
        hi = (b >> I64(32)).to(I32)
        lo2 = cute.arch.shuffle_sync_bfly(lo, offset=1 << sh)
        hi2 = cute.arch.shuffle_sync_bfly(hi, offset=1 << sh)
        o = (hi2.to(I64) << I64(32)) | (lo2.to(I64) & I64(0xFFFFFFFF))
        v = v + o.bitcast(F64)
    return v


def _r3(t):
    return cute.append_ones(t, up_to_rank=3)


def _mma6(tiled_mma, t0, t1, a0, a1, a2, b0, b1, b2, zf, first, mlist, nlist):
    """six_term: t0 += a0 b0 ; t1 += a2 b0 + a1 b1 + a0 b2 + a1 b0 + a0 b1 (product-major order for ILP)."""
    z3 = _r3(zf)
    d0 = {}
    d1 = {}
    for mi in mlist:
        for ni in nlist:
            d0[(mi, ni)] = _r3(t0[None, mi, ni])
            d1[(mi, ni)] = _r3(t1[None, mi, ni])
    A0 = {mi: _r3(a0[mi]) for mi in mlist}
    A1 = {mi: _r3(a1[mi]) for mi in mlist}
    A2 = {mi: _r3(a2[mi]) for mi in mlist}
    B0 = {ni: _r3(b0[ni]) for ni in nlist}
    B1 = {ni: _r3(b1[ni]) for ni in nlist}
    B2 = {ni: _r3(b2[ni]) for ni in nlist}
    for mi in mlist:
        for ni in nlist:
            d = d0[(mi, ni)]
            cute.gemm(tiled_mma, d, A0[mi], B0[ni], z3 if first else d)
    for mi in mlist:
        for ni in nlist:
            d = d1[(mi, ni)]
            cute.gemm(tiled_mma, d, A2[mi], B0[ni], z3 if first else d)
    for prod in ((A1, B1), (A0, B2), (A1, B0), (A0, B1)):
        for mi in mlist:
            for ni in nlist:
                d = d1[(mi, ni)]
                cute.gemm(tiled_mma, d, prod[0][mi], prod[1][ni], d)


def _mma6_balanced(tiled_mma, t0, t1, a0, a1, a2, b0, b1, b2, zf, first, mlist, nlist):
    """All six bf16 products on two independent three-product chains."""
    z3 = _r3(zf)
    dst0 = {(mi, ni): _r3(t0[None, mi, ni]) for mi in mlist for ni in nlist}
    dst1 = {(mi, ni): _r3(t1[None, mi, ni]) for mi in mlist for ni in nlist}
    A0 = {mi: _r3(a0[mi]) for mi in mlist}
    A1 = {mi: _r3(a1[mi]) for mi in mlist}
    A2 = {mi: _r3(a2[mi]) for mi in mlist}
    B0 = {ni: _r3(b0[ni]) for ni in nlist}
    B1 = {ni: _r3(b1[ni]) for ni in nlist}
    B2 = {ni: _r3(b2[ni]) for ni in nlist}
    for dst, aa, bb, init in (
        (dst0, A0, B0, True),
        (dst1, A2, B0, True),
        (dst0, A1, B0, False),
        (dst1, A1, B1, False),
        (dst0, A0, B1, False),
        (dst1, A0, B2, False),
    ):
        for mi in mlist:
            for ni in nlist:
                d = dst[(mi, ni)]
                cute.gemm(tiled_mma, d, aa[mi], bb[ni], z3 if first and init else d)


def _mma6_fwd_merged(tiled_mma, t0, t1, a0, a1, a2, b0, b1, b2, zf, first, mlist, nlist):
    """six_term: t0 += a0 b0 ; t1 += a2 b0 + a1 b1 + a0 b2 + a1 b0 + a0 b1 (product-major order for ILP)."""
    _z3 = _r3(zf)
    d0 = {}
    d1 = {}
    for mi in mlist:
        for ni in nlist:
            d0[(mi, ni)] = _r3(t0[None, mi, ni])
            d1[(mi, ni)] = _r3(t1[None, mi, ni])
    A0 = {mi: _r3(a0[mi]) for mi in mlist}
    A1 = {mi: _r3(a1[mi]) for mi in mlist}
    A2 = {mi: _r3(a2[mi]) for mi in mlist}
    B0 = {ni: _r3(b0[ni]) for ni in nlist}
    B1 = {ni: _r3(b1[ni]) for ni in nlist}
    B2 = {ni: _r3(b2[ni]) for ni in nlist}
    for prod in ((A2, B0), (A1, B1), (A0, B2), (A1, B0), (A0, B1), (A0, B0)):
        for mi in mlist:
            for ni in nlist:
                d = d1[(mi, ni)]
                cute.gemm(tiled_mma, d, prod[0][mi], prod[1][ni], d)


def _mma6s(tiled_mma, t0, t1, t2, a0, a1, a2, b0, b1, b2):
    """six_term for one A tile and a list of B tiles: t0 += a0 b0 ; t1 += a2 b0 + a1 b1 + a0 b2 ; t2 += a1 b0 + a0 b1."""
    nl = list(range(len(b0)))
    A = [_r3(a0), _r3(a1), _r3(a2)]
    B = [[_r3(b[ni]) for ni in nl] for b in (b0, b1, b2)]
    T = [t0, t1, t2]
    for ia, ib, it in ((0, 0, 0), (2, 0, 1), (1, 0, 2), (1, 1, 1), (0, 1, 2), (0, 2, 1)):
        for ni in nl:
            d = _r3(T[it][None, 0, ni])
            cute.gemm(tiled_mma, d, A[ia], B[ib][ni], d)


@cute.kernel
def k_prep(
    mX: cute.Tensor,
    mG: cute.Tensor,
    mZ: cute.Tensor,
    mSid: cute.Tensor,
    mDsid: cute.Tensor,
    mD2S: cute.Tensor,
    mA: cute.Tensor,
    mRI: cute.Tensor,
    mR: cute.Tensor,
    mHB: cute.Tensor,
    mDEDH: cute.Tensor,
    mF: cute.Tensor,
    mST: cute.Tensor,
    mMXI: cute.Tensor,
    mMXV: cute.Tensor,
    M: I32,
    S: I32,
    eps: F32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    DS: cutlass.Constexpr,  # noqa: E741
    GRAD: cutlass.Constexpr,
    EFS: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = tidx // 32
    lane = tidx % 32
    row = bidx
    smem = cutlass.utils.SmemAllocator()
    sSquares = smem.allocate_tensor(F64, cute.make_layout(4), 8)
    sD2S = smem.allocate_tensor(I32, cute.make_layout(DS), 16)
    sKey = smem.allocate_tensor(I32, cute.make_layout(8), 16)
    NC = (D + 255) // 256
    rXAll = cute.make_rmem_tensor(cute.make_layout((2, NC)), F32)
    rGAll = cute.make_rmem_tensor(cute.make_layout((2, NC)), F32)
    if row < M:
        for c in cutlass.range_constexpr(NC):
            j = c * 256 + 2 * tidx
            if j < D:
                cute.autovec_copy(cute.local_tile(mX[row, None], (2,), (j // 2,)), rXAll[None, c])
                cute.autovec_copy(cute.local_tile(mG, (2,), (j // 2,)), rGAll[None, c])
        sv = mSid[row]
        zv = mZ[row]
        svc = sv
        if svc < I64(0):
            svc = I64(0)
        if svc > (S - 1).to(I64):
            svc = (S - 1).to(I64)
        dvp = mDsid[svc.to(I32)]
        for e in range(tidx, DS, 128):
            ov = mD2S[e]
            o = I32(-1)
            if ov >= I64(0):
                o = ov.to(I32)
            sD2S[e] = o
        ss = F64(0.0)
        for c in cutlass.range_constexpr((D + 255) // 256):
            j = c * 256 + 2 * tidx
            if j < D:
                x0 = rXAll[0, c].to(F64)
                x1 = rXAll[1, c].to(F64)
                ss = (ss + x0 * x0) + x1 * x1
        ss = _warp_sum_f64(ss)
        a1 = I32(-1)
        a2 = I32(-1)
        for c in cutlass.range_constexpr(NC):
            j = c * 256 + 2 * tidx
            if j < D:
                for q in cutlass.range_constexpr(2):
                    vn = rXAll[q, c] * rGAll[q, c]
                    mag = vn.bitcast(I32) & I32(0x7FFFFFFF)
                    key = (mag & I32(0x7FFFF000)) | (I32(4095) - (j + q))
                    t2 = key
                    if key > a1:
                        t2 = a1
                        a1 = key
                    if t2 > a2:
                        a2 = t2
        for sh in cutlass.range_constexpr(5):
            b1 = cute.arch.shuffle_sync_bfly(a1, offset=1 << sh)
            b2 = cute.arch.shuffle_sync_bfly(a2, offset=1 << sh)
            a1, a2 = _top2_keys(a1, a2, b1, b2)
        if lane == 0:
            sSquares[warp] = ss
            sKey[2 * warp] = a1
            sKey[2 * warp + 1] = a2
        valid = I32(0)
        ds = I32(0)
        owner = I32(-1)
        if sv >= I64(0):
            if sv < S.to(I64):
                valid = I32(1)
                dv = dvp
                if dv < I64(0):
                    dv = I64(0)
                if dv > I64(DS - 1):
                    dv = I64(DS - 1)
                ds = dv.to(I32)
        if zv < I64(0):
            zv = I64(0)
        if zv > I64(ZMAX - 1):
            zv = I64(ZMAX - 1)
        cute.arch.sync_threads()
        if valid != 0:
            owner = sD2S[ds]
        k1a = sKey[0]
        k2a = sKey[1]
        for w in cutlass.range_constexpr(1, 4):
            k1a, k2a = _top2_keys(k1a, k2a, sKey[2 * w], sKey[2 * w + 1])
        xk1 = I32(4095) - (k1a & I32(4095))
        xk2 = I32(4095) - (k2a & I32(4095))
        ss01 = sSquares[0] + sSquares[1]
        ss23 = sSquares[2] + sSquares[3]
        sq = ss01 + ss23
        rs = F64(1.0) / cute.math.sqrt(sq / F64(D) + eps.to(F64))
        r = F64(0.0)
        if valid != 0:
            r = rs
        rN = cute.make_rmem_tensor(cute.make_layout(2), F32)
        rH = cute.make_rmem_tensor(cute.make_layout(2), BF16)
        rM = cute.make_rmem_tensor(cute.make_layout(2), BF16)
        rL = cute.make_rmem_tensor(cute.make_layout(2), BF16)
        for c in cutlass.range_constexpr((D + 255) // 256):
            j = c * 256 + 2 * tidx
            if j < D:
                rN.fill(0.0)
                if valid != 0:
                    for q in cutlass.range_constexpr(2):
                        rN[q] = (rXAll[q, c].to(F64) * r * rGAll[q, c].to(F64)).to(F32)
                for q in cutlass.range_constexpr(2):
                    if j + q == xk1:
                        mMXV[row, 0] = rN[q]
                        rN[q] = F32(0.0)
                    if j + q == xk2:
                        mMXV[row, 1] = rN[q]
                        rN[q] = F32(0.0)
                _split_frag(rN, rN, rH, rM, rL)
                cute.autovec_copy(rH, cute.local_tile(mA[0, row, None], (2,), (j // 2,)))
                cute.autovec_copy(rM, cute.local_tile(mA[1, row, None], (2,), (j // 2,)))
                cute.autovec_copy(rL, cute.local_tile(mA[2, row, None], (2,), (j // 2,)))
        if tidx == 0:
            mRI[0, row] = valid
            mRI[1, row] = ds
            mRI[2, row] = owner
            mRI[3, row] = zv.to(I32)
            mR[row] = r
            mMXI[row, 0] = xk1
            mMXI[row, 1] = xk2
        if cutlass.const_expr(GRAD):
            if tidx < 3 * K:
                mF[row * (3 * K) + tidx] = F32(0.0)
        else:
            for c in cutlass.range_constexpr((D + 255) // 256):
                j = c * 256 + 2 * tidx
                if j < D:
                    mDEDH[row, j] = F32(0.0)
                    mDEDH[row, j + 1] = F32(0.0)
    if cutlass.const_expr(not EFS):
        nst = K * S * 6
        for e in range(bidx * 128 + tidx, nst, gdim * 128):
            mST[e] = F32(0.0)


@cute.jit
def _fwd_active(
    mA: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mWd: cute.Tensor,
    mPART: cute.Tensor,
    mHB: cute.Tensor,
    mRI: cute.Tensor,
    mMXI: cute.Tensor,
    mMXV: cute.Tensor,
    sA0: cute.Tensor,
    sA1: cute.Tensor,
    sA2: cute.Tensor,
    sB: cute.Tensor,
    sBg: cute.Tensor,
    sBu: cute.Tensor,
    sRed: cute.Tensor,
    sAcc: cute.Tensor,
    sOwn: cute.Tensor,
    M: I32,
    dscale: F32,
    tidx: I32,
    bm: I32,
    bn: I32,
    kslot: I32,
    m0: I32,
    xbase: I32,
    warp: I32,
    lane: I32,
    nm: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    G: cutlass.Constexpr,  # noqa: E741
    GRAD: cutlass.Constexpr,
    NMC: cutlass.Constexpr,
    FST: cutlass.Constexpr,
    FBK: cutlass.Constexpr,
    FBNI: cutlass.Constexpr,
    FBM: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    NK: cutlass.Constexpr,
):
    C = 1 if GRAD else OUT
    BNB = 2 * FBNI
    NTF = 32 * NW
    NTA = NTF * NK
    KQ = FBK // 16 // NK
    tidm = tidx % NTF
    kg = tidx // NTF
    nme = nm
    ecap = I32(FBM * C)
    if cutlass.const_expr(NK > 1):
        if kg != 0:
            ecap = I32(0)
    NF = FBNI // (4 * NW)
    GF = FBNI // (8 * NW)
    RK = 1
    KT = D // FBK
    gA0 = cute.local_tile(mA[0, None, None], (FBM, FBK), (bm, None))
    gA1 = cute.local_tile(mA[1, None, None], (FBM, FBK), (bm, None))
    gA2 = cute.local_tile(mA[2, None, None], (FBM, FBK), (bm, None))
    gA0 = cute.make_tensor(gA0.iterator.align(16), gA0.layout)
    gA1 = cute.make_tensor(gA1.iterator.align(16), gA1.layout)
    gA2 = cute.make_tensor(gA2.iterator.align(16), gA2.layout)
    cA = cute.local_tile(cute.make_identity_tensor((M, D)), (FBM, FBK), (bm, None))

    atom_cpa = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        BF16,
        num_bits_per_copy=128,
    )
    NCA = NTA if FBM % (NTA // (FBK // 8)) == 0 else 128
    tidA = tidx
    ktA = KT
    nmA = I32(NMC)
    if cutlass.const_expr(NCA < NTA):
        tidA = tidx % NCA
        ktA = I32(KT)
        if tidx >= NCA:
            ktA = I32(0)
            nmA = I32(0)
    tcA = cute.make_tiled_copy_tv(
        atom_cpa,
        cute.make_layout((NCA // (FBK // 8), FBK // 8), stride=(FBK // 8, 1)),
        cute.make_layout((1, 8)),
    )
    atom_cpb = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        F32,
        num_bits_per_copy=128,
    )
    tcB = cute.make_tiled_copy_tv(
        atom_cpb,
        cute.make_layout((FBNI // 4, NTA // (FBNI // 4)), stride=(1, FBNI // 4)),
        cute.make_layout((4, 1)),
    )
    thr_cA = tcA.get_slice(tidA)
    tAg0 = thr_cA.partition_S(gA0)
    tAg1 = thr_cA.partition_S(gA1)
    tAg2 = thr_cA.partition_S(gA2)
    tAs0 = thr_cA.partition_D(sA0)
    tAs1 = thr_cA.partition_D(sA1)
    tAs2 = thr_cA.partition_D(sA2)
    tAc = thr_cA.partition_S(cA)
    tAp = cute.make_rmem_tensor(
        cute.make_layout(
            (tAg0.shape[0][1], cute.size(tAg0, mode=[1]), cute.size(tAg0, mode=[2])),
            stride=(cute.size(tAg0, mode=[1]), 1, 0),
        ),
        cutlass.Boolean,
    )
    for rest_v in range(tAp.shape[0]):
        for m in range(tAp.shape[1]):
            tAp[rest_v, m, 0] = cute.elem_less(tAc[(0, rest_v), m, 0, 0][0], m0 + 16 * nm)
    thr_cB = tcB.get_slice(tidx)
    tBsG = thr_cB.partition_D(sBg)
    tBsU = thr_cB.partition_D(sBu)

    op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(op, cute.make_layout((1, NW, 1)))
    thr_mma = tiled_mma.get_slice(tidm)
    tCsA0 = thr_mma.partition_A(sA0)
    pA_full = tCsA0[None, None, None, 0]
    pA_prefix = cute.make_tensor(
        pA_full.iterator,
        cute.make_layout(
            (pA_full.shape[0], NMC, RK),
            stride=(pA_full.stride[0], pA_full.stride[1], pA_full.stride[2]),
        ),
    )
    rAX = tiled_mma.make_fragment_A(pA_prefix)
    rA1 = tiled_mma.make_fragment_A(pA_prefix)
    SEPA = NK > 1
    rA2 = rAX
    if cutlass.const_expr(SEPA):
        rA2 = tiled_mma.make_fragment_A(pA_prefix)
    tCsB = thr_mma.partition_B(sB)
    bshape = (tCsB.shape[0], tCsB.shape[1], RK)
    rB0 = cute.make_rmem_tensor(bshape, BF16)
    rB1 = cute.make_rmem_tensor(bshape, BF16)
    rB2 = cute.make_rmem_tensor(bshape, BF16)
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((16 * NMC, BNB)), F32)
    t1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((16 * NMC, BNB)), F32)
    xfB = cute.make_rmem_tensor(tCsB[None, None, 0, 0].shape, F32)
    tCc = thr_mma.partition_C(cute.make_identity_tensor((FBM, BNB)))

    s2r_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BF16)
    s2r_A = cute.make_tiled_copy_A(s2r_atom, tiled_mma)
    thr_s2r = s2r_A.get_slice(tidm)
    tXs0 = thr_s2r.partition_S(sA0)
    tXs1 = thr_s2r.partition_S(sA1)
    tXs2 = thr_s2r.partition_S(sA2)
    tXr0 = thr_s2r.retile(rAX)
    tXr1 = thr_s2r.retile(rA1)
    tXr2 = thr_s2r.retile(rA2)

    if nm < nmA:
        tAs0.fill(0)
        tAs1.fill(0)
        tAs2.fill(0)
    if cutlass.const_expr(GRAD):
        rAcc = F32(0.0)
    elif cutlass.const_expr(G > 1):
        rAccD = cute.make_rmem_tensor(cute.make_layout((FBM * C + NTF - 1) // NTF), F32)
        rAccD.fill(0.0)
    cute.arch.sync_threads()

    for gi in range(G):
        ntile = bn * G + gi
        n0 = ntile * FBNI
        wg_k = cute.make_tensor(pWg + kslot * (D * I), cute.make_layout((I, D), stride=(1, I)))
        wu_k = cute.make_tensor(pWu + kslot * (D * I), cute.make_layout((I, D), stride=(1, I)))
        gBg = cute.local_tile(wg_k, (FBNI, FBK), (ntile, None))
        gBu = cute.local_tile(wu_k, (FBNI, FBK), (ntile, None))
        gBg = cute.make_tensor(gBg.iterator.align(16), gBg.layout)
        gBu = cute.make_tensor(gBu.iterator.align(16), gBu.layout)
        tBgG = thr_cB.partition_S(gBg)
        tBgU = thr_cB.partition_S(gBu)

        acc.fill(0.0)
        for s in cutlass.range_constexpr(FST - 1):
            if ktA > s:
                cute.copy(tcA, tAg0[None, None, None, s], tAs0[None, None, None, s], pred=tAp)
                cute.copy(tcA, tAg1[None, None, None, s], tAs1[None, None, None, s], pred=tAp)
                cute.copy(tcA, tAg2[None, None, None, s], tAs2[None, None, None, s], pred=tAp)
            cute.copy(tcB, tBgG[None, None, None, s], tBsG[None, None, None, s])
            cute.copy(tcB, tBgU[None, None, None, s], tBsU[None, None, None, s])
            cute.arch.cp_async_commit_group()
        if cutlass.const_expr(C <= 4):
            for e in range(tidx, FBNI * C, NTA):
                sAcc[e] = dscale * mWd[kslot, n0 + e // C, e % C]
        for kc in range(KT // FST):
            for sub in cutlass.range_constexpr(FST):
                kt = kc * FST + sub
                cute.arch.cp_async_wait_group(FST - 2)
                cute.arch.sync_threads()
                nk = kt + FST - 1
                ws = (sub + FST - 1) % FST
                st = sub
                for kq in cutlass.range_constexpr(KQ):
                    kk = kq
                    if cutlass.const_expr(NK > 1):
                        kk = kg * KQ + kq
                    rk = 0
                    if cutlass.const_expr(kq % PROMO == 0):
                        t1.fill(0.0)
                    if cutlass.const_expr(SEPA):
                        for mi in cutlass.range_constexpr(NMC):
                            cute.copy(s2r_A, tXs2[None, mi, kk, st], tXr2[None, mi, rk])
                        for mi in cutlass.range_constexpr(NMC):
                            cute.copy(s2r_A, tXs1[None, mi, kk, st], tXr1[None, mi, rk])
                        for mi in cutlass.range_constexpr(NMC):
                            cute.copy(s2r_A, tXs0[None, mi, kk, st], tXr0[None, mi, rk])
                    hB = _split_issue_first(tCsB[None, None, kk, st], xfB, rB0[None, None, rk])
                    if cutlass.const_expr(not SEPA):
                        for mi in cutlass.range_constexpr(NMC):
                            cute.copy(s2r_A, tXs2[None, mi, kk, st], tXr2[None, mi, rk])
                    _mma_issue_product(
                        tiled_mma,
                        t1,
                        [rA2[None, mi, rk] for mi in range(NMC)],
                        [rB0[None, ni, rk] for ni in range(NF)],
                        list(range(NMC)),
                        list(range(NF)),
                    )
                    if cutlass.const_expr(kq == 0):
                        if nk < ktA:
                            cute.copy(
                                tcA,
                                tAg0[None, None, None, nk],
                                tAs0[None, None, None, ws],
                                pred=tAp,
                            )
                    mB = _split_issue_next(xfB, hB, rB1[None, None, rk])
                    if cutlass.const_expr(not SEPA):
                        for mi in cutlass.range_constexpr(NMC):
                            cute.copy(s2r_A, tXs1[None, mi, kk, st], tXr1[None, mi, rk])
                    _mma_issue_product(
                        tiled_mma,
                        t1,
                        [rA1[None, mi, rk] for mi in range(NMC)],
                        [rB1[None, ni, rk] for ni in range(NF)],
                        list(range(NMC)),
                        list(range(NF)),
                    )
                    if cutlass.const_expr(kq == 0):
                        if nk < ktA:
                            cute.copy(
                                tcA,
                                tAg1[None, None, None, nk],
                                tAs1[None, None, None, ws],
                                pred=tAp,
                            )
                    _split_issue_next(xfB, mB, rB2[None, None, rk])
                    if cutlass.const_expr(not SEPA):
                        for mi in cutlass.range_constexpr(NMC):
                            cute.copy(s2r_A, tXs0[None, mi, kk, st], tXr0[None, mi, rk])
                    _mma_issue_product(
                        tiled_mma,
                        t1,
                        [rAX[None, mi, rk] for mi in range(NMC)],
                        [rB2[None, ni, rk] for ni in range(NF)],
                        list(range(NMC)),
                        list(range(NF)),
                    )
                    if cutlass.const_expr(kq == 0):
                        if nk < ktA:
                            cute.copy(
                                tcA,
                                tAg2[None, None, None, nk],
                                tAs2[None, None, None, ws],
                                pred=tAp,
                            )
                    _mma_issue_product(
                        tiled_mma,
                        t1,
                        [rA1[None, mi, rk] for mi in range(NMC)],
                        [rB0[None, ni, rk] for ni in range(NF)],
                        list(range(NMC)),
                        list(range(NF)),
                    )
                    if cutlass.const_expr(kq == 0):
                        if nk < KT:
                            cute.copy(tcB, tBgG[None, None, None, nk], tBsG[None, None, None, ws])
                    _mma_issue_product(
                        tiled_mma,
                        t1,
                        [rAX[None, mi, rk] for mi in range(NMC)],
                        [rB1[None, ni, rk] for ni in range(NF)],
                        list(range(NMC)),
                        list(range(NF)),
                    )
                    if cutlass.const_expr(kq == 0):
                        if nk < KT:
                            cute.copy(tcB, tBgU[None, None, None, nk], tBsU[None, None, None, ws])
                    _mma_issue_product(
                        tiled_mma,
                        t1,
                        [rAX[None, mi, rk] for mi in range(NMC)],
                        [rB0[None, ni, rk] for ni in range(NF)],
                        list(range(NMC)),
                        list(range(NF)),
                    )
                    if cutlass.const_expr(kq == 0):
                        cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(kq % PROMO == PROMO - 1):
                        acc.store(acc.load() + t1.load())
        if cutlass.const_expr(C == 4 and NK == 1):
            wdv = [
                [[sAcc[tCc[(v0, 0), 0, jj][1] * C + o] for o in range(C)] for v0 in range(2)]
                for jj in range(GF)
            ]
        elif cutlass.const_expr(C > 4):
            wdv = [
                [
                    [dscale * mWd[kslot, n0 + tCc[(v0, 0), 0, jj][1], o] for o in range(C)]
                    for v0 in range(2)
                ]
                for jj in range(GF)
            ]
        if cutlass.const_expr(NK > 1):
            rXW = cute.make_rmem_tensor(cute.make_layout((4, 2, GF, 2, NMC)), F32)
            for mi in cutlass.range_constexpr(NMC):
                if mi < nme:
                    if kg == mi % NK:
                        for v1 in cutlass.range_constexpr(2):
                            xloc = xbase + tCc[(0, v1), mi, 0][0]
                            xk1 = mMXI[xloc, 0]
                            xk2 = mMXI[xloc, 1]
                            for jj in cutlass.range_constexpr(GF):
                                for v0 in cutlass.range_constexpr(2):
                                    xcol = n0 + tCc[(v0, v1), mi, jj][1]
                                    rXW[0, v0, jj, v1, mi] = wg_k[xcol, xk1]
                                    rXW[1, v0, jj, v1, mi] = wu_k[xcol, xk1]
                                    rXW[2, v0, jj, v1, mi] = wg_k[xcol, xk2]
                                    rXW[3, v0, jj, v1, mi] = wu_k[xcol, xk2]
        if cutlass.const_expr(NK > 1):
            NACC = cute.size(acc)
            NFT = cute.size(acc, mode=[2])
            sX = cute.make_tensor(
                cute.recast_ptr(sB.iterator, dtype=F32),
                cute.make_layout((NK, NACC, NTF), stride=(NACC * NTF, NTF, 1)),
            )
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            for mi in cutlass.range_constexpr(NMC):
                for nf in cutlass.range_constexpr(NFT):
                    for v1 in cutlass.range_constexpr(2):
                        for v0 in cutlass.range_constexpr(2):
                            sX[kg, ((mi * NFT + nf) * 2 + v1) * 2 + v0, tidm] = acc[
                                (v0, v1), mi, nf
                            ]
            cute.arch.sync_threads()
            for mi in cutlass.range_constexpr(NMC):
                if kg == mi % NK:
                    for nf in cutlass.range_constexpr(NFT):
                        for v1 in cutlass.range_constexpr(2):
                            for v0 in cutlass.range_constexpr(2):
                                ex = ((mi * NFT + nf) * 2 + v1) * 2 + v0
                                v = sX[0, ex, tidm]
                                for q in cutlass.range_constexpr(1, NK):
                                    v = v + sX[q, ex, tidm]
                                acc[(v0, v1), mi, nf] = v
        for mi in cutlass.range_constexpr(NMC):
            if mi < nme:
                if kg == mi % NK:
                    for v1 in cutlass.range_constexpr(2):
                        xloc = xbase + tCc[(0, v1), mi, 0][0]
                        xv1 = mMXV[xloc, 0]
                        xv2 = mMXV[xloc, 1]
                        if cutlass.const_expr(NK > 1):
                            for jj in cutlass.range_constexpr(GF):
                                for v0 in cutlass.range_constexpr(2):
                                    a = acc[(v0, v1), mi, jj] + xv1 * rXW[0, v0, jj, v1, mi]
                                    u = acc[(v0, v1), mi, jj + GF] + xv1 * rXW[1, v0, jj, v1, mi]
                                    a = a + xv2 * rXW[2, v0, jj, v1, mi]
                                    u = u + xv2 * rXW[3, v0, jj, v1, mi]
                                    acc[(v0, v1), mi, jj] = a
                                    acc[(v0, v1), mi, jj + GF] = u
                        else:
                            xk1 = mMXI[xloc, 0]
                            xk2 = mMXI[xloc, 1]
                            for jj in cutlass.range_constexpr(GF):
                                for v0 in cutlass.range_constexpr(2):
                                    xcol = n0 + tCc[(v0, v1), mi, jj][1]
                                    a = acc[(v0, v1), mi, jj] + xv1 * wg_k[xcol, xk1]
                                    u = acc[(v0, v1), mi, jj + GF] + xv1 * wu_k[xcol, xk1]
                                    a = a + xv2 * wg_k[xcol, xk2]
                                    u = u + xv2 * wu_k[xcol, xk2]
                                    acc[(v0, v1), mi, jj] = a
                                    acc[(v0, v1), mi, jj + GF] = u
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if cutlass.const_expr(C == 1 or (C == 4 and NK > 1)):
            wdv = [
                [[sAcc[tCc[(v0, 0), 0, jj][1] * C + o] for o in range(C)] for v0 in range(2)]
                for jj in range(GF)
            ]
        wsl = tidm // 32
        for mi in cutlass.range_constexpr(NMC):
            if mi < nme:
                if kg == mi % NK:
                    for v1 in cutlass.range_constexpr(2):
                        mloc = tCc[(0, v1), mi, 0][0]
                        row = m0 + mloc
                        if cutlass.const_expr(GRAD):
                            own = sOwn[mloc]
                        else:
                            own = I32(-1)
                        pc = [F32(0.0) for _ in range(C)]
                        for jj in cutlass.range_constexpr(GF):
                            for v0 in cutlass.range_constexpr(2):
                                icol = n0 + tCc[(v0, v1), mi, jj][1]
                                a = acc[(v0, v1), mi, jj]
                                u = acc[(v0, v1), mi, jj + GF]
                                sg = _sigmoid(a)
                                sa = a * sg
                                mid = sa * u
                                for o in cutlass.range_constexpr(C):
                                    pc[o] = pc[o] + mid * wdv[jj][v0][o]
                                if cutlass.const_expr(GRAD):
                                    if own == kslot:
                                        wd0 = wdv[jj][v0][0]
                                        mHB[row, icol] = (
                                            wd0 * u * (sg * (F32(1.0) + a * (F32(1.0) - sg)))
                                        )
                                        mHB[row, I + icol] = wd0 * sa
                        for c in cutlass.range_constexpr(C):
                            pc[c] = _quad_sum_f32(pc[c])
                            if lane % 4 == 0:
                                sRed[wsl, mloc, c] = pc[c]
        cute.arch.sync_threads()
        if cutlass.const_expr(GRAD):
            if tidx < FBM:
                if tidx < 16 * nm:
                    rAcc = rAcc + _wsum([sRed[w_, tidx, 0] for w_ in range(NW)])
        else:
            for j in cutlass.range_constexpr((FBM * C + NTF - 1) // NTF):
                e = tidx + NTF * j
                cc_ = e // FBM
                mm_ = e % FBM
                if e < ecap:
                    if mm_ < 16 * nm:
                        pv = _wsum([sRed[w_, mm_, cc_] for w_ in range(NW)])
                        if cutlass.const_expr(G == 1):
                            if m0 + mm_ < M:
                                mPART[kslot, bn, cc_, m0 + mm_] = pv
                        else:
                            rAccD[j] = rAccD[j] + pv
        if gi + 1 < G:
            cute.arch.sync_threads()

    if cutlass.const_expr(GRAD):
        if tidx < FBM:
            if m0 + tidx < M:
                mPART[kslot, bn, 0, m0 + tidx] = rAcc
    elif cutlass.const_expr(G > 1):
        for j in cutlass.range_constexpr((FBM * C + NTF - 1) // NTF):
            e = tidx + NTF * j
            cc_ = e // FBM
            mm_ = e % FBM
            if e < ecap:
                if m0 + mm_ < M:
                    mPART[kslot, bn, cc_, m0 + mm_] = rAccD[j]


@cute.kernel
def k_fwd(
    mA: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mWd: cute.Tensor,
    mRI: cute.Tensor,
    mMXI: cute.Tensor,
    mMXV: cute.Tensor,
    mPART: cute.Tensor,
    mHB: cute.Tensor,
    M: I32,
    dscale: F32,
    bfull: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    OUT: cutlass.Constexpr,
    G: cutlass.Constexpr,  # noqa: E741
    GRAD: cutlass.Constexpr,
    FST: cutlass.Constexpr,
    FBK: cutlass.Constexpr,
    FBNI: cutlass.Constexpr,
    FBM: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    NK: cutlass.Constexpr,
):
    C = 1 if GRAD else OUT
    BNB = 2 * FBNI
    _KT = D // FBK
    tidx, _, _ = cute.arch.thread_idx()
    b0_, b1_, b2_ = cute.arch.block_idx()
    bm = b2_
    bn = b0_
    kslot = b1_
    if bfull != 0:
        bm = b0_
        bn = b1_
        kslot = b2_
    m0 = bm * FBM
    warp = tidx // 32
    lane = tidx % 32

    smem = cutlass.utils.SmemAllocator()
    sA_atom = cute.make_layout((8, FBK), stride=(FBK, 1))
    sA_layout = cute.tile_to_shape(sA_atom, (FBM, FBK, FST), (0, 1, 2))
    sA_swz = cute.make_swizzle(3 if FBK == 64 else 2, 4, 3)
    sA0 = smem.allocate_tensor(BF16, sA_layout, 16, sA_swz)
    sA1 = smem.allocate_tensor(BF16, sA_layout, 16, sA_swz)
    sA2 = smem.allocate_tensor(BF16, sA_layout, 16, sA_swz)
    LDB = BNB
    sB_swz = cute.make_swizzle(3, 4, 5 if FBNI == 64 else 4)
    sB = smem.allocate_tensor(
        F32, cute.make_layout((BNB, FBK, FST), stride=(1, LDB, LDB * FBK)), 128, sB_swz
    )
    sBh_layout = cute.make_layout((FBNI, FBK, FST), stride=(1, LDB, LDB * FBK))
    sBg = cute.make_tensor(sB.iterator, sBh_layout)
    sBu = cute.make_tensor(sB.iterator + FBNI, sBh_layout)
    sRed_layout = cute.make_layout((NW, FBM, C), stride=(FBM * C, 1, FBM))
    sRed = cute.make_tensor(cute.recast_ptr(sA0.iterator, dtype=F32), sRed_layout)
    sFlag = cute.make_tensor(cute.recast_ptr(sB.iterator, dtype=I32), cute.make_layout(NW * NK))
    sOwn = smem.allocate_tensor(I32, cute.make_layout(FBM), 16)
    sAcc = smem.allocate_tensor(F32, cute.make_layout(FBNI * C if C <= 4 else 4), 16)
    xbase = m0
    sMXI = mMXI
    sMXV = mMXV
    if cutlass.const_expr(NK > 1):
        xbase = I32(0)
        sMXI = smem.allocate_tensor(I32, cute.make_layout((FBM, 2), stride=(2, 1)), 16)
        sMXV = smem.allocate_tensor(F32, cute.make_layout((FBM, 2), stride=(2, 1)), 16)

    vr = I32(0)
    ow = I32(-1)
    if tidx < FBM:
        if m0 + tidx < M:
            vr = mRI[0, m0 + tidx]
            if cutlass.const_expr(GRAD):
                ow = mRI[2, m0 + tidx]
        if cutlass.const_expr(GRAD):
            sOwn[tidx] = ow
        if cutlass.const_expr(NK > 1):
            xi0 = I32(0)
            xi1 = I32(0)
            xf0 = F32(0.0)
            xf1 = F32(0.0)
            if m0 + tidx < M:
                xi0 = mMXI[m0 + tidx, 0]
                xi1 = mMXI[m0 + tidx, 1]
                xf0 = mMXV[m0 + tidx, 0]
                xf1 = mMXV[m0 + tidx, 1]
            sMXI[tidx, 0] = xi0
            sMXI[tidx, 1] = xi1
            sMXV[tidx, 0] = xf0
            sMXV[tidx, 1] = xf1
    bal = cute.arch.vote_ballot_sync(vr != 0)
    if lane == 0:
        f = I32(0)
        if (bal & U32(0xFFFF)) != U32(0):
            f = f | I32(1)
        if (bal >> U32(16)) != U32(0):
            f = f | I32(2)
        sFlag[warp] = f
    cute.arch.sync_threads()
    mmask = sFlag[0] | (sFlag[1] << 2)
    nm = I32(0)
    if mmask != 0:
        nm = I32(1)
    if (mmask >> 1) != 0:
        nm = I32(2)
    if (mmask >> 2) != 0:
        nm = I32(3)
    if (mmask >> 3) != 0:
        nm = I32(4)

    if nm == FBM // 16:
        _fwd_active(
            mA,
            pWg,
            pWu,
            mWd,
            mPART,
            mHB,
            mRI,
            sMXI,
            sMXV,
            sA0,
            sA1,
            sA2,
            sB,
            sBg,
            sBu,
            sRed,
            sAcc,
            sOwn,
            M,
            dscale,
            tidx,
            bm,
            bn,
            kslot,
            m0,
            xbase,
            warp,
            lane,
            nm,
            D,
            I,
            OUT,
            G,
            GRAD,
            FBM // 16,
            FST,
            FBK,
            FBNI,
            FBM,
            NW,
            NK,
        )
    elif nm > 0:
        _fwd_active(
            mA,
            pWg,
            pWu,
            mWd,
            mPART,
            mHB,
            mRI,
            sMXI,
            sMXV,
            sA0,
            sA1,
            sA2,
            sB,
            sBg,
            sBu,
            sRed,
            sAcc,
            sOwn,
            M,
            dscale,
            tidx,
            bm,
            bn,
            kslot,
            m0,
            xbase,
            warp,
            lane,
            nm,
            D,
            I,
            OUT,
            G,
            GRAD,
            FBM // 16 - 1,
            FST,
            FBK,
            FBNI,
            FBM,
            NW,
            NK,
        )


@cute.kernel
def k_bwd(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mRI: cute.Tensor,
    mDN: cute.Tensor,
    mDN2: cute.Tensor,
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mE: cute.Tensor,
    mGq: cute.Tensor,
    M: I32,
    aclamp: F32,
    n_gemm: I32,
    n_mt: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    NTE: cutlass.Constexpr,  # noqa: E741
    EMODE: cutlass.Constexpr,
    BRB: cutlass.Constexpr,
    NORD: cutlass.Constexpr,
    STB: cutlass.Constexpr,
    WD: cutlass.Constexpr,
    BTHR: cutlass.Constexpr,
    NZ: cutlass.Constexpr,
    MERGED: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    KT = I // BKB
    NB8 = BRB // 8
    PIPE = STB >= 4
    OVL = STB == 3
    NPB = 2 if (PIPE or OVL) else 1
    HROWS = BTHR // (BKB // 4)
    HREP = BRB // HROWS
    warp = tidx // 32
    lane = tidx % 32
    WK = (BTHR // 32) // WD
    KQ = (BKB // 16) // WK
    BND = 16 * WD
    NTD = 32 * WD
    kh = warp // WD
    t128 = tidx % NTD
    smem = cutlass.utils.SmemAllocator()
    LDK = BKB + 8
    sW = smem.allocate_tensor(
        F32, cute.make_layout((BND, BKB, STB), stride=(LDK, 1, LDK * BND)), 16
    )
    sHf = smem.allocate_tensor(
        F32, cute.make_layout((BRB, BKB, STB), stride=(BKB, 1, BKB * BRB)), 16
    )
    LDP = BKB + 8
    pl = cute.make_layout((BRB, BKB, NPB), stride=(LDP, 1, LDP * BRB))
    sP0 = smem.allocate_tensor(BF16, pl, 16)
    sP1 = smem.allocate_tensor(BF16, pl, 16)
    sP2 = smem.allocate_tensor(BF16, pl, 16)
    sRedB = cute.make_tensor(
        sW.iterator, cute.make_layout((NTD, 4 * NB8, WK), stride=(1, NTD, NTD * 4 * NB8))
    )
    sOwn = smem.allocate_tensor(I32, cute.make_layout(BRB), 16)
    sFlag = smem.allocate_tensor(I32, cute.make_layout(BTHR // 32), 16)

    if bid < n_gemm:
        NDT = D // BND
        bj = bid % NDT
        rest = bid // NDT
        z = rest % NZ
        ordinal_class = (rest // NZ) % NORD
        bmr = rest // (NZ * NORD)
        p_lo = (z * KT) // NZ
        p_hi = ((z + 1) * KT) // NZ
        t_lo = 2 * p_lo
        t_hi = 2 * p_hi
        m0 = bmr * BRB
        bits = I32(0)
        if tidx < BRB:
            o = I32(-1)
            if m0 + tidx < M:
                o = mRI[2, m0 + tidx]
            sOwn[tidx] = o
            if o >= 0:
                bits = I32(1) << o
        for sh in cutlass.range_constexpr(5):
            bits = bits | cute.arch.shuffle_sync_bfly(bits, offset=1 << sh)
        if lane == 0:
            sFlag[warp] = bits
        cute.arch.sync_threads()
        kmask = I32(0)
        for owner_warp in cutlass.range_constexpr((BRB + 31) // 32):
            kmask = kmask | sFlag[owner_warp]

        selected = I32(0)
        owner_rank = I32(0)
        for kk_owner in cutlass.range_constexpr(K):
            if ((kmask >> kk_owner) & 1) != 0:
                if owner_rank % NORD == ordinal_class:
                    selected = selected | (I32(1) << kk_owner)
                owner_rank = owner_rank + 1

        if selected != 0:
            atom_cp = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                F32,
                num_bits_per_copy=128,
            )
            tc = cute.make_tiled_copy_tv(
                atom_cp,
                cute.make_layout((BTHR // (BKB // 4), BKB // 4), stride=(BKB // 4, 1)),
                cute.make_layout((1, 4)),
            )
            thr_c = tc.get_slice(tidx)
            if cutlass.const_expr(PIPE):
                hb_z = cute.make_tensor(
                    mHB.iterator + z * I, cute.make_layout((M, I), stride=(2 * I, 1))
                )
                gH = cute.local_tile(hb_z, (BRB, BKB), (bmr, None))
            else:
                gH = cute.local_tile(mHB, (BRB, BKB), (bmr, None))
            gH = cute.make_tensor(gH.iterator.align(16), gH.layout)
            tHg = thr_c.partition_S(gH)
            tHs = thr_c.partition_D(sHf)
            tWs = thr_c.partition_D(sW)
            hrow = tidx // (BKB // 4)
            hvec_col = tidx % (BKB // 4)
            sH4 = cute.make_tensor(
                sHf.iterator,
                cute.make_layout((4, BKB // 4, BRB, STB), stride=(1, 4, BKB, BKB * BRB)),
            )
            p4 = cute.make_layout((4, BKB // 4, BRB, NPB), stride=(1, 4, LDP, LDP * BRB))
            sP04 = cute.make_tensor(sP0.iterator, p4)
            sP14 = cute.make_tensor(sP1.iterator, p4)
            sP24 = cute.make_tensor(sP2.iterator, p4)
            rh4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
            rh0 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
            rh1 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
            rh2 = cute.make_rmem_tensor(cute.make_layout(4), BF16)

            op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
            tiled_mma = cute.make_tiled_mma(op, cute.make_layout((WD, 1, 1)))
            thr_mma = tiled_mma.get_slice(t128)
            tCsW = thr_mma.partition_A(sW)
            tCsP0 = thr_mma.partition_B(sP0)
            _tCsP1 = thr_mma.partition_B(sP1)
            _tCsP2 = thr_mma.partition_B(sP2)
            rA0 = cute.make_rmem_tensor(tCsW[None, None, 0, 0].shape, BF16)
            rA1 = cute.make_rmem_tensor(tCsW[None, None, 0, 0].shape, BF16)
            rA2 = cute.make_rmem_tensor(tCsW[None, None, 0, 0].shape, BF16)
            rB0 = tiled_mma.make_fragment_B(tCsP0[None, None, None, 0])
            rB1 = tiled_mma.make_fragment_B(tCsP0[None, None, None, 0])
            rB2 = tiled_mma.make_fragment_B(tCsP0[None, None, None, 0])
            s2r_B = cute.make_tiled_copy_B(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), BF16), tiled_mma
            )
            thr_s2rB = s2r_B.get_slice(t128)
            tYs0 = thr_s2rB.partition_S(sP0)
            tYs1 = thr_s2rB.partition_S(sP1)
            tYs2 = thr_s2rB.partition_S(sP2)
            tYr0 = thr_s2rB.retile(rB0)
            tYr1 = thr_s2rB.retile(rB1)
            tYr2 = thr_s2rB.retile(rB2)
            xfA = cute.make_rmem_tensor(tCsW[None, None, 0, 0].shape, F32)
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((BND, BRB)), F32)
            t0 = cute.make_rmem_tensor(thr_mma.partition_shape_C((BND, BRB)), F32)
            t1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((BND, BRB)), F32)
            t2 = cute.make_rmem_tensor(thr_mma.partition_shape_C((BND, BRB)), F32)
            zf = cute.make_rmem_tensor(acc[None, 0, 0].layout, F32)
            zf.fill(0.0)
            tCc = thr_mma.partition_C(cute.make_identity_tensor((BND, BRB)))
            acc.fill(0.0)
            t0.fill(0.0)
            t1.fill(0.0)
            t2.fill(0.0)
            own_rows = cute.make_rmem_tensor(cute.make_layout(HREP), cutlass.Boolean)

            for k in range(K):
                if ((selected >> k) & 1) != 0:
                    for hr in cutlass.range_constexpr(HREP):
                        own_rows[hr] = sOwn[hrow + HROWS * hr] == k
                    wg_k = cute.make_tensor(
                        pWg + k * (D * I), cute.make_layout((D, I), stride=(I, 1))
                    )
                    wu_k = cute.make_tensor(
                        pWu + k * (D * I), cute.make_layout((D, I), stride=(I, 1))
                    )
                    gWg = cute.local_tile(wg_k, (BND, BKB), (bj, None))
                    gWu = cute.local_tile(wu_k, (BND, BKB), (bj, None))
                    gWg = cute.make_tensor(gWg.iterator.align(16), gWg.layout)
                    gWu = cute.make_tensor(gWu.iterator.align(16), gWu.layout)
                    tWgG = thr_c.partition_S(gWg)
                    tWgU = thr_c.partition_S(gWu)
                    if cutlass.const_expr(PIPE):
                        for s0 in cutlass.range_constexpr(3):
                            if z == 0:
                                cute.copy(tc, tWgG[None, None, None, s0], tWs[None, None, None, s0])
                            else:
                                cute.copy(tc, tWgU[None, None, None, s0], tWs[None, None, None, s0])
                            for hr in cutlass.range_constexpr(HREP):
                                if own_rows[hr]:
                                    cute.copy(tc, tHg[None, hr, None, s0], tHs[None, hr, None, s0])
                            cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(2)
                        cute.arch.sync_threads()
                        for hr in cutlass.range_constexpr(HREP):
                            rr = hrow + HROWS * hr
                            rh4.fill(0.0)
                            if own_rows[hr]:
                                cute.autovec_copy(sH4[None, hvec_col, rr, 0], rh4)
                            _split_frag(rh4, rh4, rh0, rh1, rh2)
                            cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 0])
                            cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 0])
                            cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 0])
                        for kc in range(KT // 4):
                            if cutlass.const_expr(True):
                                kt = kc * 4 + 0
                                cute.arch.cp_async_wait_group(STB - 3)
                                cute.arch.sync_threads()
                                if kt + STB - 1 < KT:
                                    if z == 0:
                                        cute.copy(
                                            tc,
                                            tWgG[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 3],
                                        )
                                    else:
                                        cute.copy(
                                            tc,
                                            tWgU[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 3],
                                        )
                                    for hr in cutlass.range_constexpr(HREP):
                                        if own_rows[hr]:
                                            cute.copy(
                                                tc,
                                                tHg[None, hr, None, kt + STB - 1],
                                                tHs[None, hr, None, 3],
                                            )
                                cute.arch.cp_async_commit_group()
                                if kt + 1 < KT:
                                    for hr in cutlass.range_constexpr(HREP):
                                        rr = hrow + HROWS * hr
                                        rh4.fill(0.0)
                                        if own_rows[hr]:
                                            cute.autovec_copy(sH4[None, hvec_col, rr, 1], rh4)
                                        _split_frag(rh4, rh4, rh0, rh1, rh2)
                                        cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 1])
                                        cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 1])
                                        cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 1])
                                t0.fill(0.0)
                                t1.fill(0.0)
                                t2.fill(0.0)
                                for q in cutlass.range_constexpr(KQ):
                                    kk = kh * KQ + q
                                    cute.copy(s2r_B, tYs0[None, None, kk, 0], tYr0[None, None, q])
                                    cute.copy(s2r_B, tYs1[None, None, kk, 0], tYr1[None, None, q])
                                    cute.copy(s2r_B, tYs2[None, None, kk, 0], tYr2[None, None, q])
                                    _split_frag(tCsW[None, None, kk, 0], xfA, rA0, rA1, rA2)
                                    _mma6s(
                                        tiled_mma,
                                        t0,
                                        t1,
                                        t2,
                                        rA0[None, 0],
                                        rA1[None, 0],
                                        rA2[None, 0],
                                        [rB0[None, ni, q] for ni in range(NB8)],
                                        [rB1[None, ni, q] for ni in range(NB8)],
                                        [rB2[None, ni, q] for ni in range(NB8)],
                                    )
                            if cutlass.const_expr(True):
                                kt = kc * 4 + 1
                                cute.arch.cp_async_wait_group(STB - 3)
                                cute.arch.sync_threads()
                                if kt + STB - 1 < KT:
                                    if z == 0:
                                        cute.copy(
                                            tc,
                                            tWgG[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 0],
                                        )
                                    else:
                                        cute.copy(
                                            tc,
                                            tWgU[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 0],
                                        )
                                    for hr in cutlass.range_constexpr(HREP):
                                        if own_rows[hr]:
                                            cute.copy(
                                                tc,
                                                tHg[None, hr, None, kt + STB - 1],
                                                tHs[None, hr, None, 0],
                                            )
                                cute.arch.cp_async_commit_group()
                                if kt + 1 < KT:
                                    for hr in cutlass.range_constexpr(HREP):
                                        rr = hrow + HROWS * hr
                                        rh4.fill(0.0)
                                        if own_rows[hr]:
                                            cute.autovec_copy(sH4[None, hvec_col, rr, 2], rh4)
                                        _split_frag(rh4, rh4, rh0, rh1, rh2)
                                        cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 0])
                                for q in cutlass.range_constexpr(KQ):
                                    kk = kh * KQ + q
                                    cute.copy(s2r_B, tYs0[None, None, kk, 1], tYr0[None, None, q])
                                    cute.copy(s2r_B, tYs1[None, None, kk, 1], tYr1[None, None, q])
                                    cute.copy(s2r_B, tYs2[None, None, kk, 1], tYr2[None, None, q])
                                    _split_frag(tCsW[None, None, kk, 1], xfA, rA0, rA1, rA2)
                                    _mma6s(
                                        tiled_mma,
                                        t0,
                                        t1,
                                        t2,
                                        rA0[None, 0],
                                        rA1[None, 0],
                                        rA2[None, 0],
                                        [rB0[None, ni, q] for ni in range(NB8)],
                                        [rB1[None, ni, q] for ni in range(NB8)],
                                        [rB2[None, ni, q] for ni in range(NB8)],
                                    )
                                acc.store(acc.load() + (t0.load() + (t1.load() + t2.load())))
                            if cutlass.const_expr(True):
                                kt = kc * 4 + 2
                                cute.arch.cp_async_wait_group(STB - 3)
                                cute.arch.sync_threads()
                                if kt + STB - 1 < KT:
                                    if z == 0:
                                        cute.copy(
                                            tc,
                                            tWgG[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 1],
                                        )
                                    else:
                                        cute.copy(
                                            tc,
                                            tWgU[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 1],
                                        )
                                    for hr in cutlass.range_constexpr(HREP):
                                        if own_rows[hr]:
                                            cute.copy(
                                                tc,
                                                tHg[None, hr, None, kt + STB - 1],
                                                tHs[None, hr, None, 1],
                                            )
                                cute.arch.cp_async_commit_group()
                                if kt + 1 < KT:
                                    for hr in cutlass.range_constexpr(HREP):
                                        rr = hrow + HROWS * hr
                                        rh4.fill(0.0)
                                        if own_rows[hr]:
                                            cute.autovec_copy(sH4[None, hvec_col, rr, 3], rh4)
                                        _split_frag(rh4, rh4, rh0, rh1, rh2)
                                        cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 1])
                                        cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 1])
                                        cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 1])
                                t0.fill(0.0)
                                t1.fill(0.0)
                                t2.fill(0.0)
                                for q in cutlass.range_constexpr(KQ):
                                    kk = kh * KQ + q
                                    cute.copy(s2r_B, tYs0[None, None, kk, 0], tYr0[None, None, q])
                                    cute.copy(s2r_B, tYs1[None, None, kk, 0], tYr1[None, None, q])
                                    cute.copy(s2r_B, tYs2[None, None, kk, 0], tYr2[None, None, q])
                                    _split_frag(tCsW[None, None, kk, 2], xfA, rA0, rA1, rA2)
                                    _mma6s(
                                        tiled_mma,
                                        t0,
                                        t1,
                                        t2,
                                        rA0[None, 0],
                                        rA1[None, 0],
                                        rA2[None, 0],
                                        [rB0[None, ni, q] for ni in range(NB8)],
                                        [rB1[None, ni, q] for ni in range(NB8)],
                                        [rB2[None, ni, q] for ni in range(NB8)],
                                    )
                            if cutlass.const_expr(True):
                                kt = kc * 4 + 3
                                cute.arch.cp_async_wait_group(STB - 3)
                                cute.arch.sync_threads()
                                if kt + STB - 1 < KT:
                                    if z == 0:
                                        cute.copy(
                                            tc,
                                            tWgG[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 2],
                                        )
                                    else:
                                        cute.copy(
                                            tc,
                                            tWgU[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 2],
                                        )
                                    for hr in cutlass.range_constexpr(HREP):
                                        if own_rows[hr]:
                                            cute.copy(
                                                tc,
                                                tHg[None, hr, None, kt + STB - 1],
                                                tHs[None, hr, None, 2],
                                            )
                                cute.arch.cp_async_commit_group()
                                if kt + 1 < KT:
                                    for hr in cutlass.range_constexpr(HREP):
                                        rr = hrow + HROWS * hr
                                        rh4.fill(0.0)
                                        if own_rows[hr]:
                                            cute.autovec_copy(sH4[None, hvec_col, rr, 0], rh4)
                                        _split_frag(rh4, rh4, rh0, rh1, rh2)
                                        cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 0])
                                for q in cutlass.range_constexpr(KQ):
                                    kk = kh * KQ + q
                                    cute.copy(s2r_B, tYs0[None, None, kk, 1], tYr0[None, None, q])
                                    cute.copy(s2r_B, tYs1[None, None, kk, 1], tYr1[None, None, q])
                                    cute.copy(s2r_B, tYs2[None, None, kk, 1], tYr2[None, None, q])
                                    _split_frag(tCsW[None, None, kk, 3], xfA, rA0, rA1, rA2)
                                    _mma6s(
                                        tiled_mma,
                                        t0,
                                        t1,
                                        t2,
                                        rA0[None, 0],
                                        rA1[None, 0],
                                        rA2[None, 0],
                                        [rB0[None, ni, q] for ni in range(NB8)],
                                        [rB1[None, ni, q] for ni in range(NB8)],
                                        [rB2[None, ni, q] for ni in range(NB8)],
                                    )
                                acc.store(acc.load() + (t0.load() + (t1.load() + t2.load())))
                        for sub in cutlass.range_constexpr(KT % 4):
                            if cutlass.const_expr(sub == 0):
                                kt = (KT // 4) * 4 + 0
                                cute.arch.cp_async_wait_group(STB - 3)
                                cute.arch.sync_threads()
                                if kt + STB - 1 < KT:
                                    if z == 0:
                                        cute.copy(
                                            tc,
                                            tWgG[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 3],
                                        )
                                    else:
                                        cute.copy(
                                            tc,
                                            tWgU[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 3],
                                        )
                                    for hr in cutlass.range_constexpr(HREP):
                                        if own_rows[hr]:
                                            cute.copy(
                                                tc,
                                                tHg[None, hr, None, kt + STB - 1],
                                                tHs[None, hr, None, 3],
                                            )
                                cute.arch.cp_async_commit_group()
                                if kt + 1 < KT:
                                    for hr in cutlass.range_constexpr(HREP):
                                        rr = hrow + HROWS * hr
                                        rh4.fill(0.0)
                                        if own_rows[hr]:
                                            cute.autovec_copy(sH4[None, hvec_col, rr, 1], rh4)
                                        _split_frag(rh4, rh4, rh0, rh1, rh2)
                                        cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 1])
                                        cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 1])
                                        cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 1])
                                t0.fill(0.0)
                                t1.fill(0.0)
                                t2.fill(0.0)
                                for q in cutlass.range_constexpr(KQ):
                                    kk = kh * KQ + q
                                    cute.copy(s2r_B, tYs0[None, None, kk, 0], tYr0[None, None, q])
                                    cute.copy(s2r_B, tYs1[None, None, kk, 0], tYr1[None, None, q])
                                    cute.copy(s2r_B, tYs2[None, None, kk, 0], tYr2[None, None, q])
                                    _split_frag(tCsW[None, None, kk, 0], xfA, rA0, rA1, rA2)
                                    _mma6s(
                                        tiled_mma,
                                        t0,
                                        t1,
                                        t2,
                                        rA0[None, 0],
                                        rA1[None, 0],
                                        rA2[None, 0],
                                        [rB0[None, ni, q] for ni in range(NB8)],
                                        [rB1[None, ni, q] for ni in range(NB8)],
                                        [rB2[None, ni, q] for ni in range(NB8)],
                                    )
                            if cutlass.const_expr(sub == 1):
                                kt = (KT // 4) * 4 + 1
                                cute.arch.cp_async_wait_group(STB - 3)
                                cute.arch.sync_threads()
                                if kt + STB - 1 < KT:
                                    if z == 0:
                                        cute.copy(
                                            tc,
                                            tWgG[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 0],
                                        )
                                    else:
                                        cute.copy(
                                            tc,
                                            tWgU[None, None, None, kt + STB - 1],
                                            tWs[None, None, None, 0],
                                        )
                                    for hr in cutlass.range_constexpr(HREP):
                                        if own_rows[hr]:
                                            cute.copy(
                                                tc,
                                                tHg[None, hr, None, kt + STB - 1],
                                                tHs[None, hr, None, 0],
                                            )
                                cute.arch.cp_async_commit_group()
                                if kt + 1 < KT:
                                    for hr in cutlass.range_constexpr(HREP):
                                        rr = hrow + HROWS * hr
                                        rh4.fill(0.0)
                                        if own_rows[hr]:
                                            cute.autovec_copy(sH4[None, hvec_col, rr, 2], rh4)
                                        _split_frag(rh4, rh4, rh0, rh1, rh2)
                                        cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 0])
                                for q in cutlass.range_constexpr(KQ):
                                    kk = kh * KQ + q
                                    cute.copy(s2r_B, tYs0[None, None, kk, 1], tYr0[None, None, q])
                                    cute.copy(s2r_B, tYs1[None, None, kk, 1], tYr1[None, None, q])
                                    cute.copy(s2r_B, tYs2[None, None, kk, 1], tYr2[None, None, q])
                                    _split_frag(tCsW[None, None, kk, 1], xfA, rA0, rA1, rA2)
                                    _mma6s(
                                        tiled_mma,
                                        t0,
                                        t1,
                                        t2,
                                        rA0[None, 0],
                                        rA1[None, 0],
                                        rA2[None, 0],
                                        [rB0[None, ni, q] for ni in range(NB8)],
                                        [rB1[None, ni, q] for ni in range(NB8)],
                                        [rB2[None, ni, q] for ni in range(NB8)],
                                    )
                                acc.store(acc.load() + (t0.load() + (t1.load() + t2.load())))
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                    else:
                        for s0 in cutlass.range_constexpr(STB - 1):
                            if t_lo + s0 < t_hi:
                                if t_lo + s0 < KT:
                                    cute.copy(
                                        tc,
                                        tWgG[None, None, None, t_lo + s0],
                                        tWs[None, None, None, s0],
                                    )
                                else:
                                    cute.copy(
                                        tc,
                                        tWgU[None, None, None, t_lo + s0 - KT],
                                        tWs[None, None, None, s0],
                                    )
                                for hr in cutlass.range_constexpr(HREP):
                                    if own_rows[hr]:
                                        cute.copy(
                                            tc,
                                            tHg[None, hr, None, t_lo + s0],
                                            tHs[None, hr, None, s0],
                                        )
                            cute.arch.cp_async_commit_group()
                        if cutlass.const_expr(OVL):
                            cute.arch.cp_async_wait_group(STB - 2)
                            cute.arch.sync_threads()
                            if t_lo < t_hi:
                                for hr in cutlass.range_constexpr(HREP):
                                    rr = hrow + HROWS * hr
                                    rh4.fill(0.0)
                                    if own_rows[hr]:
                                        cute.autovec_copy(sH4[None, hvec_col, rr, 0], rh4)
                                    _split_frag(rh4, rh4, rh0, rh1, rh2)
                                    cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 0])
                                    cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 0])
                                    cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 0])
                        for kc in range(p_lo, p_hi):
                            for sub in cutlass.range_constexpr(2):
                                kt = (kc - p_lo) * 2 + sub
                                if cutlass.const_expr(OVL):
                                    cute.arch.cp_async_wait_group(0)
                                    cute.arch.sync_threads()
                                    ng = t_lo + kt + STB - 1
                                    if ng < t_hi:
                                        ws = (kt + STB - 1) % STB
                                        if ng < KT:
                                            cute.copy(
                                                tc,
                                                tWgG[None, None, None, ng],
                                                tWs[None, None, None, ws],
                                            )
                                        else:
                                            cute.copy(
                                                tc,
                                                tWgU[None, None, None, ng - KT],
                                                tWs[None, None, None, ws],
                                            )
                                        for hr in cutlass.range_constexpr(HREP):
                                            if own_rows[hr]:
                                                cute.copy(
                                                    tc,
                                                    tHg[None, hr, None, ng],
                                                    tHs[None, hr, None, ws],
                                                )
                                    cute.arch.cp_async_commit_group()
                                    if t_lo + kt + 1 < t_hi:
                                        st1 = (kt + 1) % STB
                                        for hr in cutlass.range_constexpr(HREP):
                                            rr = hrow + HROWS * hr
                                            rh4.fill(0.0)
                                            if own_rows[hr]:
                                                cute.autovec_copy(sH4[None, hvec_col, rr, st1], rh4)
                                            _split_frag(rh4, rh4, rh0, rh1, rh2)
                                            cute.autovec_copy(
                                                rh0, sP04[None, hvec_col, rr, 1 - sub]
                                            )
                                            cute.autovec_copy(
                                                rh1, sP14[None, hvec_col, rr, 1 - sub]
                                            )
                                            cute.autovec_copy(
                                                rh2, sP24[None, hvec_col, rr, 1 - sub]
                                            )
                                    st = kt % STB
                                    if cutlass.const_expr(sub == 0):
                                        if cutlass.const_expr(not MERGED):
                                            t0.fill(0.0)
                                        t1.fill(0.0)
                                    for q in cutlass.range_constexpr(KQ):
                                        kk = kh * KQ + q
                                        cute.copy(
                                            s2r_B, tYs0[None, None, kk, sub], tYr0[None, None, q]
                                        )
                                        cute.copy(
                                            s2r_B, tYs1[None, None, kk, sub], tYr1[None, None, q]
                                        )
                                        cute.copy(
                                            s2r_B, tYs2[None, None, kk, sub], tYr2[None, None, q]
                                        )
                                        _split_frag(tCsW[None, None, kk, st], xfA, rA0, rA1, rA2)
                                        if cutlass.const_expr(MERGED):
                                            _mma6_fwd_merged(
                                                tiled_mma,
                                                t0,
                                                t1,
                                                [rA0[None, 0]],
                                                [rA1[None, 0]],
                                                [rA2[None, 0]],
                                                [rB0[None, ni, q] for ni in range(NB8)],
                                                [rB1[None, ni, q] for ni in range(NB8)],
                                                [rB2[None, ni, q] for ni in range(NB8)],
                                                zf,
                                                False,
                                                [0],
                                                list(range(NB8)),
                                            )
                                        else:
                                            _mma6_balanced(
                                                tiled_mma,
                                                t0,
                                                t1,
                                                [rA0[None, 0]],
                                                [rA1[None, 0]],
                                                [rA2[None, 0]],
                                                [rB0[None, ni, q] for ni in range(NB8)],
                                                [rB1[None, ni, q] for ni in range(NB8)],
                                                [rB2[None, ni, q] for ni in range(NB8)],
                                                zf,
                                                False,
                                                [0],
                                                list(range(NB8)),
                                            )
                                else:
                                    cute.arch.cp_async_wait_group(STB - 2)
                                    cute.arch.sync_threads()
                                    ng = t_lo + kt + STB - 1
                                    if ng < t_hi:
                                        ws = (kt + STB - 1) % STB
                                        if ng < KT:
                                            cute.copy(
                                                tc,
                                                tWgG[None, None, None, ng],
                                                tWs[None, None, None, ws],
                                            )
                                        else:
                                            cute.copy(
                                                tc,
                                                tWgU[None, None, None, ng - KT],
                                                tWs[None, None, None, ws],
                                            )
                                        for hr in cutlass.range_constexpr(HREP):
                                            if own_rows[hr]:
                                                cute.copy(
                                                    tc,
                                                    tHg[None, hr, None, ng],
                                                    tHs[None, hr, None, ws],
                                                )
                                    cute.arch.cp_async_commit_group()
                                    st = kt % STB
                                    for hr in cutlass.range_constexpr(HREP):
                                        rr = hrow + HROWS * hr
                                        rh4.fill(0.0)
                                        if own_rows[hr]:
                                            cute.autovec_copy(sH4[None, hvec_col, rr, st], rh4)
                                        _split_frag(rh4, rh4, rh0, rh1, rh2)
                                        cute.autovec_copy(rh0, sP04[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh1, sP14[None, hvec_col, rr, 0])
                                        cute.autovec_copy(rh2, sP24[None, hvec_col, rr, 0])
                                    cute.arch.sync_threads()
                                    if cutlass.const_expr(sub == 0):
                                        if cutlass.const_expr(not MERGED):
                                            t0.fill(0.0)
                                        t1.fill(0.0)
                                    for q in cutlass.range_constexpr(KQ):
                                        kk = kh * KQ + q
                                        cute.copy(
                                            s2r_B, tYs0[None, None, kk, 0], tYr0[None, None, q]
                                        )
                                        cute.copy(
                                            s2r_B, tYs1[None, None, kk, 0], tYr1[None, None, q]
                                        )
                                        cute.copy(
                                            s2r_B, tYs2[None, None, kk, 0], tYr2[None, None, q]
                                        )
                                        _split_frag(tCsW[None, None, kk, st], xfA, rA0, rA1, rA2)
                                        if cutlass.const_expr(MERGED):
                                            _mma6_fwd_merged(
                                                tiled_mma,
                                                t0,
                                                t1,
                                                [rA0[None, 0]],
                                                [rA1[None, 0]],
                                                [rA2[None, 0]],
                                                [rB0[None, ni, q] for ni in range(NB8)],
                                                [rB1[None, ni, q] for ni in range(NB8)],
                                                [rB2[None, ni, q] for ni in range(NB8)],
                                                zf,
                                                False,
                                                [0],
                                                list(range(NB8)),
                                            )
                                        else:
                                            _mma6_balanced(
                                                tiled_mma,
                                                t0,
                                                t1,
                                                [rA0[None, 0]],
                                                [rA1[None, 0]],
                                                [rA2[None, 0]],
                                                [rB0[None, ni, q] for ni in range(NB8)],
                                                [rB1[None, ni, q] for ni in range(NB8)],
                                                [rB2[None, ni, q] for ni in range(NB8)],
                                                zf,
                                                False,
                                                [0],
                                                list(range(NB8)),
                                            )
                            if cutlass.const_expr(MERGED):
                                acc.store(acc.load() + t1.load())
                            else:
                                acc.store(acc.load() + (t0.load() + t1.load()))
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()

            for ni in cutlass.range_constexpr(NB8):
                for v1 in cutlass.range_constexpr(2):
                    for v0 in cutlass.range_constexpr(2):
                        sRedB[t128, v0 + 2 * v1 + 4 * ni, kh] = acc[(v0, v1), 0, ni]
            cute.arch.sync_threads()
            for ni in cutlass.range_constexpr(NB8):
                for v1 in cutlass.range_constexpr(2):
                    for v0 in cutlass.range_constexpr(2):
                        ef = v0 + 2 * v1 + 4 * ni
                        if kh == ef % WK:
                            value = sRedB[t128, ef, 0]
                            for g in cutlass.range_constexpr(1, WK):
                                value = value + sRedB[t128, ef, g]
                            jl = tCc[(v0, v1), 0, ni][0]
                            rl = tCc[(v0, v1), 0, ni][1]
                            if m0 + rl < M:
                                owner = sOwn[rl]
                                if owner >= 0:
                                    if ((selected >> owner) & 1) != 0:
                                        if z < 2:
                                            mDN[z, m0 + rl, bj * BND + jl] = value
                                        else:
                                            mDN2[m0 + rl, bj * BND + jl] = value
    else:
        RF_ROWS = BTHR // 4
        rf_id = bid - n_gemm
        k = rf_id % K
        part = lane // 8
        row = (rf_id // K) * RF_ROWS + warp * 8 + lane % 8
        valid = I32(0)
        ds = I32(0)
        own = I32(-1)
        zc = I32(0)
        if row < M:
            valid = mRI[0, row]
            ds = mRI[1, row]
            own = mRI[2, row]
            zc = mRI[3, row]
        ep = F64(0.0)
        if valid != 0:
            for tt in cutlass.range_constexpr((NTE + 3) // 4):
                t = tt * 4 + part
                if t < NTE:
                    ep = ep + mPART[k, t, 0, row].to(F64)
        e64 = _row4_sum_f64(ep)
        if part == 0:
            if row < M:
                e64 = e64 + mBD[k, 0].to(F64)
                c64 = aclamp.to(F64)
                ev = F64(0.0)
                if valid != 0:
                    sig = mEstd[k, ds]
                    mu = mEmean[k, ds]
                    if cutlass.const_expr(EMODE == 1):
                        ec = e64
                        if ec > c64:
                            ec = c64
                        if ec < -c64:
                            ec = -c64
                        ev = sig * cute.math.sinh(ec) + mu
                    else:
                        ev = sig * e64 + mu
                    ev = ev + mErefs[k, ds, zc]
                mE[k, row] = ev
                if own == k:
                    sig = mEstd[k, ds]
                    gv = F64(0.0)
                    if cutlass.const_expr(EMODE == 1):
                        ae = e64
                        if ae < F64(0.0):
                            ae = -ae
                        if ae <= c64:
                            gv = sig * cute.math.cosh(e64)
                    else:
                        gv = sig
                    mGq[row] = gv
                elif own < 0:
                    if k == 0:
                        mGq[row] = F64(0.0)


@cute.jit
def _rd_load(
    wg_k: cute.Tensor,
    wu_k: cute.Tensor,
    mHB: cute.Tensor,
    rW: cute.Tensor,
    rH: cute.Tensor,
    z: I32,
    wrow: I32,
    hrow: I32,
    ci: I32,
    ownbits: I32,
    I: cutlass.Constexpr,  # noqa: E741
    NB8: cutlass.Constexpr,
):  # noqa: E741
    """One k16 step of raw operands: W rows wrow, wrow + 8 and the NB8 hbar rows hrow + 8 j, four consecutive fp32 at vector index ci each (rows not owned by the current slot read as zero)."""
    for h in cutlass.range_constexpr(2):
        if z == 0:
            v = cute.local_tile(wg_k[wrow + 8 * h, None], (4,), (ci,))
            v = cute.make_tensor(v.iterator.align(16), v.layout)
            cute.autovec_copy(v, rW[None, h])
        else:
            v = cute.local_tile(wu_k[wrow + 8 * h, None], (4,), (ci,))
            v = cute.make_tensor(v.iterator.align(16), v.layout)
            cute.autovec_copy(v, rW[None, h])
    for j in cutlass.range_constexpr(NB8):
        for q in cutlass.range_constexpr(4):
            rH[q, j] = F32(0.0)
        if ((ownbits >> j) & 1) != 0:
            hv = cute.local_tile(mHB[hrow + 8 * j, None], (4,), (z * (I // 4) + ci,))
            hv = cute.make_tensor(hv.iterator.align(16), hv.layout)
            cute.autovec_copy(hv, rH[None, j])


def _rd_convert(rW, rH, xA, xB, rA0, rA1, rA2, rB0, rB1, rB2, NB8):
    xA[0] = rW[0, 0]
    xA[1] = rW[1, 0]
    xA[2] = rW[0, 1]
    xA[3] = rW[1, 1]
    xA[4] = rW[2, 0]
    xA[5] = rW[3, 0]
    xA[6] = rW[2, 1]
    xA[7] = rW[3, 1]
    _split_frag(xA, xA, rA0, rA1, rA2)
    for j in range(NB8):
        _split_frag(rH[None, j], xB, rB0[j], rB1[j], rB2[j])


@cute.jit
def _bwd_rd_body(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mDN: cute.Tensor,
    sOwn: cute.Tensor,
    sRed: cute.Tensor,
    M: I32,
    kmask: I32,
    warp: I32,
    lane: I32,
    dt: I32,
    z: I32,
    m0: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,  # noqa: E741
    NB8: cutlass.Constexpr,
    WK: cutlass.Constexpr,
):
    g = lane // 4
    t = lane % 4
    KW = I // WK
    NSTEP = KW // 16
    NCH = NSTEP // 2
    op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(op, cute.make_layout((1, 1, 1)))
    thr_mma = tiled_mma.get_slice(lane)
    tCcA = thr_mma.partition_A(cute.make_identity_tensor((16, 16)))
    tCcB = thr_mma.partition_B(cute.make_identity_tensor((8 * NB8, 16)))
    _tCc = thr_mma.partition_C(cute.make_identity_tensor((16, 8 * NB8)))
    rA0 = cute.make_rmem_tensor(tCcA.shape, BF16)
    rA1 = cute.make_rmem_tensor(tCcA.shape, BF16)
    rA2 = cute.make_rmem_tensor(tCcA.shape, BF16)
    shB = cute.slice_(tCcB.shape, (None, 0, None))
    rB0 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    rB1 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    rB2 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 8 * NB8)), F32)
    t0 = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 8 * NB8)), F32)
    t1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 8 * NB8)), F32)
    zf = cute.make_rmem_tensor(acc[None, 0, 0].layout, F32)
    zf.fill(0.0)
    rW = cute.make_rmem_tensor(cute.make_layout((4, 2)), F32)
    rH = cute.make_rmem_tensor(cute.make_layout((4, NB8)), F32)
    xA = cute.make_rmem_tensor(cute.make_layout(8), F32)
    xB = cute.make_rmem_tensor(cute.make_layout(4), F32)
    acc.fill(0.0)
    d0 = dt * 16

    for k in range(K):
        if ((kmask >> k) & 1) != 0:
            ownbits = I32(0)
            for j in cutlass.range_constexpr(NB8):
                if sOwn[8 * j + g] == k:
                    ownbits = ownbits | (I32(1) << j)
            wg_k = cute.make_tensor(pWg + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
            wu_k = cute.make_tensor(pWu + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
            cw = warp * (KW // 4) + t
            _rd_load(wg_k, wu_k, mHB, rW, rH, z, d0 + g, m0 + g, cw, ownbits, I, NB8)
            for c in range(NCH):
                t0.fill(0.0)
                t1.fill(0.0)
                for sub in cutlass.range_constexpr(2):
                    s = 2 * c + sub
                    _rd_convert(rW, rH, xA, xB, rA0, rA1, rA2, rB0, rB1, rB2, NB8)
                    if s + 1 < NSTEP:
                        _rd_load(
                            wg_k,
                            wu_k,
                            mHB,
                            rW,
                            rH,
                            z,
                            d0 + g,
                            m0 + g,
                            cw + 4 * (s + 1),
                            ownbits,
                            I,
                            NB8,
                        )
                    _mma6(
                        tiled_mma,
                        t0,
                        t1,
                        [rA0],
                        [rA1],
                        [rA2],
                        rB0,
                        rB1,
                        rB2,
                        zf,
                        False,
                        [0],
                        list(range(NB8)),
                    )
                acc.store(acc.load() + (t0.load() + t1.load()))
            if cutlass.const_expr(NSTEP % 2 == 1):
                t0.fill(0.0)
                t1.fill(0.0)
                _rd_convert(rW, rH, xA, xB, rA0, rA1, rA2, rB0, rB1, rB2, NB8)
                _mma6(
                    tiled_mma,
                    t0,
                    t1,
                    [rA0],
                    [rA1],
                    [rA2],
                    rB0,
                    rB1,
                    rB2,
                    zf,
                    False,
                    [0],
                    list(range(NB8)),
                )
                acc.store(acc.load() + (t0.load() + t1.load()))

    for e in cutlass.range_constexpr(cute.size(acc)):
        sRed[lane, e, warp] = acc[e]
    cute.arch.sync_threads()
    for re in cutlass.range_constexpr((cute.size(acc) + WK - 1) // WK):
        e = warp + WK * re
        if e < cute.size(acc):
            value = sRed[lane, e, 0]
            for w in cutlass.range_constexpr(1, WK):
                value = value + sRed[lane, e, w]
            dl = lane // 4 + 8 * ((e // 2) % 2)
            rl = 2 * (lane % 4) + (e % 2) + 8 * (e // 4)
            if m0 + rl < M:
                if sOwn[rl] >= 0:
                    mDN[z, m0 + rl, d0 + dl] = value


@cute.kernel
def k_bwd_rd(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mRI: cute.Tensor,
    mDN: cute.Tensor,
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mE: cute.Tensor,
    mGq: cute.Tensor,
    M: I32,
    aclamp: F32,
    n_gemm: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    NTE: cutlass.Constexpr,  # noqa: E741
    EMODE: cutlass.Constexpr,
    WK: cutlass.Constexpr,
):
    BTHR = 32 * WK
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(F32, cute.make_layout((32, 32, WK), stride=(1, 32, 32 * 32)), 16)
    sOwn = smem.allocate_tensor(I32, cute.make_layout(64), 16)
    sFlag = smem.allocate_tensor(I32, cute.make_layout(WK), 16)
    sGrp = smem.allocate_tensor(I32, cute.make_layout(WK), 16)

    if bid < n_gemm:
        NDT = D // 16
        dt = bid % NDT
        rest = bid // NDT
        z = rest % 2
        rb = rest // 2
        m0 = rb * 64
        o = I32(-1)
        if tidx < 64:
            if m0 + tidx < M:
                o = mRI[2, m0 + tidx]
            sOwn[tidx] = o
        bits = I32(0)
        if o >= 0:
            bits = I32(1) << o
        for sh in cutlass.range_constexpr(5):
            bits = bits | cute.arch.shuffle_sync_bfly(bits, offset=1 << sh)
        bal = cute.arch.vote_ballot_sync(o >= 0)
        if lane == 0:
            f = I32(0)
            if (bal & U32(0xFFFF)) != U32(0):
                f = f | I32(1)
            if (bal >> U32(16)) != U32(0):
                f = f | I32(2)
            sFlag[warp] = bits
            sGrp[warp] = f
        cute.arch.sync_threads()
        kmask = sFlag[0] | sFlag[1]
        gm = sGrp[0] | (sGrp[1] << 2)
        nm = I32(0)
        if gm != 0:
            nm = I32(1)
        if (gm >> 1) != 0:
            nm = I32(2)
        if (gm >> 2) != 0:
            nm = I32(3)
        if (gm >> 3) != 0:
            nm = I32(4)
        if kmask != 0:
            if nm == 4:
                _bwd_rd_body(
                    mHB, pWg, pWu, mDN, sOwn, sRed, M, kmask, warp, lane, dt, z, m0, D, I, K, 8, WK
                )
            elif nm == 3:
                _bwd_rd_body(
                    mHB, pWg, pWu, mDN, sOwn, sRed, M, kmask, warp, lane, dt, z, m0, D, I, K, 6, WK
                )
            elif nm == 2:
                _bwd_rd_body(
                    mHB, pWg, pWu, mDN, sOwn, sRed, M, kmask, warp, lane, dt, z, m0, D, I, K, 4, WK
                )
            else:
                _bwd_rd_body(
                    mHB, pWg, pWu, mDN, sOwn, sRed, M, kmask, warp, lane, dt, z, m0, D, I, K, 2, WK
                )
    else:
        RF_ROWS = BTHR // 4
        rf_id = bid - n_gemm
        k = rf_id % K
        part = lane // 8
        row = (rf_id // K) * RF_ROWS + warp * 8 + lane % 8
        valid = I32(0)
        ds = I32(0)
        own = I32(-1)
        zc = I32(0)
        if row < M:
            valid = mRI[0, row]
            ds = mRI[1, row]
            own = mRI[2, row]
            zc = mRI[3, row]
        ep = F64(0.0)
        if valid != 0:
            for tt in cutlass.range_constexpr((NTE + 3) // 4):
                tq = tt * 4 + part
                if tq < NTE:
                    ep = ep + mPART[k, tq, 0, row].to(F64)
        e64 = _row4_sum_f64(ep)
        if part == 0:
            if row < M:
                e64 = e64 + mBD[k, 0].to(F64)
                c64 = aclamp.to(F64)
                ev = F64(0.0)
                if valid != 0:
                    sig = mEstd[k, ds]
                    mu = mEmean[k, ds]
                    if cutlass.const_expr(EMODE == 1):
                        ec = e64
                        if ec > c64:
                            ec = c64
                        if ec < -c64:
                            ec = -c64
                        ev = sig * cute.math.sinh(ec) + mu
                    else:
                        ev = sig * e64 + mu
                    ev = ev + mErefs[k, ds, zc]
                mE[k, row] = ev
                if own == k:
                    sig = mEstd[k, ds]
                    gv = F64(0.0)
                    if cutlass.const_expr(EMODE == 1):
                        ae = e64
                        if ae < F64(0.0):
                            ae = -ae
                        if ae <= c64:
                            gv = sig * cute.math.cosh(e64)
                    else:
                        gv = sig
                    mGq[row] = gv
                elif own < 0:
                    if k == 0:
                        mGq[row] = F64(0.0)


@cute.jit
def _bwd_rd32_body(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mDN: cute.Tensor,
    sOwn: cute.Tensor,
    sRed: cute.Tensor,
    M: I32,
    kmask: I32,
    warp: I32,
    lane: I32,
    dt: I32,
    z: I32,
    m0: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,  # noqa: E741
    NB8: cutlass.Constexpr,
    WK: cutlass.Constexpr,
):
    g = lane // 4
    t = lane % 4
    KW = I // WK
    NSTEP = KW // 16
    NCH = NSTEP // 2
    op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(op, cute.make_layout((1, 1, 1)))
    thr_mma = tiled_mma.get_slice(lane)
    tCcA = thr_mma.partition_A(cute.make_identity_tensor((16, 16)))
    tCcB = thr_mma.partition_B(cute.make_identity_tensor((8 * NB8, 16)))
    _tCc = thr_mma.partition_C(cute.make_identity_tensor((16, 8 * NB8)))
    rA0 = cute.make_rmem_tensor(tCcA.shape, BF16)
    rA1 = cute.make_rmem_tensor(tCcA.shape, BF16)
    rA2 = cute.make_rmem_tensor(tCcA.shape, BF16)
    shB = cute.slice_(tCcB.shape, (None, 0, None))
    rB0 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    rB1 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    rB2 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 8 * NB8)), F32)
    t1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 8 * NB8)), F32)
    zf = cute.make_rmem_tensor(acc[None, 0, 0].layout, F32)
    zf.fill(0.0)
    rW = cute.make_rmem_tensor(cute.make_layout((4, 2)), F32)
    rH = cute.make_rmem_tensor(cute.make_layout((4, NB8)), F32)
    xA = cute.make_rmem_tensor(cute.make_layout(8), F32)
    xB = cute.make_rmem_tensor(cute.make_layout(4), F32)
    acc.fill(0.0)
    d0 = dt * 16

    for k in range(K):
        if ((kmask >> k) & 1) != 0:
            ownbits = I32(0)
            for j in cutlass.range_constexpr(NB8):
                if sOwn[8 * j + g] == k:
                    ownbits = ownbits | (I32(1) << j)
            wg_k = cute.make_tensor(pWg + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
            wu_k = cute.make_tensor(pWu + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
            cw = warp * (KW // 4) + t
            _rd_load(wg_k, wu_k, mHB, rW, rH, z, d0 + g, m0 + g, cw, ownbits, I, NB8)
            for c in range(NCH):
                t1.fill(0.0)
                for sub in cutlass.range_constexpr(2):
                    s = 2 * c + sub
                    _rd_convert(rW, rH, xA, xB, rA0, rA1, rA2, rB0, rB1, rB2, NB8)
                    if s + 1 < NSTEP:
                        _rd_load(
                            wg_k,
                            wu_k,
                            mHB,
                            rW,
                            rH,
                            z,
                            d0 + g,
                            m0 + g,
                            cw + 4 * (s + 1),
                            ownbits,
                            I,
                            NB8,
                        )
                    _mma6_fwd_merged(
                        tiled_mma,
                        t1,
                        t1,
                        [rA0],
                        [rA1],
                        [rA2],
                        rB0,
                        rB1,
                        rB2,
                        zf,
                        False,
                        [0],
                        list(range(NB8)),
                    )
                acc.store(acc.load() + t1.load())
            if cutlass.const_expr(NSTEP % 2 == 1):
                t1.fill(0.0)
                _rd_convert(rW, rH, xA, xB, rA0, rA1, rA2, rB0, rB1, rB2, NB8)
                _mma6_fwd_merged(
                    tiled_mma,
                    t1,
                    t1,
                    [rA0],
                    [rA1],
                    [rA2],
                    rB0,
                    rB1,
                    rB2,
                    zf,
                    False,
                    [0],
                    list(range(NB8)),
                )
                acc.store(acc.load() + t1.load())

    for e in cutlass.range_constexpr(cute.size(acc)):
        sRed[lane, e, warp] = acc[e]
    cute.arch.sync_threads()
    for re in cutlass.range_constexpr((cute.size(acc) + WK - 1) // WK):
        e = warp + WK * re
        if e < cute.size(acc):
            value = sRed[lane, e, 0]
            for w in cutlass.range_constexpr(1, WK):
                value = value + sRed[lane, e, w]
            dl = lane // 4 + 8 * ((e // 2) % 2)
            rl = 2 * (lane % 4) + (e % 2) + 8 * (e // 4)
            if m0 + rl < M:
                if sOwn[rl] >= 0:
                    mDN[z, m0 + rl, d0 + dl] = value


@cute.kernel
def k_bwd_rd32(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mRI: cute.Tensor,
    mDN: cute.Tensor,
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mE: cute.Tensor,
    mGq: cute.Tensor,
    M: I32,
    aclamp: F32,
    n_gemm: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    NTE: cutlass.Constexpr,  # noqa: E741
    EMODE: cutlass.Constexpr,
    WK: cutlass.Constexpr,
):
    BTHR = 32 * WK
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(F32, cute.make_layout((32, 16, WK), stride=(1, 32, 32 * 16)), 16)
    sOwn = smem.allocate_tensor(I32, cute.make_layout(32), 16)
    sFlag = smem.allocate_tensor(I32, cute.make_layout(WK), 16)
    sGrp = smem.allocate_tensor(I32, cute.make_layout(WK), 16)

    if bid < n_gemm:
        NDT = D // 16
        dt = bid % NDT
        rest = bid // NDT
        z = rest % 2
        rb = rest // 2
        m0 = rb * 32
        o = I32(-1)
        if tidx < 32:
            if m0 + tidx < M:
                o = mRI[2, m0 + tidx]
            sOwn[tidx] = o
        bits = I32(0)
        if o >= 0:
            bits = I32(1) << o
        for sh in cutlass.range_constexpr(5):
            bits = bits | cute.arch.shuffle_sync_bfly(bits, offset=1 << sh)
        bal = cute.arch.vote_ballot_sync(o >= 0)
        if lane == 0:
            f = I32(0)
            if (bal & U32(0xFFFF)) != U32(0):
                f = f | I32(1)
            if (bal >> U32(16)) != U32(0):
                f = f | I32(2)
            sFlag[warp] = bits
            sGrp[warp] = f
        cute.arch.sync_threads()
        kmask = sFlag[0]
        gm = sGrp[0]
        nm = I32(0)
        if gm != 0:
            nm = I32(1)
        if (gm >> 1) != 0:
            nm = I32(2)
        if kmask != 0:
            if nm == 2:
                _bwd_rd32_body(
                    mHB, pWg, pWu, mDN, sOwn, sRed, M, kmask, warp, lane, dt, z, m0, D, I, K, 4, WK
                )
            else:
                _bwd_rd32_body(
                    mHB, pWg, pWu, mDN, sOwn, sRed, M, kmask, warp, lane, dt, z, m0, D, I, K, 2, WK
                )
    else:
        RF_ROWS = BTHR // 4
        rf_id = bid - n_gemm
        k = rf_id % K
        part = lane // 8
        row = (rf_id // K) * RF_ROWS + warp * 8 + lane % 8
        valid = I32(0)
        ds = I32(0)
        own = I32(-1)
        zc = I32(0)
        if row < M:
            valid = mRI[0, row]
            ds = mRI[1, row]
            own = mRI[2, row]
            zc = mRI[3, row]
        ep = F64(0.0)
        if valid != 0:
            for tt in cutlass.range_constexpr((NTE + 3) // 4):
                tq = tt * 4 + part
                if tq < NTE:
                    ep = ep + mPART[k, tq, 0, row].to(F64)
        e64 = _row4_sum_f64(ep)
        if part == 0:
            if row < M:
                e64 = e64 + mBD[k, 0].to(F64)
                c64 = aclamp.to(F64)
                ev = F64(0.0)
                if valid != 0:
                    sig = mEstd[k, ds]
                    mu = mEmean[k, ds]
                    if cutlass.const_expr(EMODE == 1):
                        ec = e64
                        if ec > c64:
                            ec = c64
                        if ec < -c64:
                            ec = -c64
                        ev = sig * cute.math.sinh(ec) + mu
                    else:
                        ev = sig * e64 + mu
                    ev = ev + mErefs[k, ds, zc]
                mE[k, row] = ev
                if own == k:
                    sig = mEstd[k, ds]
                    gv = F64(0.0)
                    if cutlass.const_expr(EMODE == 1):
                        ae = e64
                        if ae < F64(0.0):
                            ae = -ae
                        if ae <= c64:
                            gv = sig * cute.math.cosh(e64)
                    else:
                        gv = sig
                    mGq[row] = gv
                elif own < 0:
                    if k == 0:
                        mGq[row] = F64(0.0)


RW_WK = 8
RW_HR = 64
RW_DT = 32
RW_LD = 36


@cute.jit
def _rw_load(
    wg_k: cute.Tensor,
    wu_k: cute.Tensor,
    mHB: cute.Tensor,
    rW: cute.Tensor,
    rH: cute.Tensor,
    s: I32,
    wrow: I32,
    hrow: I32,
    t: I32,
    ownbits: I32,
    I: cutlass.Constexpr,  # noqa: E741
    NB8: cutlass.Constexpr,
):  # noqa: E741
    """Raw operands of k16 step s of the concatenated [gate | up] reduction: W rows wrow + 8 h (h < 4) and the hbar rows hrow + 8 j, four consecutive fp32 at quarter t each."""
    c4 = s * 4 + t
    if s * 16 < I:
        for h in cutlass.range_constexpr(4):
            v = cute.local_tile(wg_k[wrow + 8 * h, None], (4,), (c4,))
            v = cute.make_tensor(v.iterator.align(16), v.layout)
            cute.autovec_copy(v, rW[None, h])
    else:
        for h in cutlass.range_constexpr(4):
            v = cute.local_tile(wu_k[wrow + 8 * h, None], (4,), (c4 - I // 4,))
            v = cute.make_tensor(v.iterator.align(16), v.layout)
            cute.autovec_copy(v, rW[None, h])
    for j in cutlass.range_constexpr(NB8):
        if ((ownbits >> j) & 1) != 0:
            hv = cute.local_tile(mHB[hrow + 8 * j, None], (4,), (c4,))
            hv = cute.make_tensor(hv.iterator.align(16), hv.layout)
            cute.autovec_copy(hv, rH[None, j])


def _rw_convert(rW, rH, xA, rA0, rA1, rA2, rB0, rB1, rB2, NB8):
    """Split one k16 step's staged operands into bf16 pieces."""
    for mi in range(2):
        xA[0] = rW[0, 2 * mi]
        xA[1] = rW[1, 2 * mi]
        xA[2] = rW[0, 2 * mi + 1]
        xA[3] = rW[1, 2 * mi + 1]
        xA[4] = rW[2, 2 * mi]
        xA[5] = rW[3, 2 * mi]
        xA[6] = rW[2, 2 * mi + 1]
        xA[7] = rW[3, 2 * mi + 1]
        _split_frag(xA, xA, rA0[mi], rA1[mi], rA2[mi])
    for j in range(NB8):
        _split_frag(rH[None, j], rH[None, j], rB0[j], rB1[j], rB2[j])


@cute.jit
def _bwd_rw_body(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    sOwn: cute.Tensor,
    sRed: cute.Tensor,
    kmask: I32,
    warp: I32,
    lane: I32,
    d0: I32,
    p: I32,
    m0: I32,
    r0: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,  # noqa: E741
    NB8: cutlass.Constexpr,
    WK: cutlass.Constexpr,
    NPL: cutlass.Constexpr,
):
    g = lane // 4
    t = lane % 4
    TOT = (2 * I) // 16
    NQ = NPL * WK
    q = p * WK + warp
    s_beg = (q * TOT) // NQ
    nst = ((q + 1) * TOT) // NQ - s_beg
    op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(op, cute.make_layout((1, 1, 1)))
    thr_mma = tiled_mma.get_slice(lane)
    tCcA = thr_mma.partition_A(cute.make_identity_tensor((16, 16)))
    tCcB = thr_mma.partition_B(cute.make_identity_tensor((8 * NB8, 16)))
    rA0 = [cute.make_rmem_tensor(tCcA.shape, BF16) for _ in range(2)]
    rA1 = [cute.make_rmem_tensor(tCcA.shape, BF16) for _ in range(2)]
    rA2 = [cute.make_rmem_tensor(tCcA.shape, BF16) for _ in range(2)]
    shB = cute.slice_(tCcB.shape, (None, 0, None))
    rB0 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    rB1 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    rB2 = [cute.make_rmem_tensor(shB, BF16) for _ in range(NB8)]
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((32, 8 * NB8)), F32)
    t1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((32, 8 * NB8)), F32)
    zf = cute.make_rmem_tensor(acc[None, 0, 0].layout, F32)
    zf.fill(0.0)
    rW = cute.make_rmem_tensor(cute.make_layout((4, 4)), F32)
    rH = cute.make_rmem_tensor(cute.make_layout((4, NB8)), F32)
    xA = cute.make_rmem_tensor(cute.make_layout(8), F32)
    _xB = cute.make_rmem_tensor(cute.make_layout(4), F32)
    acc.fill(0.0)

    for k in range(K):
        if ((kmask >> k) & 1) != 0:
            ownbits = I32(0)
            for j in cutlass.range_constexpr(NB8):
                if sOwn[r0 + 8 * j + g] == k:
                    ownbits = ownbits | (I32(1) << j)
            wg_k = cute.make_tensor(pWg + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
            wu_k = cute.make_tensor(pWu + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
            rH.fill(0.0)
            _rw_load(wg_k, wu_k, mHB, rW, rH, s_beg, d0 + g, m0 + r0 + g, t, ownbits, I, NB8)
            for c in range((nst + 1) // 2):
                t1.fill(0.0)
                nsub = nst - 2 * c
                if nsub > 2:
                    nsub = 2
                for sub in range(nsub):
                    r = 2 * c + sub
                    _rw_convert(rW, rH, xA, rA0, rA1, rA2, rB0, rB1, rB2, NB8)
                    if r + 1 < nst:
                        _rw_load(
                            wg_k,
                            wu_k,
                            mHB,
                            rW,
                            rH,
                            s_beg + r + 1,
                            d0 + g,
                            m0 + r0 + g,
                            t,
                            ownbits,
                            I,
                            NB8,
                        )
                    _mma6_fwd_merged(
                        tiled_mma,
                        t1,
                        t1,
                        rA0,
                        rA1,
                        rA2,
                        rB0,
                        rB1,
                        rB2,
                        zf,
                        False,
                        [0, 1],
                        list(range(NB8)),
                    )
                acc.store(acc.load() + t1.load())

    for mi in cutlass.range_constexpr(2):
        for j in cutlass.range_constexpr(NB8):
            for v in cutlass.range_constexpr(4):
                rl = r0 + 2 * t + (v % 2) + 8 * j
                dl = g + 8 * (v // 2) + 16 * mi
                sRed[warp, rl, dl] = acc[v, mi, j]


@cute.kernel
def k_bwd_rw(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mRI: cute.Tensor,
    mDN: cute.Tensor,
    mDh: cute.Tensor,
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mE: cute.Tensor,
    mGq: cute.Tensor,
    M: I32,
    aclamp: F32,
    n_gemm: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    NTE: cutlass.Constexpr,  # noqa: E741
    EMODE: cutlass.Constexpr,
    WK: cutlass.Constexpr,
    NPL: cutlass.Constexpr,
):
    BTHR = 32 * WK
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(
        F32, cute.make_layout((WK, RW_HR, RW_DT), stride=(RW_HR * RW_LD, RW_LD, 1)), 16
    )
    sOwn = smem.allocate_tensor(I32, cute.make_layout(RW_HR), 16)
    sFlag = smem.allocate_tensor(I32, cute.make_layout(WK), 16)
    sGrp = smem.allocate_tensor(I32, cute.make_layout(WK), 16)

    if bid < n_gemm:
        NDT = D // RW_DT
        dt = bid % NDT
        rest = bid // NDT
        p = rest % NPL
        rb = rest // NPL
        m0 = rb * RW_HR
        d0 = dt * RW_DT
        o = I32(-1)
        if tidx < RW_HR:
            if m0 + tidx < M:
                o = mRI[2, m0 + tidx]
            sOwn[tidx] = o
        bits = I32(0)
        if o >= 0:
            bits = I32(1) << o
        for sh in cutlass.range_constexpr(5):
            bits = bits | cute.arch.shuffle_sync_bfly(bits, offset=1 << sh)
        bal = cute.arch.vote_ballot_sync(o >= 0)
        if lane == 0:
            f = I32(0)
            if (bal & U32(0xFFFF)) != U32(0):
                f = f | I32(1)
            if (bal >> U32(16)) != U32(0):
                f = f | I32(2)
            sFlag[warp] = bits
            sGrp[warp] = f
        cute.arch.sync_threads()
        kmask = sFlag[0] | sFlag[1]
        gm = sGrp[0] | (sGrp[1] << 2)
        nm = I32(0)
        if gm != 0:
            nm = I32(1)
        if (gm >> 1) != 0:
            nm = I32(2)
        if (gm >> 2) != 0:
            nm = I32(3)
        if (gm >> 3) != 0:
            nm = I32(4)
        if kmask != 0:
            if nm == 4:
                _bwd_rw_body(
                    mHB,
                    pWg,
                    pWu,
                    sOwn,
                    sRed,
                    kmask,
                    warp,
                    lane,
                    d0,
                    p,
                    m0,
                    I32(0),
                    D,
                    I,
                    K,
                    4,
                    WK,
                    NPL,
                )
                _bwd_rw_body(
                    mHB,
                    pWg,
                    pWu,
                    sOwn,
                    sRed,
                    kmask,
                    warp,
                    lane,
                    d0,
                    p,
                    m0,
                    I32(32),
                    D,
                    I,
                    K,
                    4,
                    WK,
                    NPL,
                )
            elif nm == 3:
                _bwd_rw_body(
                    mHB,
                    pWg,
                    pWu,
                    sOwn,
                    sRed,
                    kmask,
                    warp,
                    lane,
                    d0,
                    p,
                    m0,
                    I32(0),
                    D,
                    I,
                    K,
                    6,
                    WK,
                    NPL,
                )
            elif nm == 2:
                _bwd_rw_body(
                    mHB,
                    pWg,
                    pWu,
                    sOwn,
                    sRed,
                    kmask,
                    warp,
                    lane,
                    d0,
                    p,
                    m0,
                    I32(0),
                    D,
                    I,
                    K,
                    4,
                    WK,
                    NPL,
                )
            else:
                _bwd_rw_body(
                    mHB,
                    pWg,
                    pWu,
                    sOwn,
                    sRed,
                    kmask,
                    warp,
                    lane,
                    d0,
                    p,
                    m0,
                    I32(0),
                    D,
                    I,
                    K,
                    2,
                    WK,
                    NPL,
                )
        cute.arch.sync_threads()
        if kmask != 0:
            for u in cutlass.range_constexpr(RW_HR * RW_DT // BTHR):
                e = tidx + BTHR * u
                rl = e // RW_DT
                dl = e % RW_DT
                if rl < 16 * nm:
                    if m0 + rl < M:
                        if sOwn[rl] >= 0:
                            value = sRed[0, rl, dl]
                            for w in cutlass.range_constexpr(1, WK):
                                value = value + sRed[w, rl, dl]
                            if p < 2:
                                mDN[p, m0 + rl, d0 + dl] = value
                            else:
                                mDh[m0 + rl, d0 + dl] = value
    else:
        RF_ROWS = BTHR // 4
        rf_id = bid - n_gemm
        k = rf_id % K
        part = lane // 8
        row = (rf_id // K) * RF_ROWS + warp * 8 + lane % 8
        valid = I32(0)
        ds = I32(0)
        own = I32(-1)
        zc = I32(0)
        if row < M:
            valid = mRI[0, row]
            ds = mRI[1, row]
            own = mRI[2, row]
            zc = mRI[3, row]
        ep = F64(0.0)
        if valid != 0:
            for tt in cutlass.range_constexpr((NTE + 3) // 4):
                tq = tt * 4 + part
                if tq < NTE:
                    ep = ep + mPART[k, tq, 0, row].to(F64)
        e64 = _row4_sum_f64(ep)
        if part == 0:
            if row < M:
                e64 = e64 + mBD[k, 0].to(F64)
                c64 = aclamp.to(F64)
                ev = F64(0.0)
                if valid != 0:
                    sig = mEstd[k, ds]
                    mu = mEmean[k, ds]
                    if cutlass.const_expr(EMODE == 1):
                        ec = e64
                        if ec > c64:
                            ec = c64
                        if ec < -c64:
                            ec = -c64
                        ev = sig * cute.math.sinh(ec) + mu
                    else:
                        ev = sig * e64 + mu
                    ev = ev + mErefs[k, ds, zc]
                mE[k, row] = ev
                if own == k:
                    sig = mEstd[k, ds]
                    gv = F64(0.0)
                    if cutlass.const_expr(EMODE == 1):
                        ae = e64
                        if ae < F64(0.0):
                            ae = -ae
                        if ae <= c64:
                            gv = sig * cute.math.cosh(e64)
                    else:
                        gv = sig
                    mGq[row] = gv
                elif own < 0:
                    if k == 0:
                        mGq[row] = F64(0.0)


LG_BD = 64
LG_BR = 64
LG_BK = 32
LG_ST = 3
LG_THR = 128


@cute.jit
def _rf_rows_lg(
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mRI: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mE: cute.Tensor,
    mGq: cute.Tensor,
    M: I32,
    aclamp: F32,
    rf_id: I32,
    warp: I32,
    lane: I32,
    K: cutlass.Constexpr,
    NTE: cutlass.Constexpr,
    EMODE: cutlass.Constexpr,
):
    k = rf_id % K
    part = lane // 8
    row = (rf_id // K) * 32 + warp * 8 + lane % 8
    valid = I32(0)
    ds = I32(0)
    own = I32(-1)
    zc = I32(0)
    if row < M:
        valid = mRI[0, row]
        ds = mRI[1, row]
        own = mRI[2, row]
        zc = mRI[3, row]
    ep = F64(0.0)
    if valid != 0:
        for tt in cutlass.range_constexpr((NTE + 3) // 4):
            tq = tt * 4 + part
            if tq < NTE:
                ep = ep + mPART[k, tq, 0, row].to(F64)
    e64 = _row4_sum_f64(ep)
    if part == 0:
        if row < M:
            e64 = e64 + mBD[k, 0].to(F64)
            c64 = aclamp.to(F64)
            ev = F64(0.0)
            if valid != 0:
                sig = mEstd[k, ds]
                mu = mEmean[k, ds]
                if cutlass.const_expr(EMODE == 1):
                    ec = e64
                    if ec > c64:
                        ec = c64
                    if ec < -c64:
                        ec = -c64
                    ev = sig * cute.math.sinh(ec) + mu
                else:
                    ev = sig * e64 + mu
                ev = ev + mErefs[k, ds, zc]
            mE[k, row] = ev
            if own == k:
                sig = mEstd[k, ds]
                gv = F64(0.0)
                if cutlass.const_expr(EMODE == 1):
                    ae = e64
                    if ae < F64(0.0):
                        ae = -ae
                    if ae <= c64:
                        gv = sig * cute.math.cosh(e64)
                else:
                    gv = sig
                mGq[row] = gv
            elif own < 0:
                if k == 0:
                    mGq[row] = F64(0.0)


@cute.jit
def _bwd_lg_gemm(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mRI: cute.Tensor,
    mDN: cute.Tensor,
    M: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    NORD: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    KT = I // LG_BK
    NDT = D // LG_BD
    bj = bid % NDT
    rest = bid // NDT
    z = rest % 2
    ordinal_class = (rest // 2) % NORD
    bmr = rest // (2 * NORD)
    m0 = bmr * LG_BR

    smem = cutlass.utils.SmemAllocator()
    sW = smem.allocate_tensor(
        F32, cute.make_layout((LG_BD, LG_BK, LG_ST), stride=(LG_BK, 1, LG_BD * LG_BK)), 16
    )
    sH = smem.allocate_tensor(
        F32, cute.make_layout((LG_BR, LG_BK, LG_ST), stride=(LG_BK, 1, LG_BR * LG_BK)), 16
    )
    pl_atom = cute.make_layout((8, LG_BK), stride=(LG_BK, 1))
    pl_w = cute.tile_to_shape(pl_atom, (LG_BD, LG_BK), (0, 1))
    pl_h = cute.tile_to_shape(pl_atom, (LG_BR, LG_BK), (0, 1))
    pl_swz = cute.make_swizzle(2, 4, 3)
    sPW0 = smem.allocate_tensor(BF16, pl_w, 16, pl_swz)
    sPW1 = smem.allocate_tensor(BF16, pl_w, 16, pl_swz)
    sPW2 = smem.allocate_tensor(BF16, pl_w, 16, pl_swz)
    sPH0 = smem.allocate_tensor(BF16, pl_h, 16, pl_swz)
    sPH1 = smem.allocate_tensor(BF16, pl_h, 16, pl_swz)
    sPH2 = smem.allocate_tensor(BF16, pl_h, 16, pl_swz)
    sOwn = smem.allocate_tensor(I32, cute.make_layout(LG_BR), 16)
    sFlag = smem.allocate_tensor(I32, cute.make_layout(LG_THR // 32), 16)

    bits = I32(0)
    if tidx < LG_BR:
        o = I32(-1)
        if m0 + tidx < M:
            o = mRI[2, m0 + tidx]
        sOwn[tidx] = o
        if o >= 0:
            bits = I32(1) << o
    for sh in cutlass.range_constexpr(5):
        bits = bits | cute.arch.shuffle_sync_bfly(bits, offset=1 << sh)
    if lane == 0:
        sFlag[warp] = bits
    cute.arch.sync_threads()
    kmask = sFlag[0] | sFlag[1]
    selected = I32(0)
    owner_rank = I32(0)
    for kk_owner in cutlass.range_constexpr(K):
        if ((kmask >> kk_owner) & 1) != 0:
            if owner_rank % NORD == ordinal_class:
                selected = selected | (I32(1) << kk_owner)
            owner_rank = owner_rank + 1

    if selected != 0:
        atom_cp = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            F32,
            num_bits_per_copy=128,
        )
        tc = cute.make_tiled_copy_tv(
            atom_cp,
            cute.make_layout((LG_THR // (LG_BK // 4), LG_BK // 4), stride=(LG_BK // 4, 1)),
            cute.make_layout((1, 4)),
        )
        thr_c = tc.get_slice(tidx)
        HROWS = LG_THR // (LG_BK // 4)
        HREP = LG_BR // HROWS
        hrow = tidx // (LG_BK // 4)
        hcol = tidx % (LG_BK // 4)
        hb_z = cute.make_tensor(mHB.iterator + z * I, cute.make_layout((M, I), stride=(2 * I, 1)))
        gH = cute.local_tile(hb_z, (LG_BR, LG_BK), (bmr, None))
        gH = cute.make_tensor(gH.iterator.align(16), gH.layout)
        tHg = thr_c.partition_S(gH)
        tHs = thr_c.partition_D(sH)
        tWs = thr_c.partition_D(sW)

        op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, 16, 16)
        )
        thr_mma = tiled_mma.get_slice(tidx)
        tCsW0 = thr_mma.partition_A(sPW0)
        tCsH0 = thr_mma.partition_B(sPH0)
        rA0 = tiled_mma.make_fragment_A(tCsW0)
        rA1 = tiled_mma.make_fragment_A(tCsW0)
        rA2 = tiled_mma.make_fragment_A(tCsW0)
        rB0 = tiled_mma.make_fragment_B(tCsH0)
        rB1 = tiled_mma.make_fragment_B(tCsH0)
        rB2 = tiled_mma.make_fragment_B(tCsH0)
        s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BF16), tiled_mma
        )
        thr_s2rA = s2r_A.get_slice(tidx)
        tXs0 = thr_s2rA.partition_S(sPW0)
        tXs1 = thr_s2rA.partition_S(sPW1)
        tXs2 = thr_s2rA.partition_S(sPW2)
        tXr0 = thr_s2rA.retile(rA0)
        tXr1 = thr_s2rA.retile(rA1)
        tXr2 = thr_s2rA.retile(rA2)
        s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), BF16), tiled_mma
        )
        thr_s2rB = s2r_B.get_slice(tidx)
        tYs0 = thr_s2rB.partition_S(sPH0)
        tYs1 = thr_s2rB.partition_S(sPH1)
        tYs2 = thr_s2rB.partition_S(sPH2)
        tYr0 = thr_s2rB.retile(rB0)
        tYr1 = thr_s2rB.retile(rB1)
        tYr2 = thr_s2rB.retile(rB2)
        acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((LG_BD, LG_BR)), F32)
        t0 = cute.make_rmem_tensor(thr_mma.partition_shape_C((LG_BD, LG_BR)), F32)
        t1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((LG_BD, LG_BR)), F32)
        zf = cute.make_rmem_tensor(acc[None, 0, 0].layout, F32)
        zf.fill(0.0)
        tCc = thr_mma.partition_C(cute.make_identity_tensor((LG_BD, LG_BR)))
        NMI = cute.size(acc, mode=[1])
        NNI = cute.size(acc, mode=[2])
        acc.fill(0.0)
        own_rows = cute.make_rmem_tensor(cute.make_layout(HREP), cutlass.Boolean)
        rv4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        NWR = LG_BD // HROWS
        rvall = cute.make_rmem_tensor(cute.make_layout((4, NWR + HREP), stride=(1, 4)), F32)
        rp0 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
        rp1 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
        rp2 = cute.make_rmem_tensor(cute.make_layout(4), BF16)

        for k in range(K):
            if ((selected >> k) & 1) != 0:
                for hr in cutlass.range_constexpr(HREP):
                    own_rows[hr] = sOwn[hrow + HROWS * hr] == k
                wg_k = cute.make_tensor(pWg + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
                wu_k = cute.make_tensor(pWu + k * (D * I), cute.make_layout((D, I), stride=(I, 1)))
                gWg = cute.local_tile(wg_k, (LG_BD, LG_BK), (bj, None))
                gWu = cute.local_tile(wu_k, (LG_BD, LG_BK), (bj, None))
                gWg = cute.make_tensor(gWg.iterator.align(16), gWg.layout)
                gWu = cute.make_tensor(gWu.iterator.align(16), gWu.layout)
                tWgG = thr_c.partition_S(gWg)
                tWgU = thr_c.partition_S(gWu)
                for s0 in cutlass.range_constexpr(LG_ST - 1):
                    if z == 0:
                        cute.copy(tc, tWgG[None, None, None, s0], tWs[None, None, None, s0])
                    else:
                        cute.copy(tc, tWgU[None, None, None, s0], tWs[None, None, None, s0])
                    for hr in cutlass.range_constexpr(HREP):
                        if own_rows[hr]:
                            cute.copy(tc, tHg[None, hr, None, s0], tHs[None, hr, None, s0])
                    cute.arch.cp_async_commit_group()
                for kt in range(KT):
                    slot = kt % LG_ST
                    cute.arch.cp_async_wait_group(LG_ST - 2)
                    cute.arch.sync_threads()
                    nk = kt + LG_ST - 1
                    if nk < KT:
                        ws = nk % LG_ST
                        if z == 0:
                            cute.copy(tc, tWgG[None, None, None, nk], tWs[None, None, None, ws])
                        else:
                            cute.copy(tc, tWgU[None, None, None, nk], tWs[None, None, None, ws])
                        for hr in cutlass.range_constexpr(HREP):
                            if own_rows[hr]:
                                cute.copy(tc, tHg[None, hr, None, nk], tHs[None, hr, None, ws])
                    cute.arch.cp_async_commit_group()
                    for hr in cutlass.range_constexpr(NWR):
                        rr = hrow + HROWS * hr
                        cute.autovec_copy(
                            cute.local_tile(sW[rr, None, slot], (4,), (hcol,)), rvall[None, hr]
                        )
                    for hr in cutlass.range_constexpr(HREP):
                        rr = hrow + HROWS * hr
                        for q in cutlass.range_constexpr(4):
                            rvall[q, NWR + hr] = F32(0.0)
                        if own_rows[hr]:
                            cute.autovec_copy(
                                cute.local_tile(sH[rr, None, slot], (4,), (hcol,)),
                                rvall[None, NWR + hr],
                            )
                    for hr in cutlass.range_constexpr(NWR):
                        rr = hrow + HROWS * hr
                        _split_frag(rvall[None, hr], rv4, rp0, rp1, rp2)
                        cute.autovec_copy(rp0, cute.local_tile(sPW0[rr, None], (4,), (hcol,)))
                        cute.autovec_copy(rp1, cute.local_tile(sPW1[rr, None], (4,), (hcol,)))
                        cute.autovec_copy(rp2, cute.local_tile(sPW2[rr, None], (4,), (hcol,)))
                    for hr in cutlass.range_constexpr(HREP):
                        rr = hrow + HROWS * hr
                        _split_frag(rvall[None, NWR + hr], rv4, rp0, rp1, rp2)
                        cute.autovec_copy(rp0, cute.local_tile(sPH0[rr, None], (4,), (hcol,)))
                        cute.autovec_copy(rp1, cute.local_tile(sPH1[rr, None], (4,), (hcol,)))
                        cute.autovec_copy(rp2, cute.local_tile(sPH2[rr, None], (4,), (hcol,)))
                    cute.arch.sync_threads()
                    t0.fill(0.0)
                    t1.fill(0.0)
                    for kk in cutlass.range_constexpr(LG_BK // 16):
                        for mi in cutlass.range_constexpr(NMI):
                            cute.copy(s2r_A, tXs0[None, mi, kk], tXr0[None, mi, kk])
                            cute.copy(s2r_A, tXs1[None, mi, kk], tXr1[None, mi, kk])
                            cute.copy(s2r_A, tXs2[None, mi, kk], tXr2[None, mi, kk])
                        cute.copy(s2r_B, tYs0[None, None, kk], tYr0[None, None, kk])
                        cute.copy(s2r_B, tYs1[None, None, kk], tYr1[None, None, kk])
                        cute.copy(s2r_B, tYs2[None, None, kk], tYr2[None, None, kk])
                        _mma6(
                            tiled_mma,
                            t0,
                            t1,
                            [rA0[None, mi, kk] for mi in range(NMI)],
                            [rA1[None, mi, kk] for mi in range(NMI)],
                            [rA2[None, mi, kk] for mi in range(NMI)],
                            [rB0[None, ni, kk] for ni in range(NNI)],
                            [rB1[None, ni, kk] for ni in range(NNI)],
                            [rB2[None, ni, kk] for ni in range(NNI)],
                            zf,
                            False,
                            list(range(NMI)),
                            list(range(NNI)),
                        )
                    acc.store(acc.load() + (t0.load() + t1.load()))
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

        for e in cutlass.range_constexpr(cute.size(acc)):
            dl = tCc[e][0]
            rl = tCc[e][1]
            if m0 + rl < M:
                owner = sOwn[rl]
                if owner >= 0:
                    if ((selected >> owner) & 1) != 0:
                        mDN[z, m0 + rl, bj * LG_BD + dl] = acc[e]


@cute.kernel
def k_bwd_lg(
    mHB: cute.Tensor,
    pWg: cute.Pointer,
    pWu: cute.Pointer,
    mRI: cute.Tensor,
    mDN: cute.Tensor,
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mE: cute.Tensor,
    mGq: cute.Tensor,
    M: I32,
    aclamp: F32,
    n_gemm: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,  # noqa: E741
    NTE: cutlass.Constexpr,
    EMODE: cutlass.Constexpr,
    NORD: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    if bid < n_gemm:
        _bwd_lg_gemm(mHB, pWg, pWu, mRI, mDN, M, D, I, K, NORD)
    else:
        _rf_rows_lg(
            mPART,
            mBD,
            mRI,
            mEmean,
            mEstd,
            mErefs,
            mE,
            mGq,
            M,
            aclamp,
            bid - n_gemm,
            tidx // 32,
            tidx % 32,
            K,
            NTE,
            EMODE,
        )


@cute.kernel
def k_gfin(
    mX: cute.Tensor,
    mG: cute.Tensor,
    mRI: cute.Tensor,
    mR: cute.Tensor,
    mGq: cute.Tensor,
    mDN: cute.Tensor,
    mDEDH: cute.Tensor,
    mE: cute.Tensor,
    mSid: cute.Tensor,
    mEnergy: cute.Tensor,
    M: I32,
    S: I32,
    n_rows: I32,
    D: cutlass.Constexpr,
    K: cutlass.Constexpr,
    NZ: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(F64, cute.make_layout((4, K), stride=(K, 1)), 16)
    if bid < n_rows:
        row = bid
        if row < M:
            own = mRI[2, row]
            r = mR[row]
            NC = (D + 255) // 256
            rG = cute.make_rmem_tensor(cute.make_layout((2, NC)), F32)
            rX = cute.make_rmem_tensor(cute.make_layout((2, NC)), F32)
            if own >= 0:
                for c in cutlass.range_constexpr((D + 255) // 256):
                    j = c * 256 + 2 * tidx
                    if j < D:
                        cute.autovec_copy(cute.local_tile(mG, (2,), (j // 2,)), rG[None, c])
                        cute.autovec_copy(
                            cute.local_tile(mX[row, None], (2,), (j // 2,)), rX[None, c]
                        )
            if own >= 0:
                g = mGq[row]
                rD0 = cute.make_rmem_tensor(cute.make_layout((2, NC)), F32)
                rD1 = cute.make_rmem_tensor(cute.make_layout((2, NC)), F32)
                if cutlass.const_expr(NZ == 3):
                    rD2 = cute.make_rmem_tensor(cute.make_layout((2, NC)), F32)
                rOut = cute.make_rmem_tensor(cute.make_layout(2), F32)
                dot = F64(0.0)
                for c in cutlass.range_constexpr((D + 255) // 256):
                    j = c * 256 + 2 * tidx
                    if j < D:
                        cute.autovec_copy(
                            cute.local_tile(mDN[0, row, None], (2,), (j // 2,)), rD0[None, c]
                        )
                        cute.autovec_copy(
                            cute.local_tile(mDN[1, row, None], (2,), (j // 2,)), rD1[None, c]
                        )
                        if cutlass.const_expr(NZ == 3):
                            cute.autovec_copy(
                                cute.local_tile(mDEDH[row, None], (2,), (j // 2,)), rD2[None, c]
                            )
                        for q in cutlass.range_constexpr(2):
                            h = rD0[q, c].to(F64) + rD1[q, c].to(F64)
                            if cutlass.const_expr(NZ == 3):
                                h = h + rD2[q, c].to(F64)
                            dn = h * rG[q, c].to(F64)
                            xhat = rX[q, c].to(F64) * r
                            dot = dot + dn * xhat
                dot = _warp_sum_f64(dot)
                if lane == 0:
                    sRed[warp, 0] = dot
                cute.arch.sync_threads()
                total = F64(0.0)
                for w in cutlass.range_constexpr(4):
                    total = total + sRed[w, 0]
                proj = total / F64(D)
                for c in cutlass.range_constexpr((D + 255) // 256):
                    j = c * 256 + 2 * tidx
                    if j < D:
                        for q in cutlass.range_constexpr(2):
                            h = rD0[q, c].to(F64) + rD1[q, c].to(F64)
                            if cutlass.const_expr(NZ == 3):
                                h = h + rD2[q, c].to(F64)
                            v = rG[q, c].to(F64) * h - (rX[q, c].to(F64) * r) * proj
                            rOut[q] = (g.to(F64) * r * v).to(F32)
                        cute.autovec_copy(rOut, cute.local_tile(mDEDH[row, None], (2,), (j // 2,)))
            else:
                rZero = cute.make_rmem_tensor(cute.make_layout(2), F32)
                rZero.fill(0.0)
                for c in cutlass.range_constexpr((D + 255) // 256):
                    j = c * 256 + 2 * tidx
                    if j < D:
                        cute.autovec_copy(rZero, cute.local_tile(mDEDH[row, None], (2,), (j // 2,)))
    else:
        s = bid - n_rows
        accs = cute.make_rmem_tensor(cute.make_layout(K), F64)
        accs.fill(0.0)
        rS = cute.make_rmem_tensor(cute.make_layout(4), I64)
        rEv = cute.make_rmem_tensor(cute.make_layout((4, K), stride=(K, 1)), F64)
        for base in range(0, M, 512):
            for u in cutlass.range_constexpr(4):
                rr = base + u * 128 + tidx
                rS[u] = I64(-1)
                if rr < M:
                    rS[u] = mSid[rr]
                    for k in cutlass.range_constexpr(K):
                        rEv[u, k] = mE[k, rr]
            for u in cutlass.range_constexpr(4):
                if rS[u] == s.to(I64):
                    for k in cutlass.range_constexpr(K):
                        accs[k] = accs[k] + rEv[u, k]
        for k in cutlass.range_constexpr(K):
            v = _warp_sum_f64(accs[k])
            if lane == 0:
                sRed[warp, k] = v
        cute.arch.sync_threads()
        if tidx < K:
            t = F64(0.0)
            for w in cutlass.range_constexpr(4):
                t = t + sRed[w, tidx]
            mEnergy[s, tidx] = t


def _row4_sum_f64(v):
    for sh in range(2):
        b = v.bitcast(I64)
        lo = (b & I64(0xFFFFFFFF)).to(I32)
        hi = (b >> I64(32)).to(I32)
        lo2 = cute.arch.shuffle_sync_bfly(lo, offset=8 << sh)
        hi2 = cute.arch.shuffle_sync_bfly(hi, offset=8 << sh)
        o = (hi2.to(I64) << I64(32)) | (lo2.to(I64) & I64(0xFFFFFFFF))
        v = v + o.bitcast(F64)
    return v


@cute.jit
def _sum_parts(
    mPART: cute.Tensor,
    k: I32,
    chans: cutlass.Constexpr,
    row: I32,
    part: I32,
    pred: cutlass.Boolean,
    outt: cute.Tensor,
    NTE: cutlass.Constexpr,
):
    """outt[j] = per-row fixed-order fp64 sum of the NTE forward partials of channel chans[j] (four lanes spaced by eight own one row)."""
    NQ = (NTE + 3) // 4
    CG = max(1, 64 // NQ)
    NG = (len(chans) + CG - 1) // CG
    for g in cutlass.range_constexpr(NG):
        grp = chans[g * CG : (g + 1) * CG]
        vals = cute.make_rmem_tensor(cute.make_layout((NQ, len(grp)), stride=(len(grp), 1)), F32)
        vals.fill(0.0)
        if pred:
            for j in cutlass.range_constexpr(len(grp)):
                for tt in cutlass.range_constexpr(NQ):
                    t = tt * 4 + part
                    if t < NTE:
                        vals[tt, j] = mPART[k, t, grp[j], row]
        for j in cutlass.range_constexpr(len(grp)):
            acc0 = F64(0.0)
            acc1 = F64(0.0)
            acc2 = F64(0.0)
            acc3 = F64(0.0)
            for tt in cutlass.range_constexpr(NQ):
                if cutlass.const_expr(tt % 4 == 0):
                    acc0 = acc0 + vals[tt, j].to(F64)
                elif cutlass.const_expr(tt % 4 == 1):
                    acc1 = acc1 + vals[tt, j].to(F64)
                elif cutlass.const_expr(tt % 4 == 2):
                    acc2 = acc2 + vals[tt, j].to(F64)
                else:
                    acc3 = acc3 + vals[tt, j].to(F64)
            acc = (acc0 + acc1) + (acc2 + acc3)
            outt[g * CG + j] = _row4_sum_f64(acc)


@cute.kernel
def k_drows(
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mRI: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mFmean: cute.Tensor,
    mFstd: cute.Tensor,
    mE: cute.Tensor,
    mF: cute.Tensor,
    mSC: cute.Tensor,
    M: I32,
    aclamp: F32,
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    NTE: cutlass.Constexpr,
    EMODE: cutlass.Constexpr,
    FMODE: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    mt, k, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    part = lane // 8
    row = mt * 32 + warp * 8 + lane % 8
    if row < M:
        valid = mRI[0, row]
        outv = cute.make_rmem_tensor(cute.make_layout(OUT), F64)
        _sum_parts(mPART, k, tuple(range(OUT)), row, part, valid != 0, outv, NTE)
        if part == 0:
            ds = mRI[1, row]
            zc = mRI[3, row]
            c64 = aclamp.to(F64)
            for o in cutlass.range_constexpr(OUT):
                outv[o] = outv[o] + mBD[k, o].to(F64)
            ev = F64(0.0)
            f0 = F32(0.0)
            f1 = F32(0.0)
            f2 = F32(0.0)
            if valid != 0:
                e64 = outv[0].to(F64)
                sig = mEstd[k, ds]
                mu = mEmean[k, ds]
                if cutlass.const_expr(EMODE == 1):
                    ec = e64
                    if ec > c64:
                        ec = c64
                    if ec < -c64:
                        ec = -c64
                    ev = sig * cute.math.sinh(ec) + mu
                else:
                    ev = sig * e64 + mu
                ev = ev + mErefs[k, ds, zc]
                fs = mFstd[k, ds]
                fm = mFmean[k, ds]
                p0 = outv[1].to(F64)
                p1 = outv[2].to(F64)
                p2 = outv[3].to(F64)
                if cutlass.const_expr(FMODE == 0):
                    f0 = (p0 * fs + fm).to(F32)
                    f1 = (p1 * fs + fm).to(F32)
                    f2 = (p2 * fs + fm).to(F32)
                elif cutlass.const_expr(FMODE == 1):
                    f0 = (cute.math.sinh(p0) * fs + fm).to(F32)
                    f1 = (cute.math.sinh(p1) * fs + fm).to(F32)
                    f2 = (cute.math.sinh(p2) * fs + fm).to(F32)
                else:
                    rr = cute.math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
                    sc = fs
                    if rr > F64(1e-8):
                        sc = fs * cute.math.sinh(rr) / rr
                    f0 = (p0 * sc).to(F32)
                    f1 = (p1 * sc).to(F32)
                    f2 = (p2 * sc).to(F32)
            mE[k, row] = ev
            mF[row, k, 0] = f0
            mF[row, k, 1] = f1
            mF[row, k, 2] = f2
            if cutlass.const_expr(OUT == 10):
                for c in cutlass.range_constexpr(6):
                    sv = F64(0.0)
                    if valid != 0:
                        sv = outv[4 + c]
                    mSC[k, c, row] = sv


@cute.kernel
def k_dsamp(
    mE: cute.Tensor,
    mSC: cute.Tensor,
    mSid: cute.Tensor,
    mDsid: cute.Tensor,
    mSmean: cute.Tensor,
    mSstd: cute.Tensor,
    mEnergy: cute.Tensor,
    mST: cute.Tensor,
    M: I32,
    K: cutlass.Constexpr,
    DS: cutlass.Constexpr,
    EFS: cutlass.Constexpr,
    SMODE: cutlass.Constexpr,
    SPOOL: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    s, kslot, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    NV = 8 if EFS else 2
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(F64, cute.make_layout((8, NV), stride=(NV, 1)), 16)
    sTot = smem.allocate_tensor(F64, cute.make_layout(NV), 16)
    accs = cute.make_rmem_tensor(cute.make_layout(NV), F64)
    accs.fill(0.0)
    NSC = 6 if EFS else 1
    rS = cute.make_rmem_tensor(cute.make_layout(4), I64)
    rEv = cute.make_rmem_tensor(cute.make_layout(4), F64)
    rSc = cute.make_rmem_tensor(cute.make_layout((4, NSC), stride=(NSC, 1)), F64)
    st_s = F64(0.0)
    st_m = F64(0.0)
    if cutlass.const_expr(EFS):
        if tidx < 6:
            dv = mDsid[s]
            if dv < I64(0):
                dv = I64(0)
            if dv > I64(DS - 1):
                dv = I64(DS - 1)
            st_s = mSstd[kslot, dv.to(I32)]
            st_m = mSmean[kslot, dv.to(I32)]
    for base in range(0, M, 1024):
        for u in cutlass.range_constexpr(4):
            rr = base + u * 256 + tidx
            rS[u] = I64(-1)
            if rr < M:
                rS[u] = mSid[rr]
                rEv[u] = mE[kslot, rr]
                if cutlass.const_expr(EFS):
                    for c in cutlass.range_constexpr(6):
                        rSc[u, c] = mSC[kslot, c, rr]
        for u in cutlass.range_constexpr(4):
            if rS[u] == s.to(I64):
                accs[0] = accs[0] + rEv[u]
                accs[NV - 1] = accs[NV - 1] + F64(1.0)
                if cutlass.const_expr(EFS):
                    for c in cutlass.range_constexpr(6):
                        accs[1 + c] = accs[1 + c] + rSc[u, c].to(F64)
    for v in cutlass.range_constexpr(NV):
        t = _warp_sum_f64(accs[v])
        if lane == 0:
            sRed[warp, v] = t
    cute.arch.sync_threads()
    for v in range(tidx, NV, 256):
        t = F64(0.0)
        for w in cutlass.range_constexpr(8):
            t = t + sRed[w, v]
        sTot[v] = t
    cute.arch.sync_threads()
    if tidx == 0:
        mEnergy[s, kslot] = sTot[0]
    if cutlass.const_expr(EFS):
        if tidx < 6:
            k = kslot
            c = tidx
            nat = sTot[NV - 1]
            res = F32(0.0)
            if nat > F64(0.0):
                q = sTot[1 + c]
                if cutlass.const_expr(SPOOL == 1):
                    q = q / nat
                ss = st_s
                sm = st_m
                if cutlass.const_expr(SMODE == 1):
                    res = (cute.math.sinh(q) * ss + sm).to(F32)
                else:
                    res = (q * ss + sm).to(F32)
            mST[k, s, c] = res


@cute.kernel
def k_dfin(
    mPART: cute.Tensor,
    mBD: cute.Tensor,
    mRI: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mFmean: cute.Tensor,
    mFstd: cute.Tensor,
    mSmean: cute.Tensor,
    mSstd: cute.Tensor,
    mSid: cute.Tensor,
    mDsid: cute.Tensor,
    mF: cute.Tensor,
    mEnergy: cute.Tensor,
    mST: cute.Tensor,
    M: I32,
    n_rows: I32,
    aclamp: F32,
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    NTE: cutlass.Constexpr,
    DS: cutlass.Constexpr,
    EMODE: cutlass.Constexpr,
    FMODE: cutlass.Constexpr,
    SMODE: cutlass.Constexpr,
    SPOOL: cutlass.Constexpr,
):
    EFS = OUT == 10
    tidx, _, _ = cute.arch.thread_idx()
    bid, kslot, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    part = lane // 8
    row_local = warp * 8 + lane % 8
    NSAMP = 7 if EFS else 1
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(F64, cute.make_layout((8, 2), stride=(2, 1)), 16)
    sTot = smem.allocate_tensor(F64, cute.make_layout(2), 16)
    c64 = aclamp.to(F64)
    if bid < n_rows:
        row = bid * 64 + row_local
        valid = I32(0)
        dsf = I32(0)
        if row < M:
            valid = mRI[0, row]
            dsf = mRI[1, row]
        fs_r = mFstd[kslot, dsf]
        fm_r = mFmean[kslot, dsf]
        outv = [F64(0.0) for _ in range(3)]
        NTT = (NTE + 3) // 4
        pv = cute.make_rmem_tensor(cute.make_layout((3, NTT), stride=(NTT, 1)), F32)
        pv.fill(0.0)
        if valid != 0:
            for c in cutlass.range_constexpr(3):
                for tt in cutlass.range_constexpr(NTT):
                    t = tt * 4 + part
                    if t < NTE:
                        pv[c, tt] = mPART[kslot, t, 1 + c, row]
        for c in cutlass.range_constexpr(3):
            acc = F64(0.0)
            for tt in cutlass.range_constexpr(NTT):
                acc = acc + pv[c, tt].to(F64)
            outv[c] = _row4_sum_f64(acc)
        if part == 0:
            if row < M:
                f0 = F32(0.0)
                f1 = F32(0.0)
                f2 = F32(0.0)
                if valid != 0:
                    fs = fs_r
                    fm = fm_r
                    p0 = outv[0] + mBD[kslot, 1].to(F64)
                    p1 = outv[1] + mBD[kslot, 2].to(F64)
                    p2 = outv[2] + mBD[kslot, 3].to(F64)
                    if cutlass.const_expr(FMODE == 0):
                        f0 = (p0 * fs + fm).to(F32)
                        f1 = (p1 * fs + fm).to(F32)
                        f2 = (p2 * fs + fm).to(F32)
                    elif cutlass.const_expr(FMODE == 1):
                        f0 = (cute.math.sinh(p0) * fs + fm).to(F32)
                        f1 = (cute.math.sinh(p1) * fs + fm).to(F32)
                        f2 = (cute.math.sinh(p2) * fs + fm).to(F32)
                    else:
                        rr = cute.math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
                        sc = fs
                        if rr > F64(1e-8):
                            sc = fs * cute.math.sinh(rr) / rr
                        f0 = (p0 * sc).to(F32)
                        f1 = (p1 * sc).to(F32)
                        f2 = (p2 * sc).to(F32)
                mF[row, kslot, 0] = f0
                mF[row, kslot, 1] = f1
                mF[row, kslot, 2] = f2
    else:
        task = bid - n_rows
        s = task
        chan = I32(0)
        if cutlass.const_expr(EFS):
            s = task // NSAMP
            chan = task - s * NSAMP
        accv = F64(0.0)
        accn = F64(0.0)
        NTT = (NTE + 3) // 4
        pv = cute.make_rmem_tensor(cute.make_layout((2, NTT), stride=(NTT, 1)), F32)
        bd0 = mBD[kslot, 0].to(F64)
        bdc = F64(0.0)
        cc = I32(0)
        st_s = F64(0.0)
        st_m = F64(0.0)
        if cutlass.const_expr(EFS):
            if chan != 0:
                cc = I32(3) + chan
                bdc = mBD[kslot, 3 + chan].to(F64)
                if tidx == 0:
                    dv = mDsid[s]
                    if dv < I64(0):
                        dv = I64(0)
                    if dv > I64(DS - 1):
                        dv = I64(DS - 1)
                    st_s = mSstd[kslot, dv.to(I32)]
                    st_m = mSmean[kslot, dv.to(I32)]
        for rt2 in range(((M + 63) // 64 + 1) // 2):
            rr0 = rt2 * 128 + row_local
            rr1 = rr0 + 64
            match0 = I32(0)
            match1 = I32(0)
            ds0 = I32(0)
            ds1 = I32(0)
            zc0 = I32(0)
            zc1 = I32(0)
            if rr0 < M:
                if mSid[rr0] == s.to(I64):
                    match0 = I32(1)
                ds0 = mRI[1, rr0]
                zc0 = mRI[3, rr0]
            if rr1 < M:
                if mSid[rr1] == s.to(I64):
                    match1 = I32(1)
                ds1 = mRI[1, rr1]
                zc1 = mRI[3, rr1]
            match = [match0, match1]
            dsr = [ds0, ds1]
            zcr = [zc0, zc1]
            sig_r = [mEstd[kslot, dsr[h]] for h in range(2)]
            mu_r = [mEmean[kslot, dsr[h]] for h in range(2)]
            eref_r = [mErefs[kslot, dsr[h], zcr[h]] for h in range(2)]
            pv.fill(0.0)
            for h in cutlass.range_constexpr(2):
                rr = (rt2 * 2 + h) * 64 + row_local
                if match[h] != 0:
                    for tt in cutlass.range_constexpr(NTT):
                        t = tt * 4 + part
                        if t < NTE:
                            pv[h, tt] = mPART[kslot, t, cc, rr]
            vals = [F64(0.0), F64(0.0)]
            for h in cutlass.range_constexpr(2):
                val = F64(0.0)
                for tt in cutlass.range_constexpr(NTT):
                    val = val + pv[h, tt].to(F64)
                vals[h] = _row4_sum_f64(val)
            if part == 0:
                for h in cutlass.range_constexpr(2):
                    if match[h] != 0:
                        if chan == 0:
                            e64 = vals[h] + bd0
                            sig = sig_r[h]
                            mu = mu_r[h]
                            if cutlass.const_expr(EMODE == 1):
                                ec = e64
                                if ec > c64:
                                    ec = c64
                                if ec < -c64:
                                    ec = -c64
                                ev = sig * cute.math.sinh(ec) + mu
                            else:
                                ev = sig * e64 + mu
                            accv = accv + ev + eref_r[h]
                        else:
                            accv = accv + vals[h] + bdc
                            accn = accn + F64(1.0)
        tv = _warp_sum_f64(accv)
        tn = _warp_sum_f64(accn)
        if lane == 0:
            sRed[warp, 0] = tv
            sRed[warp, 1] = tn
        cute.arch.sync_threads()
        if tidx < 2:
            total = F64(0.0)
            for w in cutlass.range_constexpr(8):
                total = total + sRed[w, tidx]
            sTot[tidx] = total
        cute.arch.sync_threads()
        if tidx == 0:
            if chan == 0:
                mEnergy[s, kslot] = sTot[0]
            else:
                nat = sTot[1]
                res = F32(0.0)
                if nat > F64(0.0):
                    q = sTot[0]
                    if cutlass.const_expr(SPOOL == 1):
                        q = q / nat
                    ss = st_s
                    sm = st_m
                    if cutlass.const_expr(SMODE == 1):
                        res = (cute.math.sinh(q) * ss + sm).to(F32)
                    else:
                        res = (q * ss + sm).to(F32)
                mST[kslot, s, chan - 1] = res


@cute.jit
def launch_chain(
    px: cute.Pointer,
    pg: cute.Pointer,
    pwg: cute.Pointer,
    pwu: cute.Pointer,
    pwd: cute.Pointer,
    pbd: cute.Pointer,
    pem: cute.Pointer,
    pes: cute.Pointer,
    per: cute.Pointer,
    pfm: cute.Pointer,
    pfs: cute.Pointer,
    psm: cute.Pointer,
    pss: cute.Pointer,
    pd2s: cute.Pointer,
    pz: cute.Pointer,
    psid: cute.Pointer,
    pdsid: cute.Pointer,
    pwsA: cute.Pointer,
    pwsDN: cute.Pointer,
    pwsHB: cute.Pointer,
    pwsRI: cute.Pointer,
    pwsR: cute.Pointer,
    pwsGQ: cute.Pointer,
    pwsE: cute.Pointer,
    pwsP: cute.Pointer,
    pwsSC: cute.Pointer,
    pwsMXI: cute.Pointer,
    pwsMXV: cute.Pointer,
    pen: cute.Pointer,
    pfo: cute.Pointer,
    pst: cute.Pointer,
    pdh: cute.Pointer,
    M: I32,
    S: I32,
    eps: F32,
    dscale: F32,
    aclamp: F32,
    bfull: I32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,  # noqa: E741
    DS: cutlass.Constexpr,
    FBNI: cutlass.Constexpr,
    G: cutlass.Constexpr,
    EMODE: cutlass.Constexpr,
    FMODE: cutlass.Constexpr,
    SMODE: cutlass.Constexpr,
    SPOOL: cutlass.Constexpr,
    SMALL_DIRECT: cutlass.Constexpr,
    BRB: cutlass.Constexpr,
    NORD: cutlass.Constexpr,
    FSTK: cutlass.Constexpr,
    FBK: cutlass.Constexpr,
    STBK: cutlass.Constexpr,
    BWD: cutlass.Constexpr,
    BTHR: cutlass.Constexpr,
    SPLIT_RF: cutlass.Constexpr,
    NZ: cutlass.Constexpr,
    BWD_RD: cutlass.Constexpr,
    RDWK: cutlass.Constexpr,
    BWD_MERGED: cutlass.Constexpr,
    FBM: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    NK: cutlass.Constexpr,
    PART: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    GRAD = OUT == 1
    EFS = OUT == 10
    NT = I // FBNI
    NTE = NT // G
    C = 1 if GRAD else OUT
    mX = cute.make_tensor(px, cute.make_layout((M, D), stride=(D, 1)))
    mG = cute.make_tensor(pg, cute.make_layout(D))
    mWd = cute.make_tensor(pwd, cute.make_layout((K, I, OUT), stride=(I * OUT, OUT, 1)))
    mBD = cute.make_tensor(pbd, cute.make_layout((K, OUT), stride=(OUT, 1)))
    mEm = cute.make_tensor(pem, cute.make_layout((K, DS), stride=(DS, 1)))
    mEs = cute.make_tensor(pes, cute.make_layout((K, DS), stride=(DS, 1)))
    mEr = cute.make_tensor(per, cute.make_layout((K, DS, ZMAX), stride=(DS * ZMAX, ZMAX, 1)))
    mFm = cute.make_tensor(pfm, cute.make_layout((K, DS), stride=(DS, 1)))
    mFs = cute.make_tensor(pfs, cute.make_layout((K, DS), stride=(DS, 1)))
    mSm = cute.make_tensor(psm, cute.make_layout((K, DS), stride=(DS, 1)))
    mSs = cute.make_tensor(pss, cute.make_layout((K, DS), stride=(DS, 1)))
    mD2S = cute.make_tensor(pd2s, cute.make_layout(DS))
    mZ = cute.make_tensor(pz, cute.make_layout(M))
    mSid = cute.make_tensor(psid, cute.make_layout(M))
    mDsid = cute.make_tensor(pdsid, cute.make_layout(S))
    mA = cute.make_tensor(pwsA, cute.make_layout((3, M, D), stride=(M * D, D, 1)))
    mDN = cute.make_tensor(pwsDN, cute.make_layout((2, M, D), stride=(M * D, D, 1)))
    mHB = cute.make_tensor(pwsHB, cute.make_layout((M, 2 * I), stride=(2 * I, 1)))
    mRI = cute.make_tensor(pwsRI, cute.make_layout((4, M), stride=(M, 1)))
    mR = cute.make_tensor(pwsR, cute.make_layout(M))
    mGq = cute.make_tensor(pwsGQ, cute.make_layout(M))
    mE = cute.make_tensor(pwsE, cute.make_layout((K, M), stride=(M, 1)))
    mP = cute.make_tensor(pwsP, cute.make_layout((K, NTE, C, M), stride=(NTE * C * M, C * M, M, 1)))
    mSC = cute.make_tensor(pwsSC, cute.make_layout((K, 6, M), stride=(6 * M, M, 1)))
    mMXI = cute.make_tensor(pwsMXI, cute.make_layout((M, 2), stride=(2, 1)))
    mMXV = cute.make_tensor(pwsMXV, cute.make_layout((M, 2), stride=(2, 1)))
    mEn = cute.make_tensor(pen, cute.make_layout((S, K), stride=(K, 1)))
    mFo = cute.make_tensor(pfo, cute.make_layout((M, K, 3), stride=(3 * K, 3, 1)))
    mFo1 = cute.make_tensor(pfo, cute.make_layout(M * K * 3))
    mSt = cute.make_tensor(pst, cute.make_layout((K, S, 6), stride=(6 * S, 6, 1)))
    mSt1 = cute.make_tensor(pst, cute.make_layout(K * S * 6))
    mDh = cute.make_tensor(pdh, cute.make_layout((M, D), stride=(D, 1)))

    if cutlass.const_expr(PART == 0):
        k_prep(
            mX,
            mG,
            mZ,
            mSid,
            mDsid,
            mD2S,
            mA,
            mRI,
            mR,
            mHB,
            mDh,
            mFo1,
            mSt1,
            mMXI,
            mMXV,
            M,
            S,
            eps,
            D,
            I,
            K,
            DS,
            GRAD,
            EFS,
        ).launch(grid=[M, 1, 1], block=[128, 1, 1], stream=stream)
    if cutlass.const_expr(PART == 1):
        nmb = (M + FBM - 1) // FBM
        g0 = NTE
        g1 = K
        g2 = nmb
        if bfull != 0:
            g0 = nmb
            g1 = NTE
            g2 = K
        k_fwd(
            mA,
            pwg,
            pwu,
            mWd,
            mRI,
            mMXI,
            mMXV,
            mP,
            mHB,
            M,
            dscale,
            bfull,
            D,
            I,
            OUT,
            G,
            GRAD,
            FSTK,
            FBK,
            FBNI,
            FBM,
            NW,
            NK,
        ).launch(grid=[g0, g1, g2], block=[32 * NW * NK, 1, 1], stream=stream)
    if cutlass.const_expr(PART == 2):
        _launch_rest(
            mX,
            mG,
            mWd,
            mBD,
            mEm,
            mEs,
            mEr,
            mFm,
            mFs,
            mSm,
            mSs,
            mSid,
            mDsid,
            mDN,
            mHB,
            mRI,
            mR,
            mGq,
            mE,
            mP,
            mSC,
            mEn,
            mFo,
            mSt,
            mDh,
            pwg,
            pwu,
            M,
            S,
            aclamp,
            D,
            I,
            K,
            OUT,
            DS,
            NTE,
            EMODE,
            FMODE,
            SMODE,
            SPOOL,
            SMALL_DIRECT,
            BRB,
            NORD,
            STBK,
            BWD,
            BTHR,
            SPLIT_RF,
            NZ,
            BWD_RD,
            RDWK,
            BWD_MERGED,
            stream,
        )


@cute.jit
def _launch_rest(
    mX: cute.Tensor,
    mG: cute.Tensor,
    mWd: cute.Tensor,
    mBD: cute.Tensor,
    mEm: cute.Tensor,
    mEs: cute.Tensor,
    mEr: cute.Tensor,
    mFm: cute.Tensor,
    mFs: cute.Tensor,
    mSm: cute.Tensor,
    mSs: cute.Tensor,
    mSid: cute.Tensor,
    mDsid: cute.Tensor,
    mDN: cute.Tensor,
    mHB: cute.Tensor,
    mRI: cute.Tensor,
    mR: cute.Tensor,
    mGq: cute.Tensor,
    mE: cute.Tensor,
    mP: cute.Tensor,
    mSC: cute.Tensor,
    mEn: cute.Tensor,
    mFo: cute.Tensor,
    mSt: cute.Tensor,
    mDh: cute.Tensor,
    pwg: cute.Pointer,
    pwu: cute.Pointer,
    M: I32,
    S: I32,
    aclamp: F32,
    D: cutlass.Constexpr,
    I: cutlass.Constexpr,  # noqa: E741
    K: cutlass.Constexpr,
    OUT: cutlass.Constexpr,  # noqa: E741
    DS: cutlass.Constexpr,
    NTE: cutlass.Constexpr,
    EMODE: cutlass.Constexpr,
    FMODE: cutlass.Constexpr,
    SMODE: cutlass.Constexpr,
    SPOOL: cutlass.Constexpr,
    SMALL_DIRECT: cutlass.Constexpr,
    BRB: cutlass.Constexpr,
    NORD: cutlass.Constexpr,
    STBK: cutlass.Constexpr,
    BWD: cutlass.Constexpr,
    BTHR: cutlass.Constexpr,
    SPLIT_RF: cutlass.Constexpr,
    NZ: cutlass.Constexpr,
    BWD_RD: cutlass.Constexpr,
    RDWK: cutlass.Constexpr,
    BWD_MERGED: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    GRAD = OUT == 1
    EFS = OUT == 10
    mP = mP
    if cutlass.const_expr(GRAD):
        if cutlass.const_expr(BWD_RD == 4):
            n_gemm = (D // RW_DT) * NZ * ((M + RW_HR - 1) // RW_HR)
            n_rf = ((M + 8 * RDWK - 1) // (8 * RDWK)) * K
            if cutlass.const_expr(SPLIT_RF):
                k_bwd_rw(
                    mHB,
                    pwg,
                    pwu,
                    mRI,
                    mDN,
                    mDh,
                    mP,
                    mBD,
                    mEm,
                    mEs,
                    mEr,
                    mE,
                    mGq,
                    M,
                    aclamp,
                    0,
                    D,
                    I,
                    K,
                    NTE,
                    EMODE,
                    RDWK,
                    NZ,
                ).launch(grid=[n_rf, 1, 1], block=[32 * RDWK, 1, 1], stream=stream)
            n_rf_after = 0 if SPLIT_RF else n_rf
            k_bwd_rw(
                mHB,
                pwg,
                pwu,
                mRI,
                mDN,
                mDh,
                mP,
                mBD,
                mEm,
                mEs,
                mEr,
                mE,
                mGq,
                M,
                aclamp,
                n_gemm,
                D,
                I,
                K,
                NTE,
                EMODE,
                RDWK,
                NZ,
            ).launch(grid=[n_gemm + n_rf_after, 1, 1], block=[32 * RDWK, 1, 1], stream=stream)
        elif cutlass.const_expr(BWD_RD == 2):
            n_rb = (M + 31) // 32
            n_gemm = (D // 16) * 2 * n_rb
            n_rf = ((M + 8 * RDWK - 1) // (8 * RDWK)) * K
            if cutlass.const_expr(SPLIT_RF):
                k_bwd_rd32(
                    mHB,
                    pwg,
                    pwu,
                    mRI,
                    mDN,
                    mP,
                    mBD,
                    mEm,
                    mEs,
                    mEr,
                    mE,
                    mGq,
                    M,
                    aclamp,
                    0,
                    D,
                    I,
                    K,
                    NTE,
                    EMODE,
                    RDWK,
                ).launch(grid=[n_rf, 1, 1], block=[32 * RDWK, 1, 1], stream=stream)
            n_rf_after = 0 if SPLIT_RF else n_rf
            k_bwd_rd32(
                mHB,
                pwg,
                pwu,
                mRI,
                mDN,
                mP,
                mBD,
                mEm,
                mEs,
                mEr,
                mE,
                mGq,
                M,
                aclamp,
                n_gemm,
                D,
                I,
                K,
                NTE,
                EMODE,
                RDWK,
            ).launch(grid=[n_gemm + n_rf_after, 1, 1], block=[32 * RDWK, 1, 1], stream=stream)
        elif cutlass.const_expr(BWD_RD == 3):
            rf_rows = BTHR // 4
            n_rf = ((M + rf_rows - 1) // rf_rows) * K
            if cutlass.const_expr(SPLIT_RF):
                k_bwd(
                    mHB,
                    pwg,
                    pwu,
                    mRI,
                    mDN,
                    mDh,
                    mP,
                    mBD,
                    mEm,
                    mEs,
                    mEr,
                    mE,
                    mGq,
                    M,
                    aclamp,
                    0,
                    0,
                    D,
                    I,
                    K,
                    NTE,
                    EMODE,
                    BRB,
                    NORD,
                    STBK,
                    BWD,
                    BTHR,
                    NZ,
                    BWD_MERGED,
                ).launch(
                    grid=[n_rf, 1, 1],
                    block=[BTHR, 1, 1],
                    stream=stream,
                    min_blocks_per_mp=(3 if BTHR == 128 else 1),
                )
            n_lg = (D // LG_BD) * ((M + LG_BR - 1) // LG_BR) * 2 * NORD
            n_rf_lg = 0 if SPLIT_RF else ((M + 31) // 32) * K
            k_bwd_lg(
                mHB,
                pwg,
                pwu,
                mRI,
                mDN,
                mP,
                mBD,
                mEm,
                mEs,
                mEr,
                mE,
                mGq,
                M,
                aclamp,
                n_lg,
                D,
                I,
                K,
                NTE,
                EMODE,
                NORD,
            ).launch(
                grid=[n_lg + n_rf_lg, 1, 1],
                block=[LG_THR, 1, 1],
                stream=stream,
                min_blocks_per_mp=2,
            )
        elif cutlass.const_expr(BWD_RD == 1):
            n_rb = (M + 63) // 64
            n_gemm = (D // 16) * 2 * n_rb
            n_rf = ((M + 8 * RDWK - 1) // (8 * RDWK)) * K
            k_bwd_rd(
                mHB,
                pwg,
                pwu,
                mRI,
                mDN,
                mP,
                mBD,
                mEm,
                mEs,
                mEr,
                mE,
                mGq,
                M,
                aclamp,
                n_gemm,
                D,
                I,
                K,
                NTE,
                EMODE,
                RDWK,
            ).launch(grid=[n_gemm + n_rf, 1, 1], block=[32 * RDWK, 1, 1], stream=stream)
        else:
            n_mt = (M + BRB - 1) // BRB
            n_gemm = (D // (16 * BWD)) * n_mt * NZ * NORD
            rf_rows = BTHR // 4
            n_rf = ((M + rf_rows - 1) // rf_rows) * K
            if cutlass.const_expr(SPLIT_RF):
                k_bwd(
                    mHB,
                    pwg,
                    pwu,
                    mRI,
                    mDN,
                    mDh,
                    mP,
                    mBD,
                    mEm,
                    mEs,
                    mEr,
                    mE,
                    mGq,
                    M,
                    aclamp,
                    0,
                    0,
                    D,
                    I,
                    K,
                    NTE,
                    EMODE,
                    BRB,
                    NORD,
                    STBK,
                    BWD,
                    BTHR,
                    NZ,
                    BWD_MERGED,
                ).launch(
                    grid=[n_rf, 1, 1],
                    block=[BTHR, 1, 1],
                    stream=stream,
                    min_blocks_per_mp=(3 if BTHR == 128 else 1),
                )
            n_rf_after = 0 if SPLIT_RF else n_rf
            k_bwd(
                mHB,
                pwg,
                pwu,
                mRI,
                mDN,
                mDh,
                mP,
                mBD,
                mEm,
                mEs,
                mEr,
                mE,
                mGq,
                M,
                aclamp,
                n_gemm,
                n_mt,
                D,
                I,
                K,
                NTE,
                EMODE,
                BRB,
                NORD,
                STBK,
                BWD,
                BTHR,
                NZ,
                BWD_MERGED,
            ).launch(
                grid=[n_gemm + n_rf_after, 1, 1],
                block=[BTHR, 1, 1],
                stream=stream,
                min_blocks_per_mp=(3 if BTHR == 128 else 1),
            )
        n_rows = M
        k_gfin(mX, mG, mRI, mR, mGq, mDN, mDh, mE, mSid, mEn, M, S, n_rows, D, K, NZ).launch(
            grid=[n_rows + S, 1, 1], block=[128, 1, 1], stream=stream
        )
    else:
        if cutlass.const_expr(SMALL_DIRECT):
            n_direct_rows = (M + 63) // 64
            k_dfin(
                mP,
                mBD,
                mRI,
                mEm,
                mEs,
                mEr,
                mFm,
                mFs,
                mSm,
                mSs,
                mSid,
                mDsid,
                mFo,
                mEn,
                mSt,
                M,
                n_direct_rows,
                aclamp,
                K,
                OUT,
                NTE,
                DS,
                EMODE,
                FMODE,
                SMODE,
                SPOOL,
            ).launch(
                grid=[n_direct_rows + S * (7 if EFS else 1), K, 1], block=[256, 1, 1], stream=stream
            )
        else:
            k_drows(
                mP,
                mBD,
                mRI,
                mEm,
                mEs,
                mEr,
                mFm,
                mFs,
                mE,
                mFo,
                mSC,
                M,
                aclamp,
                K,
                OUT,
                NTE,
                EMODE,
                FMODE,
            ).launch(grid=[(M + 31) // 32, K, 1], block=[NTHR, 1, 1], stream=stream)
            k_dsamp(mE, mSC, mSid, mDsid, mSm, mSs, mEn, mSt, M, K, DS, EFS, SMODE, SPOOL).launch(
                grid=[S, K, 1], block=[256, 1, 1], stream=stream
            )


_COMPILED = {}
_NSM = {}


def _num_sms(dev):
    """Streaming-multiprocessor count of the device (read once per device)."""
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _NSM.get(key)
    if n is None:
        n = int(torch.cuda.get_device_properties(key).multi_processor_count)
        _NSM[key] = n
    return n


def _align(v, a=256):
    return (v + a - 1) // a * a


def _plan(M, D, I, K, OUT, ws_bytes, FBNI):  # noqa: E741
    """Workspace regions (byte offsets) and the forward N-tile grouping G (smallest that fits)."""
    grad = OUT == 1
    C = 1 if grad else OUT
    NT = I // FBNI
    G = 1
    while True:
        NTE = NT // G
        off = 0
        reg = {}
        reg["A"] = 0
        reg["DN"] = 0
        off = _align(8 * M * D)
        reg["HB"] = off
        off = _align(off + 8 * M * I)
        reg["RI"] = off
        off = _align(off + 16 * M)
        reg["R"] = off
        off = _align(off + 8 * M)
        reg["GQ"] = off
        off = _align(off + 8 * M)
        reg["E"] = off
        off = _align(off + 8 * K * M)
        reg["SC"] = off
        off = _align(off + (48 * K * M if OUT == 10 else 4))
        reg["MXI"] = off
        off = _align(off + 8 * M)
        reg["MXV"] = off
        off = _align(off + 8 * M)
        psz = 4 * K * NTE * C * M
        if not grad and psz <= 8 * M * I:
            reg["P"] = reg["HB"]
        else:
            reg["P"] = off
            off = _align(off + psz)
        if off <= ws_bytes:
            return reg, G
        G += 1
        while NT % G != 0:
            G += 1


def _plan_split(M, D, I, K, OUT, S, ws_bytes, FBNI):  # noqa: E741
    """Use the retired A tail for full-width gradient partials when it fits."""
    reg, G = _plan(M, D, I, K, OUT, ws_bytes, FBNI)
    split_rf = False
    if OUT == 1 and G > 1 and (M > 2 * BM or S > 1):
        tail = _align(6 * M * D)
        partial_bytes = 4 * K * (I // FBNI) * M
        if tail + partial_bytes <= 8 * M * D:
            reg["P"] = tail
            G = 1
            split_rf = True
    return reg, G, split_rf


def _select_fbni(M, D, I, K, OUT, S, ws_bytes):  # noqa: E741
    _, narrow_g, _ = _plan_split(M, D, I, K, OUT, S, ws_bytes, 32)
    return 64 if OUT == 1 and narrow_g > 1 and not (M <= 2 * BM and S == 1) else 32


def _select_nw(M, D, I, K, OUT, S, ws_bytes, fbni, nsm):  # noqa: E741
    """Forward warps per CTA for small calls (gate columns per CTA = 8 NW)."""
    if fbni != 32 or M > 2 * BM or (D <= 768 and S > 1):
        return 4, fbni
    best = (-(-(K * I // 32) // nsm) * 4, 0, 4)
    for nw in (6,):
        if I % (8 * nw) != 0:
            continue
        if _plan_split(M, D, I, K, OUT, S, ws_bytes, 8 * nw)[1] != 1:
            continue
        cost = -(-(K * I // (8 * nw)) // nsm) * nw
        if (cost, 1, nw) < best:
            best = (cost, 1, nw)
    return best[2], 8 * best[2]


def _consts(M, D, I, K, OUT, DS, S, ws_bytes, e_mode, f_mode, s_mode, s_pool, FBNI, NW, nsm):  # noqa: E741
    """Compile-time shape class of one call."""
    _, G, split_rf = _plan_split(M, D, I, K, OUT, S, ws_bytes, FBNI)
    small_direct = OUT != 1 and M <= (4 * BM if OUT == 4 else 6 * BM)
    merged_bwd = OUT == 1 and S == 1 and D > 1280 and M <= 2 * BM
    backward_rows = 48 if merged_bwd else (16 if M <= 2 * BM else 32)
    owner_classes = 1 if M <= 2 * BM or S == 1 else 2
    batch_full = M > 2 * BM
    fwd_rows = 32 if (M <= 2 * BM and D <= 768 and S > 1 and FBNI == 32) else BM
    if NW == 6 or (M <= 2 * BM and S == 1 and FBNI == 32):
        fwd_rows = 48
    fwd_bk = 32 if FBNI == 64 else 64
    fwd_stages = 2
    fwd_nk = 2 if (NW == 6 and fwd_rows == 48 and fwd_bk == 64) else 1
    if NW == 6 and fwd_rows == 48 and fwd_bk == 64 and (D // 64) % 3 == 0:
        fwd_stages = 3
    small_bwd = M <= 2 * BM and D < 1024 and S == 1
    pipe_bwd = M <= 2 * BM and D <= 1280 and I // BKB >= 4 and (I // BKB) % 2 == 0
    bwd_stages = 4 if pipe_bwd else (3 if merged_bwd else 2)
    bwd_dwarps = 1 if small_bwd else (2 if pipe_bwd else 4)
    bwd_threads = 128 if small_bwd else NTHR_BWD
    bwd_planes = (
        3
        if (
            (merged_bwd and M <= 2 * BM)
            or (2 * BM < M <= 4 * BM and (D < 1024 or (D == 1024 and S > 1)))
        )
        else 2
    )
    rd_warps = 8
    bwd_rd = 0
    if (
        OUT == 1
        and M <= 2 * BM
        and S == 1
        and D < 1024
        and D % 16 == 0
        and I % (16 * rd_warps) == 0
    ):
        bwd_rd = 1
    elif (
        OUT == 1
        and M <= 4 * BM
        and S == 1
        and 1024 < D <= 1280
        and D % 16 == 0
        and I % (16 * 4) == 0
    ):
        bwd_rd = 2
        rd_warps = 4
        bwd_planes = 2
    if (
        OUT == 1
        and S == 1
        and (M > 4 * BM or (M > 2 * BM and D > 1024))
        and bwd_rd == 0
        and bwd_planes == 2
        and D % LG_BD == 0
        and I % LG_BK == 0
        and I // LG_BK >= LG_ST
    ):
        bwd_rd = 3
    if (
        OUT == 1
        and S == 1
        and M <= 2 * BM
        and bwd_rd == 0
        and not merged_bwd
        and D % RW_DT == 0
        and I % 16 == 0
        and 3 * (D // RW_DT) <= nsm
    ):
        bwd_rd = 4
        rd_warps = RW_WK
        bwd_planes = 3
    part_on_dh = split_rf and bwd_planes == 2 and K * (I // FBNI // G) <= D
    split_rf = split_rf and not part_on_dh
    return (
        (
            D,
            I,
            K,
            OUT,
            DS,
            FBNI,
            G,
            e_mode,
            f_mode,
            s_mode,
            s_pool,
            small_direct,
            backward_rows,
            owner_classes,
            fwd_stages,
            fwd_bk,
            bwd_stages,
            bwd_dwarps,
            bwd_threads,
            split_rf,
            bwd_planes,
            bwd_rd,
            rd_warps,
            merged_bwd,
            fwd_rows,
            NW,
            fwd_nk,
        ),
        int(batch_full),
        part_on_dh,
    )


def _part_consts(consts, part):
    """The compile key of one launch group: the constexprs the group does not read take canonical values, so shape classes that differ only there share the group's compiled kernels."""
    (
        D,
        I_,
        K,
        OUT,
        DS,
        FBNI,
        G,
        em,
        fm,
        sm,
        sp,
        small,
        brb,
        nord,
        fst,
        fbk,
        stb,
        bwd,
        bthr,
        split,
        nz,
        rd,
        rdwk,
        merged,
        fbm,
        nw,
        nk,
    ) = consts
    if part == 0:
        return (
            D,
            I_,
            K,
            OUT,
            DS,
            32,
            1,
            1,
            2,
            1,
            1,
            False,
            16,
            1,
            2,
            64,
            2,
            1,
            128,
            False,
            2,
            0,
            8,
            False,
            BM,
            4,
            1,
            0,
        )
    if part == 1:
        return (
            D,
            I_,
            K,
            OUT,
            1,
            FBNI,
            G,
            1,
            2,
            1,
            1,
            False,
            16,
            1,
            fst,
            fbk,
            2,
            1,
            128,
            False,
            2,
            0,
            8,
            False,
            fbm,
            nw,
            nk,
            1,
        )
    if OUT == 1:
        fm, sm, sp, small = 2, 1, 1, False
        if rd == 4:
            brb, nord, stb, bwd, bthr, merged = 16, 1, 2, 1, 128, False
    else:
        brb, nord, stb, bwd, bthr, split, nz, rd, rdwk, merged = (
            16,
            1,
            2,
            1,
            128,
            False,
            2,
            0,
            8,
            False,
        )
    return (
        D,
        I_,
        K,
        OUT,
        DS,
        FBNI,
        G,
        em,
        fm,
        sm,
        sp,
        small,
        brb,
        nord,
        2,
        64,
        stb,
        bwd,
        bthr,
        split,
        nz,
        rd,
        rdwk,
        merged,
        BM,
        4,
        1,
        2,
    )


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
    S = int(energy.shape[0])
    DS = int(e_refs.shape[1])
    ws_bytes = int(workspace.numel())
    fbni = _select_fbni(M, D, I_, K, OUT, S, ws_bytes)
    nw, fbni = _select_nw(M, D, I_, K, OUT, S, ws_bytes, fbni, _num_sms(x.device))
    reg, G, _ = _plan_split(M, D, I_, K, OUT, S, ws_bytes, fbni)
    consts, bfull, part_on_dh = _consts(
        M,
        D,
        I_,
        K,
        OUT,
        DS,
        S,
        ws_bytes,
        int(e_mode),
        int(f_mode),
        int(s_mode),
        int(s_pool),
        fbni,
        nw,
        _num_sms(x.device),
    )
    wbase = workspace.data_ptr()

    def P(dt, addr):
        return make_ptr(dt, addr, GM, assumed_align=16)

    args = [
        P(F32, x.data_ptr()),
        P(F32, g_final.data_ptr()),
        P(F32, w_gate.data_ptr()),
        P(F32, w_up.data_ptr()),
        P(F32, w_down.data_ptr()),
        P(F32, b_down.data_ptr()),
        P(F64, e_mean.data_ptr()),
        P(F64, e_std.data_ptr()),
        P(F64, e_refs.data_ptr()),
        P(F64, f_mean.data_ptr()),
        P(F64, f_std.data_ptr()),
        P(F64, s_mean.data_ptr()),
        P(F64, s_std.data_ptr()),
        P(I64, dataset_to_slot.data_ptr()),
        P(I64, Z.data_ptr()),
        P(I64, sid.data_ptr()),
        P(I64, dataset_id.data_ptr()),
        P(BF16, wbase + reg["A"]),
        P(F32, wbase + reg["DN"]),
        P(F32, wbase + reg["HB"]),
        P(I32, wbase + reg["RI"]),
        P(F64, wbase + reg["R"]),
        P(F64, wbase + reg["GQ"]),
        P(F64, wbase + reg["E"]),
        P(F32, dEdh.data_ptr() if part_on_dh else wbase + reg["P"]),
        P(F64, wbase + reg["SC"]),
        P(I32, wbase + reg["MXI"]),
        P(F32, wbase + reg["MXV"]),
        P(F64, energy.data_ptr()),
        P(F32, forces.data_ptr()),
        P(F32, stress.data_ptr()),
        P(F32, dEdh.data_ptr()),
        I32(M),
        I32(S),
        F32(float(eps)),
        F32(float(down_scale)),
        F32(float(atom_clamp)),
        I32(bfull),
    ]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for part in range(3):
        key = _part_consts(consts, part)
        fn = _COMPILED.get(key)
        if fn is None:
            fn = cute.compile(launch_chain, *args, *key, stream)
            _COMPILED[key] = fn
        fn(*args, stream)
