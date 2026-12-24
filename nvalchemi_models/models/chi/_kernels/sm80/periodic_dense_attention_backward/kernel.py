# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import from_dlpack

RT, CT, DH = 128, 32, 128
NPAIR = RT * CT
PPS = NPAIR + 4
NT = 256
NSPLIT = 3
P1 = False
GRP = 2
NTL = 4
WHOLE_DQ = True
NZB = 512
LSTWS = 128
LSTIT = 64
LSTCAP = 1024
NCTA_C = 4096
ECAP = 2048
ECAP_A = 1024 * NSPLIT
ECAP_B = 512 * NSPLIT
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
ROWMASK = True
STOUT = True
NOLIVE = 1.0e30
KNEE = 8.0


def setup(context):  # noqa: ARG001
    return {"state": None, "input_buffers": {}}


def _acc_mn(t: cute.Tensor) -> cute.Tensor:
    """((2, 2), M, N) accumulator -> ((2, M), (2, N)) row / column view."""
    lc = cute.make_layout(t.layout.shape)
    mn = cute.make_layout(
        ((lc.shape[0][1], lc.shape[1]), (lc.shape[0][0], lc.shape[2])),
        stride=((lc.stride[0][1], lc.stride[1]), (lc.stride[0][0], lc.stride[2])),
    )
    return cute.make_tensor(t.iterator, cute.composition(t.layout, mn))


def _tview(s: cute.Tensor, rows: int, cols: int) -> cute.Tensor:
    """(rows, cols) smem tensor -> (cols, rows) transposed view."""
    return cute.composition(s, cute.make_layout((cols, rows), stride=(rows, 1)))


@cute.jit
def _ex2(x):
    return cute.math.exp2(x, fastmath=True)


@cute.jit
def _row_stats(tcoord_mn, mD, mL2, row0, N, rD, rL2):
    for i in cutlass.range_constexpr(cute.size(rD)):
        r = row0 + tcoord_mn[i, 0][0]
        rD[i] = mD[r]
        rL2[i] = mL2[r]


@cute.jit
def _load_rows(tiled_copy, tg, ts, tc, row0, N):
    """cp.async a full release row tile (can_implement requires N % 128 == 0)."""
    for m in cutlass.range_constexpr(cute.size(ts.shape[1])):
        cute.copy(tiled_copy, tg[None, m, None], ts[None, m, None])


@cute.jit
def _load_rows_live(tiled_copy, tg, ts, rowlive, tid):
    """cp.async the 16-row blocks of a 64-row half whose warps have a live pair (bit b of rowlive: rows 16 b .. 16 b + 15); the blocks of dead warps are never read (those warps skip the GEMM)."""
    if rowlive == (1 << (RT // 32)) - 1:
        for m in cutlass.range_constexpr(cute.size(ts.shape[1])):
            cute.copy(tiled_copy, tg[None, m, None], ts[None, m, None])
    else:
        for m in cutlass.range_constexpr(cute.size(ts.shape[1])):
            if (rowlive >> ((tid // 8 + m * (NT // 8)) // 16)) & 1 != 0:
                cute.copy(tiled_copy, tg[None, m, None], ts[None, m, None])


@cute.jit
def _gemm_ss(tiled_mma, acc, rA, rB, sA, sB, cpA, cpB):
    """acc += A B with both operands streamed from smem one k-block ahead (cpA / cpB: (tiled copy, thread slice))."""
    rAv = cpA[1].retile(rA)
    rBv = cpB[1].retile(rB)
    nk = cute.size(sA.shape[2])
    cute.copy(cpA[0], sA[None, None, 0], rAv[None, None, 0])
    cute.copy(cpB[0], sB[None, None, 0], rBv[None, None, 0])
    for k in cutlass.range_constexpr(nk):
        if const_expr(k + 1 < nk):
            cute.copy(cpA[0], sA[None, None, k + 1], rAv[None, None, k + 1])
            cute.copy(cpB[0], sB[None, None, k + 1], rBv[None, None, k + 1])
        cute.gemm(tiled_mma, acc, rA[None, None, k], rB[None, None, k], acc)


@cute.jit
def _gemm_splits(tiled_mma, acc, rA, rB, tsA, sB, cpA, cpB):
    """acc += sum_s A_s B: the B k-block is loaded from smem once for all NSPLIT A terms (tsA: list of partitioned A tiles)."""
    rBv = cpB[1].retile(rB)
    rAv = cpA[1].retile(rA)
    for k in cutlass.range_constexpr(cute.size(sB.shape[2])):
        cute.copy(cpB[0], sB[None, None, k], rBv[None, None, k])
        for sp in cutlass.range_constexpr(len(tsA)):
            cute.copy(cpA[0], tsA[sp][None, None, k], rAv[None, None, k])
            cute.gemm(tiled_mma, acc, rA[None, None, k], rB[None, None, k], acc)


@cute.jit
def _gemm2_ss(tiled_mma, acc1, rA1, rB1, sA1, sB1, acc2, rA2, rB2, sA2, sB2, cpA, cpB):
    """acc1 += A1 B1 and acc2 += A2 B2 in one k-loop (twice the independent MMAs per k-block)."""
    rA1v = cpA[1].retile(rA1)
    rB1v = cpB[1].retile(rB1)
    rA2v = cpA[1].retile(rA2)
    rB2v = cpB[1].retile(rB2)
    nk = cute.size(sA1.shape[2])
    cute.copy(cpA[0], sA1[None, None, 0], rA1v[None, None, 0])
    cute.copy(cpB[0], sB1[None, None, 0], rB1v[None, None, 0])
    cute.copy(cpA[0], sA2[None, None, 0], rA2v[None, None, 0])
    cute.copy(cpB[0], sB2[None, None, 0], rB2v[None, None, 0])
    for k in cutlass.range_constexpr(nk):
        if const_expr(k + 1 < nk):
            cute.copy(cpA[0], sA1[None, None, k + 1], rA1v[None, None, k + 1])
            cute.copy(cpB[0], sB1[None, None, k + 1], rB1v[None, None, k + 1])
            cute.copy(cpA[0], sA2[None, None, k + 1], rA2v[None, None, k + 1])
            cute.copy(cpB[0], sB2[None, None, k + 1], rB2v[None, None, k + 1])
        cute.gemm(tiled_mma, acc1, rA1[None, None, k], rB1[None, None, k], acc1)
        cute.gemm(tiled_mma, acc2, rA2[None, None, k], rB2[None, None, k], acc2)


@cute.jit
def _stage_entries(
    mPP, mT, mB, sStT, sStB, pbase, rows: cutlass.Constexpr, cap: cutlass.Constexpr, tid
):
    """cp.async the band entries (t, b) of the pairs [pbase, pbase + rows * 32) (one contiguous range) into smem when they fit (the caller commits / waits)."""
    eb = mPP[pbase]
    ne = mPP[pbase + rows * CT] - eb
    if ne <= cap:
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
        for k in cutlass.range_constexpr(cap // NT):
            q = k * NT + tid
            if q < ne:
                cute.copy(
                    atom,
                    cute.make_tensor(mT.iterator + (eb + q), cute.make_layout(1)),
                    cute.make_tensor(sStT.iterator + q, cute.make_layout(1)),
                )
                cute.copy(
                    atom,
                    cute.make_tensor(mB.iterator + (eb + q), cute.make_layout(1)),
                    cute.make_tensor(sStB.iterator + q, cute.make_layout(1)),
                )
    return eb, ne


@cute.jit
def _cap2(s_mn, scale):
    """s_mn: raw q.k -> c2 = cap(scale q.k) log2e; returns whether some |x| > KNEE (then cap' is rebuilt from c2 by _capd)."""
    amax = Float32(0.0)
    for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
        for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
            amax = cute.arch.fmax(amax, cute.math.absf(s_mn[i, j]))
    capon = amax * scale > KNEE
    if capon:
        for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
            for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                x = s_mn[i, j] * scale
                a = cute.math.absf(x)
                if a > KNEE:
                    ee = _ex2((a - KNEE) * LOG2E)
                    th = Float32(1.0) - Float32(2.0) * cute.arch.rcp_approx(ee + Float32(1.0))
                    cx = Float32(KNEE) + Float32(2.0) * th
                    if x < 0.0:
                        cx = -cx
                    x = cx
                s_mn[i, j] = x * LOG2E
    else:
        for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
            for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                s_mn[i, j] = s_mn[i, j] * (scale * LOG2E)
    return capon


@cute.jit
def _capd(c2, capon):
    """cap'(x) from the capped logit c2 (log2 units): 1 - th^2, th = (|cap(x)| - 8) / 2 (1 below the knee)."""
    d = Float32(1.0)
    if capon:
        th = cute.arch.fmax(cute.math.absf(c2) * LN2 - KNEE, Float32(0.0)) * Float32(0.5)
        d = Float32(1.0) - th * th
    return d


@cute.jit
def _pair_load(mPP, base, thr_mma, rps, rpe, rows: cutlass.Constexpr):
    """Entry offsets [rps, rpe) of every pair of the thread's fragment; base = the pair-pointer slot of the fragment's (0, 0) pair (a multiple of 4)."""
    base = cute.assume(base, divby=4)
    gPS = cute.make_tensor(mPP.iterator + base, cute.make_layout((rows, CT), stride=(CT, 1)))
    gP2 = cute.make_tensor(mPP.iterator + base + 2, cute.make_layout((rows, CT), stride=(CT, 1)))
    cute.autovec_copy(thr_mma.partition_C(gPS), rps)
    t2 = _acc_mn(thr_mma.partition_C(gP2))
    ps_mn = _acc_mn(rps)
    pe_mn = _acc_mn(rpe)
    for i in cutlass.range_constexpr(cute.size(ps_mn, mode=[0])):
        for j in cutlass.range_constexpr(cute.size(ps_mn, mode=[1]) // 2):
            pe_mn[i, 2 * j] = ps_mn[i, 2 * j + 1]
            pe_mn[i, 2 * j + 1] = t2[i, 2 * j]


@cute.jit
def _tile_core(
    tiled_mma_s,
    thr_mma_s,
    sQ_t,
    sK_t,
    sdO_t,
    sV_t,
    rQ,
    rK,
    rdO,
    rV,
    cpA,
    cpB,
    mLB,
    mPP,
    mT,
    mB,
    t,
    rh0,
    tcoord_mn,
    rD,
    rL2,
    scale,
    acc_s,
    acc_p,
    need_p: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    sStT,
    sStB,
    ebase,
    fast,
):
    """S / dP of one (tile, head) and the pair terms."""
    gLB = cute.make_tensor(
        mLB.iterator + cute.assume(t * NPAIR + rh0 * CT, divby=CT),
        cute.make_layout((rows, CT), stride=(CT, 1)),
    )
    rLB = cute.make_rmem_tensor_like(acc_s)
    cute.autovec_copy(thr_mma_s.partition_C(gLB), rLB)
    rps = cute.make_rmem_tensor_like(acc_s, Int32)
    rcn = cute.make_rmem_tensor_like(acc_s, Int32)
    _pair_load(mPP, t * PPS + rh0 * CT, thr_mma_s, rps, rcn, rows)
    acc_s.fill(0.0)
    acc_p.fill(0.0)
    _gemm2_ss(tiled_mma_s, acc_s, rQ, rK, sQ_t, sK_t, acc_p, rdO, rV, sdO_t, sV_t, cpA, cpB)
    s_mn = _acc_mn(acc_s)
    p_mn = _acc_mn(acc_p)
    capon = _cap2(s_mn, scale)
    e1 = cute.make_rmem_tensor_like(acc_s)
    e2 = cute.make_rmem_tensor_like(acc_s)
    e1_mn = _acc_mn(e1)
    fused_embedding_mn = _acc_mn(e2)
    ps_mn = _acc_mn(rps)
    pe_mn = _acc_mn(rcn)
    if fast:
        for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
            l2 = rL2[i]
            for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                c2 = s_mn[i, j]
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                for q in cutlass.range(ps_mn[i, j] - ebase, pe_mn[i, j] - ebase, unroll=2):
                    te = sStT[q]
                    w = _ex2(te * c2 + sStB[q] - l2)
                    a1 = a1 + w
                    a2 = a2 + te * w
                e1_mn[i, j] = a1
                fused_embedding_mn[i, j] = a2
    else:
        for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
            l2 = rL2[i]
            for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                c2 = s_mn[i, j]
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                for e in cutlass.range(ps_mn[i, j], pe_mn[i, j], unroll=2):
                    te = mT[e]
                    w = _ex2(te * c2 + mB[e] - l2)
                    a1 = a1 + w
                    a2 = a2 + te * w
                e1_mn[i, j] = a1
                fused_embedding_mn[i, j] = a2
    lb_mn = _acc_mn(rLB)
    for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
        l2 = rL2[i]
        dd = rD[i]
        for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
            t0 = _ex2(s_mn[i, j] + lb_mn[i, j] - l2)
            p_mn[i, j] = (
                (p_mn[i, j] - dd) * (t0 + fused_embedding_mn[i, j]) * _capd(s_mn[i, j], capon)
            )
            if const_expr(need_p):
                s_mn[i, j] = t0 + e1_mn[i, j]


def _cfg():
    c = {}
    c["sw128"] = cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
    )
    c["sw32"] = cute.make_composed_layout(
        cute.make_swizzle(2, 3, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    c["sRows"] = cute.tile_to_shape(c["sw128"], (RT, DH), (0, 1))
    c["sCols"] = cute.tile_to_shape(c["sw128"], (CT, DH), (0, 1))
    c["sCols2"] = cute.tile_to_shape(c["sw128"], (CT, DH, 2), (0, 1, 2))
    c["sPS"] = cute.tile_to_shape(c["sw32"], (RT, CT), (0, 1))
    atom_cp = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )
    c["g2s"] = cute.make_tiled_copy_tv(
        atom_cp, cute.make_layout((NT // 8, 8), stride=(8, 1)), cute.make_layout((1, 8))
    )
    c["mma_s"] = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (8, 1, 1), permutation_mnk=(128, 16, 16)
    )
    c["mma_kv"] = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (2, 4, 1), permutation_mnk=(32, 64, 16)
    )
    return c


def _ldsm(mma, operand: str, trans: bool, tid):
    atom = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=trans, num_matrices=4), BFloat16)
    tc = cute.make_tiled_copy_A(atom, mma) if operand == "A" else cute.make_tiled_copy_B(atom, mma)
    return (tc, tc.get_slice(tid))


def _assume16(t: cute.Tensor) -> cute.Tensor:
    st = tuple(cute.assume(s, divby=8) for s in t.stride[:-1]) + (t.stride[-1],)
    return cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=st))


@cute.jit
def _rows_body(
    mO: cute.Tensor,
    mdO: cute.Tensor,
    mLSE: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    bx,
    h,
):
    """D = rowsum(dO o) and lse2 per (head, row): a half warp per row, four rows per warp with loads issued up front."""
    RPW = 4
    tid, _, _ = cute.arch.thread_idx()
    wi = tid // 32
    lane = tid % 32
    l16 = lane % 16
    rbase = (bx * (NT // 32) + wi) * RPW + lane // 16
    rds = [cute.make_rmem_tensor(8, BFloat16) for _ in range(RPW // 2)]
    ros = [cute.make_rmem_tensor(8, Float32) for _ in range(RPW // 2)]
    rls = cute.make_rmem_tensor(RPW // 2, Float32)
    rlv = cute.make_rmem_tensor(RPW // 2, Int32)
    for it in cutlass.range_constexpr(RPW // 2):
        r = rbase + 2 * it
        rlv[it] = Int32(cutlass.select_((mAm[r] != 0) and (mSid[r] >= 0), Int32(1), Int32(0)))
        rls[it] = mLSE[h, r]
        cute.autovec_copy(
            cute.make_tensor(
                mdO.iterator
                + cute.assume(r * mdO.stride[0] + h * mdO.stride[1] + l16 * 8, divby=8),
                cute.make_layout(8),
            ),
            rds[it],
        )
        cute.autovec_copy(
            cute.make_tensor(
                mO.iterator + cute.assume(r * mO.stride[0] + h * mO.stride[1] + l16 * 8, divby=8),
                cute.make_layout(8),
            ),
            ros[it],
        )
    for it in cutlass.range_constexpr(RPW // 2):
        r = rbase + 2 * it
        acc = Float32(0.0)
        for j in cutlass.range_constexpr(8):
            acc = acc + rds[it][j].to(Float32) * ros[it][j]
        for sh in cutlass.range_constexpr(4):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=8 >> sh)
        if l16 == 0:
            dv = Float32(0.0)
            lv = Float32(NOLIVE)
            if rlv[it] != 0:
                dv = acc
                lv = rls[it] * LOG2E
            mD[h, r] = dv
            mL2[h, r] = lv


@cute.jit
def _tiles_body(
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCnt: cute.Tensor,
    mPP: cute.Tensor,
    mDLB: cute.Tensor,
    mDET: cute.Tensor,
    mDEB: cute.Tensor,
    mLBt: cute.Tensor,
    mLV: cute.Tensor,
    CAPT: Int32,
    CAPE: Int32,
    t,
):
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    sMk = smem.allocate_tensor(Int32, cute.make_layout(PPS + 16), 16)
    sCF = smem.allocate_tensor(Int32, cute.make_layout(NT + 16), 16)
    nnz = mCnt[0]
    nent = mCnt[1]
    if t < CAPT:
        if t < nnz:
            if const_expr(True):
                s = mOff[t].to(Int32)
                ee = mOff[t + 1].to(Int32)
                base = t * PPS
                for q in cutlass.range(tid, NPAIR + 1, NT, unroll=1):
                    sMk[q] = Int32(-1)
                cute.arch.barrier()
                for e in cutlass.range(s + tid, ee, NT, unroll=2):
                    p = mPair[e]
                    pv = Int32(-1)
                    if e > s:
                        pv = mPair[e - 1]
                    if p != pv:
                        q0 = p
                        if p - pv <= 16:
                            q0 = pv + 1
                        for q in cutlass.range(q0, p + 1, unroll=1):
                            sMk[q] = e
                cute.arch.barrier()
                CH = (NPAIR + NT) // NT
                c0 = tid * CH
                cf = Int32(-1)
                for k in cutlass.range_constexpr(CH):
                    qq = c0 + (CH - 1 - k)
                    if qq <= NPAIR:
                        vv = sMk[qq]
                        if vv >= 0:
                            cf = vv
                lane = tid % 32
                sfx = cf
                for sh in cutlass.range_constexpr(5):
                    o = cute.arch.shuffle_sync_down(sfx, offset=1 << sh)
                    if sfx < 0 and lane + (1 << sh) < 32:
                        sfx = o
                if lane == 0:
                    sCF[tid // 32] = sfx
                nx = cute.arch.shuffle_sync_down(sfx, offset=1)
                if lane == 31:
                    nx = Int32(-1)
                cute.arch.barrier()
                if nx < 0:
                    for w in cutlass.range(tid // 32 + 1, NT // 32, unroll=1):
                        if nx < 0:
                            nx = sCF[w]
                if nx < 0:
                    nx = ee
                for k in cutlass.range_constexpr(CH):
                    qq = c0 + (CH - 1 - k)
                    if qq <= NPAIR:
                        vv = sMk[qq]
                        if vv >= 0:
                            nx = vv
                        else:
                            sMk[qq] = nx
                cute.arch.barrier()
                for q in cutlass.range(tid, NPAIR + 1, NT, unroll=1):
                    mPP[base + q] = sMk[q]
                rl = cute.make_rmem_tensor(NPAIR // NT, Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        mLBt.iterator
                        + cute.assume(t * NPAIR + tid * (NPAIR // NT), divby=NPAIR // NT),
                        cute.make_layout(NPAIR // NT),
                    ),
                    rl,
                )
                anyl = Int32(0)
                for k in cutlass.range_constexpr(NPAIR // NT):
                    if rl[k] > Float32(-1.0e29):
                        anyl = Int32(1)
                wl = cute.arch.vote_ballot_sync(anyl != 0)
                cute.arch.barrier()
                if tid % 32 == 0:
                    sCF[NT // 32 + tid // 32] = wl
                cute.arch.barrier()
                if tid < 2:
                    lv = Int32(0)
                    for w in cutlass.range_constexpr(NT // 64):
                        if sCF[NT // 32 + tid * (NT // 64) + w] != 0:
                            lv = Int32(1)
                    if sMk[tid * (NPAIR // 2)] < sMk[(tid + 1) * (NPAIR // 2)]:
                        lv = Int32(1)
                    mLV[2 * t + tid] = lv
        else:
            for q in cutlass.range(tid, NPAIR, NT, unroll=1):
                mDLB[t * NPAIR + q] = Float32(0.0)
    else:
        zb = t - CAPT
        for e in cutlass.range(nent + zb * NT + tid, CAPE, NZB * NT, unroll=1):
            mDET[e] = Float32(0.0)
            mDEB[e] = Float32(0.0)


@cute.kernel
def k_prep(
    mO: cute.Tensor,
    mdO: cute.Tensor,
    mLSE: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCnt: cute.Tensor,
    mPP: cute.Tensor,
    mDLB: cute.Tensor,
    mDET: cute.Tensor,
    mDEB: cute.Tensor,
    mLBt: cute.Tensor,
    mLV: cute.Tensor,
    N: Int32,
    CAPT: Int32,
    CAPE: Int32,
    NTB: Int32,
    WITH_PP: cutlass.Constexpr,
):
    bid, _, _ = cute.arch.block_idx()
    nbx = (N + 31) // 32
    if const_expr(WITH_PP):
        if bid < NTB:
            _tiles_body(mOff, mPair, mCnt, mPP, mDLB, mDET, mDEB, mLBt, mLV, CAPT, CAPE, bid)
        else:
            _rows_body(mO, mdO, mLSE, mAm, mSid, mD, mL2, (bid - NTB) % nbx, (bid - NTB) // nbx)
    else:
        _rows_body(mO, mdO, mLSE, mAm, mSid, mD, mL2, bid % nbx, bid // nbx)


@cute.jit
def launch_prep(
    mO,
    mdO,
    mLSE,
    mAm,
    mSid,
    mD,
    mL2,
    mOff,
    mPair,
    mCnt,
    mPP,
    mDLB,
    mDET,
    mDEB,
    mLBt,
    mLV,
    N: Int32,
    HD: Int32,
    CAPT: Int32,
    CAPE: Int32,
    with_pp: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    ntb = CAPT + NZB if const_expr(with_pp) else 0
    k_prep(
        mO,
        mdO,
        mLSE,
        mAm,
        mSid,
        mD,
        mL2,
        mOff,
        mPair,
        mCnt,
        mPP,
        mDLB,
        mDET,
        mDEB,
        mLBt,
        mLV,
        N,
        CAPT,
        CAPE,
        ntb,
        with_pp,
    ).launch(
        grid=[ntb + (N + 31) // 32 * HD, 1, 1],
        block=[NT, 1, 1],
        smem=PPS * 4 + NT * 4 + 256 if const_expr(with_pp) else 0,
        stream=stream,
    )


@cute.jit
def _st_out(mma, tid, rOut, gOut):
    """Write-once bf16 output tile through evict-first stores in the MMA C-fragment layout."""
    r2g_t = cute.make_tiled_copy_C(
        cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            BFloat16,
            num_bits_per_copy=32,
            store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
        ),
        mma,
    )
    r2g = r2g_t.get_slice(tid)
    cute.copy(r2g_t, r2g.retile(rOut), r2g.partition_D(gOut))


@cute.jit
def _st_out_s(mma, tid, rOut, gOut, sptr):
    """The same output tile staged through the (idle) swizzled operand smem, then 16-byte coalesced evict-first stores."""
    sO = cute.make_tensor(
        cute.recast_ptr(sptr, dtype=BFloat16),
        cute.tile_to_shape(
            cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            ),
            (cute.size(gOut, mode=[0]), DH),
            (0, 1),
        ),
    )
    cute.arch.barrier()
    r2s_t = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32), mma
    )
    r2s = r2s_t.get_slice(tid)
    cute.copy(r2s_t, r2s.retile(rOut), r2s.partition_D(sO))
    cute.arch.barrier()
    tv = (cute.make_layout((NT // 16, 16), stride=(16, 1)), cute.make_layout((1, 8)))
    s2r_t = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128), *tv
    )
    r2g_t = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            BFloat16,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
        ),
        *tv,
    )
    tS = s2r_t.get_slice(tid).partition_S(sO)
    rv = cute.make_rmem_tensor_like(tS)
    cute.copy(s2r_t, tS, rv)
    cute.copy(r2g_t, rv, r2g_t.get_slice(tid).partition_D(gOut))


@cute.jit
def _load_kv(
    g2s,
    thr_g,
    mKh,
    mVh,
    tdK,
    tdV,
    cC,
    b,
    N,
    with_v: cutlass.Constexpr = True,
    perm: cutlass.Constexpr = False,
):
    gK = cute.local_tile(mKh, (CT, DH), (b, 0))
    if const_expr(perm):
        gK = _kperm(gK)
    _load_rows(g2s, thr_g.partition_S(gK), tdK, cC, b * CT, N)
    if const_expr(with_v):
        gV = cute.local_tile(mVh, (CT, DH), (b, 0))
        _load_rows(g2s, thr_g.partition_S(gV), tdV, cC, b * CT, N)


def _tview3(s: cute.Tensor, rows: int, cols: int) -> cute.Tensor:
    """(rows, cols, 2) staged smem tensor -> (cols, rows, 2) transposed view."""
    return cute.composition(s, cute.make_layout((cols, rows, 2), stride=(rows, 1, rows * cols)))


@cute.jit
def _split_to_smem(acc, r2s_t, r2s, sbuf, lay, nelem: cutlass.Constexpr):
    """acc (fp32) -> NSPLIT bf16 terms (hi, lo, ...) in consecutive smem tiles of `lay`; acc is consumed."""
    for sp in cutlass.range_constexpr(NSPLIT):
        rT = cute.make_rmem_tensor_like(acc, BFloat16)
        rT.store(acc.load().to(BFloat16))
        if const_expr(sp < NSPLIT - 1):
            acc.store(acc.load() - rT.load().to(Float32))
        cute.copy(
            r2s_t,
            r2s.retile(rT),
            r2s.partition_D(cute.make_tensor(sbuf.iterator + sp * nelem, lay)),
        )


@cute.jit
def _st_plane(acc, mWS, off):
    """Round a producer fragment to bf16 and store two 8-byte streaming vectors per lane without a lane exchange."""
    rb = cute.make_rmem_tensor_like(acc, BFloat16)
    rb.store(acc.load().to(BFloat16))
    rw = cute.recast_tensor(rb, Int32)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyR2GOp(),
        Int32,
        num_bits_per_copy=64,
        store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
    )
    for r in cutlass.range_constexpr(2):
        rv = cute.make_rmem_tensor(2, Int32)
        rv[0] = rw[r]
        rv[1] = rw[r + 2]
        cute.copy(
            atom,
            rv,
            cute.make_tensor(
                cute.recast_ptr(mWS.iterator + cute.assume(off + r * 8 * CT, divby=4), dtype=Int32),
                cute.make_layout(2),
            ),
        )
    return rb


def _kperm(g: cute.Tensor, tiles: int = 1) -> cute.Tensor:
    """View column-tile rows in the producer workspace's permuted order."""
    rs = g.stride[0]
    return cute.make_tensor(
        g.iterator,
        cute.make_layout(
            ((2, 2, 4, 2, tiles), DH), stride=((rs, 16 * rs, 2 * rs, 8 * rs, 32 * rs), 1)
        ),
    )


@cute.jit
def _ws_tiles(mWS, wb, sbase, sXL, first: cutlass.Constexpr, count: cutlass.Constexpr, tid):
    """cp.async consecutive bf16 workspace term planes into consecutive shared-memory planes."""
    atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )
    tc = cute.make_tiled_copy_tv(
        atom, cute.make_layout((NT // 4, 4), stride=(4, 1)), cute.make_layout((1, 8))
    )
    thr = tc.get_slice(tid)
    hp = NPAIR // 2
    for sp in cutlass.range_constexpr(count):
        g = cute.make_tensor(
            mWS.iterator + cute.assume(wb + (first + sp) * hp, divby=hp),
            cute.make_layout((RT // 2, CT), stride=(CT, 1)),
        )
        cute.copy(
            tc, thr.partition_S(g), thr.partition_D(cute.make_tensor(sbase.iterator + sp * hp, sXL))
        )


@cute.jit
def _live_list(mRP, mLV, a, hf, sLst, sWB, tid, both: cutlass.Constexpr = False):
    """The kept tiles of row tile a whose 64-row half hf (both: either half) is live, compacted in order into sLst; returns their count."""
    t_lo = mRP[a]
    t_hi = mRP[a + 1]
    nlive = Int32(0)
    lane = tid % 32
    wi = tid // 32
    for c0 in cutlass.range(t_lo, t_hi, NT, unroll=1):
        tt = c0 + tid
        fl = Int32(0)
        if tt < t_hi:
            if const_expr(both):
                fl = mLV[2 * tt] | mLV[2 * tt + 1]
            else:
                fl = mLV[2 * tt + hf]
        bal = cute.arch.vote_ballot_sync(fl != 0)
        below = cute.arch.popc(bal & ((Int32(1) << lane) - 1))
        if lane == 0:
            sWB[wi] = cute.arch.popc(bal)
        cute.arch.barrier()
        if tid == 0:
            acc_w = Int32(0)
            for w in cutlass.range_constexpr(NT // 32):
                cw = sWB[w]
                sWB[w] = acc_w
                acc_w = acc_w + cw
            sWB[NT // 32] = acc_w
        cute.arch.barrier()
        if fl != 0:
            sLst[nlive + sWB[wi] + below] = tt
        nlive = nlive + sWB[NT // 32]
    cute.arch.barrier()
    return nlive


@cute.jit
def _body_dq(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mdO: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLB: cute.Tensor,
    mPP: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mLV: cute.Tensor,
    mDQ: cute.Tensor,
    N: Int32,
    scale: Float32,
    sHalf: cute.ComposedLayout,
    sCols2: cute.ComposedLayout,
    sXL: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    mma_c: cute.TiledMma,
    Storage: cutlass.Constexpr,
    bx: Int32,
    h: Int32,
    HD: Int32,
):
    HR = RT // 2
    tid, _, _ = cute.arch.thread_idx()
    a = bx // 2
    rh0 = (bx % 2) * HR
    row0 = a * RT + rh0
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    sQ = st.sQ.get_tensor(sHalf)
    sdO = st.sdO.get_tensor(sHalf)
    sKs = st.sK.get_tensor(sCols2)
    sVs = st.sV.get_tensor(sCols2)
    sX = st.sX.get_tensor(sXL)
    sStT = cute.make_tensor(
        cute.recast_ptr(st.sX.get_tensor(cute.make_layout(ECAP_B * 4)).iterator, dtype=Float32),
        cute.make_layout(ECAP_B),
    )
    sStB = cute.make_tensor(
        cute.recast_ptr(st.sX.get_tensor(cute.make_layout(ECAP_B * 4)).iterator, dtype=Float32)
        + ECAP_B,
        cute.make_layout(ECAP_B),
    )

    mKh = mK[h, None, None]
    mVh = mV[h, None, None]
    thr_g = g2s.get_slice(tid)
    cH = thr_g.partition_S(cute.make_identity_tensor((HR, DH)))
    cC = thr_g.partition_S(cute.make_identity_tensor((CT, DH)))
    sLst = st.sLst.get_tensor(cute.make_layout(LSTCAP))
    sWB = st.sWB.get_tensor(cute.make_layout(NT // 32 + 1))
    hf = rh0 // HR
    nlive = _live_list(mRP, mLV, a, hf, sLst, sWB, tid)
    _load_rows(
        g2s,
        thr_g.partition_S(cute.local_tile(mQ[h, None, None], (HR, DH), (row0 // HR, 0))),
        thr_g.partition_D(sQ),
        cH,
        row0,
        N,
    )
    _load_rows(
        g2s,
        thr_g.partition_S(cute.local_tile(mdO[None, h, None], (HR, DH), (row0 // HR, 0))),
        thr_g.partition_D(sdO),
        cH,
        row0,
        N,
    )
    tdK = thr_g.partition_D(sKs)
    tdV = thr_g.partition_D(sVs)
    if nlive > 0:
        _load_kv(
            g2s,
            thr_g,
            mKh,
            mVh,
            tdK[None, None, None, 0],
            tdV[None, None, None, 0],
            cC,
            mCols[sLst[0]],
            N,
        )
    cute.arch.cp_async_commit_group()

    thr_mma = mma_c.get_slice(tid)
    rQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
    rdO = thr_mma.make_fragment_A(thr_mma.partition_A(sdO))
    rK = thr_mma.make_fragment_B(thr_mma.partition_B(sKs[None, None, 0]))
    rV = thr_mma.make_fragment_B(thr_mma.partition_B(sVs[None, None, 0]))
    sKt2 = _tview3(sKs, CT, DH)
    rKt = thr_mma.make_fragment_B(thr_mma.partition_B(sKt2[None, None, 0]))
    rXa = thr_mma.make_fragment_A(thr_mma.partition_A(sX))
    cpA = _ldsm(mma_c, "A", False, tid)
    cpB = _ldsm(mma_c, "B", False, tid)
    cpBt = _ldsm(mma_c, "B", True, tid)
    tsQ = cpA[1].partition_S(sQ)
    tsdO = cpA[1].partition_S(sdO)
    tsK2 = cpB[1].partition_S(sKs)
    tsV2 = cpB[1].partition_S(sVs)
    tsKt2 = cpBt[1].partition_S(sKt2)
    r2s_t = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32), mma_c
    )
    r2s = r2s_t.get_slice(tid)

    acc_dq = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, DH)), Float32)
    acc_dq.fill(0.0)
    acc_s = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, CT)), Float32)
    acc_p = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, CT)), Float32)
    tcoord = _acc_mn(thr_mma.partition_C(cute.make_identity_tensor((HR, CT))))
    rD = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)
    rL2 = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)
    _row_stats(tcoord, mD[h, None], mL2[h, None], row0, N, rD, rL2)

    for li in cutlass.range(nlive, unroll=1):
        t = sLst[li]
        stg = li % 2
        eb, ne = _stage_entries(mPP, mT, mB, sStT, sStB, t * PPS + rh0 * CT, HR, ECAP_B, tid)
        cute.arch.cp_async_commit_group()
        if li + 1 < nlive:
            _load_kv(
                g2s,
                thr_g,
                mKh,
                mVh,
                tdK[None, None, None, 1 - stg],
                tdV[None, None, None, 1 - stg],
                cC,
                mCols[sLst[li + 1]],
                N,
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        _tile_core(
            mma_c,
            thr_mma,
            tsQ,
            tsK2[None, None, None, stg],
            tsdO,
            tsV2[None, None, None, stg],
            rQ,
            rK,
            rdO,
            rV,
            cpA,
            cpB,
            mLB,
            mPP,
            mT,
            mB,
            t,
            rh0,
            tcoord,
            rD,
            rL2,
            scale,
            acc_s,
            acc_p,
            False,
            HR,
            sStT,
            sStB,
            eb,
            ne <= ECAP_B,
        )
        cute.arch.barrier()
        _split_to_smem(acc_p, r2s_t, r2s, sX, sXL, HR * CT)
        cute.arch.barrier()
        tsX = [
            cpA[1].partition_S(cute.make_tensor(sX.iterator + sp * HR * CT, sXL))
            for sp in range(NSPLIT)
        ]
        _gemm_splits(mma_c, acc_dq, rXa, rKt, tsX, tsKt2[None, None, None, stg], cpA, cpBt)
        cute.arch.barrier()

    gDQ = cute.local_tile(mDQ[h, None, None], (HR, DH), (row0 // HR, 0))
    rDQ = cute.make_rmem_tensor_like(acc_dq, BFloat16)
    for i in cutlass.range_constexpr(cute.size(acc_dq)):
        rDQ[i] = (acc_dq[i] * scale).to(BFloat16)
    _st_out(mma_c, tid, rDQ, gDQ)


def _mma_c():
    return cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (4, 2, 1), permutation_mnk=(64, 32, 16)
    )


@cute.jit
def _body_dkv(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mdO: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLB: cute.Tensor,
    mPP: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mLV: cute.Tensor,
    mDK: cute.Tensor,
    mDV: cute.Tensor,
    N: Int32,
    scale: Float32,
    sHalf: cute.ComposedLayout,
    sCols: cute.ComposedLayout,
    sXL: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    mma_c: cute.TiledMma,
    mma_kv: cute.TiledMma,
    Storage: cutlass.Constexpr,
    b: Int32,
    h: Int32,
    HD: Int32,
):
    HR = RT // 2
    tid, _, _ = cute.arch.thread_idx()
    _ = b * CT
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    sQ = st.sQ.get_tensor(sHalf)
    sdO = st.sdO.get_tensor(sHalf)
    sK = st.sK.get_tensor(sCols)
    sV = st.sV.get_tensor(sCols)
    sP = st.sP.get_tensor(sXL)
    sX = st.sX.get_tensor(sXL)
    sStT = cute.make_tensor(
        cute.recast_ptr(st.sP.get_tensor(cute.make_layout(ECAP_A * 2)).iterator, dtype=Float32),
        cute.make_layout(ECAP_A),
    )
    sStB = cute.make_tensor(
        cute.recast_ptr(st.sX.get_tensor(cute.make_layout(ECAP_A * 2)).iterator, dtype=Float32),
        cute.make_layout(ECAP_A),
    )
    sLT = st.sLT.get_tensor(cute.make_layout(RT * 2))
    sLA = st.sLA.get_tensor(cute.make_layout(RT * 2))
    sWC = st.sWC.get_tensor(cute.make_layout(NT // 32 + 1))

    TR = (N + RT - 1) // RT
    found = Int32(0)
    tfound = Int32(0)
    if tid < TR:
        lo = mRP[tid]
        hi = mRP[tid + 1]
        while lo < hi:
            mid = (lo + hi) // 2
            if mCols[mid] < b:
                lo = mid + 1
            else:
                hi = mid
        if lo < mRP[tid + 1]:
            if mCols[lo] == b:
                found = Int32(1)
                tfound = lo
    lane = tid % 32
    wi = tid // 32
    ballot = cute.arch.vote_ballot_sync(found != 0)
    below = cute.arch.popc(ballot & ((Int32(1) << lane) - 1))
    if lane == 0:
        sWC[wi] = cute.arch.popc(ballot)
    cute.arch.barrier()
    if tid == 0:
        acc_w = Int32(0)
        for w in cutlass.range_constexpr(NT // 32):
            cw = sWC[w]
            sWC[w] = acc_w
            acc_w = acc_w + cw
        sWC[NT // 32] = acc_w
    cute.arch.barrier()
    if found != 0:
        pos = sWC[wi] + below
        sLT[pos] = tfound
        sLA[pos] = tid
    cute.arch.barrier()
    cnt = sWC[NT // 32]

    mQh = mQ[h, None, None]
    mdOh = mdO[None, h, None]
    thr_g = g2s.get_slice(tid)
    cH = thr_g.partition_S(cute.make_identity_tensor((HR, DH)))
    cC = thr_g.partition_S(cute.make_identity_tensor((CT, DH)))
    tgQ_s = thr_g.partition_D(sQ)
    tgdO_s = thr_g.partition_D(sdO)
    _load_kv(
        g2s,
        thr_g,
        mK[h, None, None],
        mV[h, None, None],
        thr_g.partition_D(sK),
        thr_g.partition_D(sV),
        cC,
        b,
        N,
    )
    cute.arch.cp_async_commit_group()

    thr_mma = mma_c.get_slice(tid)
    rQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
    rdO = thr_mma.make_fragment_A(thr_mma.partition_A(sdO))
    rK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
    rV = thr_mma.make_fragment_B(thr_mma.partition_B(sV))
    cpA = _ldsm(mma_c, "A", False, tid)
    cpB = _ldsm(mma_c, "B", False, tid)
    tsQ = cpA[1].partition_S(sQ)
    tsdO = cpA[1].partition_S(sdO)
    tsK = cpB[1].partition_S(sK)
    tsV = cpB[1].partition_S(sV)
    r2s_t = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32), mma_c
    )
    r2s = r2s_t.get_slice(tid)

    thr_kv = mma_kv.get_slice(tid)
    cpAt = _ldsm(mma_kv, "A", True, tid)
    cpBt = _ldsm(mma_kv, "B", True, tid)
    sdOt = _tview(sdO, HR, DH)
    sQt = _tview(sQ, HR, DH)
    rdOt = thr_kv.make_fragment_B(thr_kv.partition_B(sdOt))
    rQt = thr_kv.make_fragment_B(thr_kv.partition_B(sQt))
    tsdOt = cpBt[1].partition_S(sdOt)
    tsQt = cpBt[1].partition_S(sQt)
    rXt = thr_kv.make_fragment_A(thr_kv.partition_A(_tview(sX, HR, CT)))
    tsXt = [
        cpAt[1].partition_S(_tview(cute.make_tensor(sX.iterator + sp * HR * CT, sXL), HR, CT))
        for sp in range(NSPLIT)
    ]
    tsPt = [
        cpAt[1].partition_S(_tview(cute.make_tensor(sP.iterator + sp * HR * CT, sXL), HR, CT))
        for sp in range(NSPLIT)
    ]

    acc_dk = cute.make_rmem_tensor(thr_kv.partition_shape_C((CT, DH)), Float32)
    acc_dv = cute.make_rmem_tensor(thr_kv.partition_shape_C((CT, DH)), Float32)
    acc_dk.fill(0.0)
    acc_dv.fill(0.0)
    acc_s = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, CT)), Float32)
    acc_p = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, CT)), Float32)
    tcoord = _acc_mn(thr_mma.partition_C(cute.make_identity_tensor((HR, CT))))
    rD = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)
    rL2 = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)

    for it in cutlass.range(2 * cnt, unroll=1):
        k = it // 2
        rh0 = (it % 2) * HR
        t = sLT[k]
        row0 = sLA[k] * RT + rh0
        if mLV[2 * t + it % 2] != 0:
            cute.arch.barrier()
            _load_rows(
                g2s,
                thr_g.partition_S(cute.local_tile(mQh, (HR, DH), (row0 // HR, 0))),
                tgQ_s,
                cH,
                row0,
                N,
            )
            _load_rows(
                g2s,
                thr_g.partition_S(cute.local_tile(mdOh, (HR, DH), (row0 // HR, 0))),
                tgdO_s,
                cH,
                row0,
                N,
            )
            eb, ne = _stage_entries(mPP, mT, mB, sStT, sStB, t * PPS + rh0 * CT, HR, ECAP_A, tid)
            cute.arch.cp_async_commit_group()
            _row_stats(tcoord, mD[h, None], mL2[h, None], row0, N, rD, rL2)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            _tile_core(
                mma_c,
                thr_mma,
                tsQ,
                tsK,
                tsdO,
                tsV,
                rQ,
                rK,
                rdO,
                rV,
                cpA,
                cpB,
                mLB,
                mPP,
                mT,
                mB,
                t,
                rh0,
                tcoord,
                rD,
                rL2,
                scale,
                acc_s,
                acc_p,
                True,
                HR,
                sStT,
                sStB,
                eb,
                ne <= ECAP_A,
            )
            cute.arch.barrier()
            _split_to_smem(acc_s, r2s_t, r2s, sP, sXL, HR * CT)
            _split_to_smem(acc_p, r2s_t, r2s, sX, sXL, HR * CT)
            cute.arch.barrier()
            _gemm_splits(mma_kv, acc_dk, rXt, rQt, tsXt, tsQt, cpAt, cpBt)
            _gemm_splits(mma_kv, acc_dv, rXt, rdOt, tsPt, tsdOt, cpAt, cpBt)

    cute.arch.cp_async_wait_group(0)
    gDK = cute.local_tile(mDK[h, None, None], (CT, DH), (b, 0))
    gDV = cute.local_tile(mDV[h, None, None], (CT, DH), (b, 0))
    rDK = cute.make_rmem_tensor_like(acc_dk, BFloat16)
    rDV = cute.make_rmem_tensor_like(acc_dv, BFloat16)
    for i in cutlass.range_constexpr(cute.size(acc_dk)):
        rDK[i] = (acc_dk[i] * scale).to(BFloat16)
        rDV[i] = acc_dv[i].to(BFloat16)
    _st_out(mma_kv, tid, rDK, gDK)
    _st_out(mma_kv, tid, rDV, gDV)


@cute.jit
def _ld_dq_step(
    g2s, thr_g, thr_x, g2s_x, mKh, mCols, mLV, sLst, nlive, i, h, HD, hf0, tdK, tdX, s, mWS
):
    """Step i of the dQ pipeline into stage s: K rows and the bf16 dX planes of two live column tiles."""
    for j in cutlass.range_constexpr(2):
        q = 2 * i + j
        if q < nlive:
            t = sLst[q]
            b = mCols[t]
            src = thr_g.partition_S(_kperm(cute.local_tile(mKh, (CT, DH), (b, 0))))
            cute.copy(g2s, src[None, 0, None], tdK[None, j, None, s])
            for lh in cutlass.range_constexpr(2 if WHOLE_DQ else 1):
                hf = lh if const_expr(WHOLE_DQ) else hf0
                if mLV[2 * t + hf] != 0:
                    gX = cute.make_tensor(
                        mWS.iterator
                        + cute.assume(
                            ((t * HD + h) * 2 + hf) * NPAIR + NPAIR // 2, divby=NPAIR // 2
                        ),
                        cute.make_layout((RT // 2, CT), stride=(CT, 1)),
                    )
                    cute.copy(g2s_x, thr_x.partition_S(gX)[None, 0, 0], tdX[None, lh, j, s])
                else:
                    tdX[None, lh, j, s].fill(0)
        else:
            tdK[None, j, None, s].fill(0)
            for lh in cutlass.range_constexpr(2 if WHOLE_DQ else 1):
                tdX[None, lh, j, s].fill(0)


@cute.jit
def _body_dq_bf(
    mK: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLV: cute.Tensor,
    mDQ: cute.Tensor,
    N: Int32,
    scale: Float32,
    sK2L: cute.ComposedLayout,
    sX2L: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    g2s_x: cute.TiledCopy,
    mma_c: cute.TiledMma,
    Storage: cutlass.Constexpr,
    bx: Int32,
    h: Int32,
    HD: Int32,
    mWS: cute.Tensor,
):
    HR = RT if const_expr(WHOLE_DQ) else RT // 2
    tid, _, _ = cute.arch.thread_idx()
    a = bx if const_expr(WHOLE_DQ) else bx // 2
    hf = Int32(0) if const_expr(WHOLE_DQ) else bx % 2
    row0 = a * RT + hf * (RT // 2)
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    sKs = st.sK.get_tensor(sK2L)
    sXs = st.sX.get_tensor(sX2L)
    sLst = st.sLst.get_tensor(cute.make_layout(LSTWS))
    sWB = st.sWB.get_tensor(cute.make_layout(NT // 32 + 1))
    nlive = Int32(0)
    if N <= 1024:
        lane = tid % 32
        wi = tid // 32
        if wi == 0:
            t_lo = mRP[a]
            t_hi = mRP[a + 1]
            tt = t_lo + lane
            if tt < t_hi:
                sLst[lane] = tt
            if lane == 0:
                sWB[0] = t_hi - t_lo
        cute.arch.barrier()
        nlive = sWB[0]
    else:
        nlive = _live_list(mRP, mLV, a, hf, sLst, sWB, tid, WHOLE_DQ)

    mKh = mK[h, None, None]
    thr_g = g2s.get_slice(tid)
    tdK = thr_g.partition_D(sKs)
    thr_x = g2s_x.get_slice(tid)
    tdX = thr_x.partition_D(sXs)
    nit = (nlive + 1) // 2
    if nit > 0:
        _ld_dq_step(
            g2s, thr_g, thr_x, g2s_x, mKh, mCols, mLV, sLst, nlive, 0, h, HD, hf, tdK, tdX, 0, mWS
        )
    cute.arch.cp_async_commit_group()

    thr_mma = mma_c.get_slice(tid)
    sKt2 = _tview3(sKs, 2 * CT, DH)
    rKt = thr_mma.make_fragment_B(thr_mma.partition_B(sKt2[None, None, 0]))
    rXa = thr_mma.make_fragment_A(thr_mma.partition_A(sXs[None, None, 0]))
    cpA = _ldsm(mma_c, "A", False, tid)
    cpBt = _ldsm(mma_c, "B", True, tid)
    tsX = cpA[1].partition_S(sXs)
    tsKt2 = cpBt[1].partition_S(sKt2)
    acc_dq = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, DH)), Float32)
    acc_dq.fill(0.0)
    for li in cutlass.range(nit, unroll=1):
        stg = li % 2
        if li + 1 < nit:
            _ld_dq_step(
                g2s,
                thr_g,
                thr_x,
                g2s_x,
                mKh,
                mCols,
                mLV,
                sLst,
                nlive,
                li + 1,
                h,
                HD,
                hf,
                tdK,
                tdX,
                1 - stg,
                mWS,
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        _gemm_ss(
            mma_c,
            acc_dq,
            rXa,
            rKt,
            tsX[None, None, None, stg],
            tsKt2[None, None, None, stg],
            cpA,
            cpBt,
        )
        if li + 1 < nit:
            cute.arch.barrier()
    cute.arch.cp_async_wait_group(0)

    gDQ = cute.local_tile(mDQ[h, None, None], (HR, DH), (row0 // HR, 0))
    rDQ = cute.make_rmem_tensor_like(acc_dq, BFloat16)
    for i in cutlass.range_constexpr(cute.size(acc_dq)):
        rDQ[i] = (acc_dq[i] * scale).to(BFloat16)
    _st_out_s(mma_c, tid, rDQ, gDQ, sKs.iterator) if const_expr(STOUT) else _st_out(
        mma_c, tid, rDQ, gDQ
    )


@cute.jit
def _csc_items(mRP, mCols, mLV, N, b, sIt, sWC, tid):
    """The live half tiles (t, half) of column tile b over the row tiles a, in row order (item = (2 t + half) * 256 + a) -> sIt; returns the count."""
    TR = (N + RT - 1) // RT
    nit = Int32(0)
    i0 = Int32(0)
    i1 = Int32(0)
    if tid < TR:
        lo = mRP[tid]
        hi = mRP[tid + 1]
        while lo < hi:
            mid = (lo + hi) // 2
            if mCols[mid] < b:
                lo = mid + 1
            else:
                hi = mid
        if lo < mRP[tid + 1]:
            if mCols[lo] == b:
                if mLV[2 * lo] != 0:
                    i0 = (2 * lo) * 256 + tid
                    nit = nit + 1
                if mLV[2 * lo + 1] != 0:
                    if nit == 0:
                        i0 = (2 * lo + 1) * 256 + tid
                    else:
                        i1 = (2 * lo + 1) * 256 + tid
                    nit = nit + 1
    lane = tid % 32
    wi = tid // 32
    incl = nit
    for sh in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync_up(incl, offset=1 << sh)
        if lane >= (1 << sh):
            incl = incl + o
    if lane == 31:
        sWC[wi] = incl
    cute.arch.barrier()
    if tid == 0:
        acc_w = Int32(0)
        for w in cutlass.range_constexpr(NT // 32):
            cw = sWC[w]
            sWC[w] = acc_w
            acc_w = acc_w + cw
        sWC[NT // 32] = acc_w
    cute.arch.barrier()
    pos = sWC[wi] + incl - nit
    if nit > 0:
        sIt[pos] = i0
    if nit > 1:
        sIt[pos + 1] = i1
    cute.arch.barrier()
    cnt = sWC[NT // 32]
    return cnt


@cute.jit
def _body_dkv_bf2(
    mQ: cute.Tensor,
    mdO: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLV: cute.Tensor,
    mDK: cute.Tensor,
    mDV: cute.Tensor,
    N: Int32,
    scale: Float32,
    sHalf2: cute.ComposedLayout,
    sPX: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    s2s_x: cute.TiledCopy,
    mma_kv: cute.TiledMma,
    Storage: cutlass.Constexpr,
    bp: Int32,
    h: Int32,
    HD: Int32,
    mWS: cute.Tensor,
    role: cutlass.Constexpr,
):
    """dK (role 0) or dV (role 1) over NTL adjacent column tiles for one head: each Q / dO half tile is loaded once for all column tiles; the bf16 dX / P planes of the next half tile are prefetched into registers (a column tile without that live half contributes 0)."""
    HR = RT // 2
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    sQs = st.sQ.get_tensor(sHalf2)
    sX = st.sX.get_tensor(sPX)
    sIA = st.sIA.get_tensor(cute.make_layout(LSTIT))
    sIT = st.sIT.get_tensor(cute.make_layout((LSTIT, NTL)))
    sWC = st.sWC.get_tensor(cute.make_layout(NT // 32 + 1))
    TR = (N + RT - 1) // RT
    tk = cute.make_rmem_tensor(NTL, Int32)
    tk.fill(-1)
    if tid < TR:
        lo = mRP[tid]
        hi = mRP[tid + 1]
        e1 = hi
        while lo < hi:
            mid = (lo + hi) // 2
            if mCols[mid] < NTL * bp:
                lo = mid + 1
            else:
                hi = mid
        for j in cutlass.range_constexpr(NTL):
            if lo < e1:
                if mCols[lo] == NTL * bp + j:
                    tk[j] = lo
                    lo = lo + 1
    lvh = cute.make_rmem_tensor((NTL, 2), Int32)
    nit = Int32(0)
    for hh in cutlass.range_constexpr(2):
        lv = Int32(0)
        for j in cutlass.range_constexpr(NTL):
            lvh[j, hh] = Int32(-1)
            if tk[j] >= 0:
                if mLV[2 * tk[j] + hh] != 0:
                    lv = Int32(1)
                    lvh[j, hh] = tk[j]
        nit = nit + lv
    lane = tid % 32
    wi = tid // 32
    incl = nit
    if wi == 0:
        for sh in cutlass.range_constexpr(5):
            o = cute.arch.shuffle_sync_up(incl, offset=1 << sh)
            if lane >= (1 << sh):
                incl = incl + o
        pos = incl - nit
        for hh in cutlass.range_constexpr(2):
            anyv = Int32(0)
            for j in cutlass.range_constexpr(NTL):
                if lvh[j, hh] >= 0:
                    anyv = Int32(1)
            if anyv != 0:
                sIA[pos] = tid * 2 + hh
                for j in cutlass.range_constexpr(NTL):
                    sIT[pos, j] = lvh[j, hh]
                pos = pos + 1
        if lane == 31:
            sWC[0] = incl
    cute.arch.barrier()
    cnt = sWC[0]

    mOh = mQ[h, None, None] if const_expr(role == 0) else mdO[None, h, None]
    poff = NSPLIT * NPAIR // 2 if const_expr(role == 0) else 0
    nts = 1 if const_expr(role == 1 and P1) else NSPLIT
    thr_g = g2s.get_slice(tid)
    cH = thr_g.partition_S(cute.make_identity_tensor((HR, DH)))
    tgQ = thr_g.partition_D(sQs)
    thr_s = s2s_x.get_slice(tid)
    g2r_t = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        ),
        cute.make_layout((NT // 4, 4), stride=(4, 1)),
        cute.make_layout((1, 8)),
    )
    g2r = (g2r_t, g2r_t.get_slice(tid))
    tdX = [
        thr_s.partition_D(cute.make_tensor(sX.iterator + sp * cute.cosize(sPX), sPX))
        for sp in range(nts)
    ]
    rX = [cute.make_rmem_tensor_like(tdX[0]) for sp in range(nts)]
    if cnt > 0:
        ia = sIA[0]
        r0 = ia * HR
        _load_rows(
            g2s,
            thr_g.partition_S(cute.local_tile(mOh, (HR, DH), (r0 // HR, 0))),
            tgQ[None, None, None, 0],
            cH,
            r0,
            N,
        )
        _ld_px(g2r, mWS, sIT, 0, ia % 2, h, HD, poff, rX)
    cute.arch.cp_async_commit_group()

    thr_kv = mma_kv.get_slice(tid)
    cpAt = _ldsm(mma_kv, "A", True, tid)
    cpBt = _ldsm(mma_kv, "B", True, tid)
    sQt = _tview3(sQs, HR, DH)
    rQt = thr_kv.make_fragment_B(thr_kv.partition_B(sQt[None, None, 0]))
    rXt = thr_kv.make_fragment_A(thr_kv.partition_A(_tview(sX, HR, NTL * CT)))
    tsQt = cpBt[1].partition_S(sQt)
    tsXt = [
        cpAt[1].partition_S(
            _tview(cute.make_tensor(sX.iterator + sp * cute.cosize(sPX), sPX), HR, NTL * CT)
        )
        for sp in range(nts)
    ]
    acc = cute.make_rmem_tensor(thr_kv.partition_shape_C((NTL * CT, DH)), Float32)
    acc.fill(0.0)
    for k in cutlass.range(cnt, unroll=1):
        stg = k % 2
        for sp in cutlass.range_constexpr(nts):
            cute.copy(s2s_x, rX[sp], tdX[sp])
        if k + 1 < cnt:
            ian = sIA[k + 1]
            rn = ian * HR
            _load_rows(
                g2s,
                thr_g.partition_S(cute.local_tile(mOh, (HR, DH), (rn // HR, 0))),
                tgQ[None, None, None, 1 - stg],
                cH,
                rn,
                N,
            )
            _ld_px(g2r, mWS, sIT, k + 1, ian % 2, h, HD, poff, rX)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        _gemm_splits(mma_kv, acc, rXt, rQt, tsXt, tsQt[None, None, None, stg], cpAt, cpBt)
        if k + 1 < cnt:
            cute.arch.barrier()
    cute.arch.cp_async_wait_group(0)
    gD = cute.local_tile(
        (mDK if const_expr(role == 0) else mDV)[h, None, None], (NTL * CT, DH), (bp, 0)
    )
    rD = cute.make_rmem_tensor_like(acc, BFloat16)
    for i in cutlass.range_constexpr(cute.size(acc)):
        rD[i] = (acc[i] * scale if const_expr(role == 0) else acc[i]).to(BFloat16)
    _st_out_s(mma_kv, tid, rD, _kperm(gD, NTL), sQs.iterator)


@cute.jit
def _ld_px(g2r, mWS, sIT, k, hf, h, HD, poff, rX):
    """Evict-first register prefetch of P or dX planes at their last use."""
    for j in cutlass.range_constexpr(NTL):
        tj = sIT[k, j]
        for sp in cutlass.range_constexpr(len(rX)):
            if tj >= 0:
                off = cute.assume(
                    ((tj * HD + h) * 2 + hf) * (NSPLIT * NPAIR) + poff + sp * (NPAIR // 2),
                    divby=NPAIR // 2,
                )
                gX = g2r[1].partition_S(
                    cute.make_tensor(
                        mWS.iterator + off, cute.make_layout((RT // 2, CT), stride=(CT, 1))
                    )
                )
                cute.copy(g2r[0], gX[None, 0, 0], rX[sp][None, 0, j])
            else:
                rX[sp][None, 0, j].fill(0.0)


@cute.jit
def _body_dq2(
    mK: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLV: cute.Tensor,
    mDQ: cute.Tensor,
    N: Int32,
    scale: Float32,
    sCols2: cute.ComposedLayout,
    sXL: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    mma_c: cute.TiledMma,
    Storage: cutlass.Constexpr,
    bx: Int32,
    h: Int32,
    HD: Int32,
    mWS: cute.Tensor,
):
    HR = RT // 2
    tid, _, _ = cute.arch.thread_idx()
    a = bx // 2
    hf = bx % 2
    row0 = a * RT + hf * HR
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    sKs = st.sK.get_tensor(sCols2)
    sX = st.sX.get_tensor(sXL)
    sLst = st.sLst.get_tensor(cute.make_layout(LSTCAP))
    sWB = st.sWB.get_tensor(cute.make_layout(NT // 32 + 1))
    nlive = _live_list(mRP, mLV, a, hf, sLst, sWB, tid)

    mKh = mK[h, None, None]
    thr_g = g2s.get_slice(tid)
    cC = thr_g.partition_S(cute.make_identity_tensor((CT, DH)))
    tdK = thr_g.partition_D(sKs)
    if nlive > 0:
        t0 = sLst[0]
        _load_kv(
            g2s,
            thr_g,
            mKh,
            mKh,
            tdK[None, None, None, 0],
            tdK[None, None, None, 0],
            cC,
            mCols[t0],
            N,
            False,
            True,
        )
        wb0 = ((t0 * HD + h) * 2 + hf) * (NSPLIT * NPAIR)
        _ws_tiles(mWS, wb0, sX, sXL, NSPLIT, NSPLIT, tid)
    cute.arch.cp_async_commit_group()

    thr_mma = mma_c.get_slice(tid)
    sKt2 = _tview3(sKs, CT, DH)
    rKt = thr_mma.make_fragment_B(thr_mma.partition_B(sKt2[None, None, 0]))
    rXa = thr_mma.make_fragment_A(thr_mma.partition_A(sX))
    cpA = _ldsm(mma_c, "A", False, tid)
    cpBt = _ldsm(mma_c, "B", True, tid)
    tsKt2 = cpBt[1].partition_S(sKt2)
    acc_dq = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, DH)), Float32)
    acc_dq.fill(0.0)
    for li in cutlass.range(nlive, unroll=1):
        stg = li % 2
        if li + 1 < nlive:
            tn = sLst[li + 1]
            _load_kv(
                g2s,
                thr_g,
                mKh,
                mKh,
                tdK[None, None, None, 1 - stg],
                tdK[None, None, None, 1 - stg],
                cC,
                mCols[tn],
                N,
                False,
                True,
            )
            wbn = ((tn * HD + h) * 2 + hf) * (NSPLIT * NPAIR)
            sn = cute.make_tensor(
                sX.iterator + cute.assume((1 - stg) * (NSPLIT * HR * CT), divby=HR * CT), sXL
            )
            _ws_tiles(mWS, wbn, sn, sXL, NSPLIT, NSPLIT, tid)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        xoff = stg * (NSPLIT * HR * CT)
        tsX = [
            cpA[1].partition_S(
                cute.make_tensor(sX.iterator + cute.assume(xoff + sp * HR * CT, divby=HR * CT), sXL)
            )
            for sp in range(NSPLIT)
        ]
        _gemm_splits(mma_c, acc_dq, rXa, rKt, tsX, tsKt2[None, None, None, stg], cpA, cpBt)
        cute.arch.barrier()
    cute.arch.cp_async_wait_group(0)

    gDQ = cute.local_tile(mDQ[h, None, None], (HR, DH), (row0 // HR, 0))
    rDQ = cute.make_rmem_tensor_like(acc_dq, BFloat16)
    for i in cutlass.range_constexpr(cute.size(acc_dq)):
        rDQ[i] = (acc_dq[i] * scale).to(BFloat16)
    _st_out(mma_c, tid, rDQ, gDQ)


@cute.jit
def _ld_f8(mWS, off, tid, dst):
    """The thread's 8 consecutive fp32 values (row tid / 4, columns 8 (tid % 4) ...) of a 64 x 32 workspace plane -> registers."""
    cute.autovec_copy(
        cute.make_tensor(mWS.iterator + cute.assume(off + tid * 8, divby=8), cute.make_layout(8)),
        dst,
    )


@cute.jit
def _split8(src, s2s, tdT, nelem: cutlass.Constexpr):
    """8 fp32 values -> NSPLIT bf16 terms (hi, residual, ...) stored into consecutive smem term tiles (tdT: the thread's 8 slots of term 0)."""
    acc = cute.make_rmem_tensor(8, Float32)
    for i in cutlass.range_constexpr(8):
        acc[i] = src[i]
    for sp in cutlass.range_constexpr(NSPLIT):
        rT = cute.make_rmem_tensor_like(tdT)
        for i in cutlass.range_constexpr(8):
            v = acc[i].to(BFloat16)
            rT[i] = v
            if const_expr(sp < NSPLIT - 1):
                acc[i] = acc[i] - v.to(Float32)
        cute.copy(s2s, rT, cute.make_tensor(tdT.iterator + sp * nelem, tdT.layout))


@cute.jit
def _body_dq3(
    mK: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLV: cute.Tensor,
    mDQ: cute.Tensor,
    N: Int32,
    scale: Float32,
    sCols2: cute.ComposedLayout,
    sXL: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    s2s_x: cute.TiledCopy,
    mma_c: cute.TiledMma,
    Storage: cutlass.Constexpr,
    bx: Int32,
    h: Int32,
    HD: Int32,
    mWS: cute.Tensor,
):
    HR = RT // 2
    tid, _, _ = cute.arch.thread_idx()
    a = bx // 2
    hf = bx % 2
    row0 = a * RT + hf * HR
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    sKs = st.sK.get_tensor(sCols2)
    sX = st.sX.get_tensor(sXL)
    sLst = st.sLst.get_tensor(cute.make_layout(LSTCAP))
    sWB = st.sWB.get_tensor(cute.make_layout(NT // 32 + 1))
    nlive = _live_list(mRP, mLV, a, hf, sLst, sWB, tid)

    mKh = mK[h, None, None]
    thr_g = g2s.get_slice(tid)
    cC = thr_g.partition_S(cute.make_identity_tensor((CT, DH)))
    tdK = thr_g.partition_D(sKs)
    tdT = s2s_x.get_slice(tid).partition_D(sX)
    rXn = cute.make_rmem_tensor(8, Float32)
    if nlive > 0:
        t0 = sLst[0]
        _load_kv(
            g2s,
            thr_g,
            mKh,
            mKh,
            tdK[None, None, None, 0],
            tdK[None, None, None, 0],
            cC,
            mCols[t0],
            N,
            False,
        )
        _ld_f8(mWS, ((t0 * HD + h) * 2 + hf) * NPAIR + NPAIR // 2, tid, rXn)
    cute.arch.cp_async_commit_group()

    thr_mma = mma_c.get_slice(tid)
    sKt2 = _tview3(sKs, CT, DH)
    rKt = thr_mma.make_fragment_B(thr_mma.partition_B(sKt2[None, None, 0]))
    rXa = thr_mma.make_fragment_A(thr_mma.partition_A(sX))
    cpA = _ldsm(mma_c, "A", False, tid)
    cpBt = _ldsm(mma_c, "B", True, tid)
    tsX = [
        cpA[1].partition_S(cute.make_tensor(sX.iterator + sp * HR * CT, sXL))
        for sp in range(NSPLIT)
    ]
    tsKt2 = cpBt[1].partition_S(sKt2)
    acc_dq = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, DH)), Float32)
    acc_dq.fill(0.0)
    for li in cutlass.range(nlive, unroll=1):
        stg = li % 2
        _split8(rXn, s2s_x, tdT, HR * CT)
        if li + 1 < nlive:
            tn = sLst[li + 1]
            _load_kv(
                g2s,
                thr_g,
                mKh,
                mKh,
                tdK[None, None, None, 1 - stg],
                tdK[None, None, None, 1 - stg],
                cC,
                mCols[tn],
                N,
                False,
            )
            _ld_f8(mWS, ((tn * HD + h) * 2 + hf) * NPAIR + NPAIR // 2, tid, rXn)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        _gemm_splits(mma_c, acc_dq, rXa, rKt, tsX, tsKt2[None, None, None, stg], cpA, cpBt)
        cute.arch.barrier()
    cute.arch.cp_async_wait_group(0)

    gDQ = cute.local_tile(mDQ[h, None, None], (HR, DH), (row0 // HR, 0))
    rDQ = cute.make_rmem_tensor_like(acc_dq, BFloat16)
    for i in cutlass.range_constexpr(cute.size(acc_dq)):
        rDQ[i] = (acc_dq[i] * scale).to(BFloat16)
    _st_out(mma_c, tid, rDQ, gDQ)


@cute.jit
def _body_dkv3(
    mQ: cute.Tensor,
    mdO: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLV: cute.Tensor,
    mDK: cute.Tensor,
    mDV: cute.Tensor,
    N: Int32,
    scale: Float32,
    sHalf2: cute.ComposedLayout,
    sXL: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    s2s_x: cute.TiledCopy,
    mma_kv: cute.TiledMma,
    Storage: cutlass.Constexpr,
    b: Int32,
    h: Int32,
    HD: Int32,
    mWS: cute.Tensor,
    role: cutlass.Constexpr,
):
    HR = RT // 2
    tid, _, _ = cute.arch.thread_idx()
    _ = b * CT
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    sRs = st.sR.get_tensor(sHalf2)
    sX = st.sX.get_tensor(sXL)
    sIt = st.sIt.get_tensor(cute.make_layout(LSTIT))
    sWC = st.sWC.get_tensor(cute.make_layout(NT // 32 + 1))
    cnt = _csc_items(mRP, mCols, mLV, N, b, sIt, sWC, tid)

    mRh = mQ[h, None, None] if const_expr(role == 0) else mdO[None, h, None]
    thr_g = g2s.get_slice(tid)
    cH = thr_g.partition_S(cute.make_identity_tensor((HR, DH)))
    tgR = thr_g.partition_D(sRs)
    tdT = s2s_x.get_slice(tid).partition_D(sX)
    rWn = cute.make_rmem_tensor(8, Float32)
    if cnt > 0:
        it0 = sIt[0]
        th0 = it0 // 256
        r0 = (it0 % 256) * RT + (th0 % 2) * HR
        _load_rows(
            g2s,
            thr_g.partition_S(cute.local_tile(mRh, (HR, DH), (r0 // HR, 0))),
            tgR[None, None, None, 0],
            cH,
            r0,
            N,
        )
        wb = ((th0 // 2 * HD + h) * 2 + th0 % 2) * NPAIR
        _ld_f8(mWS, wb + (NPAIR // 2 if const_expr(role == 0) else 0), tid, rWn)
    cute.arch.cp_async_commit_group()

    thr_kv = mma_kv.get_slice(tid)
    cpAt = _ldsm(mma_kv, "A", True, tid)
    cpBt = _ldsm(mma_kv, "B", True, tid)
    sRt = _tview3(sRs, HR, DH)
    rRt = thr_kv.make_fragment_B(thr_kv.partition_B(sRt[None, None, 0]))
    rWt = thr_kv.make_fragment_A(thr_kv.partition_A(_tview(sX, HR, CT)))
    tsRt = cpBt[1].partition_S(sRt)
    tsWt = [
        cpAt[1].partition_S(_tview(cute.make_tensor(sX.iterator + sp * HR * CT, sXL), HR, CT))
        for sp in range(NSPLIT)
    ]
    acc = cute.make_rmem_tensor(thr_kv.partition_shape_C((CT, DH)), Float32)
    acc.fill(0.0)
    for k in cutlass.range(cnt, unroll=1):
        stg = k % 2
        _split8(rWn, s2s_x, tdT, HR * CT)
        if k + 1 < cnt:
            itn = sIt[k + 1]
            thn = itn // 256
            rn = (itn % 256) * RT + (thn % 2) * HR
            _load_rows(
                g2s,
                thr_g.partition_S(cute.local_tile(mRh, (HR, DH), (rn // HR, 0))),
                tgR[None, None, None, 1 - stg],
                cH,
                rn,
                N,
            )
            wbn = ((thn // 2 * HD + h) * 2 + thn % 2) * NPAIR
            _ld_f8(mWS, wbn + (NPAIR // 2 if const_expr(role == 0) else 0), tid, rWn)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        _gemm_splits(mma_kv, acc, rWt, rRt, tsWt, tsRt[None, None, None, stg], cpAt, cpBt)
        cute.arch.barrier()
    cute.arch.cp_async_wait_group(0)
    mOut = mDK if const_expr(role == 0) else mDV
    osc = scale if const_expr(role == 0) else Float32(1.0)
    gOut = cute.local_tile(mOut[h, None, None], (CT, DH), (b, 0))
    rOut = cute.make_rmem_tensor_like(acc, BFloat16)
    for i in cutlass.range_constexpr(cute.size(acc)):
        rOut[i] = (acc[i] * osc).to(BFloat16)
    _st_out(mma_kv, tid, rOut, gOut)


@cute.jit
def _tab_entries(
    s_mn,
    p_mn,
    ps_mn,
    pe_mn,
    rL2,
    h,
    ebase,
    mT,
    mB,
    sT,
    sB,
    sEB,
    sET,
    mDEB,
    mDET,
    e1_mn,
    fused_embedding_mn,
    fast: cutlass.Constexpr,
    want_e: cutlass.Constexpr,
):
    """Band-entry terms of one head: dent cotangents (+= ln2 g Te, ln2 g Te c2) and, with want_e, E1 = sum Te, FUSED_EMBEDDING = sum t Te."""
    for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
        l2 = rL2[i]
        for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
            c2 = s_mn[i, j]
            gl = p_mn[i, j] * LN2
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            if const_expr(fast):
                for q in cutlass.range(ps_mn[i, j] - ebase, pe_mn[i, j] - ebase, unroll=2):
                    te = sT[q]
                    pe = _ex2(te * c2 + sB[q] - l2)
                    w = gl * pe
                    sEB[q] = sEB[q] + w
                    sET[q] = sET[q] + w * c2
                    if const_expr(want_e):
                        a1 = a1 + pe
                        a2 = a2 + te * pe
            else:
                for e in cutlass.range(ps_mn[i, j], pe_mn[i, j], unroll=1):
                    te = mT[e]
                    pe = _ex2(te * c2 + mB[e] - l2)
                    w = gl * pe
                    if h == 0:
                        mDEB[e] = w
                        mDET[e] = w * c2
                    else:
                        mDEB[e] = mDEB[e] + w
                        mDET[e] = mDET[e] + w * c2
                    if const_expr(want_e):
                        a1 = a1 + pe
                        a2 = a2 + te * pe
            if const_expr(want_e):
                e1_mn[i, j] = a1
                fused_embedding_mn[i, j] = a2


@cute.jit
def _zero_dlb_half(mma_c, tid, mDLB, t, hf):
    """dlb of a dead 64-row half (no live pair) is exactly 0."""
    rows = RT // 2
    for q in cutlass.range(tid, rows * CT, NT, unroll=1):
        mDLB[t * NPAIR + hf * rows * CT + q] = Float32(0.0)
    return Int32(0)


@cute.jit
def _body_tab(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mdO: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mCnt: cute.Tensor,
    mLB: cute.Tensor,
    mPP: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mLV: cute.Tensor,
    mDLB: cute.Tensor,
    mDET: cute.Tensor,
    mDEB: cute.Tensor,
    N: Int32,
    HD: Int32,
    scale: Float32,
    sHalf: cute.ComposedLayout,
    sCols: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    mma_c: cute.TiledMma,
    Storage: cutlass.Constexpr,
    t: Int32,
    hf: Int32,
    h0: Int32,
    h1: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    if mLV[2 * t + hf] == 0:
        _zero_dlb_half(mma_c, tid, mDLB, t, hf)
    elif t < mCnt[0]:
        TR = (N + RT - 1) // RT
        lo = Int32(0)
        hi = TR
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if mRP[mid] <= t:
                lo = mid
            else:
                hi = mid
        a = lo
        rh0 = hf * (RT // 2)
        row0 = a * RT + rh0
        b = mCols[t]
        sQ = st.sQ.get_tensor(sHalf)
        sdO = st.sdO.get_tensor(sHalf)
        sK = st.sK.get_tensor(sCols)
        sV = st.sV.get_tensor(sCols)
        sT = st.sT.get_tensor(cute.make_layout(ECAP))
        sB = st.sB.get_tensor(cute.make_layout(ECAP))
        sEB = st.sEB.get_tensor(cute.make_layout(ECAP))
        sET = st.sET.get_tensor(cute.make_layout(ECAP))
        ppb = t * PPS + hf * (NPAIR // 2)
        ebase = mPP[ppb]
        eend = mPP[ppb + NPAIR // 2]
        ne = eend - ebase
        for q in cutlass.range(tid, ECAP, NT, unroll=1):
            tq = Float32(0.0)
            bq = Float32(0.0)
            if q < ne:
                tq = mT[ebase + q]
                bq = mB[ebase + q]
            sT[q] = tq
            sB[q] = bq
            sEB[q] = Float32(0.0)
            sET[q] = Float32(0.0)

        thr_g = g2s.get_slice(tid)
        cH = thr_g.partition_S(cute.make_identity_tensor((RT // 2, DH)))
        cC = thr_g.partition_S(cute.make_identity_tensor((CT, DH)))
        tdQ = thr_g.partition_D(sQ)
        tddO = thr_g.partition_D(sdO)
        tdK = thr_g.partition_D(sK)
        tdV = thr_g.partition_D(sV)
        thr_mma = mma_c.get_slice(tid)
        rQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        rdO = thr_mma.make_fragment_A(thr_mma.partition_A(sdO))
        rK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
        rV = thr_mma.make_fragment_B(thr_mma.partition_B(sV))
        cpA = _ldsm(mma_c, "A", False, tid)
        cpB = _ldsm(mma_c, "B", False, tid)
        tsQ = cpA[1].partition_S(sQ)
        tsdO = cpA[1].partition_S(sdO)
        tsK = cpB[1].partition_S(sK)
        tsV = cpB[1].partition_S(sV)
        acc_s = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT // 2, CT)), Float32)
        acc_p = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT // 2, CT)), Float32)
        tcoord = _acc_mn(thr_mma.partition_C(cute.make_identity_tensor((RT // 2, CT))))
        rD = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)
        rL2 = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)
        gLBh = cute.make_tensor(
            mLB.iterator + t * NPAIR + rh0 * CT, cute.make_layout((RT // 2, CT), stride=(CT, 1))
        )
        rLB = cute.make_rmem_tensor_like(acc_s)
        cute.autovec_copy(thr_mma.partition_C(gLBh), rLB)
        gPS = cute.make_tensor(mPP.iterator + ppb, cute.make_layout((RT // 2, CT), stride=(CT, 1)))
        gPE = cute.make_tensor(
            mPP.iterator + ppb + 1, cute.make_layout((RT // 2, CT), stride=(CT, 1))
        )
        rps = cute.make_rmem_tensor_like(acc_s, Int32)
        rcn = cute.make_rmem_tensor_like(acc_s, Int32)
        tPS = thr_mma.partition_C(gPS)
        tPE = thr_mma.partition_C(gPE)
        for k in cutlass.range_constexpr(cute.size(rps)):
            rps[k] = tPS[k]
            rcn[k] = tPE[k]
        acc_lb = cute.make_rmem_tensor_like(acc_s)
        acc_lb.fill(0.0)
        rT0 = cute.make_rmem_tensor_like(acc_s)
        rE1 = cute.make_rmem_tensor_like(acc_s)
        rE2 = cute.make_rmem_tensor_like(acc_s)
        _acc_mn(rT0)
        e1_mn = _acc_mn(rE1)
        fused_embedding_mn = _acc_mn(rE2)
        s_mn = _acc_mn(acc_s)
        p_mn = _acc_mn(acc_p)
        lb_mn = _acc_mn(rLB)
        al_mn = _acc_mn(acc_lb)
        ps_mn = _acc_mn(rps)
        cn_mn = _acc_mn(rcn)
        cute.arch.barrier()
        _load_rows(
            g2s,
            thr_g.partition_S(
                cute.local_tile(mQ[h0, None, None], (RT // 2, DH), (row0 // (RT // 2), 0))
            ),
            tdQ,
            cH,
            row0,
            N,
        )
        _load_rows(
            g2s,
            thr_g.partition_S(
                cute.local_tile(mdO[None, h0, None], (RT // 2, DH), (row0 // (RT // 2), 0))
            ),
            tddO,
            cH,
            row0,
            N,
        )
        _load_kv(g2s, thr_g, mK[h0, None, None], mV[h0, None, None], tdK, tdV, cC, b, N)
        cute.arch.cp_async_commit_group()
        for h in cutlass.range(h0, h1, unroll=1):
            _row_stats(tcoord, mD[h, None], mL2[h, None], row0, N, rD, rL2)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            acc_s.fill(0.0)
            acc_p.fill(0.0)
            _gemm2_ss(mma_c, acc_s, rQ, rK, tsQ, tsK, acc_p, rdO, rV, tsdO, tsV, cpA, cpB)
            cute.arch.barrier()
            if h + 1 < h1:
                hn = h + 1
                _load_rows(
                    g2s,
                    thr_g.partition_S(
                        cute.local_tile(mQ[hn, None, None], (RT // 2, DH), (row0 // (RT // 2), 0))
                    ),
                    tdQ,
                    cH,
                    row0,
                    N,
                )
                _load_rows(
                    g2s,
                    thr_g.partition_S(
                        cute.local_tile(mdO[None, hn, None], (RT // 2, DH), (row0 // (RT // 2), 0))
                    ),
                    tddO,
                    cH,
                    row0,
                    N,
                )
                _load_kv(g2s, thr_g, mK[hn, None, None], mV[hn, None, None], tdK, tdV, cC, b, N)
            cute.arch.cp_async_commit_group()
            _cap2(s_mn, scale)
            for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
                l2 = rL2[i]
                dd = rD[i]
                for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                    gp = p_mn[i, j] - dd
                    p_mn[i, j] = gp
                    t0 = _ex2(s_mn[i, j] + lb_mn[i, j] - l2)
                    al_mn[i, j] = al_mn[i, j] + gp * t0
            if ne <= ECAP:
                _tab_entries(
                    s_mn,
                    p_mn,
                    ps_mn,
                    cn_mn,
                    rL2,
                    h - h0,
                    ebase,
                    mT,
                    mB,
                    sT,
                    sB,
                    sEB,
                    sET,
                    mDEB,
                    mDET,
                    e1_mn,
                    fused_embedding_mn,
                    True,
                    False,
                )
            else:
                _tab_entries(
                    s_mn,
                    p_mn,
                    ps_mn,
                    cn_mn,
                    rL2,
                    h - h0,
                    ebase,
                    mT,
                    mB,
                    sT,
                    sB,
                    sEB,
                    sET,
                    mDEB,
                    mDET,
                    e1_mn,
                    fused_embedding_mn,
                    False,
                    False,
                )
        cute.arch.barrier()
        if ne <= ECAP:
            for q in cutlass.range(tid, ne, NT, unroll=1):
                mDEB[ebase + q] = sEB[q]
                mDET[ebase + q] = sET[q]
        tDLB = thr_mma.partition_C(
            cute.make_tensor(
                mDLB.iterator + t * NPAIR + rh0 * CT,
                cute.make_layout((RT // 2, CT), stride=(CT, 1)),
            )
        )
        for i in cutlass.range_constexpr(cute.size(acc_lb)):
            tDLB[i] = acc_lb[i] * LN2


@cute.jit
def _ent_fast(
    s_mn,
    p_mn,
    ps_mn,
    nx_mn,
    rL2,
    sTB,
    sAc,
    e1_mn,
    fused_embedding_mn,
    d0b,
    d0t,
    mxe,
    predicated: cutlass.Constexpr,
):
    """Band entries of one head (entries staged in smem): the first entry of every pair is evaluated branch-free for all the thread's pairs at once (an empty pair reads the zero-weight dummy entry; its dent sums stay in registers), the rare further entries in one flattened loop per fragment row with smem sums (skipped when no pair of the thread has one: mxe == 0)."""
    NI = cute.size(s_mn, mode=[0])
    NJ = cute.size(s_mn, mode=[1])
    for i in cutlass.range_constexpr(NI):
        l2 = rL2[i]
        for j in cutlass.range_constexpr(NJ):
            c2 = s_mn[i, j]
            tb = cute.make_rmem_tensor(2, Float32)
            cute.autovec_copy(
                cute.make_tensor(
                    sTB.iterator + cute.assume(ps_mn[i, j] * 2, divby=2), cute.make_layout(2)
                ),
                tb,
            )
            te = tb[0]
            pe = _ex2(te * c2 + tb[1] - l2)
            w = p_mn[i, j] * pe
            d0b[i, j] = d0b[i, j] + w
            d0t[i, j] = d0t[i, j] + w * c2
            e1_mn[i, j] = e1_mn[i, j] + pe
            fused_embedding_mn[i, j] = fused_embedding_mn[i, j] + te * pe
    if mxe > 0:
        for i in cutlass.range_constexpr(NI):
            l2r = rL2[i]
            run = nx_mn[i, NJ - 1]
            for it in cutlass.range(0, run, unroll=1):
                q = ps_mn[i, 0] + 1 + it
                c2r = s_mn[i, 0]
                glr = p_mn[i, 0]
                injv = cute.make_rmem_tensor(NJ, Int32)
                injv[0] = Int32(1)
                for j in cutlass.range_constexpr(1, NJ):
                    inj = it >= nx_mn[i, j - 1]
                    injv[j] = Int32(cutlass.select_(inj, Int32(1), Int32(0)))
                    q = Int32(cutlass.select_(inj, ps_mn[i, j] + 1 + (it - nx_mn[i, j - 1]), q))
                    c2r = Float32(cutlass.select_(inj, s_mn[i, j], c2r))
                    glr = Float32(cutlass.select_(inj, p_mn[i, j], glr))
                q2 = cute.assume(q * 2, divby=2)
                tbr = cute.make_rmem_tensor(2, Float32)
                cute.autovec_copy(cute.make_tensor(sTB.iterator + q2, cute.make_layout(2)), tbr)
                per = _ex2(tbr[0] * c2r + tbr[1] - l2r)
                wr = glr * per
                gA = cute.make_tensor(sAc.iterator + q2, cute.make_layout(2))
                acr = cute.make_rmem_tensor(2, Float32)
                cute.autovec_copy(gA, acr)
                acr[0] = acr[0] + wr
                acr[1] = acr[1] + wr * c2r
                cute.autovec_copy(acr, gA)
                tpr = tbr[0] * per
                for j in cutlass.range_constexpr(NJ):
                    if const_expr(j == NJ - 1):
                        hit = injv[j] != 0
                    else:
                        hit = (injv[j] != 0) and (injv[j + 1] == 0)
                    if const_expr(predicated):
                        e1_mn[i, j] = Float32(cutlass.select_(hit, e1_mn[i, j] + per, e1_mn[i, j]))
                        fused_embedding_mn[i, j] = Float32(
                            cutlass.select_(
                                hit, fused_embedding_mn[i, j] + tpr, fused_embedding_mn[i, j]
                            )
                        )
                    else:
                        m = Int32(cutlass.select_(hit, 1, 0)).to(Float32)
                        e1_mn[i, j] = e1_mn[i, j] + per * m
                        fused_embedding_mn[i, j] = fused_embedding_mn[i, j] + tpr * m


@cute.jit
def _tab_entries2(
    s_mn, p_mn, ps_mn, pe_mn, rL2, h, eb, mT, mB, mDEB, mDET, e1_mn, fused_embedding_mn
):
    """Band-entry terms of one head when the half's entries exceed the smem stage: dent cotangents (+= ln2 g Te, ln2 g Te c2) accumulated in place in global memory by the pair's owner thread, E1 = sum Te, FUSED_EMBEDDING = sum t Te (ranges relative to eb)."""
    for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
        l2 = rL2[i]
        for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
            c2 = s_mn[i, j]
            gl = p_mn[i, j] * LN2
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            for q in cutlass.range(ps_mn[i, j], pe_mn[i, j], unroll=1):
                e = eb + q
                te = mT[e]
                pe = _ex2(te * c2 + mB[e] - l2)
                w = gl * pe
                if h == 0:
                    mDEB[e] = w
                    mDET[e] = w * c2
                else:
                    mDEB[e] = mDEB[e] + w
                    mDET[e] = mDET[e] + w * c2
                a1 = a1 + pe
                a2 = a2 + te * pe
            e1_mn[i, j] = e1_mn[i, j] + a1
            fused_embedding_mn[i, j] = fused_embedding_mn[i, j] + a2


@cute.jit
def _body_tab2(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mdO: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mLB: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mLV: cute.Tensor,
    mDLB: cute.Tensor,
    mDET: cute.Tensor,
    mDEB: cute.Tensor,
    N: Int32,
    HD: Int32,
    scale: Float32,
    sHalf: cute.ComposedLayout,
    sCols: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    mma_c: cute.TiledMma,
    Storage: cutlass.Constexpr,
    t: Int32,
    hf: Int32,
    mWS: cute.Tensor,
    mWSf: cute.Tensor,
    twoterm: Int32,
    part: Int32,
    npart: Int32,
    ks: Int32,
    ss: Int32,
    mScr: cute.Tensor,
    mSd: cute.Tensor,
    predicated: cutlass.Constexpr,
):
    """Workspace producer of one (kept tile, 64-row half): every head in a fixed order (part -1), or one of up to four fixed-order head partitions in the last partial wave; non-leading parts leave their dlb / dent sums in disjoint scratch slots."""
    HR = RT // 2
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % 32
    wi = tid // 32
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Storage)
    TR = (N + RT - 1) // RT
    sQ = st.sQ.get_tensor(sHalf)
    sdO = st.sdO.get_tensor(sHalf)
    sK = st.sK.get_tensor(sCols)
    sV = st.sV.get_tensor(sCols)
    sTB = st.sTB.get_tensor(cute.make_layout(2 * ECAP))
    sAc = st.sAc.get_tensor(cute.make_layout(2 * ECAP))
    sI = st.sI.get_tensor(cute.make_layout(16))
    sPS = cute.make_tensor(
        cute.recast_ptr(st.sQ.get_tensor(cute.make_layout(NPAIR * 2)).iterator, dtype=Int32),
        cute.make_layout(NPAIR // 2),
    )
    sPE = cute.make_tensor(sPS.iterator + NPAIR // 2, cute.make_layout(NPAIR // 2))
    s = mOff[t].to(Int32)
    e_end = mOff[t + 1].to(Int32)
    b = mCols[t]
    z4 = cute.make_rmem_tensor(4, Int32)
    z4.fill(-1)
    for q in cutlass.range(tid * 4, NPAIR // 2, NT * 4, unroll=1):
        q = cute.assume(q, divby=4)
        cute.autovec_copy(z4, cute.make_tensor(sPS.iterator + q, cute.make_layout(4)))
    if tid == 0:
        sI[0] = e_end
    if tid < TR:
        if mRP[tid] <= t and t < mRP[tid + 1]:
            sI[15] = tid
    cute.arch.barrier()
    a = sI[15]
    rh0 = hf * HR
    row0 = a * RT + rh0
    for e0 in cutlass.range(s + tid, e_end, 4 * NT, unroll=1):
        pk = cute.make_rmem_tensor((3, 4), Int32)
        for k in cutlass.range_constexpr(4):
            ec = Int32(cutlass.select_(e0 + k * NT < e_end, e0 + k * NT, e_end - 1))
            pk[0, k] = mPair[ec]
            pk[1, k] = mPair[Int32(cutlass.select_(ec > s, ec - 1, ec))]
            pk[2, k] = mPair[Int32(cutlass.select_(ec + 1 < e_end, ec + 1, ec))]
        for k in cutlass.range_constexpr(4):
            e = e0 + k * NT
            if e < e_end:
                p = pk[0, k]
                pv = Int32(-1)
                if e > s:
                    pv = pk[1, k]
                pn = Int32(NPAIR)
                if e + 1 < e_end:
                    pn = pk[2, k]
                if p >= NPAIR // 2 and pv < NPAIR // 2:
                    sI[0] = e
                lp = p - hf * (NPAIR // 2)
                if lp >= 0 and lp < NPAIR // 2:
                    if p != pv:
                        sPS[lp] = e
                    if p != pn:
                        sPE[lp] = e + 1
    cute.arch.barrier()
    bnd = sI[0]
    eb = s
    ee = bnd
    if hf == 1:
        eb = bnd
        ee = e_end
    ne = ee - eb

    thr_mma = mma_c.get_slice(tid)
    acc_s = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, CT)), Float32)
    acc_p = cute.make_rmem_tensor(thr_mma.partition_shape_C((HR, CT)), Float32)
    rps = cute.make_rmem_tensor_like(acc_s, Int32)
    rcn = cute.make_rmem_tensor_like(acc_s, Int32)
    tPS = thr_mma.partition_C(
        cute.make_tensor(sPS.iterator, cute.make_layout((HR, CT), stride=(CT, 1)))
    )
    tPE = thr_mma.partition_C(
        cute.make_tensor(sPE.iterator, cute.make_layout((HR, CT), stride=(CT, 1)))
    )
    for k in cutlass.range_constexpr(cute.size(rps)):
        sp = tPS[k]
        if sp >= 0:
            rps[k] = sp - eb
            rcn[k] = tPE[k] - eb
        else:
            rps[k] = ne
            rcn[k] = ne
    rLB = cute.make_rmem_tensor_like(acc_s)
    cute.autovec_copy(
        thr_mma.partition_C(
            cute.make_tensor(
                mLB.iterator + cute.assume(t * NPAIR + rh0 * CT, divby=CT),
                cute.make_layout((HR, CT), stride=(CT, 1)),
            )
        ),
        rLB,
    )
    anyw = Int32(0)
    for k in cutlass.range_constexpr(cute.size(rLB)):
        if rLB[k] > Float32(-1.0e29):
            anyw = Int32(1)
        if rps[k] < rcn[k]:
            anyw = Int32(1)
    wlive = cute.arch.vote_ballot_sync(anyw != 0) != 0
    if lane == 0:
        sI[1 + wi] = Int32(cutlass.select_(wlive, Int32(1), Int32(0)))
    cute.arch.barrier()
    lv = Int32(0)
    if ne > 0:
        lv = Int32(1)
    for w in cutlass.range_constexpr(NT // 32):
        if sI[1 + w] != 0:
            lv = Int32(1)
    rowlive = Int32((1 << (RT // 32)) - 1)
    if const_expr(ROWMASK):
        rowlive = Int32(0)
        for w in cutlass.range_constexpr(NT // 64):
            if (sI[1 + w] | sI[1 + w + NT // 64]) != 0:
                rowlive = rowlive | (1 << w)
    if tid == 0 and part <= 0:
        mLV[2 * t + hf] = lv
    fast = ne < ECAP
    hs = Int32(0)
    he = HD
    if part >= 0 and fast:
        chunk = HD // npart
        hs = part * chunk
        he = Int32(cutlass.select_(part == npart - 1, HD, hs + chunk))
    if part > 0:
        if ne >= ECAP or lv == 0:
            hs = HD
        if tid == 0 and part == 1:
            mSd[2 * ks] = eb
            mSd[2 * ks + 1] = Int32(cutlass.select_(hs < he, ne, Int32(-1)))
    if lv == 0:
        if part <= 0:
            _zero_dlb_half(mma_c, tid, mDLB, t, hf)
    elif hs < he:
        if fast:
            atom = cute.make_copy_atom(cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
            for q in cutlass.range(tid, ne, NT, unroll=1):
                cute.copy(
                    atom,
                    cute.make_tensor(mT.iterator + (eb + q), cute.make_layout(1)),
                    cute.make_tensor(sTB.iterator + 2 * q, cute.make_layout(1)),
                )
                cute.copy(
                    atom,
                    cute.make_tensor(mB.iterator + (eb + q), cute.make_layout(1)),
                    cute.make_tensor(sTB.iterator + 2 * q + 1, cute.make_layout(1)),
                )
                sAc[2 * q] = Float32(0.0)
                sAc[2 * q + 1] = Float32(0.0)
            if tid == 0:
                sTB[2 * ne] = Float32(0.0)
                sTB[2 * ne + 1] = Float32(-1.0e30)
        thr_g = g2s.get_slice(tid)
        cH = thr_g.partition_S(cute.make_identity_tensor((HR, DH)))
        cC = thr_g.partition_S(cute.make_identity_tensor((CT, DH)))
        tdQ = thr_g.partition_D(sQ)
        tddO = thr_g.partition_D(sdO)
        tdK = thr_g.partition_D(sK)
        tdV = thr_g.partition_D(sV)
        rQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        rdO = thr_mma.make_fragment_A(thr_mma.partition_A(sdO))
        rK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
        rV = thr_mma.make_fragment_B(thr_mma.partition_B(sV))
        cpA = _ldsm(mma_c, "A", False, tid)
        cpB = _ldsm(mma_c, "B", False, tid)
        tsQ = cpA[1].partition_S(sQ)
        tsdO = cpA[1].partition_S(sdO)
        tsK = cpB[1].partition_S(sK)
        tsV = cpB[1].partition_S(sV)
        tcoord = _acc_mn(thr_mma.partition_C(cute.make_identity_tensor((HR, CT))))
        rD = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)
        rL2 = cute.make_rmem_tensor(cute.size(tcoord, mode=[0]), Float32)
        tci = thr_mma.partition_C(cute.make_identity_tensor((HR, CT)))
        sslot = tci[0][0] * CT + 2 * tci[0][1]
        acc_lb = cute.make_rmem_tensor_like(acc_s)
        acc_lb.fill(0.0)
        rE1 = cute.make_rmem_tensor_like(acc_s)
        rE2 = cute.make_rmem_tensor_like(acc_s)
        e1_mn = _acc_mn(rE1)
        fused_embedding_mn = _acc_mn(rE2)
        rd0b = cute.make_rmem_tensor_like(acc_s)
        rd0t = cute.make_rmem_tensor_like(acc_s)
        rd0b.fill(0.0)
        rd0t.fill(0.0)
        d0b = _acc_mn(rd0b)
        d0t = _acc_mn(rd0t)
        s_mn = _acc_mn(acc_s)
        p_mn = _acc_mn(acc_p)
        lb_mn = _acc_mn(rLB)
        al_mn = _acc_mn(acc_lb)
        ps_mn = _acc_mn(rps)
        cn_mn = _acc_mn(rcn)
        hx = Int32(0)
        if fast:
            for i in cutlass.range_constexpr(cute.size(ps_mn, mode=[0])):
                run = Int32(0)
                for j in cutlass.range_constexpr(cute.size(ps_mn, mode=[1])):
                    cj = cn_mn[i, j] - ps_mn[i, j] - 1
                    run = run + Int32(cutlass.select_(cj > 0, cj, 0))
                    cn_mn[i, j] = run
                if run > 0:
                    hx = Int32(1)
        wx = cute.arch.vote_ballot_sync(hx != 0) != 0
        tgQ0 = thr_g.partition_S(cute.local_tile(mQ[0, None, None], (HR, DH), (row0 // HR, 0)))
        tgdO0 = thr_g.partition_S(cute.local_tile(mdO[None, 0, None], (HR, DH), (row0 // HR, 0)))
        tgK0 = thr_g.partition_S(cute.local_tile(mK[0, None, None], (CT, DH), (b, 0)))
        tgV0 = thr_g.partition_S(cute.local_tile(mV[0, None, None], (CT, DH), (b, 0)))
        hsQ = mQ.stride[0]
        hsO = mdO.stride[1]
        if const_expr(ROWMASK):
            _load_rows_live(
                g2s, cute.make_tensor(tgQ0.iterator + hs * hsQ, tgQ0.layout), tdQ, rowlive, tid
            )
            _load_rows_live(
                g2s, cute.make_tensor(tgdO0.iterator + hs * hsO, tgdO0.layout), tddO, rowlive, tid
            )
        else:
            _load_rows(
                g2s, cute.make_tensor(tgQ0.iterator + hs * hsQ, tgQ0.layout), tdQ, cH, row0, N
            )
            _load_rows(
                g2s, cute.make_tensor(tgdO0.iterator + hs * hsO, tgdO0.layout), tddO, cH, row0, N
            )
        _load_rows(g2s, cute.make_tensor(tgK0.iterator + hs * hsQ, tgK0.layout), tdK, cC, b * CT, N)
        _load_rows(g2s, cute.make_tensor(tgV0.iterator + hs * hsQ, tgV0.layout), tdV, cC, b * CT, N)
        cute.arch.cp_async_commit_group()
        for h in cutlass.range(hs, he, unroll=1):
            _row_stats(tcoord, mD[h, None], mL2[h, None], row0, N, rD, rL2)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            acc_s.fill(0.0)
            acc_p.fill(0.0)
            if wlive:
                _gemm2_ss(mma_c, acc_s, rQ, rK, tsQ, tsK, acc_p, rdO, rV, tsdO, tsV, cpA, cpB)
            if h + 1 < he:
                cute.arch.barrier()
                oq = (h + 1) * hsQ
                oo = (h + 1) * hsO
                if const_expr(ROWMASK):
                    _load_rows_live(
                        g2s, cute.make_tensor(tgQ0.iterator + oq, tgQ0.layout), tdQ, rowlive, tid
                    )
                    _load_rows_live(
                        g2s, cute.make_tensor(tgdO0.iterator + oo, tgdO0.layout), tddO, rowlive, tid
                    )
                else:
                    _load_rows(
                        g2s, cute.make_tensor(tgQ0.iterator + oq, tgQ0.layout), tdQ, cH, row0, N
                    )
                    _load_rows(
                        g2s, cute.make_tensor(tgdO0.iterator + oo, tgdO0.layout), tddO, cH, row0, N
                    )
                _load_rows(
                    g2s, cute.make_tensor(tgK0.iterator + oq, tgK0.layout), tdK, cC, b * CT, N
                )
                _load_rows(
                    g2s, cute.make_tensor(tgV0.iterator + oq, tgV0.layout), tdV, cC, b * CT, N
                )
            cute.arch.cp_async_commit_group()
            if wlive:
                capon = _cap2(s_mn, scale)
                for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
                    l2 = rL2[i]
                    dd = rD[i]
                    for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                        gp = p_mn[i, j] - dd
                        p_mn[i, j] = gp
                        t0 = _ex2(s_mn[i, j] + lb_mn[i, j] - l2)
                        al_mn[i, j] = al_mn[i, j] + gp * t0
                        e1_mn[i, j] = t0
                        fused_embedding_mn[i, j] = t0
                if fast:
                    _ent_fast(
                        s_mn,
                        p_mn,
                        ps_mn,
                        cn_mn,
                        rL2,
                        sTB,
                        sAc,
                        e1_mn,
                        fused_embedding_mn,
                        d0b,
                        d0t,
                        wx,
                        predicated,
                    )
                else:
                    _tab_entries2(
                        s_mn,
                        p_mn,
                        ps_mn,
                        cn_mn,
                        rL2,
                        h,
                        eb,
                        mT,
                        mB,
                        mDEB,
                        mDET,
                        e1_mn,
                        fused_embedding_mn,
                    )
                if cute.arch.vote_ballot_sync(capon) != 0:
                    for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
                        for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                            th = cute.arch.fmax(
                                cute.math.absf(s_mn[i, j]) * LN2 - KNEE, Float32(0.0)
                            ) * Float32(0.5)
                            s_mn[i, j] = e1_mn[i, j]
                            p_mn[i, j] = (
                                p_mn[i, j] * fused_embedding_mn[i, j] * (Float32(1.0) - th * th)
                            )
                else:
                    for i in cutlass.range_constexpr(cute.size(s_mn, mode=[0])):
                        for j in cutlass.range_constexpr(cute.size(s_mn, mode=[1])):
                            s_mn[i, j] = e1_mn[i, j]
                            p_mn[i, j] = p_mn[i, j] * fused_embedding_mn[i, j]
            if const_expr(NSPLIT == 1):
                wsb = ((t * HD + h) * 2 + hf) * NPAIR + sslot
                _st_plane(acc_s, mWS, wsb)
                _st_plane(acc_p, mWS, wsb + NPAIR // 2)
            elif const_expr(NSPLIT == 2):
                if twoterm != 0:
                    wbase = ((t * HD + h) * 2 + hf) * (NSPLIT * NPAIR) + sslot
                    for sp in cutlass.range_constexpr(NSPLIT):
                        for wi_, acc in (
                            ((0, acc_s), (1, acc_p)) if (sp == 0 or not P1) else ((1, acc_p),)
                        ):
                            rT = _st_plane(acc, mWS, wbase + (wi_ * NSPLIT + sp) * (NPAIR // 2))
                            if const_expr(sp < NSPLIT - 1):
                                acc.store(acc.load() - rT.load().to(Float32))
                else:
                    wbase = cute.assume(((t * HD + h) * 2 + hf) * NPAIR, divby=NPAIR)
                    gWP = thr_mma.partition_C(
                        cute.make_tensor(
                            mWSf.iterator + wbase, cute.make_layout((HR, CT), stride=(CT, 1))
                        )
                    )
                    gWX = thr_mma.partition_C(
                        cute.make_tensor(
                            mWSf.iterator + wbase + NPAIR // 2,
                            cute.make_layout((HR, CT), stride=(CT, 1)),
                        )
                    )
                    cute.autovec_copy(acc_s, gWP)
                    cute.autovec_copy(acc_p, gWX)
            else:
                wbase = cute.assume(((t * HD + h) * 2 + hf) * NPAIR, divby=NPAIR)
                gWP = thr_mma.partition_C(
                    cute.make_tensor(
                        mWS.iterator + wbase, cute.make_layout((HR, CT), stride=(CT, 1))
                    )
                )
                gWX = thr_mma.partition_C(
                    cute.make_tensor(
                        mWS.iterator + wbase + NPAIR // 2,
                        cute.make_layout((HR, CT), stride=(CT, 1)),
                    )
                )
                cute.autovec_copy(acc_s, gWP)
                cute.autovec_copy(acc_p, gWX)
        if fast:
            for i in cutlass.range_constexpr(cute.size(d0b, mode=[0])):
                for j in cutlass.range_constexpr(cute.size(d0b, mode=[1])):
                    q0 = ps_mn[i, j]
                    if q0 < ne:
                        sAc[2 * q0] = d0b[i, j]
                        sAc[2 * q0 + 1] = d0t[i, j]
        cute.arch.barrier()
        if part > 0:
            base = ss * (2 * ECAP + NPAIR // 2)
            for q in cutlass.range(tid, ne, NT, unroll=1):
                mScr[base + NPAIR // 2 + 2 * q] = sAc[2 * q] * LN2
                mScr[base + NPAIR // 2 + 2 * q + 1] = sAc[2 * q + 1] * LN2
            tSD = thr_mma.partition_C(
                cute.make_tensor(mScr.iterator + base, cute.make_layout((HR, CT), stride=(CT, 1)))
            )
            for i in cutlass.range_constexpr(cute.size(acc_lb)):
                tSD[i] = acc_lb[i] * LN2
        else:
            if fast:
                for q in cutlass.range(tid, ne, NT, unroll=1):
                    mDEB[eb + q] = sAc[2 * q] * LN2
                    mDET[eb + q] = sAc[2 * q + 1] * LN2
            tDLB = thr_mma.partition_C(
                cute.make_tensor(
                    mDLB.iterator + t * NPAIR + rh0 * CT, cute.make_layout((HR, CT), stride=(CT, 1))
                )
            )
            for i in cutlass.range_constexpr(cute.size(acc_lb)):
                tDLB[i] = acc_lb[i] * LN2


@cute.kernel
def k_main(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mdO: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mCnt: cute.Tensor,
    mLB: cute.Tensor,
    mPP: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mLV: cute.Tensor,
    mDQ: cute.Tensor,
    mDK: cute.Tensor,
    mDV: cute.Tensor,
    mDLB: cute.Tensor,
    mDET: cute.Tensor,
    mDEB: cute.Tensor,
    N: Int32,
    HD: Int32,
    scale: Float32,
    sHalf: cute.ComposedLayout,
    sCols: cute.ComposedLayout,
    sCols2: cute.ComposedLayout,
    sXL: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    mma_c: cute.TiledMma,
    mma_kv: cute.TiledMma,
    StA: cutlass.Constexpr,
    StB: cutlass.Constexpr,
    StC: cutlass.Constexpr,
    mWS: cute.Tensor,
    use_ws: cutlass.Constexpr,
    sHalf2: cute.ComposedLayout,
    sXL2: cute.ComposedLayout,
    g2s_x: cute.TiledCopy,
    StA2: cutlass.Constexpr,
    StB2: cutlass.Constexpr,
    s2s_x: cute.TiledCopy,
    StA3: cutlass.Constexpr,
    StB3: cutlass.Constexpr,
    sPX: cute.ComposedLayout,
    sK2L: cute.ComposedLayout,
    sX2L: cute.ComposedLayout,
    StB4: cutlass.Constexpr,
    mPW: cute.Tensor,
    CAPE: Int32,
    split: cutlass.Constexpr,
    mScr: cute.Tensor,
    mSd: cute.Tensor,
    NSL: cutlass.Constexpr,
    NCP: Int32,
    nmain: Int32,
    sel: cutlass.Constexpr,
):
    bid0, _, _ = cute.arch.block_idx()
    bid = bid0 + (1 - _selected(mCnt, sel, N)) * (1 << 30)
    nblk, _, _ = cute.arch.grid_dim()
    TR = (N + RT - 1) // RT
    TC = (N + CT - 1) // CT
    nA = TC * HD
    nB = 2 * TR * HD
    if const_expr(use_ws):
        if bid >= nmain:
            _tail_sum(mCnt, mDLB, mDET, mDEB, mScr, mSd, NSL, NCP, bid - nmain)
            if bid - nmain < nblk - nmain:
                _zero_tails(mCnt, mDLB, mDET, mDEB, CAPE, bid - nmain, nblk - nmain)
    if const_expr(use_ws and NSPLIT == 1):
        nB2 = (TR if const_expr(WHOLE_DQ) else 2 * TR) * HD
        if bid >= nmain:
            pass
        elif bid < nB2:
            r = nB2 - 1 - bid
            _body_dq_bf(
                mK,
                mRP,
                mCols,
                mLV,
                mDQ,
                N,
                scale,
                sK2L,
                sX2L,
                g2s,
                g2s_x,
                mma_kv,
                StB2,
                r // HD,
                r % HD,
                HD,
                mWS,
            )
        elif bid < nB2 + (TC + NTL - 1) // NTL * HD:
            r = bid - nB2
            _body_dkv_bf2(
                mQ,
                mdO,
                mRP,
                mCols,
                mLV,
                mDK,
                mDV,
                N,
                scale,
                sHalf2,
                sPX,
                g2s,
                s2s_x,
                mma_kv,
                StA2,
                r // HD,
                r % HD,
                HD,
                mWS,
                0,
            )
        else:
            r = bid - nB2 - (TC + NTL - 1) // NTL * HD
            _body_dkv_bf2(
                mQ,
                mdO,
                mRP,
                mCols,
                mLV,
                mDK,
                mDV,
                N,
                scale,
                sHalf2,
                sPX,
                g2s,
                s2s_x,
                mma_kv,
                StA2,
                r // HD,
                r % HD,
                HD,
                mWS,
                1,
            )
    elif const_expr(use_ws and NSPLIT == 2):
        nB2 = 2 * TR * HD
        if bid >= nmain:
            pass
        elif bid < nB2:
            r = nB2 - 1 - bid
            _body_dq2(
                mK,
                mRP,
                mCols,
                mLV,
                mDQ,
                N,
                scale,
                sCols2,
                sXL,
                g2s,
                mma_kv,
                StB4,
                r // HD,
                r % HD,
                HD,
                mWS,
            )
        elif bid < nB2 + (TC + NTL - 1) // NTL * HD:
            r = bid - nB2
            _body_dkv_bf2(
                mQ,
                mdO,
                mRP,
                mCols,
                mLV,
                mDK,
                mDV,
                N,
                scale,
                sHalf2,
                sPX,
                g2s,
                s2s_x,
                mma_kv,
                StA2,
                r // HD,
                r % HD,
                HD,
                mWS,
                0,
            )
        else:
            r = bid - nB2 - (TC + NTL - 1) // NTL * HD
            _body_dkv_bf2(
                mQ,
                mdO,
                mRP,
                mCols,
                mLV,
                mDK,
                mDV,
                N,
                scale,
                sHalf2,
                sPX,
                g2s,
                s2s_x,
                mma_kv,
                StA2,
                r // HD,
                r % HD,
                HD,
                mWS,
                1,
            )
    elif const_expr(use_ws):
        if bid >= nmain:
            pass
        elif bid < nB:
            r = nB - 1 - bid
            _body_dq3(
                mK,
                mRP,
                mCols,
                mLV,
                mDQ,
                N,
                scale,
                sCols2,
                sXL,
                g2s,
                s2s_x,
                mma_c,
                StB3,
                r // HD,
                r % HD,
                HD,
                mWS,
            )
        else:
            rr = bid - nB
            r2 = rr // 2
            if rr % 2 == 0:
                _body_dkv3(
                    mQ,
                    mdO,
                    mRP,
                    mCols,
                    mLV,
                    mDK,
                    mDV,
                    N,
                    scale,
                    sHalf2,
                    sXL,
                    g2s,
                    s2s_x,
                    mma_kv,
                    StA3,
                    r2 // HD,
                    r2 % HD,
                    HD,
                    mWS,
                    0,
                )
            else:
                _body_dkv3(
                    mQ,
                    mdO,
                    mRP,
                    mCols,
                    mLV,
                    mDK,
                    mDV,
                    N,
                    scale,
                    sHalf2,
                    sXL,
                    g2s,
                    s2s_x,
                    mma_kv,
                    StA3,
                    r2 // HD,
                    r2 % HD,
                    HD,
                    mWS,
                    1,
                )
    elif bid < nB:
        _body_dq(
            mQ,
            mK,
            mV,
            mdO,
            mD,
            mL2,
            mRP,
            mCols,
            mLB,
            mPP,
            mT,
            mB,
            mLV,
            mDQ,
            N,
            scale,
            sHalf,
            sCols2,
            sXL,
            g2s,
            mma_c,
            StB,
            bid // HD,
            bid % HD,
            HD,
        )
    elif bid < nA + nB:
        r = bid - nB
        _body_dkv(
            mQ,
            mK,
            mV,
            mdO,
            mD,
            mL2,
            mRP,
            mCols,
            mLB,
            mPP,
            mT,
            mB,
            mLV,
            mDK,
            mDV,
            N,
            scale,
            sHalf,
            sCols,
            sXL,
            g2s,
            mma_c,
            mma_kv,
            StA,
            r // HD,
            r % HD,
            HD,
        )
    else:
        nC = nblk - nA - nB
        if const_expr(split):
            TT = TR * TC
            for w in cutlass.range(bid - nA - nB, 2 * mCnt[0] * HD, nC, unroll=1):
                cute.arch.barrier()
                hh = w % HD
                th = w // HD
                pD = cute.make_tensor(
                    mPW.iterator + hh * (TT * NPAIR), cute.make_layout(TT * NPAIR)
                )
                pB = cute.make_tensor(
                    mPW.iterator + HD * TT * NPAIR + hh * CAPE, cute.make_layout(CAPE)
                )
                pT = cute.make_tensor(
                    mPW.iterator + HD * TT * NPAIR + (HD + hh) * CAPE, cute.make_layout(CAPE)
                )
                _body_tab(
                    mQ,
                    mK,
                    mV,
                    mdO,
                    mD,
                    mL2,
                    mRP,
                    mCols,
                    mCnt,
                    mLB,
                    mPP,
                    mT,
                    mB,
                    mLV,
                    pD,
                    pT,
                    pB,
                    N,
                    HD,
                    scale,
                    sHalf,
                    sCols,
                    g2s,
                    mma_c,
                    StC,
                    th // 2,
                    th % 2,
                    hh,
                    hh + 1,
                )
        else:
            for w in cutlass.range(bid - nA - nB, 2 * mCnt[0], nC, unroll=1):
                cute.arch.barrier()
                _body_tab(
                    mQ,
                    mK,
                    mV,
                    mdO,
                    mD,
                    mL2,
                    mRP,
                    mCols,
                    mCnt,
                    mLB,
                    mPP,
                    mT,
                    mB,
                    mLV,
                    mDLB,
                    mDET,
                    mDEB,
                    N,
                    HD,
                    scale,
                    sHalf,
                    sCols,
                    g2s,
                    mma_c,
                    StC,
                    w // 2,
                    w % 2,
                    Int32(0),
                    HD,
                )


@cute.kernel
def k_tabsum(
    mPW: cute.Tensor,
    mCnt: cute.Tensor,
    mDLB: cute.Tensor,
    mDET: cute.Tensor,
    mDEB: cute.Tensor,
    N: Int32,
    HD: Int32,
    CAPE: Int32,
):
    """Small-N head split: sum per-head dlb / dent partials in head order."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    TT = ((N + RT - 1) // RT) * ((N + CT - 1) // CT)
    for q in cutlass.range(bid * NT + tid, mCnt[0] * NPAIR, nblk * NT, unroll=1):
        acc = Float32(0.0)
        for h in cutlass.range(HD, unroll=4):
            acc = acc + mPW[h * (TT * NPAIR) + q]
        mDLB[q] = acc
    for e in cutlass.range(bid * NT + tid, mCnt[1], nblk * NT, unroll=1):
        ab = Float32(0.0)
        at = Float32(0.0)
        for h in cutlass.range(HD, unroll=4):
            ab = ab + mPW[HD * TT * NPAIR + h * CAPE + e]
            at = at + mPW[HD * TT * NPAIR + (HD + h) * CAPE + e]
        mDEB[e] = ab
        mDET[e] = at


@cute.kernel
def k_tab_ws(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mdO: cute.Tensor,
    mD: cute.Tensor,
    mL2: cute.Tensor,
    mRP: cute.Tensor,
    mCols: cute.Tensor,
    mCnt: cute.Tensor,
    mLB: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mLV: cute.Tensor,
    mDLB: cute.Tensor,
    mDET: cute.Tensor,
    mDEB: cute.Tensor,
    N: Int32,
    HD: Int32,
    scale: Float32,
    sHalf: cute.ComposedLayout,
    sCols: cute.ComposedLayout,
    g2s: cute.TiledCopy,
    mma_c: cute.TiledMma,
    StC: cutlass.Constexpr,
    mWS: cute.Tensor,
    mWSf: cute.Tensor,
    mScr: cute.Tensor,
    mSd: cute.Tensor,
    NSL: cutlass.Constexpr,
    sel: cutlass.Constexpr,
    dual: cutlass.Constexpr,
    predicated: cutlass.Constexpr,
):
    """Pass C when the P / dX workspace is used: it also stores P and dX of every live (half tile, head)."""
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    twoterm = Int32(1)
    if const_expr(dual):
        twoterm = _selected(mCnt, 2, N)
    U = 2 * mCnt[0] * _selected(mCnt, sel, N)
    W = U // NSL
    R = U - W * NSL
    fac = Int32(1)
    if R > 0:
        if 4 * R <= NSL and W * NSL + 4 * R <= nblk:
            fac = Int32(4)
        elif 3 * R <= NSL and W * NSL + 3 * R <= nblk:
            fac = Int32(3)
        elif 2 * R <= NSL and W * NSL + 2 * R <= nblk:
            fac = Int32(2)
    dosplit = fac > 1
    w0 = bid
    w1 = U
    ws = nblk
    if dosplit:
        w1 = Int32(cutlass.select_(bid < W * NSL + fac * R, bid + 1, bid))
        ws = Int32(1)
    for w in cutlass.range(w0, w1, ws, unroll=1):
        u = w
        part = Int32(-1)
        npart = Int32(1)
        ks = Int32(0)
        ss = Int32(0)
        if dosplit and w >= W * NSL:
            z = w - W * NSL
            ks = z // fac
            part = z % fac
            npart = fac
            u = W * NSL + ks
            if part > 0:
                ss = (part - 1) * R + ks
        if w != w0:
            cute.arch.barrier()
        _body_tab2(
            mQ,
            mK,
            mV,
            mdO,
            mD,
            mL2,
            mRP,
            mCols,
            mLB,
            mOff,
            mPair,
            mT,
            mB,
            mLV,
            mDLB,
            mDET,
            mDEB,
            N,
            HD,
            scale,
            sHalf,
            sCols,
            g2s,
            mma_c,
            StC,
            u // 2,
            u % 2,
            mWS,
            mWSf,
            twoterm,
            part,
            npart,
            ks,
            ss,
            mScr,
            mSd,
            predicated,
        )


@cute.jit
def _selected(mCnt, sel: cutlass.Constexpr, N):
    """Term-count selection at N >= 4096 from the live counts: band-entry-rich cells (>= 1/16 entry per kept pair: long cutoffs, many contributing pairs per output) run the two-term launch (sel 2), the others the three-term one (sel 3); sel 0: always."""
    go = Int32(1)
    if const_expr(sel == 4 or sel == 5):
        full = mCnt[0] * 8 >= ((N + RT - 1) // RT) * ((N + CT - 1) // CT) * 7
        go = Int32(cutlass.select_(full, Int32(1 if sel == 4 else 0), Int32(0 if sel == 4 else 1)))
    elif const_expr(sel != 0):
        dense = mCnt[1] * 16 >= mCnt[0] * NPAIR
        go = Int32(cutlass.select_(dense, Int32(1 if sel == 2 else 0), Int32(0 if sel == 2 else 1)))
    return go


@cute.jit
def _zero_tails(mCnt, mDLB, mDET, mDEB, CAPE, zb, nz):
    """dlb of the tiles beyond nnz and dent beyond n_ent are exact zeros (disjoint from every other write: run by the reducer CTAs of the selected consumer launch, so the row-statistics prep on the critical path stays short)."""
    tid, _, _ = cute.arch.thread_idx()
    nnz = mCnt[0]
    nent = mCnt[1]
    for q in cutlass.range(nnz * NPAIR + zb * NT + tid, cute.size(mDLB), nz * NT, unroll=1):
        mDLB[q] = Float32(0.0)
    for e in cutlass.range(nent + zb * NT + tid, CAPE, nz * NT, unroll=1):
        mDET[e] = Float32(0.0)
        mDEB[e] = Float32(0.0)


@cute.jit
def _tail_sum(mCnt, mDLB, mDET, mDEB, mScr, mSd, NSL: cutlass.Constexpr, NCP, ks):
    """Add the split tail wave's scratch parts to part 0 in fixed increasing part order."""
    tid, _, _ = cute.arch.thread_idx()
    U = 2 * mCnt[0]
    W = U // NSL
    R = U - W * NSL
    fac = Int32(1)
    if R > 0:
        if 4 * R <= NSL and W * NSL + 4 * R <= NCP:
            fac = Int32(4)
        elif 3 * R <= NSL and W * NSL + 3 * R <= NCP:
            fac = Int32(3)
        elif 2 * R <= NSL and W * NSL + 2 * R <= NCP:
            fac = Int32(2)
    if fac > 1 and ks < R:
        ne = mSd[2 * ks + 1]
        if ne >= 0:
            eb = mSd[2 * ks]
            u = W * NSL + ks
            stride = 2 * ECAP + NPAIR // 2
            for q in cutlass.range(tid, NPAIR // 2, NT, unroll=1):
                oq = (u // 2) * NPAIR + (u % 2) * (NPAIR // 2) + q
                acc = mDLB[oq]
                for p in cutlass.range(1, fac, unroll=1):
                    acc = acc + mScr[((p - 1) * R + ks) * stride + q]
                mDLB[oq] = acc
            for q in cutlass.range(tid, ne, NT, unroll=1):
                accb = mDEB[eb + q]
                acct = mDET[eb + q]
                for p in cutlass.range(1, fac, unroll=1):
                    base = ((p - 1) * R + ks) * stride + NPAIR // 2 + 2 * q
                    accb = accb + mScr[base]
                    acct = acct + mScr[base + 1]
                mDEB[eb + q] = accb
                mDET[eb + q] = acct


@cute.jit
def launch_main(
    mQ,
    mK,
    mV,
    mdO,
    mD,
    mL2,
    mRP,
    mCols,
    mCnt,
    mLB,
    mPP,
    mT,
    mB,
    mLV,
    mDQ,
    mDK,
    mDV,
    mDLB,
    mDET,
    mDEB,
    mWS,
    mWSf,
    mOff,
    mPair,
    mPW,
    mScr,
    mSd,
    N: Int32,
    HD: Int32,
    CAPT: Int32,
    CAPE: Int32,
    NSL: cutlass.Constexpr,
    scale: Float32,
    use_ws: cutlass.Constexpr,
    split: cutlass.Constexpr,
    sel: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    c = _cfg()
    mQ, mK, mV, mdO, mDQ, mDK, mDV = (_assume16(x) for x in (mQ, mK, mV, mdO, mDQ, mDK, mDV))
    sHalf = cute.tile_to_shape(c["sw128"], (RT // 2, DH), (0, 1))
    sXL = cute.tile_to_shape(c["sw32"], (RT // 2, CT), (0, 1))

    @cute.struct
    class StA:
        sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sdO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols"])], 1024]
        sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols"])], 1024]
        sP: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sXL) * NSPLIT], 1024]
        sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sXL) * NSPLIT], 1024]
        sLT: cute.struct.Align[cute.struct.MemRange[Int32, RT * 2], 16]
        sLA: cute.struct.Align[cute.struct.MemRange[Int32, RT * 2], 16]
        sWC: cute.struct.Align[cute.struct.MemRange[Int32, NT // 32 + 1], 16]

    @cute.struct
    class StB:
        sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sdO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols2"])], 1024]
        sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols2"])], 1024]
        sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sXL) * NSPLIT], 1024]
        sLst: cute.struct.Align[cute.struct.MemRange[Int32, LSTCAP], 16]
        sWB: cute.struct.Align[cute.struct.MemRange[Int32, NT // 32 + 1], 16]

    @cute.struct
    class StC:
        sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sdO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols"])], 1024]
        sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols"])], 1024]
        sT: cute.struct.Align[cute.struct.MemRange[Float32, ECAP], 16]
        sB: cute.struct.Align[cute.struct.MemRange[Float32, ECAP], 16]
        sEB: cute.struct.Align[cute.struct.MemRange[Float32, ECAP], 16]
        sET: cute.struct.Align[cute.struct.MemRange[Float32, ECAP], 16]

    sHalf2 = cute.tile_to_shape(c["sw128"], (RT // 2, DH, 2), (0, 1, 2))
    sXL2 = cute.tile_to_shape(c["sw32"], (RT // 2, CT, 2), (0, 1, 2))
    atom_x = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )
    g2s_x = cute.make_tiled_copy_tv(
        atom_x, cute.make_layout((NT // 4, 4), stride=(4, 1)), cute.make_layout((1, 8))
    )

    sPX = cute.tile_to_shape(c["sw128"], (RT // 2, NTL * CT), (0, 1))

    @cute.struct
    class StA2:
        sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf2)], 1024]
        sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sPX) * NSPLIT], 1024]
        sIA: cute.struct.Align[cute.struct.MemRange[Int32, LSTIT], 16]
        sIT: cute.struct.Align[cute.struct.MemRange[Int32, LSTIT * NTL], 16]
        sWC: cute.struct.Align[cute.struct.MemRange[Int32, NT // 32 + 1], 16]

    sK2L = cute.tile_to_shape(c["sw128"], (2 * CT, DH, 2), (0, 1, 2))
    sX2L = cute.tile_to_shape(
        c["sw128"], (RT if const_expr(WHOLE_DQ) else RT // 2, 2 * CT, 2), (0, 1, 2)
    )

    @cute.struct
    class StB2:
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sK2L)], 1024]
        sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sX2L)], 1024]
        sLst: cute.struct.Align[cute.struct.MemRange[Int32, LSTWS], 16]
        sWB: cute.struct.Align[cute.struct.MemRange[Int32, NT // 32 + 1], 16]

    s2s_x = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128),
        cute.make_layout((NT // 4, 4), stride=(4, 1)),
        cute.make_layout((1, 8)),
    )

    @cute.struct
    class StA3:
        sR: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf2)], 1024]
        sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sXL) * NSPLIT], 1024]
        sIt: cute.struct.Align[cute.struct.MemRange[Int32, LSTIT], 16]
        sWC: cute.struct.Align[cute.struct.MemRange[Int32, NT // 32 + 1], 16]

    @cute.struct
    class StB3:
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols2"])], 1024]
        sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sXL) * NSPLIT], 1024]
        sLst: cute.struct.Align[cute.struct.MemRange[Int32, LSTCAP], 16]
        sWB: cute.struct.Align[cute.struct.MemRange[Int32, NT // 32 + 1], 16]

    @cute.struct
    class StB4:
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols2"])], 1024]
        sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sXL) * NSPLIT * 2], 1024]
        sLst: cute.struct.Align[cute.struct.MemRange[Int32, LSTCAP], 16]
        sWB: cute.struct.Align[cute.struct.MemRange[Int32, NT // 32 + 1], 16]

    @cute.struct
    class StC2:
        sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sdO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sHalf)], 1024]
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols"])], 1024]
        sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(c["sCols"])], 1024]
        sTB: cute.struct.Align[cute.struct.MemRange[Float32, 2 * ECAP], 16]
        sAc: cute.struct.Align[cute.struct.MemRange[Float32, 2 * ECAP], 16]
        sI: cute.struct.Align[cute.struct.MemRange[Int32, 16], 16]

    TR = (N + RT - 1) // RT
    TC = (N + CT - 1) // CT
    ncta_c = 2 * CAPT
    if ncta_c > NCTA_C:
        ncta_c = Int32(NCTA_C)
    if const_expr(use_ws):
        nextra = NSL // 2
        if N > 1024 and N < 2304:
            if ncta_c > 4 * NSL:
                ncta_c = 4 * NSL
            nextra = Int32(0)
        elif N <= 1024:
            nextra = 3 * NSL // 4
        elif N < 4096:
            nextra = ((ncta_c + NSL - 1) // NSL) * NSL - ncta_c
        elif N >= 4096:
            nextra = Int32(0)
        ncta_c = ncta_c + nextra
        if const_expr(sel != 5 and sel != 3):
            k_tab_ws(
                mQ,
                mK,
                mV,
                mdO,
                mD,
                mL2,
                mRP,
                mCols,
                mCnt,
                mLB,
                mOff,
                mPair,
                mT,
                mB,
                mLV,
                mDLB,
                mDET,
                mDEB,
                N,
                HD,
                scale,
                sHalf,
                c["sCols"],
                c["g2s"],
                _mma_c(),
                StC2,
                mWS,
                mWSf,
                mScr,
                mSd,
                NSL,
                0 if sel == 4 or sel == 2 else sel,
                sel == 2,
                sel == 0,
            ).launch(
                grid=[ncta_c, 1, 1],
                block=[NT, 1, 1],
                smem=StC2.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=2,
            )
        nblk = TC * HD + 2 * TR * HD
        if const_expr(NSPLIT == 1):
            nblk = (TC + NTL - 1) // NTL * HD * 2 + (TR if const_expr(WHOLE_DQ) else 2 * TR) * HD
            smem_bytes = max(StA2.size_in_bytes(), StB2.size_in_bytes())
        elif const_expr(NSPLIT == 2):
            nblk = (TC + NTL - 1) // NTL * HD * 2 + 2 * TR * HD
            smem_bytes = max(StA2.size_in_bytes(), StB4.size_in_bytes())
        else:
            nblk = 2 * TC * HD + 2 * TR * HD
            smem_bytes = max(StA3.size_in_bytes(), StB3.size_in_bytes())
    else:
        if const_expr(split):
            ncta_c = 2 * CAPT * HD
            if ncta_c > NCTA_C:
                ncta_c = Int32(NCTA_C)
        nblk = TC * HD + 2 * TR * HD + ncta_c
        smem_bytes = max(StA.size_in_bytes(), StB.size_in_bytes(), StC.size_in_bytes())
    k_main(
        mQ,
        mK,
        mV,
        mdO,
        mD,
        mL2,
        mRP,
        mCols,
        mCnt,
        mLB,
        mPP,
        mT,
        mB,
        mLV,
        mDQ,
        mDK,
        mDV,
        mDLB,
        mDET,
        mDEB,
        N,
        HD,
        scale,
        sHalf,
        c["sCols"],
        c["sCols2"],
        sXL,
        c["g2s"],
        _mma_c(),
        c["mma_kv"],
        StA,
        StB,
        StC,
        mWS,
        use_ws,
        sHalf2,
        sXL2,
        g2s_x,
        StA2,
        StB2,
        s2s_x,
        StA3,
        StB3,
        sPX,
        sK2L,
        sX2L,
        StB4,
        mPW,
        CAPE,
        split,
        mScr,
        mSd,
        NSL,
        ncta_c,
        nblk,
        sel,
    ).launch(
        grid=[nblk + (NSL // 2 if const_expr(use_ws) else 0), 1, 1],
        block=[NT, 1, 1],
        smem=smem_bytes,
        stream=stream,
        min_blocks_per_mp=2
        if const_expr(use_ws and NSPLIT == 1 and WHOLE_DQ)
        else (3 if const_expr(use_ws) else 2),
        smem_merge_branch_allocs=True,
    )
    if const_expr(split):
        k_tabsum(mPW, mCnt, mDLB, mDET, mDEB, N, HD, CAPE).launch(
            grid=[256, 1, 1], block=[NT, 1, 1], stream=stream
        )


_COMPILED = {}
_ARENA = {}


def _ct(t, align=16, lead=None):
    x = from_dlpack(t.detach(), assumed_align=align, use_32bit_stride=True)
    if lead is None:
        return x.mark_layout_dynamic()
    return x.mark_layout_dynamic(leading_dim=lead)


def _call(name, fn, args, skip=()):
    """Compile once per name; `skip` contains compile-time argument indices omitted from the compiled call."""
    f = _COMPILED.get(name)
    if f is None:
        f = cute.compile(fn, *args)
        _COMPILED[name] = f
    skip = (skip,) if isinstance(skip, int) else skip
    f(*(a for i, a in enumerate(args) if i not in skip))


WS_MIN_N = 512
WS_MAX_FLOATS = 2**31 - 1


def _workspace(dev, hd, n, capt, cape):
    key = (str(dev), hd, n, capt, cape)
    ws = _ARENA.get(key)
    if ws is None:
        ws = {
            "D": torch.empty(hd, n, dtype=torch.float32, device=dev),
            "L2": torch.empty(hd, n, dtype=torch.float32, device=dev),
            "PP": torch.empty(capt * PPS, dtype=torch.int32, device=dev),
            "LV": torch.empty(capt * 2, dtype=torch.int32, device=dev),
            "PW": torch.empty(
                hd * (((n + RT - 1) // RT) * ((n + CT - 1) // CT) * NPAIR + 2 * cape)
                if n < WS_MIN_N
                else 4,
                dtype=torch.float32,
                device=dev,
            ),
            "WS": torch.empty(
                capt * hd * NPAIR * 2 if WS_MIN_N <= n <= 4096 else 4,
                dtype=torch.float32,
                device=dev,
            ),
            "NSL": 2 * torch.cuda.get_device_properties(dev).multi_processor_count,
        }
        ws["SCR"] = torch.empty(
            3 * ws["NSL"] // 4 * (2 * ECAP + NPAIR // 2), dtype=torch.float32, device=dev
        )
        ws["SD"] = torch.empty(ws["NSL"], dtype=torch.int32, device=dev)
        _ARENA[key] = ws
    return ws


def run(
    q,
    k,
    v,
    o,
    lse,
    do,
    pos,
    cell,
    amask,
    sid,
    params,
    tile_rowptr,
    tile_cols,
    pt_rowptr,
    pt_cols,
    pt_lb,
    pt_off,
    pt_pair,
    pt_t,
    pt_b,
    pt_counts,
    scale,
    delta,
    periodic,
    layout,
    state,
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):  # noqa: ARG001
    global NSPLIT, ECAP_A, ECAP_B, P1, NTL, WHOLE_DQ, ROWMASK, STOUT
    nl, p_, hd, n, dh = q.shape
    capt = pt_cols.shape[-1]
    cape = pt_pair.shape[-1]
    if dh != DH:
        raise ValueError(f"head_dim {dh} != {DH}")
    if n > 32768:
        raise ValueError("N > 32768: the in-kernel column index holds 256 row tiles")
    if capt * PPS >= 2**31 or cape >= 2**31:
        raise ValueError("table capacity beyond int32 indexing")
    dev = q.device
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    ws = _workspace(dev, hd, n, capt, cape)
    sc = Float32(float(scale))
    if n < 4096:
        routes = ((1 if q.stride(3) == 128 else 2, 0),)
    else:
        routes = ((2, 2), (3, 3)) if n <= 4096 else ((3, 0),)
    for li in range(nl):
        for pk in range(p_):
            cq, ck, cv, cdo = (
                _ct(q[li, pk], lead=2),
                _ct(k[li, pk], lead=2),
                _ct(v[li, pk], lead=2),
                _ct(do[li, pk], lead=2),
            )
            cdq, cdk, cdv = (
                _ct(dq[li, pk], lead=2),
                _ct(dk[li, pk], lead=2),
                _ct(dv[li, pk], lead=2),
            )
            co = _ct(o[li, pk], lead=2)
            clse = _ct(lse[li, pk], align=4, lead=1)
            cam, csid = _ct(amask[pk], align=4), _ct(sid[pk], align=4)
            cD, cL2, cPP, cLV = (
                _ct(ws["D"], lead=1),
                _ct(ws["L2"], lead=1),
                _ct(ws["PP"]),
                _ct(ws["LV"]),
            )
            crp, ccols = _ct(pt_rowptr[li, pk], align=4), _ct(pt_cols[li, pk], align=4)
            clb = _ct(pt_lb[li, pk].reshape(-1))
            coff = _ct(pt_off[li, pk], align=8)
            cpair, ctt, cbb = (
                _ct(pt_pair[li, pk], align=4),
                _ct(pt_t[li, pk], align=4),
                _ct(pt_b[li, pk], align=4),
            )
            ccnt = _ct(pt_counts[li, pk], align=4)
            cdlb = _ct(dlb[li, pk].reshape(-1))
            cdet, cdeb = _ct(dent_t[li, pk], align=4), _ct(dent_b[li, pk], align=4)
            use_ws = WS_MIN_N <= n <= 4096
            _call(
                "prep_ws" if use_ws else "prep",
                launch_prep,
                (
                    co,
                    cdo,
                    clse,
                    cam,
                    csid,
                    cD,
                    cL2,
                    coff,
                    cpair,
                    ccnt,
                    cPP,
                    cdlb,
                    cdet,
                    cdeb,
                    clb,
                    cLV,
                    Int32(n),
                    Int32(hd),
                    Int32(capt),
                    Int32(cape),
                    not use_ws,
                    stream,
                ),
                skip=20,
            )
            split = n < WS_MIN_N
            for NSPLIT, sel in routes:
                ECAP_A = 1024 * NSPLIT
                ECAP_B = 512 * NSPLIT
                P1 = NSPLIT == 2 and sel == 0
                WHOLE_DQ = NSPLIT == 1 and (n < 1536 or n >= 2304)
                ROWMASK, STOUT = n <= 2048, n >= 1536
                NTL = 4 if WHOLE_DQ else 2
                cws = _ct(
                    ws["WS"].view(torch.bfloat16) if (use_ws and NSPLIT in (1, 2)) else ws["WS"]
                )
                _call(
                    ("main_ws" if use_ws else ("main_s" if split else "main"))
                    + str(NSPLIT)
                    + "s"
                    + str(sel)
                    + "w"
                    + str(int(WHOLE_DQ))
                    + "m"
                    + str(int(ROWMASK))
                    + "o"
                    + str(int(STOUT)),
                    launch_main,
                    (
                        cq,
                        ck,
                        cv,
                        cdo,
                        cD,
                        cL2,
                        crp,
                        ccols,
                        ccnt,
                        clb,
                        cPP,
                        ctt,
                        cbb,
                        cLV,
                        cdq,
                        cdk,
                        cdv,
                        cdlb,
                        cdet,
                        cdeb,
                        cws,
                        _ct(ws["WS"]),
                        coff,
                        cpair,
                        _ct(ws["PW"]),
                        _ct(ws["SCR"]),
                        _ct(ws["SD"]),
                        Int32(n),
                        Int32(hd),
                        Int32(capt),
                        Int32(cape),
                        ws["NSL"],
                        sc,
                        use_ws,
                        split,
                        sel,
                        stream,
                    ),
                    skip=(31, 33, 34, 35),
                )
