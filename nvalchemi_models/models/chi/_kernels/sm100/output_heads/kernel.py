# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

BK = 16
RB = 64
NG = 4
NWARP_ROWS = 8
ZMAX = 110
F_TINY = 1e-8
RT = 128
NCH = 8


LN2_HI = 0.693145751953125
LN2_LO = 1.4286068203094172e-06


@cute.jit
def _rcp(d: Float32) -> Float32:
    """1 / d to fp32 accuracy: MUFU reciprocal + one Newton step (residual 1 - d r0 by FMA)."""
    r0 = cute.arch.rcp_approx(d)
    e = Float32(1.0) - d * r0
    return r0 + r0 * e


@cute.jit
def _rsqrt(v: Float32) -> Float32:
    """1 / sqrt(v) to fp32 accuracy: MUFU estimate + one Newton step."""
    r0 = cute.math.rsqrt(v)
    e = Float32(1.0) - (v * r0) * r0
    return r0 + (Float32(0.5) * r0) * e


@cute.jit
def _sigmoid(a: Float32) -> Float32:
    """sigmoid(a) to fp32 accuracy over the whole fp32 range: exp of -|a| only (never overflows)."""
    aa = a
    if aa > Float32(0.0):
        aa = Float32(0.0) - aa
    ex = cute.math.exp(aa)
    rr = _rcp(Float32(1.0) + ex)
    sg = rr
    if a < Float32(0.0):
        sg = ex * rr
    return sg


@cute.jit
def _split3(x: Float32):
    """x = hi + mid + lo exactly, each piece a bf16 value (returned as its fp32 bit pattern, low 16 bits zero): hi and mid round to nearest (bits + 0x8000, masked), lo is the exact remainder (<= 8 significant bits)."""
    hb = (x.bitcast(Int32) + Int32(32768)) & Int32(-65536)
    r = x - hb.bitcast(Float32)
    mb = (r.bitcast(Int32) + Int32(32768)) & Int32(-65536)
    lo = r - mb.bitcast(Float32)
    return hb, mb, lo.bitcast(Int32)


@cute.jit
def _cvt2(x2: cute.Tensor, b2: cute.Tensor, w2: cute.Tensor) -> Int32:
    """Two fp32 values x2 -> their RN bf16 pieces as one packed bf16x2 word (x2[0] in the low half); x2 is replaced by the exact fp32 residuals x - piece (so three calls give hi, mid, lo with x = hi + mid + lo exactly)."""
    v = cute.arch.cvt_f32x2_bf16x2(x2.load())
    b2.store(cute.TensorSSA.from_vector(v, dtype=BFloat16))
    w = w2[0]
    x2[0] = x2[0] - (w << 16).bitcast(Float32)
    x2[1] = x2[1] - (w & Int32(-65536)).bitcast(Float32)
    return w


@cute.jit
def _cvt2_last(x2: cute.Tensor, b2: cute.Tensor, w2: cute.Tensor) -> Int32:
    """The last (exact) piece of ``_cvt2``'s sequence: the RN bf16 pair of the residuals x2, no residual update."""
    v = cute.arch.cvt_f32x2_bf16x2(x2.load())
    b2.store(cute.TensorSSA.from_vector(v, dtype=BFloat16))
    return w2[0]


@cute.jit
def _spin_wait(bar, phase: Int32):
    """mbarrier phase wait by polling ``mbarrier.test_wait`` (no suspend / wake-up latency on the per-k-block producer -> split -> MMA handoffs; the GEMM CTAs run one per SM, so there is nothing to yield the SM to)."""
    while not cute.arch.mbarrier_test_wait(bar, phase):
        pass


@cute.jit
def _pack2(b0: Int32, b1: Int32) -> Int32:
    """Two bf16 bit patterns (high halves of fp32 words) -> one packed bf16x2 word, b0 in the low half."""
    return ((b0 >> 16) & Int32(65535)) | (b1 & Int32(-65536))


@cute.jit
def _sid(mSid: cute.Tensor, r: Int32, S: Int32) -> Int32:
    """The raw int64 sample id of row r as an Int32 in [0, S), or -1 for padding (any id outside [0, S))."""
    v = mSid[r]
    o = Int32(-1)
    if v >= Int64(0):
        if v < Int64(S):
            o = Int32(v)
    return o


@cute.jit
def _top2_keys(a1: Int32, a2: Int32, b1: Int32, b2: Int32):
    """Top 2 of two (distinct-key) top-2 pairs (a1 > a2, b1 > b2): the larger heads, then the best runner-up."""
    h = a1
    r1 = a2
    r2 = b1
    if b1 > a1:
        h = b1
        r1 = a1
        r2 = b2
    if r2 > r1:
        r1 = r2
    return h, r1


SC_T = 1024
NCAT = 9
RW_T = 128


@cute.kernel
def _k_rows(mSid: cute.Tensor, mDsid: cute.Tensor, mD2s: cute.Tensor, mRi: cute.Tensor, mBlk: cute.Tensor,
            mCnt: cute.Tensor, M: Int32, S: Int32, K: cutlass.Constexpr):  # fmt: skip
    """One CTA per 128-row block, one thread per row: the raw sample id (padding = outside [0, S)) -> its dataset and owning slot (mRi = (dataset or -1, slot or -1)); per block: its valid-id range (mBlk, (S, -1) when atom-less) and its atom rows counted per compaction category -> mCnt."""
    cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    b, _, _ = cute.arch.block_idx()
    smem = utils.SmemAllocator()
    NC = K + 1
    sc = smem.allocate_tensor(Int32, cute.make_layout((RW_T // 32) * NC), byte_alignment=16)
    sr = smem.allocate_tensor(Int32, cute.make_layout(2 * (RW_T // 32)), byte_alignment=16)
    row = b * RW_T + tid
    sidv = Int32(-1)
    ds = Int32(-1)
    sl = Int32(-1)
    if row < M:
        sidv = _sid(mSid, row, S)
    lo = S
    hi = Int32(-1)
    if sidv >= 0:
        if sidv < S:
            ds = Int32(mDsid[sidv])
            lo = sidv
            hi = sidv
    if ds >= 0:
        sl = Int32(mD2s[ds])
    if row < M:
        mRi[row * 2] = ds
        mRi[row * 2 + 1] = sl
    cat = Int32(-1)
    if ds >= 0:
        cat = sl
        if cat < 0:
            cat = K
    lane = tid % 32
    wq = tid // 32
    for c in cutlass.range_constexpr(NC):
        x = Int32(0)
        if cat == c:
            x = Int32(1)
        for lb in cutlass.range_constexpr(5):
            x = x + cute.arch.shuffle_sync_bfly(x, offset=16 >> lb)
        if lane == 0:
            sc[wq * NC + c] = x
    for lb in cutlass.range_constexpr(5):
        lo2 = cute.arch.shuffle_sync_bfly(lo, offset=16 >> lb)
        hi2 = cute.arch.shuffle_sync_bfly(hi, offset=16 >> lb)
        if lo2 < lo:
            lo = lo2
        if hi2 > hi:
            hi = hi2
    if lane == 0:
        sr[wq * 2] = lo
        sr[wq * 2 + 1] = hi
    cute.arch.sync_threads()
    if tid < NC:
        t = Int32(0)
        for w in cutlass.range_constexpr(RW_T // 32):
            t = t + sc[w * NC + tid]
        mCnt[b * NC + tid] = t
    if tid == 0:
        for w in cutlass.range_constexpr(1, RW_T // 32):
            if sr[w * 2] < lo:
                lo = sr[w * 2]
            if sr[w * 2 + 1] > hi:
                hi = sr[w * 2 + 1]
        mBlk[b * 2] = lo
        mBlk[b * 2 + 1] = hi


@cute.kernel
def _k_scan(
    mCnt: cute.Tensor, mBoff: cute.Tensor, mNv: cute.Tensor, M: Int32, K: cutlass.Constexpr
):
    """One CTA, thread b = 128-row block b: a fixed-order scan over (category, block) of the per-block category counts gives each block's first compacted row per category (mBoff[b (K + 1) + c]): the compacted rows are sorted by owning slot (unowned atoms last, padding absent), so a dgrad pair rarely spans two slots."""
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    smem = utils.SmemAllocator()
    NC = K + 1
    swt = smem.allocate_tensor(Int32, cute.make_layout(NC * (SC_T // 32)), byte_alignment=16)
    NB = (M + 127) // 128
    cnt = cute.make_rmem_tensor(cute.make_layout(NC), Int32)
    for c in cutlass.range_constexpr(NC):
        cnt[c] = Int32(0)
        if tid < NB:
            cnt[c] = mCnt[tid * NC + c]
    lane = tid % 32
    wq = tid // 32
    incs = cute.make_rmem_tensor(cute.make_layout(NC), Int32)
    for c in cutlass.range_constexpr(NC):
        inc = cnt[c]
        for lb in cutlass.range_constexpr(5):
            o = cute.arch.shuffle_sync_up(inc, offset=1 << lb)
            if lane >= (1 << lb):
                inc = inc + o
        incs[c] = inc
        if lane == 31:
            swt[c * (SC_T // 32) + wq] = inc
    cute.arch.sync_threads()
    base = Int32(0)
    nvo = Int32(0)
    nv = Int32(0)
    for c in cutlass.range_constexpr(NC):
        wb = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(SC_T // 32):
            t = swt[c * (SC_T // 32) + w]
            tot = tot + t
            if w < wq:
                wb = wb + t
        if tid < NB:
            mBoff[tid * NC + c] = base + wb + incs[c] - cnt[c]
        if tid == 0:
            mNv[2 + c] = base
        nv = nv + tot
        if const_expr(c < K):
            nvo = nvo + tot
        base = base + tot
    if tid == 0:
        mNv[0] = nv
        mNv[1] = nvo


NM_TT = 256
NM_TB = 1024


def _inr(c, d4, exact):
    """Trace-time helper: chunk c of a row is in range (always, when the threads exactly tile the row)."""
    return True if exact else c < d4


@cute.kernel
def _k_norm(
    mX: cute.Tensor,
    mG: cute.Tensor,
    mSid: cute.Tensor,
    mDsid: cute.Tensor,
    mD2s: cute.Tensor,
    mNp: cute.Tensor,
    mMc: cute.Tensor,
    mMv: cute.Tensor,
    mRi: cute.Tensor,
    mZo: cute.Tensor,
    mBlk: cute.Tensor,
    mBoff: cute.Tensor,
    mPerm: cute.Tensor,
    mInv: cute.Tensor,
    mNv: cute.Tensor,
    M: Int32,
    D: Int32,
    S: Int32,
    K: Int32,
    eps: Float32,
    TPR: cutlass.Constexpr,
    NCH1: cutlass.Constexpr,
    MX: cutlass.Constexpr,
    ZO: cutlass.Constexpr,
    CMP: cutlass.Constexpr,
    EXACT: cutlass.Constexpr = False,
    CMPL: cutlass.Constexpr = False,
    CNU: cutlass.Constexpr = 8,
    NBL: cutlass.Constexpr = 16,
    KC: cutlass.Constexpr = 8,
    DSN: Int32 = 1,
    TB: cutlass.Constexpr = False,
):
    """TPR threads per row (NM_TT / TPR rows per CTA), the row held in registers."""
    cute.arch.griddepcontrol_launch_dependents()
    NWR = TPR // 32
    NWT = NM_TT // 32
    tid, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    rr = tid // TPR
    lt = tid % TPR
    row = bx * (NM_TT // TPR) + rr
    D4 = D // 4
    smem = utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout(NWT), byte_alignment=16)
    _tv = smem.allocate_tensor(Float32, cute.make_layout(2 * NWT), byte_alignment=16)
    ti = smem.allocate_tensor(Int32, cute.make_layout(2 * NWT), byte_alignment=16)
    sT = smem.allocate_tensor(Int32, cute.make_layout(2 * NM_TB if TB else 1), byte_alignment=16)
    if const_expr(TB):
        for u in cutlass.range_constexpr(NM_TB // NM_TT):
            q = tid + NM_TT * u
            if q < S:
                sT[q] = Int32(mDsid[q])
            if q < DSN:
                sT[NM_TB + q] = Int32(mD2s[q])
        cute.arch.sync_threads()
    xr = cute.make_rmem_tensor(cute.make_layout(4 * NCH1), Float32)
    g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    ta = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    vrow = Int32(0)
    if row < M:
        vrow = Int32(1)
    ss = Float32(0.0)
    for j in cutlass.range_constexpr(NCH1):
        c = lt + j * TPR
        for i in cutlass.range_constexpr(4):
            xr[j * 4 + i] = Float32(0.0)
        if vrow != 0:
            if _inr(c, D4, EXACT):
                cute.autovec_copy(
                    cute.local_tile(mX, (4,), (row * D4 + c,)), cute.local_tile(xr, (4,), (j,))
                )
    sidv = Int32(-1)
    mrow = Int32(0)
    if row < M:
        sidv = _sid(mSid, row, S)
    if const_expr(CMPL):
        NCC = KC + 1
        sCat = smem.allocate_tensor(Int32, cute.make_layout(CNU * NM_TT), byte_alignment=16)
        sDs = smem.allocate_tensor(Int32, cute.make_layout(CNU * NM_TT), byte_alignment=16)
        sCw = smem.allocate_tensor(Int32, cute.make_layout(CNU * NWT * NCC), byte_alignment=16)
        sBo = smem.allocate_tensor(Int32, cute.make_layout((NBL + 1) * NCC + 16), byte_alignment=16)
        cq = cute.make_rmem_tensor(cute.make_layout(CNU), Int32)
        for u in cutlass.range_constexpr(CNU):
            cq[u] = Int32(-1)
            if tid + NM_TT * u < M:
                cq[u] = _sid(mSid, tid + NM_TT * u, S)
    if sidv >= 0:
        mrow = Int32(1)
    if const_expr(CMP and not CMPL):
        vrow = vrow
    elif vrow != 0:
        if row % 128 == 0:
            if lt < 32:
                lo = S
                hi = Int32(-1)
                for u in cutlass.range_constexpr(4):
                    rq = row + u * 32 + lt
                    if rq < M:
                        sv = _sid(mSid, rq, S)
                        if sv >= 0:
                            if sv < S:
                                if sv < lo:
                                    lo = sv
                                if sv > hi:
                                    hi = sv
                for lb in cutlass.range_constexpr(5):
                    lo2 = cute.arch.shuffle_sync_bfly(lo, offset=16 >> lb)
                    hi2 = cute.arch.shuffle_sync_bfly(hi, offset=16 >> lb)
                    if lo2 < lo:
                        lo = lo2
                    if hi2 > hi:
                        hi = hi2
                if lt == 0:
                    mBlk[(row // 128) * 2] = lo
                    mBlk[(row // 128) * 2 + 1] = hi
        if const_expr(not CMPL):
            if lt == 0:
                dsv = Int32(-1)
                slv = Int32(-1)
                if mrow != 0:
                    if const_expr(TB):
                        dsv = sT[sidv]
                        if dsv >= 0:
                            if dsv < DSN:
                                slv = sT[NM_TB + dsv]
                    else:
                        dsv = Int32(mDsid[sidv])
                        slv = Int32(mD2s[dsv])
                mRi[row * 2] = dsv
                mRi[row * 2 + 1] = slv
    if const_expr(CMPL):
        for u in cutlass.range_constexpr(CNU):
            if cq[u] >= 0:
                if const_expr(TB):
                    cq[u] = sT[cq[u]]
                else:
                    cq[u] = Int32(mDsid[cq[u]])
            sDs[tid + NM_TT * u] = cq[u]
        for u in cutlass.range_constexpr(CNU):
            if cq[u] >= 0:
                slq = Int32(-1)
                if const_expr(TB):
                    if cq[u] < DSN:
                        slq = sT[NM_TB + cq[u]]
                else:
                    slq = Int32(mD2s[cq[u]])
                if slq < 0:
                    slq = K
                cq[u] = slq
            sCat[tid + NM_TT * u] = cq[u]
        lnq = tid % 32
        for u in cutlass.range_constexpr(CNU):
            for cc in cutlass.range_constexpr(NCC):
                bal = cute.arch.vote_ballot_sync(cq[u] == cc)
                if lnq == 0:
                    sCw[(u * NWT + tid // 32) * NCC + cc] = cute.arch.popc(bal)
        cute.arch.sync_threads()
        if vrow != 0:
            if lt == 0:
                dsv = Int32(-1)
                slv = Int32(-1)
                if mrow != 0:
                    dsv = sDs[row]
                    slv = sCat[row]
                    if slv == K:
                        slv = Int32(-1)
                mRi[row * 2] = dsv
                mRi[row * 2 + 1] = slv
        if tid < NCC:
            run = Int32(0)
            for bq in cutlass.range(NBL):
                sBo[bq * NCC + tid] = run
                for w4 in cutlass.range_constexpr(4):
                    run = run + sCw[(bq * 4 + w4) * NCC + tid]
            sBo[NBL * NCC + tid] = run
        cute.arch.sync_threads()
        if tid == 0:
            base = Int32(0)
            nvo_ = Int32(0)
            for cc in cutlass.range_constexpr(NCC):
                tq = sBo[NBL * NCC + cc]
                sBo[NBL * NCC + cc] = base
                if bx == 0:
                    mNv[2 + cc] = base
                if const_expr(cc < KC):
                    nvo_ = nvo_ + tq
                base = base + tq
            sCw[0] = base
            if bx == 0:
                mNv[0] = base
                mNv[1] = nvo_
        cute.arch.sync_threads()
    a1 = Int32(-1)
    a2 = Int32(-1)
    kbase = Int32(4095) - lt * 4
    for j in cutlass.range_constexpr(NCH1):
        c = lt + j * TPR
        if _inr(c, D4, EXACT):
            if const_expr(MX):
                cute.autovec_copy(cute.local_tile(mG, (4,), (c,)), g4)
                if mrow == 0:
                    for i in cutlass.range_constexpr(4):
                        g4[i] = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                ss = ss + xr[j * 4 + i] * xr[j * 4 + i]
                if const_expr(MX):
                    vn = xr[j * 4 + i] * g4[i]
                    mag = vn.bitcast(Int32) & Int32(0x7FFFFFFF)
                    key = (mag & Int32(0x7FFFF000)) | (kbase - (j * TPR * 4 + i))
                    t2 = key
                    if key > a1:
                        t2 = a1
                        a1 = key
                    if t2 > a2:
                        a2 = t2
    ss = cute.arch.warp_reduction_sum(ss)
    if const_expr(MX):
        for lb in cutlass.range_constexpr(5):
            b1 = cute.arch.shuffle_sync_bfly(a1, offset=16 >> lb)
            b2 = cute.arch.shuffle_sync_bfly(a2, offset=16 >> lb)
            a1, a2 = _top2_keys(a1, a2, b1, b2)
    tss = ss
    if const_expr(NWR > 1):
        wq = tid // 32
        if tid % 32 == 0:
            red[wq] = ss
            if const_expr(MX):
                ti[2 * wq] = a1
                ti[2 * wq + 1] = a2
        cute.arch.sync_threads()
        w0 = rr * NWR
        tss = red[w0]
        for w in cutlass.range_constexpr(1, NWR):
            tss = tss + red[w0 + w]
        if const_expr(MX):
            a1 = ti[2 * w0]
            a2 = ti[2 * w0 + 1]
            for w in cutlass.range_constexpr(1, NWR):
                a1, a2 = _top2_keys(a1, a2, ti[2 * (w0 + w)], ti[2 * (w0 + w) + 1])
    k1 = Int32(D)
    k2 = Int32(D)
    if const_expr(MX):
        if a1 >= 0:
            k1 = Int32(4095) - (a1 & Int32(4095))
        if a2 >= 0:
            k2 = Int32(4095) - (a2 & Int32(4095))
    prow = row
    if const_expr(CMP):
        cute.arch.griddepcontrol_wait()
        nv0 = Int32(0)
        if const_expr(CMPL):
            nv0 = sCw[0]
        else:
            nv0 = mNv[0]
        zr = nv0 + row
        zlim = ((nv0 + Int32(255)) // Int32(256)) * Int32(256)
        if nv0 == 0:
            zlim = Int32(256)
        if zr < M:
            if zr < zlim:
                z2 = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                z2[0] = Int32(0)
                z2[1] = Int32(0)
                for j in cutlass.range_constexpr(NCH1):
                    c = lt + j * TPR
                    if c < D4:
                        cute.autovec_copy(z2, cute.local_tile(mNp, (2,), (zr * D4 + c,)))
                        cute.autovec_copy(z2, cute.local_tile(mNp, (2,), ((M + zr) * D4 + c,)))
                        cute.autovec_copy(z2, cute.local_tile(mNp, (2,), ((2 * M + zr) * D4 + c,)))
        bs = (row // 128) * 128
        mycat = Int32(-1)
        if mrow != 0:
            if const_expr(CMPL):
                mycat = sCat[row]
            else:
                mycat = mRi[row * 2 + 1]
                if mycat < 0:
                    mycat = K
        pre = Int32(0)
        r2 = cute.make_rmem_tensor(cute.make_layout(2), Int32)
        for u in cutlass.range_constexpr(4):
            q = bs + u * 32 + lt % 32
            if q < row:
                if const_expr(CMPL):
                    if sCat[q] == mycat:
                        pre = pre + Int32(1)
                else:
                    cute.autovec_copy(cute.local_tile(mRi, (2,), (q,)), r2)
                    if r2[0] >= 0:
                        cq2 = r2[1]
                        if cq2 < 0:
                            cq2 = K
                        if cq2 == mycat:
                            pre = pre + Int32(1)
        for lb in cutlass.range_constexpr(5):
            pre = pre + cute.arch.shuffle_sync_bfly(pre, offset=16 >> lb)
        if mrow != 0:
            if const_expr(CMPL):
                prow = sBo[NBL * NCC + mycat] + sBo[(row // 128) * NCC + mycat] + pre
            else:
                prow = mBoff[(row // 128) * (K + 1) + mycat] + pre
            if lt == 0:
                mPerm[prow] = row
                mInv[row] = prow
    if vrow != 0:
        r = _rsqrt(tss / Float32(D) + eps)
        nr = xr
        for j in cutlass.range_constexpr(NCH1):
            c = lt + j * TPR
            if _inr(c, D4, EXACT):
                cute.autovec_copy(cute.local_tile(mG, (4,), (c,)), g4)
            for i in cutlass.range_constexpr(4):
                if _inr(c, D4, EXACT):
                    nr[j * 4 + i] = xr[j * 4 + i] * r * g4[i]
                    if mrow == 0:
                        nr[j * 4 + i] = Float32(0.0)
                else:
                    nr[j * 4 + i] = Float32(0.0)
        if const_expr(MX):
            if k1 >= D:
                k1 = Int32(0)
            if k2 >= D or k2 == k1:
                k2 = Int32(1)
                if k1 == 1:
                    k2 = Int32(0)
            if lt == 0:
                mMc[row * 2] = k1
                mMc[row * 2 + 1] = k2
        for j in cutlass.range_constexpr(NCH1):
            c = lt + j * TPR
            if _inr(c, D4, EXACT):
                for i in cutlass.range_constexpr(4):
                    ta[i] = nr[j * 4 + i]
                ph = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                pm = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                pl = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                for h in cutlass.range_constexpr(2):
                    h0, m0, l0 = _split3(ta[2 * h])
                    h1, m1, l1 = _split3(ta[2 * h + 1])
                    ph[h] = _pack2(h0, h1)
                    pm[h] = _pack2(m0, m1)
                    pl[h] = _pack2(l0, l1)
                wr = Int32(1)
                if const_expr(CMP):
                    wr = mrow
                if wr != 0:
                    cute.autovec_copy(ph, cute.local_tile(mNp, (2,), (prow * D4 + c,)))
                    cute.autovec_copy(pm, cute.local_tile(mNp, (2,), ((M + prow) * D4 + c,)))
                    cute.autovec_copy(pl, cute.local_tile(mNp, (2,), ((2 * M + prow) * D4 + c,)))
                if const_expr(ZO):
                    for i in cutlass.range_constexpr(4):
                        ta[i] = Float32(0.0)
                    cute.autovec_copy(ta, cute.local_tile(mZo, (4,), (row * D4 + c,)))
        if const_expr(MX):
            mNh = cute.make_tensor(
                cute.recast_ptr(mNp.iterator, dtype=BFloat16), cute.make_layout(3 * M * D)
            )
            for qx in cutlass.range_constexpr(2):
                if const_expr(qx == 0 or MX > 1):
                    kq = k1
                    if const_expr(qx == 1):
                        kq = k2
                    if lt == (kq // 4) % TPR:
                        vq = Float32(0.0)
                        for jq in cutlass.range_constexpr(NCH1):
                            for iq in cutlass.range_constexpr(4):
                                if (lt + jq * TPR) * 4 + iq == kq:
                                    vq = nr[jq * 4 + iq]
                        mMv[row * 2 + qx] = vq
                        wq_ = Int32(1)
                        if const_expr(CMP):
                            wq_ = mrow
                        if wq_ != 0:
                            for pq in cutlass.range_constexpr(3):
                                mNh[(pq * M + prow) * D + kq] = BFloat16(0.0)


TC_BK = 32
TC_SMEM = 232448 - 8192
TC_P = 8
HEAD_TCP = 4
HEAD_TCP_ONE = 1
TC_BASE = 192
TC_PF = 2
TC_IDLE = 64
TC_REG_LO = 104
TC_REG_HI = 256
PERSIST_HEAD = True
OS32_ON = True
TWO_ON = True
MX_ON = True
PRE_ON = True
PRE_M = 16384
PRE_MAXB = 96 << 20
HALF_ON = True
MERGE_ON = True


@cute.jit
def _prefetch_b(tma_b0, tma_b1, tBgB0, tBgB1, kb: Int32, KBI: Int32, FWD: cutlass.Constexpr, TWO: cutlass.Constexpr,
                v: Int32):  # fmt: skip
    """L2 prefetch (TMA) of k-block ``kb``'s weight tile(s): forward gate + up (a 2-CTA pair: CTA v its own one of them), dgrad the Wg or Wu rows."""
    if const_expr(FWD and TWO):
        if v == 0:
            cute.prefetch(tma_b0.atom, tBgB0[(None, kb)])
        else:
            cute.prefetch(tma_b1.atom, tBgB1[(None, kb)])
    elif const_expr(FWD):
        cute.prefetch(tma_b0.atom, tBgB0[(None, kb)])
        cute.prefetch(tma_b1.atom, tBgB1[(None, kb)])
    else:
        if kb < KBI:
            cute.prefetch(tma_b0.atom, tBgB0[(None, kb)])
        else:
            cute.prefetch(tma_b1.atom, tBgB1[(None, kb - KBI)])


def _tc_split(nw, two=False):
    return 128


def _promote(
    tiled_ld, thr_ld, tCtAcc, frag, R, full_bar, empty_bar, ph, b, NW, epi_tiler, CW=32, TWO=False
):
    """Add TMEM accumulation buffer ``b`` -- per output block a main (hi * hi) and a correction (the five other six_term products) stage of NW fp32 columns -- into the fp32 registers R (row = TMEM lane) and hand the buffer back to the MMA warp."""
    NP = NW // CW
    G = 2 if NP <= 2 else 1
    cute.arch.mbarrier_wait(full_bar, ph)
    tm = thr_ld.partition_S(cute.zipped_divide(tCtAcc[(None, None, None, b * 2)], epi_tiler))
    tc = thr_ld.partition_S(cute.zipped_divide(tCtAcc[(None, None, None, b * 2 + 1)], epi_tiler))
    for g0 in range(0, NP, G):
        for q in range(G):
            cute.copy(tiled_ld, tm[(None, None, g0 + q)], frag[2 * q])
            cute.copy(tiled_ld, tc[(None, None, g0 + q)], frag[2 * q + 1])
        cute.arch.fence_view_async_tmem_load()
        if g0 + G >= NP:
            if TWO:
                cute.arch.mbarrier_arrive(empty_bar, 0)
            else:
                cute.arch.mbarrier_arrive(empty_bar)
        for q in range(G):
            fm = frag[2 * q]
            fc = frag[2 * q + 1]
            for i in range(CW // 2):
                s0, s1 = cute.arch.add_packed_f32x2(
                    (fm[2 * i], fm[2 * i + 1]), (fc[2 * i], fc[2 * i + 1])
                )
                r = (g0 + q) * CW + 2 * i
                R[r], R[r + 1] = cute.arch.add_packed_f32x2((R[r], R[r + 1]), (s0, s1))


@cute.jit
def _mx_ld(mMc: cute.Tensor, mMv: cute.Tensor, row: Int32, M: Int32):
    """The row's two extracted channels and their values (zeros past M)."""
    k1 = Int32(0)
    k2 = Int32(0)
    v1 = Float32(0.0)
    v2 = Float32(0.0)
    if row < M:
        k1 = mMc[row * 2]
        k2 = mMc[row * 2 + 1]
        v1 = mMv[row * 2]
        v2 = mMv[row * 2 + 1]
    return k1, k2, v1, v2


@cute.jit
def _mx_rows(
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    cw: cute.Tensor,
    o1: Int32,
    o2: Int32,
    MX: cutlass.Constexpr,
    j4: cutlass.Constexpr,
):
    """The selected massive channels' gate / up weight rows over 4 head columns -> cw."""
    cute.autovec_copy(cute.local_tile(mWg, (4,), (o1 + j4,)), cute.local_tile(cw, (4,), (0,)))
    cute.autovec_copy(cute.local_tile(mWu, (4,), (o1 + j4,)), cute.local_tile(cw, (4,), (2,)))
    if const_expr(MX > 1):
        cute.autovec_copy(cute.local_tile(mWg, (4,), (o2 + j4,)), cute.local_tile(cw, (4,), (1,)))
        cute.autovec_copy(cute.local_tile(mWu, (4,), (o2 + j4,)), cute.local_tile(cw, (4,), (3,)))


@cute.jit
def _fwd_epi(
    R: cute.Tensor,
    sWd: cute.Tensor,
    mPart: cute.Tensor,
    mQP: cute.Tensor,
    row: Int32,
    qrow: Int32,
    M: Int32,
    I: Int32,  # noqa: E741
    bx: Int32,
    slot: Int32,
    srel: Int32,
    rsl: Int32,
    NT: Int32,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    mxk1: Int32,
    mxk2: Int32,
    mxv1: Float32,
    mxv2: Float32,
    D: Int32,
    s: Float32,
    HN: cutlass.Constexpr,
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    MX: cutlass.Constexpr,
    HE: cutlass.Constexpr = 0,
    UOFS: cutlass.Constexpr = 0,
    COF: cutlass.Constexpr = 0,
    NSPL: cutlass.Constexpr = 1,
    HSEL: cutlass.Constexpr = 0,
):
    """Head epilogue of one tile row (R = [a | u] over the tile's HN columns): SwiGLU (exp / reciprocal to fp32 accuracy), the down-projection partial over the tile's columns (fp32 FFMA) -> mPart, and in gradient mode, when this slot owns the row's sample (rsl == slot), the SiLU-gate backward factors Q = s wd u silu'(a), P = s wd silu(a) in fp32 -> mQP (row-major (M, 2 I): [Q | P])."""
    HW = HE if HE > 0 else HN
    UO = UOFS if UOFS > 0 else HN
    if row < M:
        part = cute.make_rmem_tensor(cute.make_layout(OUT), Float32)
        for o in cutlass.range_constexpr(OUT):
            part[o] = Float32(0.0)
        one = Float32(1.0)
        if const_expr(MX):
            k1 = mxk1
            k2 = mxk2
            v1 = mxv1
            v2 = mxv2
            o1 = ((slot * D + k1) * I + bx * HN + COF) // 4
            o2 = ((slot * D + k2) * I + bx * HN + COF) // 4
        cw0 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        cw1 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        cws = (cw0, cw1)
        q4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        p4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        own = rsl == slot
        if const_expr(MX):
            _mx_rows(mWg, mWu, cw0, o1, o2, MX, 0)
        for j4 in cutlass.range_constexpr(HW // 4):
            cw = cws[j4 % 2]
            if const_expr(MX):
                if const_expr(j4 + 1 < HW // 4):
                    _mx_rows(mWg, mWu, cws[(j4 + 1) % 2], o1, o2, MX, j4 + 1)
            for e in cutlass.range_constexpr(4):
                jj = j4 * 4 + e
                tj = COF + jj
                a = R[jj]
                u = R[UO + jj]
                if const_expr(MX):
                    a = a + v1 * cw[e]
                    u = u + v1 * cw[8 + e]
                    if const_expr(MX > 1):
                        a = a + v2 * cw[4 + e]
                        u = u + v2 * cw[12 + e]
                sg = _sigmoid(a)
                sa = a * sg
                mid = sa * u
                for o in cutlass.range_constexpr(OUT):
                    part[o] = part[o] + mid * sWd[tj * OUT + o]
                if const_expr(GRAD):
                    w0 = sWd[tj * OUT] * s
                    q4[e] = w0 * (u * (sg * (one + a * (one - sg))))
                    p4[e] = w0 * sa
            if const_expr(GRAD):
                if own:
                    cq = (qrow * 2 * I + bx * HN + COF + j4 * 4) // 4
                    cp = (qrow * 2 * I + I + bx * HN + COF + j4 * 4) // 4
                    cute.autovec_copy(q4, cute.local_tile(mQP, (4,), (cq,)))
                    cute.autovec_copy(p4, cute.local_tile(mQP, (4,), (cp,)))
        for o in cutlass.range_constexpr(OUT):
            mPart[((srel * NT * NSPL + bx * NSPL + HSEL) * OUT + o) * M + row] = part[o] * s


@cute.kernel
def _k_tc(
    tiled_mma: cute.TiledMma,
    tiled_mma2: cute.TiledMma,
    tma_a0: cpasync.TmaInfo,
    tma_a1: cpasync.TmaInfo,
    tma_a2: cpasync.TmaInfo,
    tma_h0: cpasync.TmaInfo,
    tma_h1: cpasync.TmaInfo,
    tma_h2: cpasync.TmaInfo,
    tma_b0: cpasync.TmaInfo,
    tma_b1: cpasync.TmaInfo,
    mWd: cute.Tensor,
    mPart: cute.Tensor,
    mQP: cute.Tensor,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    mMc: cute.Tensor,
    mMv: cute.Tensor,
    mRi: cute.Tensor,
    mNv: cute.Tensor,
    mPerm: cute.Tensor,
    M: Int32,
    D: Int32,
    I: Int32,  # noqa: E741
    slot0: Int32,
    s: Float32,
    GP: Int32,
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TCBK: cutlass.Constexpr,
    TCP: cutlass.Constexpr,
    HN: cutlass.Constexpr,
    NSA: cutlass.Constexpr,
    NSB: cutlass.Constexpr,
    MX: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    CMP: cutlass.Constexpr = False,
    HALF: cutlass.Constexpr = False,
):
    NW = 2 * HN
    NWS = NW // 2 if TWO else NW
    TC_SPLIT = _tc_split(NW, TWO)
    EW = (TC_BASE + TC_SPLIT) // 32
    TC_THREADS = TC_BASE + TC_SPLIT
    NKK = TCBK // 16
    tidx, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    byh, bxh, bzh = cute.arch.block_idx()
    gdx, gdy, gdz = cute.arch.grid_dim()
    v = Int32(0)
    npair = gdx
    pr = byh
    if const_expr(TWO):
        v = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        npair = gdx // 2
        pr = byh // 2
    NN = gdy * gdz
    L = pr + npair * (bxh + gdy * bzh)
    grp = L // (GP * NN)
    wl = L - grp * GP * NN
    gsz = npair - grp * GP
    if gsz > GP:
        gsz = GP
    pr2 = grp * GP + wl % gsz
    nn = wl // gsz
    bx = nn % gdy
    bz = nn // gdy
    by = pr2
    if const_expr(TWO):
        by = 2 * pr2 + v
    m0 = by * 128
    mma_tiler = (256 if TWO else 128, NW, TCBK)
    NTI = I // HN
    slot = slot0 + bz
    nkb = D // TCBK
    kofs = slot * (D // TCBK)
    ntile = bx

    smem = utils.SmemAllocator()
    bars = smem.allocate_array(Int64, 3 * NSA + 2 * NSB + 6, byte_alignment=8)
    fullA = bars
    emptyA = bars + NSA
    splitB = bars + 2 * NSA
    fullB = bars + 3 * NSA
    freeB = bars + 3 * NSA + NSB
    tmemF = bars + 3 * NSA + 2 * NSB
    tmemE = tmemF + 2
    epiB = tmemF + 5
    a_lay = tma_a0.smem_layout
    ASZ = cute.cosize(a_lay.outer)
    pA = smem.allocate_array(BFloat16, num_elems=3 * ASZ, byte_alignment=1024)
    sA0 = cute.make_tensor(cute.recast_ptr(pA, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer)
    sA1 = cute.make_tensor(
        cute.recast_ptr(pA + ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    sA2 = cute.make_tensor(
        cute.recast_ptr(pA + 2 * ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    fA0 = cute.make_tensor(cute.recast_ptr(pA, dtype=Float32), cute.make_layout(3 * ASZ // 2))
    bmaj = OperandMajorMode.MN
    b_lay = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, NSA)
    w_lay = sm100_utils.make_smem_layout(bmaj, (NWS, TCBK), BFloat16, NSA)
    BSZ = cute.cosize(b_lay.outer)
    pB = smem.allocate_array(BFloat16, num_elems=3 * BSZ, byte_alignment=1024)
    MERGE = (not TWO) and MERGE_ON
    if const_expr(MERGE):
        NAT = NW // 64
        KAT = TCBK // 8
        PST = NW * 8
        KST = 3 * PST
        SST_B = KST * KAT
        assert 3 * BSZ == NSA * SST_B  # noqa: S101
        l_one = cute.make_layout((((64, NAT), (8, 2)), 1, KAT // 2, NSA),
                                 stride=(((1, 512), (64, KST)), 0, 2 * KST, SST_B))  # fmt: skip
        l_two = cute.make_layout((((64, 2 * NAT), (8, 2)), 1, KAT // 2, NSA),
                                 stride=(((1, 512), (64, KST)), 0, 2 * KST, SST_B))  # fmt: skip
        l_w = cute.make_layout(((64, NAT), (8, KAT), NSA), stride=((1, 512), (64, KST), SST_B))
        sB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), l_one)
        sB1 = cute.make_tensor(
            cute.recast_ptr(pB + PST, swizzle_=b_lay.inner, dtype=BFloat16), l_one
        )
        sB2 = cute.make_tensor(
            cute.recast_ptr(pB + 2 * PST, swizzle_=b_lay.inner, dtype=BFloat16), l_one
        )
        sB01 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), l_two)
        wB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), l_w)
        wB1 = cute.make_tensor(cute.recast_ptr(pB + PST, swizzle_=b_lay.inner, dtype=BFloat16), l_w)
        wB2 = cute.make_tensor(
            cute.recast_ptr(pB + 2 * PST, swizzle_=b_lay.inner, dtype=BFloat16), l_w
        )
    else:
        sB0 = cute.make_tensor(
            cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
        )
        sB1 = cute.make_tensor(
            cute.recast_ptr(pB + BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
        )
        sB2 = cute.make_tensor(
            cute.recast_ptr(pB + 2 * BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
        )
        sB01 = sB0
        wB0 = cute.make_tensor(
            cute.recast_ptr(pB, swizzle_=w_lay.inner, dtype=BFloat16), w_lay.outer
        )
        wB1 = cute.make_tensor(
            cute.recast_ptr(pB + BSZ, swizzle_=w_lay.inner, dtype=BFloat16), w_lay.outer
        )
        wB2 = cute.make_tensor(
            cute.recast_ptr(pB + 2 * BSZ, swizzle_=w_lay.inner, dtype=BFloat16), w_lay.outer
        )
    SST = NWS * TCBK
    pF = smem.allocate_array(Float32, num_elems=NSB * SST, byte_alignment=1024)
    if const_expr(TWO):
        sFt = cute.make_tensor(pF, cute.make_layout((HN, TCBK, NSB), stride=(1, HN, SST)))
        sFs = sFt
    else:
        sFt = cute.make_tensor(pF, cute.make_layout((HN, TCBK, 2 * NSB), stride=(1, HN, HN * TCBK)))
        sFs = cute.make_tensor(
            pF, cute.make_layout(((HN, 2), TCBK, NSB), stride=((1, HN * TCBK), HN, SST))
        )
    sWd = smem.allocate_tensor(Float32, cute.make_layout(HN * OUT), byte_alignment=16)

    if warp == 4:
        cpasync.prefetch_descriptor(tma_a0.atom)
        cpasync.prefetch_descriptor(tma_a1.atom)
        cpasync.prefetch_descriptor(tma_a2.atom)
        cpasync.prefetch_descriptor(tma_b0.atom)
        cpasync.prefetch_descriptor(tma_b1.atom)
    if warp == 0:
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(NSA):
                cute.arch.mbarrier_init(fullA + st, 1)
                cute.arch.mbarrier_init(emptyA + st, 1)
                cute.arch.mbarrier_init(splitB + st, TC_SPLIT * (2 if TWO else 1))
            for st in cutlass.range_constexpr(NSB):
                cute.arch.mbarrier_init(fullB + st, 1)
                cute.arch.mbarrier_init(freeB + st, TC_SPLIT)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(tmemF + b, 1)
                cute.arch.mbarrier_init(tmemE + b, 128 * (2 if TWO else 1))
            if const_expr(GRAD):
                cute.arch.mbarrier_init(epiB, 128)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()
    if const_expr(TWO):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=TC_THREADS)
    tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_bar, is_two_cta=TWO)
    tmem.allocate(4 * NW)
    acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4))

    mma_coord = (by // 2 if TWO else by, ntile, None)
    thr_mma = tiled_mma.get_slice(v)
    gA0 = cute.local_tile(tma_a0.tma_tensor, mma_tiler, mma_coord, proj=(1, None, 1))
    gA1 = cute.local_tile(tma_a1.tma_tensor, mma_tiler, mma_coord, proj=(1, None, 1))
    gA2 = cute.local_tile(tma_a2.tma_tensor, mma_tiler, mma_coord, proj=(1, None, 1))
    tCgA0 = thr_mma.partition_A(gA0)
    tCgA1 = thr_mma.partition_A(gA1)
    tCgA2 = thr_mma.partition_A(gA2)
    tAsA0, tAgA0 = cpasync.tma_partition(
        tma_a0.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sA0, 0, 3),
        cute.group_modes(tCgA0, 0, 3),
    )
    tAsA1, tAgA1 = cpasync.tma_partition(
        tma_a1.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sA1, 0, 3),
        cute.group_modes(tCgA1, 0, 3),
    )
    tAsA2, tAgA2 = cpasync.tma_partition(
        tma_a2.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sA2, 0, 3),
        cute.group_modes(tCgA2, 0, 3),
    )
    if const_expr(HALF):
        hw_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (128, TCBK), BFloat16, NSA)
        hA0 = cute.make_tensor(
            cute.recast_ptr(pA, swizzle_=hw_lay.inner, dtype=BFloat16), hw_lay.outer
        )
        hA1 = cute.make_tensor(
            cute.recast_ptr(pA + ASZ, swizzle_=hw_lay.inner, dtype=BFloat16), hw_lay.outer
        )
        hA2 = cute.make_tensor(
            cute.recast_ptr(pA + 2 * ASZ, swizzle_=hw_lay.inner, dtype=BFloat16), hw_lay.outer
        )
        hS0 = cute.local_tile(hA0, (64, TCBK, NSA), (0, 0, 0))
        hS1 = cute.local_tile(hA1, (64, TCBK, NSA), (0, 0, 0))
        hS2 = cute.local_tile(hA2, (64, TCBK, NSA), (0, 0, 0))
        hG0 = cute.local_tile(tma_h0.tma_tensor, (64, TCBK), (m0 // 64, None))
        hG1 = cute.local_tile(tma_h1.tma_tensor, (64, TCBK), (m0 // 64, None))
        hG2 = cute.local_tile(tma_h2.tma_tensor, (64, TCBK), (m0 // 64, None))
        tHs0, tHg0 = cpasync.tma_partition(
            tma_h0.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(hS0, 0, 2),
            cute.group_modes(hG0, 0, 2),
        )
        tHs1, tHg1 = cpasync.tma_partition(
            tma_h1.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(hS1, 0, 2),
            cute.group_modes(hG1, 0, 2),
        )
        tHs2, tHg2 = cpasync.tma_partition(
            tma_h2.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(hS2, 0, 2),
            cute.group_modes(hG2, 0, 2),
        )
    btile = (HN, TCBK)
    bcrd = (ntile, None)
    gB0 = cute.local_tile(tma_b0.tma_tensor, btile, bcrd)
    gB1 = cute.local_tile(tma_b1.tma_tensor, btile, bcrd)
    tBsB0, tBgB0 = cpasync.tma_partition(
        tma_b0.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sFt, 0, 2),
        cute.group_modes(gB0, 0, 2),
    )
    tBsB1, tBgB1 = cpasync.tma_partition(
        tma_b1.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sFt, 0, 2),
        cute.group_modes(gB1, 0, 2),
    )

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
    if const_expr(MERGE):
        acc_shape2 = tiled_mma2.partition_shape_C((mma_tiler[0], 2 * NW))
        tCtAcc2 = cute.make_tensor(
            tmem_ptr, tiled_mma2.make_fragment_C(cute.append(acc_shape2, 2)).layout
        )
    tmem.relinquish_alloc_permit()
    if warp != 4:
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

    TXA = 3 * 128 * TCBK * 2 * (2 if TWO else 1)
    TXB = NWS * TCBK * 4

    if warp == 4:
        npre = nkb
        if npre > NSB:
            npre = NSB
        for j in cutlass.range(npre):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(fullB + j, TXB)
            kb = j
            if const_expr(TWO):
                if v == 0:
                    cute.copy(
                        tma_b0.atom,
                        tBgB0[(None, kofs + kb)],
                        tBsB0[(None, j)],
                        tma_bar_ptr=fullB + j,
                    )
                else:
                    cute.copy(
                        tma_b1.atom,
                        tBgB1[(None, kofs + kb)],
                        tBsB1[(None, j)],
                        tma_bar_ptr=fullB + j,
                    )
            else:
                cute.copy(
                    tma_b0.atom,
                    tBgB0[(None, kofs + kb)],
                    tBsB0[(None, 2 * j)],
                    tma_bar_ptr=fullB + j,
                )
                cute.copy(
                    tma_b1.atom,
                    tBgB1[(None, kofs + kb)],
                    tBsB1[(None, 2 * j + 1)],
                    tma_bar_ptr=fullB + j,
                )
        for j in cutlass.range(npre, npre + TC_PF):
            if j < nkb:
                _prefetch_b(tma_b0, tma_b1, tBgB0, tBgB1, kofs + j, nkb, True, TWO, v)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        hrow = Int32(0)
        if const_expr(HALF):
            if const_expr(CMP):
                if mNv[0] - m0 <= 64:
                    hrow = Int32(1)
            else:
                lq = tidx % 32
                lv = Int32(0)
                for u in cutlass.range_constexpr(2):
                    rq = m0 + 64 + lq + 32 * u
                    if rq < M:
                        if mRi[rq * 2] >= 0:
                            lv = Int32(1)
                if cute.arch.vote_ballot_sync(lv != 0) == 0:
                    hrow = Int32(1)
        for j in cutlass.range(nkb):
            sa = j % NSA
            pa = (j // NSA) % 2
            kb = j
            if j >= NSA:
                _spin_wait(emptyA + sa, 1 - pa)
            if const_expr(TWO):
                if v == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA)
            elif const_expr(HALF):
                if hrow != 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA // 2)
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA)
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA)
            if const_expr(HALF):
                if hrow != 0:
                    cute.copy(
                        tma_h0.atom, tHg0[(None, kb)], tHs0[(None, sa)], tma_bar_ptr=fullA + sa
                    )
                    cute.copy(
                        tma_h1.atom, tHg1[(None, kb)], tHs1[(None, sa)], tma_bar_ptr=fullA + sa
                    )
                    cute.copy(
                        tma_h2.atom, tHg2[(None, kb)], tHs2[(None, sa)], tma_bar_ptr=fullA + sa
                    )
                else:
                    cute.copy(
                        tma_a0.atom, tAgA0[(None, kb)], tAsA0[(None, sa)], tma_bar_ptr=fullA + sa
                    )
                    cute.copy(
                        tma_a1.atom, tAgA1[(None, kb)], tAsA1[(None, sa)], tma_bar_ptr=fullA + sa
                    )
                    cute.copy(
                        tma_a2.atom, tAgA2[(None, kb)], tAsA2[(None, sa)], tma_bar_ptr=fullA + sa
                    )
            else:
                cute.copy(tma_a0.atom, tAgA0[(None, kb)], tAsA0[(None, sa)], tma_bar_ptr=fullA + sa)
                cute.copy(tma_a1.atom, tAgA1[(None, kb)], tAsA1[(None, sa)], tma_bar_ptr=fullA + sa)
                cute.copy(tma_a2.atom, tAgA2[(None, kb)], tAsA2[(None, sa)], tma_bar_ptr=fullA + sa)
            jb = j - 1 + NSB
            if j >= 1:
                if jb < nkb:
                    sb = (j - 1) % NSB
                    _spin_wait(freeB + sb, ((j - 1) // NSB) % 2)
                    if jb + TC_PF < nkb:
                        _prefetch_b(
                            tma_b0, tma_b1, tBgB0, tBgB1, kofs + jb + TC_PF, nkb, True, TWO, v
                        )
                    kbb = jb
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullB + sb, TXB)
                    if const_expr(TWO):
                        if v == 0:
                            cute.copy(
                                tma_b0.atom,
                                tBgB0[(None, kofs + kbb)],
                                tBsB0[(None, sb)],
                                tma_bar_ptr=fullB + sb,
                            )
                        else:
                            cute.copy(
                                tma_b1.atom,
                                tBgB1[(None, kofs + kbb)],
                                tBsB1[(None, sb)],
                                tma_bar_ptr=fullB + sb,
                            )
                    else:
                        cute.copy(
                            tma_b0.atom,
                            tBgB0[(None, kofs + kbb)],
                            tBsB0[(None, 2 * sb)],
                            tma_bar_ptr=fullB + sb,
                        )
                        cute.copy(tma_b1.atom, tBgB1[(None, kofs + kbb)], tBsB1[(None, 2 * sb + 1)],
                                  tma_bar_ptr=fullB + sb)  # fmt: skip
    if warp == 5:
        tCrA0 = tiled_mma.make_fragment_A(sA0)
        tCrA1 = tiled_mma.make_fragment_A(sA1)
        tCrA2 = tiled_mma.make_fragment_A(sA2)
        tCrB0 = tiled_mma.make_fragment_B(sB0)
        tCrB1 = tiled_mma.make_fragment_B(sB1)
        tCrB2 = tiled_mma.make_fragment_B(sB2)
        if const_expr(MERGE):
            tCrA0w = tiled_mma2.make_fragment_A(sA0)
            tCrA1w = tiled_mma2.make_fragment_A(sA1)
            tCrB01 = tiled_mma2.make_fragment_B(sB01)
        nmma = nkb
        if const_expr(TWO):
            if v != 0:
                nmma = Int32(0)
        for j in cutlass.range(nmma):
            sa = j % NSA
            pa = (j // NSA) % 2
            c = j // TCP
            b = c % 2
            cont = (j % TCP) != 0
            if j % TCP == 0:
                if c >= 2:
                    cute.arch.mbarrier_wait(tmemE + b, ((c // 2) - 1) % 2)
            _spin_wait(fullA + sa, pa)
            _spin_wait(splitB + sa, pa)
            accm = tCtAcc[(None, None, None, b * 2)]
            accc = tCtAcc[(None, None, None, b * 2 + 1)]
            for kk in cutlass.range_constexpr(NKK):
                crd = (None, None, kk, sa)
                if const_expr(MERGE):
                    acc2 = tCtAcc2[(None, None, None, b)]
                    if const_expr(kk == 0):
                        tiled_mma2.set(tcgen05.Field.ACCUMULATE, cont)
                    else:
                        tiled_mma2.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma2, acc2, tCrA0w[crd], tCrB01[crd], acc2)
                    tiled_mma2.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma2, acc2, tCrA1w[crd], tCrB01[crd], acc2)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB2[crd], accc)
                    cute.gemm(tiled_mma, accc, tCrA2[crd], tCrB0[crd], accc)
                else:
                    if const_expr(kk == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, cont)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma, accc, tCrA2[crd], tCrB0[crd], accc)
                    cute.gemm(tiled_mma, accm, tCrA0[crd], tCrB0[crd], accm)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB2[crd], accc)
                    cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB1[crd], accc)
                    cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB0[crd], accc)
                    cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB1[crd], accc)
            if const_expr(TWO):
                with cute.arch.elect_one():
                    tcgen05.commit(emptyA + sa, 3, tcgen05.CtaGroup.TWO)
                if (j % TCP == TCP - 1) or (j == nkb - 1):
                    with cute.arch.elect_one():
                        tcgen05.commit(tmemF + b, 3, tcgen05.CtaGroup.TWO)
            else:
                with cute.arch.elect_one():
                    tcgen05.commit(emptyA + sa, None, tcgen05.CtaGroup.ONE)
                if (j % TCP == TCP - 1) or (j == nkb - 1):
                    with cute.arch.elect_one():
                        tcgen05.commit(tmemF + b, None, tcgen05.CtaGroup.ONE)
    if warp >= 6:
        if warp < EW:
            sid_ = tidx - TC_BASE
            atom32 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
            )
            atom16 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
            )
            thr_l = cute.make_layout((NWS // 8, TC_SPLIT // (NWS // 8)), stride=(1, NWS // 8))
            val_l = cute.make_layout((8, 1))
            v8f = cute.make_tiled_copy_tv(atom32, thr_l, val_l)
            v8h = cute.make_tiled_copy_tv(atom16, thr_l, val_l)
            xs = v8f.get_slice(sid_)
            ys = v8h.get_slice(sid_)
            tSrc = xs.partition_S(sFs)
            tD0 = ys.partition_D(wB0)
            tD1 = ys.partition_D(wB1)
            tD2 = ys.partition_D(wB2)
            r8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            uh = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            um = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            ul = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            b2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
            w2 = cute.recast_tensor(b2, Int32)
            for j in cutlass.range(nkb):
                st = j % NSB
                sa = j % NSA
                _spin_wait(fullB + st, (j // NSB) % 2)
                if j >= NSA:
                    _spin_wait(emptyA + sa, 1 - (j // NSA) % 2)
                for m_ in cutlass.range_constexpr(cute.size(tSrc.shape[1])):
                    for k_ in cutlass.range_constexpr(cute.size(tSrc.shape[2])):
                        cute.autovec_copy(tSrc[None, m_, k_, st], r8)
                        for q in cutlass.range_constexpr(4):
                            uh[q] = _cvt2(cute.local_tile(r8, (2,), (q,)), b2, w2)
                            um[q] = _cvt2(cute.local_tile(r8, (2,), (q,)), b2, w2)
                            ul[q] = _cvt2_last(cute.local_tile(r8, (2,), (q,)), b2, w2)
                        cute.autovec_copy(cute.recast_tensor(uh, BFloat16), tD0[None, m_, k_, sa])
                        cute.autovec_copy(cute.recast_tensor(um, BFloat16), tD1[None, m_, k_, sa])
                        cute.autovec_copy(cute.recast_tensor(ul, BFloat16), tD2[None, m_, k_, sa])
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(freeB + st)
                if const_expr(TWO):
                    cute.arch.mbarrier_arrive(splitB + sa, 0)
                else:
                    cute.arch.mbarrier_arrive(splitB + sa)
    if const_expr(GRAD):
        if warp >= 6:
            if warp < EW:
                assert TC_SPLIT == 128  # noqa: S101
                HE2 = HN // 2
                er = tidx - TC_BASE
                cute.arch.mbarrier_wait(epiB, 0)
                Rh = cute.make_rmem_tensor(cute.make_layout(HN), Float32)
                for jj in cutlass.range_constexpr(HN):
                    Rh[jj] = fA0[jj * 128 + er]
                crow2 = m0 + er
                row2 = crow2
                if const_expr(CMP):
                    row2 = M
                    if crow2 < mNv[0]:
                        row2 = mPerm[crow2]
                ek1, ek2, ev1, ev2 = _mx_ld(mMc, mMv, row2, M)
                rsl2 = Int32(-1)
                if row2 < M:
                    rsl2 = mRi[row2 * 2 + 1]
                _fwd_epi(Rh, sWd, mPart, mQP, row2, crow2, M, I, bx, slot, bz, rsl2, NTI, mWg, mWu, ek1, ek2, ev1, ev2,
                         D, s, HN, OUT, GRAD, MX, HE2, HE2, HE2, 2, 1)  # fmt: skip
    R = cute.make_rmem_tensor(cute.make_layout(NW), Float32)
    if warp < 4:
        for q in cutlass.range_constexpr((HN * OUT + 127) // 128):
            widx = tidx + q * 128
            if widx < HN * OUT:
                sWd[widx] = mWd[(slot * I + bx * HN) * OUT + widx]
        crow = m0 + tidx
        row = crow
        if const_expr(CMP):
            row = M
            if crow < mNv[0]:
                row = mPerm[crow]
        mxk1, mxk2, mxv1, mxv2 = _mx_ld(mMc, mMv, row, M)
        rsl = Int32(-1)
        if const_expr(GRAD):
            if row < M:
                rsl = mRi[row * 2 + 1]
        for i in cutlass.range_constexpr(NW):
            R[i] = Float32(0.0)
        CW = 16 if NW == 128 else 32
        epi_tiler = ((128, CW),)
        ld_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if CW == 16 else tcgen05.Repetition.x32),
            Float32,
        )
        acc_epi0 = cute.zipped_divide(tCtAcc[(None, None, None, 0)], epi_tiler)
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, acc_epi0[(None, 0)])
        thr_ld = tiled_ld.get_slice(tidx)
        gref = cute.make_tensor(mPart.iterator, cute.make_layout((128, NW), stride=(NW, 1)))
        gref_epi = cute.zipped_divide(thr_mma.partition_C(gref), epi_tiler)
        tRg = thr_ld.partition_D(gref_epi)
        frag0 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag1 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag2 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag3 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag = (frag0, frag1, frag2, frag3)
        nch = (nkb + TCP - 1) // TCP
        for cp in cutlass.range(nch):
            _promote(tiled_ld, thr_ld, tCtAcc, frag, R, tmemF + cp % 2, tmemE + cp % 2, (cp // 2) % 2, cp % 2, NW,
                     epi_tiler, CW, TWO)  # fmt: skip
        cute.arch.barrier(barrier_id=2, number_of_threads=128)
        if const_expr(GRAD):
            HE2 = HN // 2
            for jj in cutlass.range_constexpr(HE2):
                fA0[jj * 128 + tidx] = R[HE2 + jj]
                fA0[(HE2 + jj) * 128 + tidx] = R[HN + HE2 + jj]
            cute.arch.mbarrier_arrive(epiB)
            _fwd_epi(R, sWd, mPart, mQP, row, crow, M, I, bx, slot, bz, rsl, NTI, mWg, mWu, mxk1, mxk2, mxv1, mxv2, D, s,
                     HN, OUT, GRAD, MX, HE2, HN, 0, 2, 0)  # fmt: skip
        else:
            _fwd_epi(R, sWd, mPart, mQP, row, crow, M, I, bx, slot, bz, rsl, NTI, mWg, mWu, mxk1, mxk2, mxv1, mxv2, D, s,
                     HN, OUT, GRAD, MX)  # fmt: skip
        if const_expr(GRAD and CMP):
            if slot == 0:
                qend = ((mNv[1] + Int32(127)) // Int32(128)) * Int32(128)
                if qend > M:
                    qend = M
                if crow >= mNv[1]:
                    if crow < qend:
                        for e in cutlass.range_constexpr(4):
                            R[e] = Float32(0.0)
                        for j4 in cutlass.range_constexpr(HN // 4):
                            cq = (crow * 2 * I + bx * HN + j4 * 4) // 4
                            cp = (crow * 2 * I + I + bx * HN + j4 * 4) // 4
                            cute.autovec_copy(
                                cute.local_tile(R, (4,), (0,)), cute.local_tile(mQP, (4,), (cq,))
                            )
                            cute.autovec_copy(
                                cute.local_tile(R, (4,), (0,)), cute.local_tile(mQP, (4,), (cp,))
                            )
    cute.arch.sync_threads()
    if const_expr(TWO):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    tmem.free(tmem_ptr)


@cute.jit
def _tile_m(t: Int32, NMT: Int32, NN: Int32, GP: Int32) -> Int32:
    """Persistent head tile t -> its row block (pair): groups of GP row blocks x every (n tile, slot), row block fastest inside a group (the group's A pieces stay in L2 while its weights stream once per group)."""
    grp = t // (GP * NN)
    wl = t - grp * GP * NN
    gsz = NMT - grp * GP
    if gsz > GP:
        gsz = GP
    if gsz < 1:
        gsz = Int32(1)
    r = grp * GP + wl % gsz
    if r >= NMT:
        r = Int32(0)
    return r


@cute.jit
def _tile_g(t: Int32, NMT: Int32, NNT: Int32, NN: Int32, GP: Int32, slot0: Int32, KPS: Int32):
    """Persistent head tile t -> (n tile, first weight k-block of its slot)."""
    grp = t // (GP * NN)
    wl = t - grp * GP * NN
    gsz = NMT - grp * GP
    if gsz > GP:
        gsz = GP
    if gsz < 1:
        gsz = Int32(1)
    nn = wl // gsz
    return nn % NNT, (slot0 + nn // NNT) * KPS


@cute.jit
def _prefetch_b2(
    tma_b0, tma_b1, tBgB0, tBgB1, nt: Int32, kb: Int32, TWO: cutlass.Constexpr, v: Int32
):
    """Persistent head: L2 prefetch of n tile ``nt``'s gate + up weights of k-block ``kb`` (a 2-CTA pair: CTA v its own one of them)."""
    if const_expr(TWO):
        if v == 0:
            cute.prefetch(tma_b0.atom, tBgB0[(None, nt, kb)])
        else:
            cute.prefetch(tma_b1.atom, tBgB1[(None, nt, kb)])
    else:
        cute.prefetch(tma_b0.atom, tBgB0[(None, nt, kb)])
        cute.prefetch(tma_b1.atom, tBgB1[(None, nt, kb)])


@cute.kernel
def _k_tcp(
    tiled_mma: cute.TiledMma,
    tma_a0: cpasync.TmaInfo,
    tma_a1: cpasync.TmaInfo,
    tma_a2: cpasync.TmaInfo,
    tma_b0: cpasync.TmaInfo,
    tma_b1: cpasync.TmaInfo,
    tma_p0: cpasync.TmaInfo,
    tma_p1: cpasync.TmaInfo,
    tma_p2: cpasync.TmaInfo,
    mWd: cute.Tensor,
    mPart: cute.Tensor,
    mQP: cute.Tensor,
    mWg: cute.Tensor,
    mWu: cute.Tensor,
    mMc: cute.Tensor,
    mMv: cute.Tensor,
    mRi: cute.Tensor,
    mBlk: cute.Tensor,
    mNv: cute.Tensor,
    mPerm: cute.Tensor,
    M: Int32,
    D: Int32,
    I: Int32,  # noqa: E741
    slot0: Int32,
    s: Float32,
    NMT: Int32,
    NNT: Int32,
    NTOT: Int32,
    GP: Int32,
    OUT: cutlass.Constexpr,
    GRAD: cutlass.Constexpr,
    TCBK: cutlass.Constexpr,
    TCP: cutlass.Constexpr,
    HN: cutlass.Constexpr,
    NSA: cutlass.Constexpr,
    NSB: cutlass.Constexpr,
    MX: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    CMP: cutlass.Constexpr,
    PRE: cutlass.Constexpr = False,
    NOSCAN: cutlass.Constexpr = False,
):
    """Persistent forward head (grids of more tiles than SMs): CTA (TWO: CTA pair) c runs tiles c, c + G, ... (G = the CTAs / pairs of the grid; row block / pair fastest, as in ``_k_tc``'s raster) as ONE continuous k-block stream: the stage / TMEM chunk phases run on across tiles, so the TMA warp fills the next tile's stages and the MMA warp starts its first chunks while the promotion warps run the previous tile's epilogue."""
    NW = 2 * HN
    NWS = NW // 2 if TWO else NW
    TC_SPLIT = _tc_split(NW, TWO)
    TC_THREADS = 224 if PRE else TC_BASE + TC_SPLIT
    NKK = TCBK // 16
    tidx, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    gdx, _, _ = cute.arch.grid_dim()
    v = Int32(0)
    cta = bid
    ncta = gdx
    if const_expr(TWO):
        v = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta = bid // 2
        ncta = gdx // 2
    mma_tiler = (256 if TWO else 128, NW, TCBK)
    nkb = D // TCBK
    NTI = I // HN
    nch = (nkb + TCP - 1) // TCP
    KPS = D // TCBK
    NN = NTOT // NMT

    smem = utils.SmemAllocator()
    bars = smem.allocate_array(Int64, 3 * NSA + 2 * NSB + 4, byte_alignment=8)
    fullA = bars
    emptyA = bars + NSA
    splitB = bars + 2 * NSA
    fullB = bars + 3 * NSA
    freeB = bars + 3 * NSA + NSB
    tmemF = bars + 3 * NSA + 2 * NSB
    tmemE = tmemF + 2
    a_lay = tma_a0.smem_layout
    ASZ = cute.cosize(a_lay.outer)
    pA = smem.allocate_array(BFloat16, num_elems=3 * ASZ, byte_alignment=1024)
    sA0 = cute.make_tensor(cute.recast_ptr(pA, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer)
    sA1 = cute.make_tensor(
        cute.recast_ptr(pA + ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    sA2 = cute.make_tensor(
        cute.recast_ptr(pA + 2 * ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    b_lay = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, NSA)
    w_lay = sm100_utils.make_smem_layout(OperandMajorMode.MN, (NWS, TCBK), BFloat16, NSA)
    BSZ = cute.cosize(b_lay.outer)
    pB = smem.allocate_array(BFloat16, num_elems=3 * BSZ, byte_alignment=1024)
    sB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer)
    sB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    sB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    wB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=w_lay.inner, dtype=BFloat16), w_lay.outer)
    wB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=w_lay.inner, dtype=BFloat16), w_lay.outer
    )
    wB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=w_lay.inner, dtype=BFloat16), w_lay.outer
    )
    SST = NWS * TCBK
    pF = smem.allocate_array(Float32, num_elems=(16 if PRE else NSB * SST), byte_alignment=1024)
    if const_expr(TWO):
        sFt = cute.make_tensor(pF, cute.make_layout((HN, TCBK, NSB), stride=(1, HN, SST)))
        sFs = sFt
    else:
        sFt = cute.make_tensor(pF, cute.make_layout((HN, TCBK, 2 * NSB), stride=(1, HN, HN * TCBK)))
        sFs = cute.make_tensor(
            pF, cute.make_layout(((HN, 2), TCBK, NSB), stride=((1, HN * TCBK), HN, SST))
        )
    sWd = smem.allocate_tensor(Float32, cute.make_layout(HN * OUT), byte_alignment=16)

    if warp == 4:
        cpasync.prefetch_descriptor(tma_a0.atom)
        cpasync.prefetch_descriptor(tma_a1.atom)
        cpasync.prefetch_descriptor(tma_a2.atom)
        if const_expr(PRE):
            cpasync.prefetch_descriptor(tma_p0.atom)
            cpasync.prefetch_descriptor(tma_p1.atom)
            cpasync.prefetch_descriptor(tma_p2.atom)
        else:
            cpasync.prefetch_descriptor(tma_b0.atom)
            cpasync.prefetch_descriptor(tma_b1.atom)
    if warp == 0:
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(NSA):
                cute.arch.mbarrier_init(fullA + st, 1)
                cute.arch.mbarrier_init(emptyA + st, 1)
                cute.arch.mbarrier_init(
                    splitB + st, 2 if PRE else (TC_SPLIT // 32) * (2 if TWO else 1)
                )
            for st in cutlass.range_constexpr(NSB):
                cute.arch.mbarrier_init(fullB + st, 1)
                cute.arch.mbarrier_init(freeB + st, TC_SPLIT // 32)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(tmemF + b, 1)
                cute.arch.mbarrier_init(tmemE + b, 128 * (2 if TWO else 1))
    sFl = smem.allocate_tensor(Int32, cute.make_layout(1024), byte_alignment=16)
    sPl = smem.allocate_tensor(Int32, cute.make_layout(1024), byte_alignment=16)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    NBK = (M + 127) // 128
    cute.arch.griddepcontrol_wait()
    nv = Int32(0)
    nvo = Int32(0)
    if const_expr(CMP):
        nv = mNv[0]
        nvo = mNv[1]
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
    elif const_expr(NOSCAN):
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
    else:
        for p in cutlass.range(tidx, NMT, TC_THREADS):
            f = Int32(0)
            if const_expr(TWO):
                if mBlk[(2 * p) * 2 + 1] >= 0:
                    f = Int32(1)
                if 2 * p + 1 < NBK:
                    if mBlk[(2 * p + 1) * 2 + 1] >= 0:
                        f = Int32(1)
            else:
                if mBlk[p * 2 + 1] >= 0:
                    f = Int32(1)
            sFl[p] = f
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if warp == 0:
            lane = tidx % 32
            CH = (NMT + 31) // 32
            p0 = lane * CH
            p1 = p0 + CH
            if p1 > NMT:
                p1 = NMT
            cnt = Int32(0)
            for p in cutlass.range(p0, p1):
                cnt = cnt + sFl[p]
            inc = cnt
            for lb in cutlass.range_constexpr(5):
                o = cute.arch.shuffle_sync_up(inc, offset=1 << lb)
                if lane >= (1 << lb):
                    inc = inc + o
            pos = inc - cnt
            for p in cutlass.range(p0, p1):
                if sFl[p] != 0:
                    sPl[pos] = p
                    pos = pos + 1
            if lane == 31:
                sCnt[0] = inc
        cute.arch.sync_threads()
    if const_expr(TWO):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    NME = Int32(0)
    if const_expr(CMP):
        NME = (nv + (255 if TWO else 127)) // (256 if TWO else 128)
    elif const_expr(NOSCAN):
        NME = NMT
    else:
        NME = sCnt[0]
    NTD = NME * NN
    ntl = Int32(0)
    if NTD > cta:
        ntl = (NTD - cta + ncta - 1) // ncta
    total = ntl * nkb

    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=TC_THREADS)
    tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_bar, is_two_cta=TWO)
    tmem.allocate(4 * NW)
    acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4))

    thr_mma = tiled_mma.get_slice(v)
    gA0 = cute.local_tile(tma_a0.tma_tensor, mma_tiler, (None, 0, None), proj=(1, None, 1))
    gA1 = cute.local_tile(tma_a1.tma_tensor, mma_tiler, (None, 0, None), proj=(1, None, 1))
    gA2 = cute.local_tile(tma_a2.tma_tensor, mma_tiler, (None, 0, None), proj=(1, None, 1))
    tCgA0 = thr_mma.partition_A(gA0)
    tCgA1 = thr_mma.partition_A(gA1)
    tCgA2 = thr_mma.partition_A(gA2)
    tAsA0, tAgA0 = cpasync.tma_partition(
        tma_a0.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sA0, 0, 3),
        cute.group_modes(tCgA0, 0, 3),
    )
    tAsA1, tAgA1 = cpasync.tma_partition(
        tma_a1.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sA1, 0, 3),
        cute.group_modes(tCgA1, 0, 3),
    )
    tAsA2, tAgA2 = cpasync.tma_partition(
        tma_a2.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sA2, 0, 3),
        cute.group_modes(tCgA2, 0, 3),
    )
    gB0 = cute.local_tile(tma_b0.tma_tensor, (HN, TCBK), (None, None))
    gB1 = cute.local_tile(tma_b1.tma_tensor, (HN, TCBK), (None, None))
    tBsB0, tBgB0 = cpasync.tma_partition(
        tma_b0.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sFt, 0, 2),
        cute.group_modes(gB0, 0, 2),
    )
    tBsB1, tBgB1 = cpasync.tma_partition(
        tma_b1.atom,
        0,
        cute.make_layout(1),
        cute.group_modes(sFt, 0, 2),
        cute.group_modes(gB1, 0, 2),
    )

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
    tmem.relinquish_alloc_permit()
    cute.arch.griddepcontrol_launch_dependents()

    TXA = 3 * 128 * TCBK * 2 * (2 if TWO else 1)
    TXB = NWS * TCBK * 4
    TXBP = 3 * NWS * TCBK * 2

    if const_expr(PRE):
        if warp == 4:
            gP0 = cute.local_tile(tma_p0.tma_tensor, (HN, TCBK), (None, None))
            gP1 = cute.local_tile(tma_p1.tma_tensor, (HN, TCBK), (None, None))
            gP2 = cute.local_tile(tma_p2.tma_tensor, (HN, TCBK), (None, None))
            tPsP0, tPgP0 = cpasync.tma_partition(
                tma_p0.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(wB0, 0, 2),
                cute.group_modes(gP0, 0, 2),
            )
            tPsP1, tPgP1 = cpasync.tma_partition(
                tma_p1.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(wB1, 0, 2),
                cute.group_modes(gP1, 0, 2),
            )
            tPsP2, tPgP2 = cpasync.tma_partition(
                tma_p2.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(wB2, 0, 2),
                cute.group_modes(gP2, 0, 2),
            )
            akb = Int32(0)
            atl = Int32(0)
            amt = _tile_m(cta, NME, NN, GP)
            if const_expr(not CMP and not NOSCAN):
                amt = sPl[amt]
            bnt, bk0 = _tile_g(cta, NME, NNT, NN, GP, slot0, KPS)
            for g in cutlass.range(total):
                sa = g % NSA
                pa = (g // NSA) % 2
                if g >= NSA:
                    _spin_wait(emptyA + sa, 1 - pa)
                if v == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA)
                cute.copy(
                    tma_a0.atom, tAgA0[(None, amt, akb)], tAsA0[(None, sa)], tma_bar_ptr=fullA + sa
                )
                cute.copy(
                    tma_a1.atom, tAgA1[(None, amt, akb)], tAsA1[(None, sa)], tma_bar_ptr=fullA + sa
                )
                cute.copy(
                    tma_a2.atom, tAgA2[(None, amt, akb)], tAsA2[(None, sa)], tma_bar_ptr=fullA + sa
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(fullB + sa, TXBP)
                pk = 2 * bk0 + v * KPS + akb
                cute.copy(
                    tma_p0.atom, tPgP0[(None, bnt, pk)], tPsP0[(None, sa)], tma_bar_ptr=fullB + sa
                )
                cute.copy(
                    tma_p1.atom, tPgP1[(None, bnt, pk)], tPsP1[(None, sa)], tma_bar_ptr=fullB + sa
                )
                cute.copy(
                    tma_p2.atom, tPgP2[(None, bnt, pk)], tPsP2[(None, sa)], tma_bar_ptr=fullB + sa
                )
                akb = akb + 1
                if akb == nkb:
                    akb = Int32(0)
                    atl = atl + 1
                    amt = _tile_m(cta + atl * ncta, NME, NN, GP)
                    if const_expr(not CMP and not NOSCAN):
                        amt = sPl[amt]
                    bnt, bk0 = _tile_g(cta + atl * ncta, NME, NNT, NN, GP, slot0, KPS)
        if warp == 6:
            for g in cutlass.range(total):
                sa = g % NSA
                _spin_wait(fullB + sa, (g // NSA) % 2)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(splitB + sa, 0)
    if warp == (TC_THREADS if PRE else 4):
        nt0, k00 = _tile_g(cta, NME, NNT, NN, GP, slot0, KPS)
        bkb = Int32(0)
        btl = Int32(0)
        bnt = nt0
        bk0 = k00
        npre = total
        if npre > NSB:
            npre = NSB
        for g in cutlass.range(npre):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(fullB + g, TXB)
            if const_expr(TWO):
                if v == 0:
                    cute.copy(
                        tma_b0.atom,
                        tBgB0[(None, bnt, bk0 + bkb)],
                        tBsB0[(None, g)],
                        tma_bar_ptr=fullB + g,
                    )
                else:
                    cute.copy(
                        tma_b1.atom,
                        tBgB1[(None, bnt, bk0 + bkb)],
                        tBsB1[(None, g)],
                        tma_bar_ptr=fullB + g,
                    )
            else:
                cute.copy(
                    tma_b0.atom,
                    tBgB0[(None, bnt, bk0 + bkb)],
                    tBsB0[(None, 2 * g)],
                    tma_bar_ptr=fullB + g,
                )
                cute.copy(
                    tma_b1.atom,
                    tBgB1[(None, bnt, bk0 + bkb)],
                    tBsB1[(None, 2 * g + 1)],
                    tma_bar_ptr=fullB + g,
                )
            bkb = bkb + 1
            if bkb == nkb:
                bkb = Int32(0)
                btl = btl + 1
                bnt, bk0 = _tile_g(cta + btl * ncta, NME, NNT, NN, GP, slot0, KPS)
        pkb = bkb
        ptl = btl
        pnt = bnt
        pk0 = bk0
        for g in cutlass.range(npre, npre + TC_PF):
            if g < total:
                _prefetch_b2(tma_b0, tma_b1, tBgB0, tBgB1, pnt, pk0 + pkb, TWO, v)
                pkb = pkb + 1
                if pkb == nkb:
                    pkb = Int32(0)
                    ptl = ptl + 1
                    pnt, pk0 = _tile_g(cta + ptl * ncta, NME, NNT, NN, GP, slot0, KPS)
        akb = Int32(0)
        atl = Int32(0)
        amt = _tile_m(cta, NME, NN, GP)
        if const_expr(not CMP and not NOSCAN):
            amt = sPl[amt]
        for g in cutlass.range(total):
            sa = g % NSA
            pa = (g // NSA) % 2
            if g >= NSA:
                _spin_wait(emptyA + sa, 1 - pa)
            if const_expr(TWO):
                if v == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA)
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA)
            cute.copy(
                tma_a0.atom, tAgA0[(None, amt, akb)], tAsA0[(None, sa)], tma_bar_ptr=fullA + sa
            )
            cute.copy(
                tma_a1.atom, tAgA1[(None, amt, akb)], tAsA1[(None, sa)], tma_bar_ptr=fullA + sa
            )
            cute.copy(
                tma_a2.atom, tAgA2[(None, amt, akb)], tAsA2[(None, sa)], tma_bar_ptr=fullA + sa
            )
            akb = akb + 1
            if akb == nkb:
                akb = Int32(0)
                atl = atl + 1
                amt = _tile_m(cta + atl * ncta, NME, NN, GP)
                if const_expr(not CMP and not NOSCAN):
                    amt = sPl[amt]
            gb = g - 1 + NSB
            if g >= 1:
                if gb < total:
                    sb = (g - 1) % NSB
                    _spin_wait(freeB + sb, ((g - 1) // NSB) % 2)
                    if gb + TC_PF < total:
                        _prefetch_b2(tma_b0, tma_b1, tBgB0, tBgB1, pnt, pk0 + pkb, TWO, v)
                        pkb = pkb + 1
                        if pkb == nkb:
                            pkb = Int32(0)
                            ptl = ptl + 1
                            pnt, pk0 = _tile_g(cta + ptl * ncta, NME, NNT, NN, GP, slot0, KPS)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullB + sb, TXB)
                    if const_expr(TWO):
                        if v == 0:
                            cute.copy(tma_b0.atom, tBgB0[(None, bnt, bk0 + bkb)], tBsB0[(None, sb)],
                                      tma_bar_ptr=fullB + sb)  # fmt: skip
                        else:
                            cute.copy(tma_b1.atom, tBgB1[(None, bnt, bk0 + bkb)], tBsB1[(None, sb)],
                                      tma_bar_ptr=fullB + sb)  # fmt: skip
                    else:
                        cute.copy(tma_b0.atom, tBgB0[(None, bnt, bk0 + bkb)], tBsB0[(None, 2 * sb)],
                                  tma_bar_ptr=fullB + sb)  # fmt: skip
                        cute.copy(tma_b1.atom, tBgB1[(None, bnt, bk0 + bkb)], tBsB1[(None, 2 * sb + 1)],
                                  tma_bar_ptr=fullB + sb)  # fmt: skip
                    bkb = bkb + 1
                    if bkb == nkb:
                        bkb = Int32(0)
                        btl = btl + 1
                        bnt, bk0 = _tile_g(cta + btl * ncta, NME, NNT, NN, GP, slot0, KPS)
    if warp == 5:
        tCrA0 = tiled_mma.make_fragment_A(sA0)
        tCrA1 = tiled_mma.make_fragment_A(sA1)
        tCrA2 = tiled_mma.make_fragment_A(sA2)
        tCrB0 = tiled_mma.make_fragment_B(sB0)
        tCrB1 = tiled_mma.make_fragment_B(sB1)
        tCrB2 = tiled_mma.make_fragment_B(sB2)
        nmma = total
        if const_expr(TWO):
            if v != 0:
                nmma = Int32(0)
        mkb = Int32(0)
        cbase = Int32(0)
        for g in cutlass.range(nmma):
            sa = g % NSA
            pa = (g // NSA) % 2
            c = cbase + mkb // TCP
            b = c % 2
            cont = (mkb % TCP) != 0
            if mkb % TCP == 0:
                if c >= 2:
                    cute.arch.mbarrier_wait(tmemE + b, ((c // 2) - 1) % 2)
            _spin_wait(fullA + sa, pa)
            _spin_wait(splitB + sa, pa)
            accm = tCtAcc[(None, None, None, b * 2)]
            accc = tCtAcc[(None, None, None, b * 2 + 1)]
            for kk in cutlass.range_constexpr(NKK):
                crd = (None, None, kk, sa)
                if const_expr(kk == 0):
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, cont)
                else:
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(tiled_mma, accc, tCrA2[crd], tCrB0[crd], accc)
                cute.gemm(tiled_mma, accm, tCrA0[crd], tCrB0[crd], accm)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB2[crd], accc)
                cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB1[crd], accc)
                cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB0[crd], accc)
                cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB1[crd], accc)
            if const_expr(TWO):
                with cute.arch.elect_one():
                    tcgen05.commit(emptyA + sa, 3, tcgen05.CtaGroup.TWO)
                if (mkb % TCP == TCP - 1) or (mkb == nkb - 1):
                    with cute.arch.elect_one():
                        tcgen05.commit(tmemF + b, 3, tcgen05.CtaGroup.TWO)
            else:
                with cute.arch.elect_one():
                    tcgen05.commit(emptyA + sa, None, tcgen05.CtaGroup.ONE)
                if (mkb % TCP == TCP - 1) or (mkb == nkb - 1):
                    with cute.arch.elect_one():
                        tcgen05.commit(tmemF + b, None, tcgen05.CtaGroup.ONE)
            mkb = mkb + 1
            if mkb == nkb:
                mkb = Int32(0)
                cbase = cbase + nch
    if warp >= (TC_THREADS if PRE else 6):
        sid_ = tidx - TC_BASE
        atom32 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
        atom16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        thr_l = cute.make_layout((NWS // 8, TC_SPLIT // (NWS // 8)), stride=(1, NWS // 8))
        val_l = cute.make_layout((8, 1))
        v8f = cute.make_tiled_copy_tv(atom32, thr_l, val_l)
        v8h = cute.make_tiled_copy_tv(atom16, thr_l, val_l)
        xs = v8f.get_slice(sid_)
        ys = v8h.get_slice(sid_)
        tSrc = xs.partition_S(sFs)
        tD0 = ys.partition_D(wB0)
        tD1 = ys.partition_D(wB1)
        tD2 = ys.partition_D(wB2)
        NGH = cute.size(tSrc.shape[1])
        NKH = cute.size(tSrc.shape[2])
        rbig = cute.make_rmem_tensor(cute.make_layout(8 * NGH * NKH), Float32)
        uh = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        um = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        ul = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        b2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
        w2 = cute.recast_tensor(b2, Int32)
        for g in cutlass.range(total):
            st = g % NSB
            sa = g % NSA
            _spin_wait(fullB + st, (g // NSB) % 2)
            if g >= NSA:
                _spin_wait(emptyA + sa, 1 - (g // NSA) % 2)
            for m_ in cutlass.range_constexpr(NGH):
                for k_ in cutlass.range_constexpr(NKH):
                    cute.autovec_copy(
                        tSrc[None, m_, k_, st], cute.local_tile(rbig, (8,), (m_ * NKH + k_,))
                    )
            for m_ in cutlass.range_constexpr(NGH):
                for k_ in cutlass.range_constexpr(NKH):
                    gi = m_ * NKH + k_
                    for q in cutlass.range_constexpr(4):
                        uh[q] = _cvt2(cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2)
                        um[q] = _cvt2(cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2)
                        ul[q] = _cvt2_last(cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2)
                    cute.autovec_copy(cute.recast_tensor(uh, BFloat16), tD0[None, m_, k_, sa])
                    cute.autovec_copy(cute.recast_tensor(um, BFloat16), tD1[None, m_, k_, sa])
                    cute.autovec_copy(cute.recast_tensor(ul, BFloat16), tD2[None, m_, k_, sa])
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(freeB + st)
                if const_expr(TWO):
                    cute.arch.mbarrier_arrive(splitB + sa, 0)
                else:
                    cute.arch.mbarrier_arrive(splitB + sa)
    if warp < 4:
        R = cute.make_rmem_tensor(cute.make_layout(NW), Float32)
        CW = 16 if NW == 128 else 32
        epi_tiler = ((128, CW),)
        ld_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if CW == 16 else tcgen05.Repetition.x32),
            Float32,
        )
        acc_epi0 = cute.zipped_divide(tCtAcc[(None, None, None, 0)], epi_tiler)
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, acc_epi0[(None, 0)])
        thr_ld = tiled_ld.get_slice(tidx)
        gref = cute.make_tensor(mPart.iterator, cute.make_layout((128, NW), stride=(NW, 1)))
        gref_epi = cute.zipped_divide(thr_mma.partition_C(gref), epi_tiler)
        tRg = thr_ld.partition_D(gref_epi)
        frag0 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag1 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag2 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag3 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
        frag = (frag0, frag1, frag2, frag3)
        for tl in cutlass.range(ntl):
            t = cta + tl * ncta
            mt = _tile_m(t, NME, NN, GP)
            if const_expr(not CMP and not NOSCAN):
                mt = sPl[mt]
            nt, k0_ = _tile_g(t, NME, NNT, NN, GP, slot0, KPS)
            slot = k0_ // KPS
            cute.arch.barrier(barrier_id=2, number_of_threads=128)
            for q in cutlass.range_constexpr((HN * OUT + 127) // 128):
                widx = tidx + q * 128
                if widx < HN * OUT:
                    sWd[widx] = mWd[(slot * I + nt * HN) * OUT + widx]
            for i in cutlass.range_constexpr(NW):
                R[i] = Float32(0.0)
            for cl in cutlass.range(nch):
                c = tl * nch + cl
                _promote(tiled_ld, thr_ld, tCtAcc, frag, R, tmemF + c % 2, tmemE + c % 2, (c // 2) % 2, c % 2, NW,
                         epi_tiler, CW, TWO)  # fmt: skip
            cute.arch.barrier(barrier_id=2, number_of_threads=128)
            row = mt * 128 + tidx
            if const_expr(TWO):
                row = (mt * 2 + v) * 128 + tidx
            qrow = row
            if const_expr(CMP):
                crow = row
                qrow = crow
                row = M
                if crow < nv:
                    row = mPerm[crow]
            mxk1, mxk2, mxv1, mxv2 = _mx_ld(mMc, mMv, row, M)
            rsl = Int32(-1)
            if const_expr(GRAD):
                if row < M:
                    rsl = mRi[row * 2 + 1]
            _fwd_epi(R, sWd, mPart, mQP, row, qrow, M, I, nt, slot, slot - slot0, rsl, NTI, mWg, mWu, mxk1, mxk2, mxv1,
                     mxv2, D, s, HN, OUT, GRAD, MX)  # fmt: skip
            if const_expr(GRAD and CMP):
                if slot == 0:
                    qend = ((nvo + (255 if TWO else 127)) // (256 if TWO else 128)) * (
                        256 if TWO else 128
                    )
                    if qend > M:
                        qend = M
                    if qrow >= nvo:
                        if qrow < qend:
                            for e in cutlass.range_constexpr(4):
                                R[e] = Float32(0.0)
                            for j4 in cutlass.range_constexpr(HN // 4):
                                cq = (qrow * 2 * I + nt * HN + j4 * 4) // 4
                                cp = (qrow * 2 * I + I + nt * HN + j4 * 4) // 4
                                cute.autovec_copy(
                                    cute.local_tile(R, (4,), (0,)),
                                    cute.local_tile(mQP, (4,), (cq,)),
                                )
                                cute.autovec_copy(
                                    cute.local_tile(R, (4,), (0,)),
                                    cute.local_tile(mQP, (4,), (cp,)),
                                )
    cute.arch.sync_threads()
    if const_expr(TWO):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    tmem.free(tmem_ptr)


def _make_tcp_host(OUT, GRAD, TCBK, TCP, HN, MX, TWO, CMP, PRE=False, NOSCAN=False):
    NW = 2 * HN
    NWS = NW // 2 if TWO else NW
    TC_SPLIT = _tc_split(NW, TWO)
    TC_THREADS = 224 if PRE else TC_BASE + TC_SPLIT
    TC_NSA, TC_NSB = _tc_stages(NWS, TCBK)
    if PRE:
        TC_NSB = TC_NSA

    @cute.jit
    def host(
        mA0: cute.Tensor,
        mA1: cute.Tensor,
        mA2: cute.Tensor,
        mB0: cute.Tensor,
        mB1: cute.Tensor,
        mP0: cute.Tensor,
        mP1: cute.Tensor,
        mP2: cute.Tensor,
        mWd: cute.Tensor,
        mPart: cute.Tensor,
        mQP: cute.Tensor,
        mMc: cute.Tensor,
        mMv: cute.Tensor,
        mRi: cute.Tensor,
        mBlk: cute.Tensor,
        mNv: cute.Tensor,
        mPerm: cute.Tensor,
        M: Int32,
        D: Int32,
        I: Int32,  # noqa: E741
        K: Int32,
        slot0: Int32,
        s: Float32,
        gx: Int32,
        NMT: Int32,
        NNT: Int32,
        NTOT: Int32,
        GP: Int32,
        stream,
    ):
        D_ = cute.assume(D, divby=128)
        I_ = cute.assume(I, divby=128)
        M_ = cute.assume(M, divby=16)
        la = cute.make_layout((M_, D_), stride=(D_, 1))
        A0 = cute.make_tensor(mA0.iterator, la)
        A1 = cute.make_tensor(mA1.iterator, la)
        A2 = cute.make_tensor(mA2.iterator, la)
        B0 = cute.make_tensor(mB0.iterator, cute.make_layout((I_, K * D_), stride=(1, I_)))
        B1 = cute.make_tensor(mB1.iterator, cute.make_layout((I_, K * D_), stride=(1, I_)))
        cg = tcgen05.CtaGroup.TWO if TWO else tcgen05.CtaGroup.ONE
        mt_ = 256 if TWO else 128
        op = tcgen05.MmaF16BF16Op(BFloat16, Float32, (mt_, NW, 16), cg, tcgen05.OperandSource.SMEM, OperandMajorMode.K,
                                  OperandMajorMode.MN)  # fmt: skip
        tiled_mma = cute.make_tiled_mma(op)
        mma_tiler = (mt_, NW, TCBK)
        a_l = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16, TC_NSA)
        if const_expr(TWO):
            cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            ta0 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, A0, a_l, mma_tiler, tiled_mma, cl_vmnk.shape
            )
            ta1 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, A1, a_l, mma_tiler, tiled_mma, cl_vmnk.shape
            )
            ta2 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, A2, a_l, mma_tiler, tiled_mma, cl_vmnk.shape
            )
        else:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            ta0 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A0, a_l, mma_tiler, tiled_mma)
            ta1 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A1, a_l, mma_tiler, tiled_mma)
            ta2 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A2, a_l, mma_tiler, tiled_mma)
        tma_opb = cpasync.CopyBulkTensorTileG2SOp()
        b_sl = cute.make_layout((HN, TCBK), stride=(1, HN))
        tb0 = cpasync.make_tiled_tma_atom(tma_opb, B0, b_sl, (HN, TCBK))
        tb1 = cpasync.make_tiled_tma_atom(tma_opb, B1, b_sl, (HN, TCBK))
        tp0 = tb0
        tp1 = tb0
        tp2 = tb0
        if const_expr(PRE):
            lp = cute.make_layout((I_, 2 * K * D_), stride=(1, I_))
            P0 = cute.make_tensor(cute.recast_ptr(mP0.iterator, dtype=BFloat16), lp)
            P1 = cute.make_tensor(cute.recast_ptr(mP1.iterator, dtype=BFloat16), lp)
            P2 = cute.make_tensor(cute.recast_ptr(mP2.iterator, dtype=BFloat16), lp)
            bw1 = sm100_utils.make_smem_layout(OperandMajorMode.MN, (HN, TCBK), BFloat16, 1)
            bw1s = cute.slice_(bw1, (None, None, 0))
            tp0 = cpasync.make_tiled_tma_atom(tma_opb, P0, bw1s, (HN, TCBK))
            tp1 = cpasync.make_tiled_tma_atom(tma_opb, P1, bw1s, (HN, TCBK))
            tp2 = cpasync.make_tiled_tma_atom(tma_opb, P2, bw1s, (HN, TCBK))
        if const_expr(TWO):
            _k_tcp(tiled_mma, ta0, ta1, ta2, tb0, tb1, tp0, tp1, tp2, mWd, mPart, mQP, mB0, mB1, mMc, mMv, mRi, mBlk, mNv, mPerm, M, D, I, slot0, s,
                   NMT, NNT, NTOT, GP, OUT, GRAD, TCBK, TCP, HN, TC_NSA, TC_NSB, MX, TWO, CMP, PRE, NOSCAN).launch(
                grid=[gx, 1, 1], block=[TC_THREADS, 1, 1], cluster=[2, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1
            )  # fmt: skip
        else:
            _k_tcp(tiled_mma, ta0, ta1, ta2, tb0, tb1, tp0, tp1, tp2, mWd, mPart, mQP, mB0, mB1, mMc, mMv, mRi, mBlk, mNv, mPerm, M, D, I, slot0, s,
                   NMT, NNT, NTOT, GP, OUT, GRAD, TCBK, TCP, HN, TC_NSA, TC_NSB, MX, TWO, CMP, PRE, NOSCAN).launch(
                grid=[gx, 1, 1], block=[TC_THREADS, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1
            )  # fmt: skip

    return host


@cute.jit
def _split8_store(
    src: cute.Tensor, sq: Int32, mP0: cute.Tensor, mP1: cute.Tensor, mP2: cute.Tensor, oq: Int32
):
    """8 fp32 (float4 index sq, sq + 1 of src) -> their exact bf16 pieces, stored as 4 packed bf16x2 words per piece (word-quad index oq of the piece tensors)."""
    r8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    cute.autovec_copy(cute.local_tile(src, (4,), (sq,)), cute.local_tile(r8, (4,), (0,)))
    cute.autovec_copy(cute.local_tile(src, (4,), (sq + 1,)), cute.local_tile(r8, (4,), (1,)))
    ph = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    pm = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    pl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    for h in cutlass.range_constexpr(4):
        h0, m0, l0 = _split3(r8[2 * h])
        h1, m1, l1 = _split3(r8[2 * h + 1])
        ph[h] = _pack2(h0, h1)
        pm[h] = _pack2(m0, m1)
        pl[h] = _pack2(l0, l1)
    cute.autovec_copy(ph, cute.local_tile(mP0, (4,), (oq,)))
    cute.autovec_copy(pm, cute.local_tile(mP1, (4,), (oq,)))
    cute.autovec_copy(pl, cute.local_tile(mP2, (4,), (oq,)))


WS_TT = 256


@cute.kernel
def _k_wsplit(mWg: cute.Tensor, mWu: cute.Tensor, mP0: cute.Tensor, mP1: cute.Tensor, mP2: cute.Tensor, KDI8: Int32,
              DI: Int32, WF: cutlass.Constexpr = False):  # fmt: skip
    """Per-call pre-split of the head weights (every slot: the forward head computes every slot): the K slots' gate / up (D, I) fp32 matrices -> three exact bf16 piece tensors (hi, mid, lo; RN hi / mid, exact lo) of (K 2 D, I) rows [(slot, gate | up, d)], as packed bf16x2 words."""
    if const_expr(WF):
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    t = bid * WS_TT + tid
    if t < KDI8:
        e = t * 8
        k = e // DI
        rem = e - k * DI
        _split8_store(mWg, e // 4, mP0, mP1, mP2, ((2 * k) * DI + rem) // 8)
        _split8_store(mWu, e // 4, mP0, mP1, mP2, ((2 * k + 1) * DI + rem) // 8)
    if const_expr(not WF):
        cute.arch.griddepcontrol_wait()


DG_THREADS = 512
DG_REG_HI = 224
DG_REG_LO = 96


@cute.jit
def _nth_slot(mask: Int32, si: Int32) -> Int32:
    """The si-th set bit (ascending) of the present-slot mask."""
    cnt = Int32(0)
    res = Int32(0)
    for k in cutlass.range_constexpr(8):
        if (mask >> k) & Int32(1) != 0:
            if cnt == si:
                res = Int32(k)
            cnt = cnt + Int32(1)
    return res


@cute.jit
def _lpt_pair(q: Int32, mNv: cute.Tensor, K: Int32, NPO: Int32, nvo: Int32) -> Int32:
    """Logical dgrad pair q -> physical compacted pair: the pairs that span two slots (a category start inside the pair; at most K - 1 of them, ascending) come first, then the others in order (longest tiles first: the hardware scheduler then fills the last wave with the short single-slot tiles)."""
    bp = cute.make_rmem_tensor(cute.make_layout(8), Int32)
    for i in cutlass.range_constexpr(8):
        bp[i] = Int32(2147483647)
    nb = Int32(0)
    prev = Int32(-1)
    for c in cutlass.range_constexpr(1, 8):
        if c < K:
            st = mNv[2 + c]
            if st < nvo:
                if st % 256 != 0:
                    b = st // 256
                    if b != prev:
                        for i in cutlass.range_constexpr(7):
                            if i == nb:
                                bp[i] = b
                        nb = nb + 1
                        prev = b
    r = q
    if q < NPO:
        if q < nb:
            for i in cutlass.range_constexpr(7):
                if i == q:
                    r = bp[i]
        else:
            r = q - nb
            for i in cutlass.range_constexpr(7):
                if bp[i] <= r:
                    r = r + 1
    return r


@cute.jit
def _cat_slot(mNv: cute.Tensor, crow: Int32, nvo: Int32, K: Int32) -> Int32:
    """The owning slot of compacted row ``crow`` (slot-sorted compaction: rows [cst[c], cst[c + 1]) belong to slot c); -1 past the owned rows."""
    sl = Int32(-1)
    if crow < nvo:
        for c in cutlass.range_constexpr(8):
            if c < K:
                if crow >= mNv[2 + c]:
                    sl = Int32(c)
    return sl


@cute.jit
def _seg_count(mNv: cute.Tensor, K: Int32) -> Int32:
    """Dgrad work items: the (pair, slot) segments of the slot-sorted owned rows (slot c's compacted rows [cst[c], cst[c + 1]) cover pairs cst[c] // 256 .. (cst[c + 1] - 1) // 256)."""
    n = Int32(0)
    for c in cutlass.range_constexpr(8):
        if c < K:
            a = mNv[2 + c]
            b = mNv[3 + c]
            if b > a:
                n = n + ((b - 1) // 256 - a // 256 + 1)
    return n


@cute.jit
def _seg_item(q: Int32, mNv: cute.Tensor, K: Int32):
    """Dgrad work item q (slot-major, pairs ascending inside a slot) -> (pair, slot)."""
    pr = Int32(0)
    sl = Int32(0)
    base = Int32(0)
    for c in cutlass.range_constexpr(8):
        if c < K:
            a = mNv[2 + c]
            b = mNv[3 + c]
            if b > a:
                f0 = a // 256
                n = (b - 1) // 256 - f0 + 1
                if q >= base:
                    if q < base + n:
                        pr = f0 + (q - base)
                        sl = Int32(c)
                base = base + n
    return pr, sl


@cute.jit
def _seg_index(pr: Int32, sl: Int32, mNv: cute.Tensor, K: Int32) -> Int32:
    """The dgrad work item of (pair, slot) (inverse of ``_seg_item``)."""
    base = Int32(0)
    res = Int32(0)
    for c in cutlass.range_constexpr(8):
        if c < K:
            a = mNv[2 + c]
            b = mNv[3 + c]
            if c == sl:
                res = base + (pr - a // 256)
            if b > a:
                base = base + ((b - 1) // 256 - a // 256 + 1)
    return res


@cute.jit
def _seg_nsk(
    nsg: Int32, ndt: Int32, skm: Int32, units: Int32, nkb: Int32, FW: cutlass.Constexpr
) -> Int32:
    """SEG dgrad K split from the REAL work: ``nsg`` (pair, slot) segments x ``ndt`` D tiles x s splits over ``units`` co-resident CTA pairs; the fewest rounds x (k-blocks per split x FW + setup), a smaller split unless 3 % cheaper."""
    best = Int32(1 << 24)
    bs = Int32(1)
    for sq in cutlass.range_constexpr(1, 9):
        if sq <= skm:
            rounds = (nsg * ndt * sq + units - 1) // units
            c = rounds * (((nkb + sq - 1) // sq) * FW + 800)
            if c * 100 < best * 97:
                best = c
                bs = Int32(sq)
    return bs


@cute.kernel
def _k_dg(
    tiled_mma: cute.TiledMma,
    tma_a: cpasync.TmaInfo,
    tma_ah: cpasync.TmaInfo,
    tma_b0: cpasync.TmaInfo,
    tma_b1: cpasync.TmaInfo,
    tma_p0: cpasync.TmaInfo,
    tma_p1: cpasync.TmaInfo,
    tma_p2: cpasync.TmaInfo,
    mOut: cute.Tensor,
    mOut2: cute.Tensor,
    mRi: cute.Tensor,
    mPerm: cute.Tensor,
    mNv: cute.Tensor,
    M: Int32,
    D: Int32,
    I: Int32,  # noqa: E741
    K: Int32,
    GR: Int32,
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mZ: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mEo: cute.Tensor,
    mTerm: cute.Tensor,
    mForces: cute.Tensor,
    DS: Int32,
    NTP: Int32,
    e_mode: Int32,
    clamp: Float32,
    TCBK: cutlass.Constexpr,
    TCP: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    NSA: cutlass.Constexpr,
    NSB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PB: cutlass.Constexpr = False,
    KCL: cutlass.Constexpr = 1,
    RS: cutlass.Constexpr = False,
    SKIP: cutlass.Constexpr = False,
    ONE: cutlass.Constexpr = False,
    TA: cutlass.Constexpr = False,
    SEG: cutlass.Constexpr = False,
):
    """dn'[rows, NW columns of D] = sum over the slots k present in the 128-row block of [Q | P]_k [Wg[k] ; Wu[k]]^T, where [Q | P]_k is the fp32 [Q | P] row masked to the rows whose owning slot is k (other rows: exact zero pieces)."""
    NKK = TCBK // 16
    NWS = NW // 2 if TWO else NW
    EARLY = DG_EARLY_ON
    tidx, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bxh, byh, bzh = cute.arch.block_idx()
    gdx, gdy, gdz = cute.arch.grid_dim()
    v = Int32(0)
    npr = gdx
    prh = bxh
    if const_expr(TWO):
        v = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        npr = gdx // 2
        prh = bxh // 2
    NNT = gdy * gdz
    L = prh + npr * (byh + gdy * bzh)
    grp = L // (GR * NNT)
    wl = L - grp * GR * NNT
    gsz = npr - grp * GR
    if gsz > GR:
        gsz = GR
    rb = grp * GR + wl % gsz
    nnz = wl // gsz
    seg_sl = Int32(-1)
    nsplit = gdz
    if const_expr(TWO):
        nvo0 = mNv[1]
        if const_expr(SEG):
            nsg0 = _seg_count(mNv, K)
            nsd = nsg0
            if nsd < 1:
                nsd = Int32(1)
            nsplit = _seg_nsk(nsd, gdy, gdz, GR, 2 * I // TCBK, 100 if NW == 128 else 62)
            qi = L % nsd
            nnz = L // nsd
            spr, ssl = _seg_item(qi, mNv, K)
            if L >= nsg0 * gdy * nsplit:
                spr = (nvo0 + 255) // 256
                nnz = Int32(0)
            seg_sl = ssl
            rb = 2 * spr + v
        else:
            rb = _lpt_pair(rb, mNv, K, (nvo0 + 255) // 256, nvo0)
            rb = 2 * rb + v
    nt = nnz % gdy
    kz = nnz // gdy
    if const_expr(KCL > 1):
        rb = bxh
        nt = byh
        kz = bzh
    m0 = rb * 128
    mp = m0 - v * 128
    _NDT = D // NW
    KBI = I // TCBK
    KB2 = 2 * KBI
    mma_tiler = (256 if TWO else 128, NW, TCBK)

    smem = utils.SmemAllocator()
    bars = smem.allocate_array(Int64, 3 * NSA + 2 * NSB + 4, byte_alignment=8)
    fullB = bars
    freeB = bars + NSB
    splitP = bars + 2 * NSB
    emptyP = bars + 2 * NSB + NSA
    tmemF = bars + 2 * NSB + 2 * NSA
    tmemE = tmemF + 2
    fullQ = tmemF + 4
    sRs = smem.allocate_tensor(Int32, cute.make_layout(128), byte_alignment=16)
    redB = smem.allocate_array(Int64, 1, byte_alignment=8)
    RSR = NW + 4
    sRecv = smem.allocate_tensor(
        Float32, cute.make_layout(128 * RSR if KCL > 1 else 16), byte_alignment=16
    )
    sMk = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    a_lay = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16, NSA)
    aw_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (128, TCBK), BFloat16, NSA)
    ASZ = cute.cosize(a_lay.outer)
    TAC = 4 * NW
    TAS = 3 * (TCBK // 2)
    pA = smem.allocate_array(BFloat16, num_elems=(64 if TA else 3 * ASZ), byte_alignment=1024)
    sA0 = cute.make_tensor(cute.recast_ptr(pA, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer)
    sA1 = cute.make_tensor(
        cute.recast_ptr(pA + ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    sA2 = cute.make_tensor(
        cute.recast_ptr(pA + 2 * ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    wA0 = cute.make_tensor(cute.recast_ptr(pA, swizzle_=aw_lay.inner, dtype=BFloat16), aw_lay.outer)
    wA1 = cute.make_tensor(
        cute.recast_ptr(pA + ASZ, swizzle_=aw_lay.inner, dtype=BFloat16), aw_lay.outer
    )
    wA2 = cute.make_tensor(
        cute.recast_ptr(pA + 2 * ASZ, swizzle_=aw_lay.inner, dtype=BFloat16), aw_lay.outer
    )
    b_lay = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, NSA)
    bw_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), BFloat16, NSA)
    BSZ = cute.cosize(b_lay.outer)
    pB = smem.allocate_array(BFloat16, num_elems=3 * BSZ, byte_alignment=1024)
    sB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer)
    sB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    sB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    wB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer)
    wB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer
    )
    wB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer
    )
    pFa = smem.allocate_array(Float32, num_elems=NSB * 128 * TCBK, byte_alignment=1024)
    pFb = smem.allocate_array(
        Float32, num_elems=(16 if PB else NSB * NWS * TCBK), byte_alignment=1024
    )
    fa_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (128, TCBK), Float32, NSB)
    fb_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), Float32, NSB)
    sFa = cute.make_tensor(cute.recast_ptr(pFa, swizzle_=fa_lay.inner, dtype=Float32), fa_lay.outer)
    sFb = cute.make_tensor(cute.recast_ptr(pFb, swizzle_=fb_lay.inner, dtype=Float32), fb_lay.outer)

    if const_expr(EARLY):
        if warp == 4:
            cpasync.prefetch_descriptor(tma_a.atom)
            cpasync.prefetch_descriptor(tma_b0.atom)
            cpasync.prefetch_descriptor(tma_b1.atom)
        if warp == 0:
            with cute.arch.elect_one():
                for st in cutlass.range_constexpr(NSB):
                    cute.arch.mbarrier_init(fullB + st, 1)
                    cute.arch.mbarrier_init(freeB + st, 8)
                for st in cutlass.range_constexpr(NSA):
                    cute.arch.mbarrier_init(splitP + st, 8 * (2 if TWO else 1))
                    cute.arch.mbarrier_init(emptyP + st, 1)
                    if const_expr(PB):
                        cute.arch.mbarrier_init(fullQ + st, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(tmemF + b, 1)
                    cute.arch.mbarrier_init(tmemE + b, 128 * (2 if TWO else 1))
                if const_expr(KCL > 1):
                    cute.arch.mbarrier_init(redB, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(redB, 128 * NW * 4)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if const_expr(TWO or KCL > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=DG_THREADS)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_bar, is_two_cta=TWO)
        tmem.allocate(512 if TA else 4 * NW)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()
    cute.arch.griddepcontrol_wait()
    nvo = mNv[1]
    if const_expr(SEG):
        if bxh == 0 and byh == 0 and bzh == 0 and tidx == 0:
            mNv[15] = nsplit
    nact = (nvo + 127) // 128
    if const_expr(TWO):
        nact = (nvo + 255) // 256
    aidx = rb
    if const_expr(TWO):
        aidx = rb // 2
    if aidx < nact:
        if warp == 4 and not EARLY:
            cpasync.prefetch_descriptor(tma_a.atom)
            cpasync.prefetch_descriptor(tma_b0.atom)
            cpasync.prefetch_descriptor(tma_b1.atom)
        if warp == 0 and not EARLY:
            with cute.arch.elect_one():
                for st in cutlass.range_constexpr(NSB):
                    cute.arch.mbarrier_init(fullB + st, 1)
                    cute.arch.mbarrier_init(freeB + st, 8)
                for st in cutlass.range_constexpr(NSA):
                    cute.arch.mbarrier_init(splitP + st, 8 * (2 if TWO else 1))
                    cute.arch.mbarrier_init(emptyP + st, 1)
                    if const_expr(PB):
                        cute.arch.mbarrier_init(fullQ + st, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(tmemF + b, 1)
                    cute.arch.mbarrier_init(tmemE + b, 128 * (2 if TWO else 1))
                if const_expr(KCL > 1):
                    cute.arch.mbarrier_init(redB, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(redB, 128 * NW * 4)
        if const_expr(ONE):
            if tidx == 0:
                sMk[0] = _cat_slot(mNv, Int32(0), nvo, K)
        else:
            if warp < 4:
                r_ = m0 + tidx
                sl = _cat_slot(mNv, r_, nvo, K)
                sRs[tidx] = sl
                bit = Int32(0)
                if sl >= 0:
                    bit = Int32(1) << sl
                for lb in cutlass.range_constexpr(5):
                    bit = bit | cute.arch.shuffle_sync_bfly(bit, offset=16 >> lb)
                if tidx % 32 == 0:
                    sMk[tidx // 32] = bit
            if const_expr(TWO):
                if warp >= 6:
                    if warp < 10:
                        r2 = mp + (1 - v) * 128 + (tidx - 192)
                        sl2 = _cat_slot(mNv, r2, nvo, K)
                        bit2 = Int32(0)
                        if sl2 >= 0:
                            bit2 = Int32(1) << sl2
                        for lb in cutlass.range_constexpr(5):
                            bit2 = bit2 | cute.arch.shuffle_sync_bfly(bit2, offset=16 >> lb)
                        if tidx % 32 == 0:
                            sMk[4 + (tidx - 192) // 32] = bit2
            else:
                if warp == 6:
                    if tidx % 32 == 0:
                        for q in cutlass.range_constexpr(4):
                            sMk[4 + q] = Int32(0)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        owner = Int32(-1)
        mask = Int32(0)
        nsl = Int32(0)
        if const_expr(ONE):
            owner = sMk[0]
            if owner >= 0:
                mask = Int32(1) << owner
                nsl = Int32(1)
        else:
            mask = sMk[0] | sMk[1] | sMk[2] | sMk[3] | sMk[4] | sMk[5] | sMk[6] | sMk[7]
            for k in cutlass.range_constexpr(8):
                if (mask >> k) & Int32(1) != 0:
                    nsl = nsl + Int32(1)
            if const_expr(SEG):
                mask = Int32(1) << seg_sl
                nsl = Int32(1)
        nkt = nsl * KB2
        j0 = (nkt * kz) // nsplit
        nkb = (nkt * (kz + 1)) // nsplit - j0

        if const_expr(not EARLY):
            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=DG_THREADS)
            tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_bar, is_two_cta=TWO)
            tmem.allocate(512 if TA else 4 * NW)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4))

        gA = cute.local_tile(tma_a.tma_tensor, (128, TCBK), (rb, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFa, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        if const_expr(SKIP):
            hSa = cute.local_tile(sFa, (64, TCBK, NSB), (0, 0, 0))
            hGa = cute.local_tile(tma_ah.tma_tensor, (64, TCBK), (m0 // 64, None))
            tHsA, tHgA = cpasync.tma_partition(
                tma_ah.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(hSa, 0, 2),
                cute.group_modes(hGa, 0, 2),
            )
        gB0 = cute.local_tile(tma_b0.tma_tensor, (NWS, TCBK), (None, None))
        gB1 = cute.local_tile(tma_b1.tma_tensor, (NWS, TCBK), (None, None))
        tBsB0, tBgB0 = cpasync.tma_partition(
            tma_b0.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFb, 0, 2),
            cute.group_modes(gB0, 0, 2),
        )
        tBsB1, tBgB1 = cpasync.tma_partition(
            tma_b1.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFb, 0, 2),
            cute.group_modes(gB1, 0, 2),
        )

        if const_expr(not EARLY):
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        cute.arch.griddepcontrol_launch_dependents()

        TX = (128 + (0 if PB else NWS)) * TCBK * 4
        brow = Int32(0)
        if const_expr(TWO):
            brow = nt * 2 + v
        else:
            brow = nt
        BPS = D // NWS
        if warp == 4:
            cute.arch.setmaxregister_decrease(DG_REG_LO)
            if const_expr(PB):
                gP0 = cute.local_tile(tma_p0.tma_tensor, (NWS, TCBK), (None, None))
                gP1 = cute.local_tile(tma_p1.tma_tensor, (NWS, TCBK), (None, None))
                gP2 = cute.local_tile(tma_p2.tma_tensor, (NWS, TCBK), (None, None))
                tPsP0, tPgP0 = cpasync.tma_partition(
                    tma_p0.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(wB0, 0, 2),
                    cute.group_modes(gP0, 0, 2),
                )
                tPsP1, tPgP1 = cpasync.tma_partition(
                    tma_p1.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(wB1, 0, 2),
                    cute.group_modes(gP1, 0, 2),
                )
                tPsP2, tPgP2 = cpasync.tma_partition(
                    tma_p2.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(wB2, 0, 2),
                    cute.group_modes(gP2, 0, 2),
                )
            _ahq = Int32(0)
            if const_expr(SKIP):
                if nvo - m0 <= 64:
                    _ahq = Int32(1)
            for j in cutlass.range(nkb):
                st = j % NSB
                if j >= NSB:
                    cute.arch.mbarrier_wait(freeB + st, ((j // NSB) - 1) % 2)
                si = (j0 + j) // KB2
                kb = (j0 + j) - si * KB2
                slot = owner
                if const_expr(not ONE):
                    slot = _nth_slot(mask, si)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(fullB + st, TX)
                cute.copy(tma_a.atom, tAgA[(None, kb)], tAsA[(None, st)], tma_bar_ptr=fullB + st)
                if const_expr(PB):
                    sq = j % NSA
                    if j >= NSA:
                        cute.arch.mbarrier_wait(emptyP + sq, 1 - (j // NSA) % 2)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullQ + sq, 3 * NWS * TCBK * 2)
                    gu = Int32(0)
                    kbq = kb
                    if kb >= KBI:
                        gu = Int32(1)
                        kbq = kb - KBI
                    prt = (2 * slot + gu) * BPS + brow
                    cute.copy(
                        tma_p0.atom,
                        tPgP0[(None, prt, kbq)],
                        tPsP0[(None, sq)],
                        tma_bar_ptr=fullQ + sq,
                    )
                    cute.copy(
                        tma_p1.atom,
                        tPgP1[(None, prt, kbq)],
                        tPsP1[(None, sq)],
                        tma_bar_ptr=fullQ + sq,
                    )
                    cute.copy(
                        tma_p2.atom,
                        tPgP2[(None, prt, kbq)],
                        tPsP2[(None, sq)],
                        tma_bar_ptr=fullQ + sq,
                    )
                elif kb < KBI:
                    cute.copy(
                        tma_b0.atom,
                        tBgB0[(None, slot * BPS + brow, kb)],
                        tBsB0[(None, st)],
                        tma_bar_ptr=fullB + st,
                    )
                else:
                    cute.copy(tma_b1.atom, tBgB1[(None, slot * BPS + brow, kb - KBI)], tBsB1[(None, st)],
                              tma_bar_ptr=fullB + st)  # fmt: skip
        if warp == 5:
            cute.arch.setmaxregister_decrease(DG_REG_LO)
            tCrA0 = tiled_mma.make_fragment_A(sA0)
            tCrA1 = tiled_mma.make_fragment_A(sA1)
            tCrA2 = tiled_mma.make_fragment_A(sA2)
            fat = None
            if const_expr(TA):
                fat = tiled_mma.make_fragment_A(
                    sm100_utils.make_smem_layout_a(tiled_mma, (128, NW, 16), BFloat16, 1).outer
                ).layout
            tCrB0 = tiled_mma.make_fragment_B(sB0)
            tCrB1 = tiled_mma.make_fragment_B(sB1)
            tCrB2 = tiled_mma.make_fragment_B(sB2)
            nmma = nkb
            if const_expr(TWO):
                if v != 0:
                    nmma = Int32(0)
            for j in cutlass.range(nmma):
                sa = j % NSA
                pa = (j // NSA) % 2
                c = j // TCP
                b = c % 2
                cont = (j % TCP) != 0
                if j % TCP == 0:
                    if c >= 2:
                        cute.arch.mbarrier_wait(tmemE + b, ((c // 2) - 1) % 2)
                cute.arch.mbarrier_wait(splitP + sa, pa)
                accm = tCtAcc[(None, None, None, b * 2)]
                accc = tCtAcc[(None, None, None, b * 2 + 1)]
                for kk in cutlass.range_constexpr(NKK):
                    crd = (None, None, kk, sa)
                    if const_expr(kk == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, cont)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    if const_expr(TA):
                        acol = TAC + sa * TAS + kk * 8
                        xA0 = cute.make_tensor(
                            cute.recast_ptr(tmem_ptr + acol, dtype=BFloat16), fat
                        )
                        xA1 = cute.make_tensor(
                            cute.recast_ptr(tmem_ptr + (acol + TCBK // 2), dtype=BFloat16), fat
                        )
                        xA2 = cute.make_tensor(
                            cute.recast_ptr(tmem_ptr + (acol + TCBK), dtype=BFloat16), fat
                        )
                        cra = (None, None, 0, 0)
                        cute.gemm(tiled_mma, accc, xA2[cra], tCrB0[crd], accc)
                        cute.gemm(tiled_mma, accm, xA0[cra], tCrB0[crd], accm)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(tiled_mma, accc, xA0[cra], tCrB2[crd], accc)
                        cute.gemm(tiled_mma, accc, xA1[cra], tCrB1[crd], accc)
                        cute.gemm(tiled_mma, accc, xA1[cra], tCrB0[crd], accc)
                        cute.gemm(tiled_mma, accc, xA0[cra], tCrB1[crd], accc)
                    else:
                        cute.gemm(tiled_mma, accc, tCrA2[crd], tCrB0[crd], accc)
                        cute.gemm(tiled_mma, accm, tCrA0[crd], tCrB0[crd], accm)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB2[crd], accc)
                        cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB1[crd], accc)
                        cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB0[crd], accc)
                        cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB1[crd], accc)
                if const_expr(TWO):
                    with cute.arch.elect_one():
                        tcgen05.commit(emptyP + sa, 3, tcgen05.CtaGroup.TWO)
                    if (j % TCP == TCP - 1) or (j == nkb - 1):
                        with cute.arch.elect_one():
                            tcgen05.commit(tmemF + b, 3, tcgen05.CtaGroup.TWO)
                else:
                    with cute.arch.elect_one():
                        tcgen05.commit(emptyP + sa, None, tcgen05.CtaGroup.ONE)
                    if (j % TCP == TCP - 1) or (j == nkb - 1):
                        with cute.arch.elect_one():
                            tcgen05.commit(tmemF + b, None, tcgen05.CtaGroup.ONE)
        if warp >= 6:
            cute.arch.setmaxregister_decrease(DG_REG_LO)
            if const_expr(RS):
                if warp >= 14:
                    _rsum_warp(
                        mPart,
                        mBd,
                        mRi,
                        mZ,
                        mEmean,
                        mEstd,
                        mErefs,
                        mEo,
                        mTerm,
                        mForces,
                        M,
                        K,
                        DS,
                        NTP,
                        e_mode,
                        clamp,
                        2 * (bxh + gdx * (byh + gdy * bzh)) + warp - 14,
                        2 * gdx * gdy * gdz,
                    )
            if const_expr(PB):
                if warp < 14:
                    sidp = tidx - 192
                    atom32p = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
                    )
                    atom16p = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
                    )
                    thr_lp = cute.make_layout(
                        (256 // (TCBK // 8), TCBK // 8), stride=(TCBK // 8, 1)
                    )
                    val_lp = cute.make_layout((1, 8))
                    xsp = cute.make_tiled_copy_tv(atom32p, thr_lp, val_lp).get_slice(sidp)
                    ysp = cute.make_tiled_copy_tv(atom16p, thr_lp, val_lp).get_slice(sidp)
                    tSrcP = xsp.partition_S(sFa)
                    tP0 = ysp.partition_D(wA0)
                    tP1 = ysp.partition_D(wA1)
                    tP2 = ysp.partition_D(wA2)
                    NGP = cute.size(tSrcP.shape[1])
                    NKP = cute.size(tSrcP.shape[2])
                    RPGP = 256 // (TCBK // 8)
                    rsp = cute.make_rmem_tensor(cute.make_layout(NGP), Int32)
                    if const_expr(not ONE):
                        for m_ in cutlass.range_constexpr(NGP):
                            rsp[m_] = sRs[m_ * RPGP + sidp // (TCBK // 8)]
                    rbp = cute.make_rmem_tensor(cute.make_layout(8 * NGP * NKP), Float32)
                    uhp = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    ump = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    ulp = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    b2p = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                    w2p = cute.recast_tensor(b2p, Int32)
                    for j in cutlass.range(nkb):
                        st = j % NSB
                        sa = j % NSA
                        slot = owner
                        if const_expr(not ONE):
                            slot = _nth_slot(mask, (j0 + j) // KB2)
                        cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                        if j >= NSA:
                            cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                        for m_ in cutlass.range_constexpr(NGP):
                            for k_ in cutlass.range_constexpr(NKP):
                                cute.autovec_copy(
                                    tSrcP[None, m_, k_, st],
                                    cute.local_tile(rbp, (8,), (m_ * NKP + k_,)),
                                )
                        for m_ in cutlass.range_constexpr(NGP):
                            for k_ in cutlass.range_constexpr(NKP):
                                gi = m_ * NKP + k_
                                if const_expr(not ONE):
                                    if rsp[m_] != slot:
                                        for q in cutlass.range_constexpr(8):
                                            rbp[gi * 8 + q] = Float32(0.0)
                                for q in cutlass.range_constexpr(4):
                                    uhp[q] = _cvt2(
                                        cute.local_tile(rbp, (2,), (gi * 4 + q,)), b2p, w2p
                                    )
                                    ump[q] = _cvt2(
                                        cute.local_tile(rbp, (2,), (gi * 4 + q,)), b2p, w2p
                                    )
                                    ulp[q] = _cvt2_last(
                                        cute.local_tile(rbp, (2,), (gi * 4 + q,)), b2p, w2p
                                    )
                                cute.autovec_copy(
                                    cute.recast_tensor(uhp, BFloat16), tP0[None, m_, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(ump, BFloat16), tP1[None, m_, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(ulp, BFloat16), tP2[None, m_, k_, sa]
                                )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        cute.arch.mbarrier_wait(fullQ + sa, (j // NSA) % 2)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(freeB + st)
                            cute.arch.mbarrier_arrive(splitP + sa, 0)
            else:
                isA = warp < 10
                sid_ = tidx - 192
                if not isA:
                    sid_ = tidx - 320
                atom32 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
                )
                atom16 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
                )
                thr_l = cute.make_layout((128 // (TCBK // 8), TCBK // 8), stride=(TCBK // 8, 1))
                val_l = cute.make_layout((1, 8))
                v8f = cute.make_tiled_copy_tv(atom32, thr_l, val_l)
                v8h = cute.make_tiled_copy_tv(atom16, thr_l, val_l)
                xs = v8f.get_slice(sid_)
                ys = v8h.get_slice(sid_)
                _r8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                uh = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                um = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                ul = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                b2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                w2 = cute.recast_tensor(b2, Int32)
                rs = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                RPG = 128 // (TCBK // 8)
                if const_expr(not ONE):
                    for m_ in cutlass.range_constexpr(128 // RPG):
                        rs[m_] = sRs[m_ * RPG + sid_ // (TCBK // 8)]
                ngl = 128 // RPG
                if const_expr(SKIP):
                    ngl = (nvo - m0 + Int32(RPG - 1)) // Int32(RPG)
                    if nvo <= m0:
                        ngl = Int32(0)
                if isA:
                    if const_expr(TA):
                        tl = (warp % 4) * 32 + tidx % 32
                        rowc = cute.make_tiled_copy_tv(atom32, cute.make_layout((128, 1), stride=(1, 1)),
                                                       cute.make_layout((1, TCBK), stride=(1, 1)))  # fmt: skip
                        tSrcT = rowc.get_slice(tl).partition_S(sFa)
                        rv = cute.make_rmem_tensor(cute.make_layout(TCBK), Float32)
                        st_atom = cute.make_copy_atom(
                            tcgen05.St32x32bOp(tcgen05.Repetition.x16), Float32
                        )
                        a_epi0 = cute.zipped_divide(
                            tCtAcc[(None, None, None, 0)], ((128, TCBK // 2),)
                        )
                        tiled_st = tcgen05.make_tmem_copy(st_atom, a_epi0[(None, 0)])
                        thr_st = tiled_st.get_slice(tl)
                        thr_mma0 = tiled_mma.get_slice(0)
                        cref = cute.zipped_divide(thr_mma0.partition_C(cute.make_identity_tensor((128, NW))),
                                                  ((128, TCBK // 2),))  # fmt: skip
                        rS = cute.make_rmem_tensor(
                            thr_st.partition_S(cref)[(None, None, 0)].shape, Float32
                        )
                        rSi = cute.recast_tensor(rS, Int32)
                        live = Int32(0)
                        if m0 + tl < nvo:
                            live = Int32(1)
                        if const_expr(SKIP):
                            if nvo - m0 <= 64:
                                if tl >= 64:
                                    live = Int32(0)
                        rsl = Int32(-1)
                        if const_expr(not ONE):
                            rsl = sRs[tl]
                        for j in cutlass.range(nkb):
                            st = j % NSB
                            sa = j % NSA
                            slot = owner
                            if const_expr(not ONE):
                                slot = _nth_slot(mask, (j0 + j) // KB2)
                            cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                            if j >= NSA:
                                cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                            use = live
                            if const_expr(not ONE):
                                if rsl != slot:
                                    use = Int32(0)
                            if use != 0:
                                cute.autovec_copy(tSrcT[None, 0, 0, st], rv)
                            else:
                                for q in cutlass.range_constexpr(TCBK):
                                    rv[q] = Float32(0.0)
                            dA = thr_st.partition_D(cute.zipped_divide(
                                cute.make_tensor(tmem_ptr + (TAC + sa * TAS), tCtAcc[(None, None, None, 0)].layout),
                                ((128, TCBK // 2),)))  # fmt: skip
                            for p in cutlass.range_constexpr(3):
                                for i in cutlass.range_constexpr(TCBK // 2):
                                    if const_expr(p < 2):
                                        rSi[i] = _cvt2(cute.local_tile(rv, (2,), (i,)), b2, w2)
                                    else:
                                        rSi[i] = _cvt2_last(cute.local_tile(rv, (2,), (i,)), b2, w2)
                                cute.copy(tiled_st, rS, dA[(None, None, p)])
                            cute.arch.fence_view_async_tmem_store()
                            cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(freeB + st)
                                cute.arch.mbarrier_arrive(splitP + sa)
                    else:
                        tSrc = xs.partition_S(sFa)
                        tD0 = ys.partition_D(wA0)
                        tD1 = ys.partition_D(wA1)
                        tD2 = ys.partition_D(wA2)
                        NGA = cute.size(tSrc.shape[1]) - (1 if TWO else 0)
                        NKA = cute.size(tSrc.shape[2])
                        rbig = cute.make_rmem_tensor(cute.make_layout(8 * NGA * NKA), Float32)
                        for j in cutlass.range(nkb):
                            st = j % NSB
                            sa = j % NSA
                            slot = owner
                            if const_expr(not ONE):
                                slot = _nth_slot(mask, (j0 + j) // KB2)
                            cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                            if j >= NSA:
                                cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                            if ngl >= NGA:
                                for m_ in cutlass.range_constexpr(NGA):
                                    for k_ in cutlass.range_constexpr(NKA):
                                        cute.autovec_copy(tSrc[None, m_, k_, st],
                                                          cute.local_tile(rbig, (8,), (m_ * NKA + k_,)))  # fmt: skip
                                for m_ in cutlass.range_constexpr(NGA):
                                    for k_ in cutlass.range_constexpr(NKA):
                                        gi = m_ * NKA + k_
                                        if const_expr(not ONE):
                                            if rs[m_] != slot:
                                                for q in cutlass.range_constexpr(8):
                                                    rbig[gi * 8 + q] = Float32(0.0)
                                        for q in cutlass.range_constexpr(4):
                                            uh[q] = _cvt2(
                                                cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                            )
                                            um[q] = _cvt2(
                                                cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                            )
                                            ul[q] = _cvt2_last(
                                                cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                            )
                                        cute.autovec_copy(
                                            cute.recast_tensor(uh, BFloat16), tD0[None, m_, k_, sa]
                                        )
                                        cute.autovec_copy(
                                            cute.recast_tensor(um, BFloat16), tD1[None, m_, k_, sa]
                                        )
                                        cute.autovec_copy(
                                            cute.recast_tensor(ul, BFloat16), tD2[None, m_, k_, sa]
                                        )
                            else:
                                for m_ in cutlass.range_constexpr(NGA):
                                    if m_ < ngl:
                                        for k_ in cutlass.range_constexpr(NKA):
                                            cute.autovec_copy(tSrc[None, m_, k_, st],
                                                              cute.local_tile(rbig, (8,), (m_ * NKA + k_,)))  # fmt: skip
                                for m_ in cutlass.range_constexpr(NGA):
                                    if m_ < ngl:
                                        for k_ in cutlass.range_constexpr(NKA):
                                            gi = m_ * NKA + k_
                                            if const_expr(not ONE):
                                                if rs[m_] != slot:
                                                    for q in cutlass.range_constexpr(8):
                                                        rbig[gi * 8 + q] = Float32(0.0)
                                            for q in cutlass.range_constexpr(4):
                                                uh[q] = _cvt2(
                                                    cute.local_tile(rbig, (2,), (gi * 4 + q,)),
                                                    b2,
                                                    w2,
                                                )
                                                um[q] = _cvt2(
                                                    cute.local_tile(rbig, (2,), (gi * 4 + q,)),
                                                    b2,
                                                    w2,
                                                )
                                                ul[q] = _cvt2_last(
                                                    cute.local_tile(rbig, (2,), (gi * 4 + q,)),
                                                    b2,
                                                    w2,
                                                )
                                            cute.autovec_copy(
                                                cute.recast_tensor(uh, BFloat16),
                                                tD0[None, m_, k_, sa],
                                            )
                                            cute.autovec_copy(
                                                cute.recast_tensor(um, BFloat16),
                                                tD1[None, m_, k_, sa],
                                            )
                                            cute.autovec_copy(
                                                cute.recast_tensor(ul, BFloat16),
                                                tD2[None, m_, k_, sa],
                                            )
                            cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(freeB + st)
                                cute.arch.mbarrier_arrive(splitP + sa, 0)
                elif warp < 14:
                    tSrc = xs.partition_S(sFb)
                    tD0 = ys.partition_D(wB0)
                    tD1 = ys.partition_D(wB1)
                    tD2 = ys.partition_D(wB2)
                    tSrcA = xs.partition_S(sFa)
                    tDA0 = ys.partition_D(wA0)
                    tDA1 = ys.partition_D(wA1)
                    tDA2 = ys.partition_D(wA2)
                    MA = cute.size(tSrcA.shape[1]) - 1
                    NKA2 = cute.size(tSrcA.shape[2])
                    NGB = cute.size(tSrc.shape[1])
                    NKB = cute.size(tSrc.shape[2])
                    OFB = NKA2 if TWO else 0
                    rbig = cute.make_rmem_tensor(cute.make_layout(8 * (OFB + NGB * NKB)), Float32)
                    for j in cutlass.range(nkb):
                        st = j % NSB
                        sa = j % NSA
                        cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                        if j >= NSA:
                            cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                        if const_expr(TWO):
                            for k_ in cutlass.range_constexpr(NKA2):
                                cute.autovec_copy(
                                    tSrcA[None, MA, k_, st], cute.local_tile(rbig, (8,), (k_,))
                                )
                        if const_expr(not PB):
                            for m_ in cutlass.range_constexpr(NGB):
                                for k_ in cutlass.range_constexpr(NKB):
                                    cute.autovec_copy(tSrc[None, m_, k_, st],
                                                      cute.local_tile(rbig, (8,), (OFB + m_ * NKB + k_,)))  # fmt: skip
                        if const_expr(TWO):
                            slot = owner
                            if const_expr(not ONE):
                                slot = _nth_slot(mask, (j0 + j) // KB2)
                            for k_ in cutlass.range_constexpr(NKA2):
                                if const_expr(not ONE):
                                    if rs[MA] != slot:
                                        for q in cutlass.range_constexpr(8):
                                            rbig[k_ * 8 + q] = Float32(0.0)
                                for q in cutlass.range_constexpr(4):
                                    uh[q] = _cvt2(
                                        cute.local_tile(rbig, (2,), (k_ * 4 + q,)), b2, w2
                                    )
                                    um[q] = _cvt2(
                                        cute.local_tile(rbig, (2,), (k_ * 4 + q,)), b2, w2
                                    )
                                    ul[q] = _cvt2_last(
                                        cute.local_tile(rbig, (2,), (k_ * 4 + q,)), b2, w2
                                    )
                                cute.autovec_copy(
                                    cute.recast_tensor(uh, BFloat16), tDA0[None, MA, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(um, BFloat16), tDA1[None, MA, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(ul, BFloat16), tDA2[None, MA, k_, sa]
                                )
                        if const_expr(not PB):
                            for m_ in cutlass.range_constexpr(NGB):
                                for k_ in cutlass.range_constexpr(NKB):
                                    gi = OFB + m_ * NKB + k_
                                    for q in cutlass.range_constexpr(4):
                                        uh[q] = _cvt2(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                        um[q] = _cvt2(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                        ul[q] = _cvt2_last(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                    cute.autovec_copy(
                                        cute.recast_tensor(uh, BFloat16), tD0[None, m_, k_, sa]
                                    )
                                    cute.autovec_copy(
                                        cute.recast_tensor(um, BFloat16), tD1[None, m_, k_, sa]
                                    )
                                    cute.autovec_copy(
                                        cute.recast_tensor(ul, BFloat16), tD2[None, m_, k_, sa]
                                    )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(freeB + st)
                            if const_expr(TWO):
                                cute.arch.mbarrier_arrive(splitP + sa, 0)
                            else:
                                cute.arch.mbarrier_arrive(splitP + sa)
        if warp < 4:
            cute.arch.setmaxregister_increase(DG_REG_HI)
            R = cute.make_rmem_tensor(cute.make_layout(NW), Float32)
            for i in cutlass.range_constexpr(NW):
                R[i] = Float32(0.0)
            CW = 16 if NW == 128 else 32
            epi_tiler = ((128, CW),)
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if CW == 16 else tcgen05.Repetition.x32),
                Float32,
            )
            acc_epi0 = cute.zipped_divide(tCtAcc[(None, None, None, 0)], epi_tiler)
            tiled_ld = tcgen05.make_tmem_copy(ld_atom, acc_epi0[(None, 0)])
            thr_ld = tiled_ld.get_slice(tidx)
            thr_mma = tiled_mma.get_slice(v)
            gref = cute.make_tensor(mOut.iterator, cute.make_layout((128, NW), stride=(NW, 1)))
            gref_epi = cute.zipped_divide(thr_mma.partition_C(gref), epi_tiler)
            tRg = thr_ld.partition_D(gref_epi)
            frag0 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag1 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag2 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag3 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag = (frag0, frag1, frag2, frag3)
            nch = (nkb + TCP - 1) // TCP
            for cp in cutlass.range(nch):
                _promote(tiled_ld, thr_ld, tCtAcc, frag, R, tmemF + cp % 2, tmemE + cp % 2, (cp // 2) % 2, cp % 2, NW,
                         epi_tiler, CW, TWO)  # fmt: skip
            if const_expr(KCL > 1):
                RPK = 128 // KCL
                CPT = NW // KCL
                kr = kz % KCL
                kc = kz // KCL
                dst_r = tidx // RPK
                ds_atom = cute.make_copy_atom(
                    cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128
                )
                sval = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rbar = cute.arch.map_dsmem_ptr(redB, dst_r)
                for q in cutlass.range_constexpr(NW // 4):
                    for e in cutlass.range_constexpr(4):
                        sval[e] = R[q * 4 + e]
                    off = cute.assume(((kr * RPK + tidx % RPK) * RSR + q * 4), divby=4)
                    dst = cute.make_tensor(
                        cute.arch.map_dsmem_ptr(sRecv.iterator + off, dst_r), cute.make_layout(4)
                    )
                    cute.copy(ds_atom, sval, dst, mbar_ptr=rbar)
                cute.arch.mbarrier_wait(redB, 0)
                lr = tidx % RPK
                c0 = (tidx // RPK) * CPT
                acc4 = cute.make_rmem_tensor(cute.make_layout(CPT), Float32)
                rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for e in cutlass.range_constexpr(CPT):
                    acc4[e] = Float32(0.0)
                for src in cutlass.range_constexpr(KCL):
                    for q in cutlass.range_constexpr(CPT // 4):
                        cute.autovec_copy(
                            cute.local_tile(sRecv, (4,), (((src * RPK + lr) * RSR + c0) // 4 + q,)),
                            rv,
                        )
                        for e in cutlass.range_constexpr(4):
                            acc4[q * 4 + e] = acc4[q * 4 + e] + rv[e]
                crow2 = m0 + kr * RPK + lr
                if crow2 < nvo:
                    row2 = mPerm[crow2]
                    ov2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    for q in cutlass.range_constexpr(CPT // 4):
                        for e in cutlass.range_constexpr(4):
                            ov2[e] = acc4[q * 4 + e]
                        if kc == 0:
                            cute.autovec_copy(
                                ov2,
                                cute.local_tile(mOut, (4,), ((row2 * D + nt * NW + c0) // 4 + q,)),
                            )
                        else:
                            cute.autovec_copy(
                                ov2,
                                cute.local_tile(
                                    mOut2,
                                    (4,),
                                    (
                                        (row2 * D + nt * NW + c0) // 4
                                        + (kc - 1) * ((M * D) // 4)
                                        + q,
                                    ),
                                ),
                            )
            crow = m0 + tidx
            if const_expr(KCL == 1):
                wrow = Int32(1)
                if const_expr(SEG):
                    if sRs[tidx] != seg_sl:
                        wrow = Int32(0)
                if crow < nvo and wrow != 0:
                    row = mPerm[crow]
                    ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    base4 = (row * D + nt * NW) // 4
                    for q in cutlass.range_constexpr(NW // 4):
                        for e in cutlass.range_constexpr(4):
                            ov[e] = R[q * 4 + e]
                        if kz == 0:
                            cute.autovec_copy(ov, cute.local_tile(mOut, (4,), (base4 + q,)))
                        else:
                            cute.autovec_copy(
                                ov,
                                cute.local_tile(
                                    mOut2, (4,), (base4 + (kz - 1) * ((M * D) // 4) + q,)
                                ),
                            )
    else:
        if const_expr(RS):
            if warp >= 14:
                _rsum_warp(
                    mPart,
                    mBd,
                    mRi,
                    mZ,
                    mEmean,
                    mEstd,
                    mErefs,
                    mEo,
                    mTerm,
                    mForces,
                    M,
                    K,
                    DS,
                    NTP,
                    e_mode,
                    clamp,
                    2 * (bxh + gdx * (byh + gdy * bzh)) + warp - 14,
                    2 * gdx * gdy * gdz,
                )
    if const_expr(EARLY):
        cute.arch.sync_threads()
        if const_expr(TWO):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        tmem.free(tmem_ptr)


@cute.kernel
def _k_dgf(
    tiled_mma: cute.TiledMma,
    tma_a: cpasync.TmaInfo,
    tma_b0: cpasync.TmaInfo,
    tma_b1: cpasync.TmaInfo,
    tma_p0: cpasync.TmaInfo,
    tma_p1: cpasync.TmaInfo,
    tma_p2: cpasync.TmaInfo,
    mOut: cute.Tensor,
    mOut2: cute.Tensor,
    mRi: cute.Tensor,
    mPerm: cute.Tensor,
    mNv: cute.Tensor,
    M: Int32,
    D: Int32,
    I: Int32,  # noqa: E741
    K: Int32,
    GR: Int32,
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mZ: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mEo: cute.Tensor,
    mTerm: cute.Tensor,
    mForces: cute.Tensor,
    DS: Int32,
    NTP: Int32,
    e_mode: Int32,
    clamp: Float32,
    TCBK: cutlass.Constexpr,
    TCP: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    NSA: cutlass.Constexpr,
    NSB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PB: cutlass.Constexpr = False,
    KCL: cutlass.Constexpr = 1,
    RS: cutlass.Constexpr = False,
    FLIP: cutlass.Constexpr = False,
    NKS: cutlass.Constexpr = 2,
    ONE: cutlass.Constexpr = False,
    TA: cutlass.Constexpr = False,
):
    """dn'[rows, NW columns of D] = sum over the slots k present in the 128-row block of [Q | P]_k [Wg[k] ; Wu[k]]^T, where [Q | P]_k is the fp32 [Q | P] row masked to the rows whose owning slot is k (other rows: exact zero pieces)."""
    NKK = TCBK // 16
    NWS = NW // 2 if TWO else NW
    tidx, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bxh, byh, bzh = cute.arch.block_idx()
    gdx, gdy, gdz = cute.arch.grid_dim()
    v = Int32(0)
    npr = gdx
    prh = bxh
    NNT = gdy * gdz
    L = prh + npr * (byh + gdy * bzh)
    grp = L // (GR * NNT)
    wl = L - grp * GR * NNT
    gsz = npr - grp * GR
    if gsz > GR:
        gsz = GR
    rb = grp * GR + wl % gsz
    nnz = wl // gsz
    nt = nnz % gdy
    kz = nnz // gdy
    if const_expr(KCL > 1):
        rb = bxh
        nt = byh
        kz = bzh
    if const_expr(FLIP):
        rb = Int32(0)
        nt = bxh
        kz = bzh
    m0 = rb * 128
    mp = m0 - v * 128
    _NDT = D // NW
    KBI = I // TCBK
    KB2 = 2 * KBI
    mma_tiler = (256 if TWO else 128, NW, TCBK)

    smem = utils.SmemAllocator()
    bars = smem.allocate_array(Int64, 3 * NSA + 2 * NSB + 4, byte_alignment=8)
    fullB = bars
    freeB = bars + NSB
    splitP = bars + 2 * NSB
    emptyP = bars + 2 * NSB + NSA
    tmemF = bars + 2 * NSB + 2 * NSA
    tmemE = tmemF + 2
    fullQ = tmemF + 4
    sRs = smem.allocate_tensor(Int32, cute.make_layout(128), byte_alignment=16)
    redB = smem.allocate_array(Int64, 1, byte_alignment=8)
    RSR = NW + 4
    sRecv = smem.allocate_tensor(
        Float32, cute.make_layout(128 * RSR if KCL > 1 else 16), byte_alignment=16
    )
    sMk = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    a_lay = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16, NSA)
    aw_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (128, TCBK), BFloat16, NSA)
    ASZ = cute.cosize(a_lay.outer)
    TAC = 4 * NW
    TAS = 3 * (TCBK // 2)
    pA = smem.allocate_array(BFloat16, num_elems=(64 if TA else 3 * ASZ), byte_alignment=1024)
    sA0 = cute.make_tensor(cute.recast_ptr(pA, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer)
    sA1 = cute.make_tensor(
        cute.recast_ptr(pA + ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    sA2 = cute.make_tensor(
        cute.recast_ptr(pA + 2 * ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    wA0 = cute.make_tensor(cute.recast_ptr(pA, swizzle_=aw_lay.inner, dtype=BFloat16), aw_lay.outer)
    wA1 = cute.make_tensor(
        cute.recast_ptr(pA + ASZ, swizzle_=aw_lay.inner, dtype=BFloat16), aw_lay.outer
    )
    wA2 = cute.make_tensor(
        cute.recast_ptr(pA + 2 * ASZ, swizzle_=aw_lay.inner, dtype=BFloat16), aw_lay.outer
    )
    b_lay = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, NSA)
    bw_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), BFloat16, NSA)
    BSZ = cute.cosize(b_lay.outer)
    pB = smem.allocate_array(BFloat16, num_elems=3 * BSZ, byte_alignment=1024)
    sB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer)
    sB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    sB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    wB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer)
    wB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer
    )
    wB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer
    )
    pFa = smem.allocate_array(Float32, num_elems=NSB * 128 * TCBK, byte_alignment=1024)
    pFb = smem.allocate_array(
        Float32, num_elems=(16 if PB else NSB * NWS * TCBK), byte_alignment=1024
    )
    fa_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (128, TCBK), Float32, NSB)
    fb_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), Float32, NSB)
    sFa = cute.make_tensor(cute.recast_ptr(pFa, swizzle_=fa_lay.inner, dtype=Float32), fa_lay.outer)
    sFb = cute.make_tensor(cute.recast_ptr(pFb, swizzle_=fb_lay.inner, dtype=Float32), fb_lay.outer)

    EARLY = DGF_EARLY_ON and FLIP and not TWO
    if const_expr(EARLY):
        if warp == 4:
            cpasync.prefetch_descriptor(tma_a.atom)
            cpasync.prefetch_descriptor(tma_b0.atom)
            cpasync.prefetch_descriptor(tma_b1.atom)
        if warp == 0:
            with cute.arch.elect_one():
                for st in cutlass.range_constexpr(NSB):
                    cute.arch.mbarrier_init(fullB + st, 1)
                    cute.arch.mbarrier_init(freeB + st, 8)
                for st in cutlass.range_constexpr(NSA):
                    cute.arch.mbarrier_init(splitP + st, 8 * (2 if TWO else 1))
                    cute.arch.mbarrier_init(emptyP + st, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(tmemF + b, 1)
                    cute.arch.mbarrier_init(tmemE + b, 128 * (2 if TWO else 1))
                if const_expr(KCL > 1):
                    cute.arch.mbarrier_init(redB, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(redB, 128 * NW * 4)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if const_expr(KCL > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=DG_THREADS)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_bar, is_two_cta=TWO)
        tmem.allocate(512 if TA else 4 * NW)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()
    cute.arch.griddepcontrol_wait()
    nvo = mNv[1]
    nact = (nvo + 127) // 128
    aidx = rb
    if const_expr(FLIP):
        qf = bzh // KCL
        m0 = Int32(0)
        nact = Int32(1)
        aidx = Int32(0)
        if nvo > NW:
            m0 = qf * NW
            if m0 >= nvo:
                aidx = Int32(1)
        else:
            if qf >= NKS:
                aidx = Int32(1)
    if aidx < nact:
        if const_expr(not EARLY):
            if warp == 4:
                cpasync.prefetch_descriptor(tma_a.atom)
                cpasync.prefetch_descriptor(tma_b0.atom)
                cpasync.prefetch_descriptor(tma_b1.atom)
            if warp == 0:
                with cute.arch.elect_one():
                    for st in cutlass.range_constexpr(NSB):
                        cute.arch.mbarrier_init(fullB + st, 1)
                        cute.arch.mbarrier_init(freeB + st, 8)
                    for st in cutlass.range_constexpr(NSA):
                        cute.arch.mbarrier_init(splitP + st, 8 * (2 if TWO else 1))
                        cute.arch.mbarrier_init(emptyP + st, 1)
                        if const_expr(PB):
                            cute.arch.mbarrier_init(fullQ + st, 1)
                    for b in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(tmemF + b, 1)
                        cute.arch.mbarrier_init(tmemE + b, 128 * (2 if TWO else 1))
                    if const_expr(KCL > 1):
                        cute.arch.mbarrier_init(redB, 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(redB, 128 * NW * 4)
        if const_expr(ONE):
            if tidx == 0:
                own = Int32(-1)
                if nvo > 0:
                    own = mRi[mPerm[0] * 2 + 1]
                sMk[0] = own
        else:
            if warp < 4:
                r_ = m0 + tidx
                sl = Int32(-1)
                if const_expr(not FLIP):
                    sl = _cat_slot(mNv, r_, nvo, K)
                else:
                    if tidx < NW:
                        sl = _cat_slot(mNv, r_, nvo, K)
                sRs[tidx] = sl
                bit = Int32(0)
                if sl >= 0:
                    bit = Int32(1) << sl
                for lb in cutlass.range_constexpr(5):
                    bit = bit | cute.arch.shuffle_sync_bfly(bit, offset=16 >> lb)
                if tidx % 32 == 0:
                    sMk[tidx // 32] = bit
            if const_expr(TWO):
                if warp >= 6:
                    if warp < 10:
                        r2 = mp + (1 - v) * 128 + (tidx - 192)
                        sl2 = _cat_slot(mNv, r2, nvo, K)
                        bit2 = Int32(0)
                        if sl2 >= 0:
                            bit2 = Int32(1) << sl2
                        for lb in cutlass.range_constexpr(5):
                            bit2 = bit2 | cute.arch.shuffle_sync_bfly(bit2, offset=16 >> lb)
                        if tidx % 32 == 0:
                            sMk[4 + (tidx - 192) // 32] = bit2
            else:
                if warp == 6:
                    if tidx % 32 == 0:
                        for q in cutlass.range_constexpr(4):
                            sMk[4 + q] = Int32(0)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        owner = Int32(-1)
        mask = Int32(0)
        nsl = Int32(0)
        if const_expr(ONE):
            owner = sMk[0]
            if owner >= 0:
                mask = Int32(1) << owner
                nsl = Int32(1)
        else:
            mask = sMk[0] | sMk[1] | sMk[2] | sMk[3] | sMk[4] | sMk[5] | sMk[6] | sMk[7]
            for k in cutlass.range_constexpr(8):
                if (mask >> k) & Int32(1) != 0:
                    nsl = nsl + Int32(1)
        nkt = nsl * KB2
        ksr = kz
        ksz = gdz
        if const_expr(FLIP):
            ksz = Int32(NKS * KCL)
            if nvo > NW:
                ksr = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                ksz = Int32(KCL)
        j0 = (nkt * ksr) // ksz
        nkb = (nkt * (ksr + 1)) // ksz - j0

        if const_expr(not EARLY):
            tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=DG_THREADS)
            tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_bar, is_two_cta=TWO)
            tmem.allocate(512 if TA else 4 * NW)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4))

        gFA0 = cute.local_tile(tma_a.tma_tensor, (128, TCBK), (None, None))
        gFA1 = cute.local_tile(tma_b0.tma_tensor, (128, TCBK), (None, None))
        tFAsA0, tFAgA0 = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFa, 0, 2),
            cute.group_modes(gFA0, 0, 2),
        )
        tFAsA1, tFAgA1 = cpasync.tma_partition(
            tma_b0.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFa, 0, 2),
            cute.group_modes(gFA1, 0, 2),
        )
        gFB = cute.local_tile(tma_b1.tma_tensor, (NWS, TCBK), (m0 // NW, None))
        tFBsB, tFBgB = cpasync.tma_partition(
            tma_b1.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFb, 0, 2),
            cute.group_modes(gFB, 0, 2),
        )
        gA = cute.local_tile(tma_a.tma_tensor, (128, TCBK), (rb, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFa, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        gB0 = cute.local_tile(tma_b0.tma_tensor, (NWS, TCBK), (None, None))
        gB1 = cute.local_tile(tma_b1.tma_tensor, (NWS, TCBK), (None, None))
        tBsB0, tBgB0 = cpasync.tma_partition(
            tma_b0.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFb, 0, 2),
            cute.group_modes(gB0, 0, 2),
        )
        tBsB1, tBgB1 = cpasync.tma_partition(
            tma_b1.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFb, 0, 2),
            cute.group_modes(gB1, 0, 2),
        )

        if const_expr(not EARLY):
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        cute.arch.griddepcontrol_launch_dependents()

        TX = (128 + (0 if PB else NWS)) * TCBK * 4
        brow = Int32(0)
        if const_expr(TWO):
            brow = nt * 2 + v
        else:
            brow = nt
        BPS = D // NWS
        if warp == 4:
            cute.arch.setmaxregister_decrease(DG_REG_LO)
            if const_expr(PB):
                gP0 = cute.local_tile(tma_p0.tma_tensor, (NWS, TCBK), (None, None))
                gP1 = cute.local_tile(tma_p1.tma_tensor, (NWS, TCBK), (None, None))
                gP2 = cute.local_tile(tma_p2.tma_tensor, (NWS, TCBK), (None, None))
                tPsP0, tPgP0 = cpasync.tma_partition(
                    tma_p0.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(wB0, 0, 2),
                    cute.group_modes(gP0, 0, 2),
                )
                tPsP1, tPgP1 = cpasync.tma_partition(
                    tma_p1.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(wB1, 0, 2),
                    cute.group_modes(gP1, 0, 2),
                )
                tPsP2, tPgP2 = cpasync.tma_partition(
                    tma_p2.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(wB2, 0, 2),
                    cute.group_modes(gP2, 0, 2),
                )
            for j in cutlass.range(nkb):
                st = j % NSB
                if j >= NSB:
                    cute.arch.mbarrier_wait(freeB + st, ((j // NSB) - 1) % 2)
                si = (j0 + j) // KB2
                kb = (j0 + j) - si * KB2
                slot = owner
                if const_expr(not ONE):
                    slot = _nth_slot(mask, si)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(fullB + st, TX)
                if const_expr(FLIP):
                    fprt = slot * (D // 128) + nt
                    if kb < KBI:
                        cute.copy(tma_a.atom, tFAgA0[(None, fprt, kb)], tFAsA0[(None, st)],
                                  tma_bar_ptr=fullB + st)  # fmt: skip
                    else:
                        cute.copy(tma_b0.atom, tFAgA1[(None, fprt, kb - KBI)], tFAsA1[(None, st)],
                                  tma_bar_ptr=fullB + st)  # fmt: skip
                    cute.copy(
                        tma_b1.atom, tFBgB[(None, kb)], tFBsB[(None, st)], tma_bar_ptr=fullB + st
                    )
                else:
                    cute.copy(
                        tma_a.atom, tAgA[(None, kb)], tAsA[(None, st)], tma_bar_ptr=fullB + st
                    )
                    if const_expr(PB):
                        sq = j % NSA
                        if j >= NSA:
                            cute.arch.mbarrier_wait(emptyP + sq, 1 - (j // NSA) % 2)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(fullQ + sq, 3 * NWS * TCBK * 2)
                        gu = Int32(0)
                        kbq = kb
                        if kb >= KBI:
                            gu = Int32(1)
                            kbq = kb - KBI
                        prt = (2 * slot + gu) * BPS + brow
                        cute.copy(
                            tma_p0.atom,
                            tPgP0[(None, prt, kbq)],
                            tPsP0[(None, sq)],
                            tma_bar_ptr=fullQ + sq,
                        )
                        cute.copy(
                            tma_p1.atom,
                            tPgP1[(None, prt, kbq)],
                            tPsP1[(None, sq)],
                            tma_bar_ptr=fullQ + sq,
                        )
                        cute.copy(
                            tma_p2.atom,
                            tPgP2[(None, prt, kbq)],
                            tPsP2[(None, sq)],
                            tma_bar_ptr=fullQ + sq,
                        )
                    elif kb < KBI:
                        cute.copy(tma_b0.atom, tBgB0[(None, slot * BPS + brow, kb)], tBsB0[(None, st)],
                                  tma_bar_ptr=fullB + st)  # fmt: skip
                    else:
                        cute.copy(tma_b1.atom, tBgB1[(None, slot * BPS + brow, kb - KBI)], tBsB1[(None, st)],
                                  tma_bar_ptr=fullB + st)  # fmt: skip
        if warp == 5:
            cute.arch.setmaxregister_decrease(DG_REG_LO)
            _tCrA0 = tiled_mma.make_fragment_A(sA0)
            _tCrA1 = tiled_mma.make_fragment_A(sA1)
            _tCrA2 = tiled_mma.make_fragment_A(sA2)
            fat = None
            if const_expr(TA):
                fat = tiled_mma.make_fragment_A(
                    sm100_utils.make_smem_layout_a(tiled_mma, (128, NW, 16), BFloat16, 1).outer
                ).layout
            tCrB0 = tiled_mma.make_fragment_B(sB0)
            tCrB1 = tiled_mma.make_fragment_B(sB1)
            tCrB2 = tiled_mma.make_fragment_B(sB2)
            nmma = nkb
            if const_expr(TWO):
                if v != 0:
                    nmma = Int32(0)
            for j in cutlass.range(nmma):
                sa = j % NSA
                pa = (j // NSA) % 2
                c = j // TCP
                b = c % 2
                cont = (j % TCP) != 0
                if j % TCP == 0:
                    if c >= 2:
                        cute.arch.mbarrier_wait(tmemE + b, ((c // 2) - 1) % 2)
                cute.arch.mbarrier_wait(splitP + sa, pa)
                accm = tCtAcc[(None, None, None, b * 2)]
                accc = tCtAcc[(None, None, None, b * 2 + 1)]
                for kk in cutlass.range_constexpr(NKK):
                    crd = (None, None, kk, sa)
                    if const_expr(kk == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, cont)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    acol = TAC + sa * TAS + kk * 8
                    xA0 = cute.make_tensor(cute.recast_ptr(tmem_ptr + acol, dtype=BFloat16), fat)
                    xA1 = cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + (acol + TCBK // 2), dtype=BFloat16), fat
                    )
                    xA2 = cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + (acol + TCBK), dtype=BFloat16), fat
                    )
                    cra = (None, None, 0, 0)
                    cute.gemm(tiled_mma, accc, xA2[cra], tCrB0[crd], accc)
                    cute.gemm(tiled_mma, accm, xA0[cra], tCrB0[crd], accm)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma, accc, xA0[cra], tCrB2[crd], accc)
                    cute.gemm(tiled_mma, accc, xA1[cra], tCrB1[crd], accc)
                    cute.gemm(tiled_mma, accc, xA1[cra], tCrB0[crd], accc)
                    cute.gemm(tiled_mma, accc, xA0[cra], tCrB1[crd], accc)
                with cute.arch.elect_one():
                    tcgen05.commit(emptyP + sa, None, tcgen05.CtaGroup.ONE)
                if (j % TCP == TCP - 1) or (j == nkb - 1):
                    with cute.arch.elect_one():
                        tcgen05.commit(tmemF + b, None, tcgen05.CtaGroup.ONE)
        if warp >= 6:
            cute.arch.setmaxregister_decrease(DG_REG_LO)
            if const_expr(RS):
                if warp >= 14:
                    _rsum_warp(
                        mPart,
                        mBd,
                        mRi,
                        mZ,
                        mEmean,
                        mEstd,
                        mErefs,
                        mEo,
                        mTerm,
                        mForces,
                        M,
                        K,
                        DS,
                        NTP,
                        e_mode,
                        clamp,
                        2 * (bxh + gdx * (byh + gdy * bzh)) + warp - 14,
                        2 * gdx * gdy * gdz,
                    )
            if const_expr(PB):
                if warp < 14:
                    sidp = tidx - 192
                    atom32p = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
                    )
                    atom16p = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
                    )
                    thr_lp = cute.make_layout(
                        (256 // (TCBK // 8), TCBK // 8), stride=(TCBK // 8, 1)
                    )
                    val_lp = cute.make_layout((1, 8))
                    xsp = cute.make_tiled_copy_tv(atom32p, thr_lp, val_lp).get_slice(sidp)
                    ysp = cute.make_tiled_copy_tv(atom16p, thr_lp, val_lp).get_slice(sidp)
                    tSrcP = xsp.partition_S(sFa)
                    tP0 = ysp.partition_D(wA0)
                    tP1 = ysp.partition_D(wA1)
                    tP2 = ysp.partition_D(wA2)
                    NGP = cute.size(tSrcP.shape[1])
                    NKP = cute.size(tSrcP.shape[2])
                    RPGP = 256 // (TCBK // 8)
                    rsp = cute.make_rmem_tensor(cute.make_layout(NGP), Int32)
                    for m_ in cutlass.range_constexpr(NGP):
                        rsp[m_] = sRs[m_ * RPGP + sidp // (TCBK // 8)]
                    rbp = cute.make_rmem_tensor(cute.make_layout(8 * NGP * NKP), Float32)
                    uhp = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    ump = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    ulp = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    b2p = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                    w2p = cute.recast_tensor(b2p, Int32)
                    for j in cutlass.range(nkb):
                        st = j % NSB
                        sa = j % NSA
                        slot = _nth_slot(mask, (j0 + j) // KB2)
                        cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                        if j >= NSA:
                            cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                        for m_ in cutlass.range_constexpr(NGP):
                            for k_ in cutlass.range_constexpr(NKP):
                                cute.autovec_copy(
                                    tSrcP[None, m_, k_, st],
                                    cute.local_tile(rbp, (8,), (m_ * NKP + k_,)),
                                )
                        for m_ in cutlass.range_constexpr(NGP):
                            for k_ in cutlass.range_constexpr(NKP):
                                gi = m_ * NKP + k_
                                if rsp[m_] != slot:
                                    for q in cutlass.range_constexpr(8):
                                        rbp[gi * 8 + q] = Float32(0.0)
                                for q in cutlass.range_constexpr(4):
                                    uhp[q] = _cvt2(
                                        cute.local_tile(rbp, (2,), (gi * 4 + q,)), b2p, w2p
                                    )
                                    ump[q] = _cvt2(
                                        cute.local_tile(rbp, (2,), (gi * 4 + q,)), b2p, w2p
                                    )
                                    ulp[q] = _cvt2_last(
                                        cute.local_tile(rbp, (2,), (gi * 4 + q,)), b2p, w2p
                                    )
                                cute.autovec_copy(
                                    cute.recast_tensor(uhp, BFloat16), tP0[None, m_, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(ump, BFloat16), tP1[None, m_, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(ulp, BFloat16), tP2[None, m_, k_, sa]
                                )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        cute.arch.mbarrier_wait(fullQ + sa, (j // NSA) % 2)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(freeB + st)
                            if const_expr(TWO):
                                cute.arch.mbarrier_arrive(splitP + sa, 0)
                            else:
                                cute.arch.mbarrier_arrive(splitP + sa)
            else:
                isA = warp < 10
                sid_ = tidx - 192
                if not isA:
                    sid_ = tidx - 320
                atom32 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
                )
                atom16 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
                )
                thr_l = cute.make_layout((128 // (TCBK // 8), TCBK // 8), stride=(TCBK // 8, 1))
                val_l = cute.make_layout((1, 8))
                v8f = cute.make_tiled_copy_tv(atom32, thr_l, val_l)
                v8h = cute.make_tiled_copy_tv(atom16, thr_l, val_l)
                xs = v8f.get_slice(sid_)
                ys = v8h.get_slice(sid_)
                _r8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                uh = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                um = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                ul = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                b2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                w2 = cute.recast_tensor(b2, Int32)
                rs = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                RPG = 128 // (TCBK // 8)
                if const_expr(not ONE):
                    for m_ in cutlass.range_constexpr(128 // RPG):
                        rs[m_] = sRs[m_ * RPG + sid_ // (TCBK // 8)]
                if isA:
                    if const_expr(TA):
                        tl = (warp % 4) * 32 + tidx % 32
                        rowc = cute.make_tiled_copy_tv(atom32, cute.make_layout((128, 1), stride=(1, 1)),
                                                       cute.make_layout((1, TCBK), stride=(1, 1)))  # fmt: skip
                        tSrcT = rowc.get_slice(tl).partition_S(sFa)
                        rv = cute.make_rmem_tensor(cute.make_layout(TCBK), Float32)
                        st_atom = cute.make_copy_atom(
                            tcgen05.St32x32bOp(tcgen05.Repetition.x16), Float32
                        )
                        a_epi0 = cute.zipped_divide(
                            tCtAcc[(None, None, None, 0)], ((128, TCBK // 2),)
                        )
                        tiled_st = tcgen05.make_tmem_copy(st_atom, a_epi0[(None, 0)])
                        thr_st = tiled_st.get_slice(tl)
                        thr_mma0 = tiled_mma.get_slice(0)
                        cref = cute.zipped_divide(thr_mma0.partition_C(cute.make_identity_tensor((128, NW))),
                                                  ((128, TCBK // 2),))  # fmt: skip
                        rS = cute.make_rmem_tensor(
                            thr_st.partition_S(cref)[(None, None, 0)].shape, Float32
                        )
                        rSi = cute.recast_tensor(rS, Int32)
                        for j in cutlass.range(nkb):
                            st = j % NSB
                            sa = j % NSA
                            cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                            if j >= NSA:
                                cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                            cute.autovec_copy(tSrcT[None, 0, 0, st], rv)
                            dA = thr_st.partition_D(cute.zipped_divide(
                                cute.make_tensor(tmem_ptr + (TAC + sa * TAS), tCtAcc[(None, None, None, 0)].layout),
                                ((128, TCBK // 2),)))  # fmt: skip
                            for p in cutlass.range_constexpr(3):
                                for i in cutlass.range_constexpr(TCBK // 2):
                                    if const_expr(p < 2):
                                        rSi[i] = _cvt2(cute.local_tile(rv, (2,), (i,)), b2, w2)
                                    else:
                                        rSi[i] = _cvt2_last(cute.local_tile(rv, (2,), (i,)), b2, w2)
                                cute.copy(tiled_st, rS, dA[(None, None, p)])
                            cute.arch.fence_view_async_tmem_store()
                            cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(freeB + st)
                                cute.arch.mbarrier_arrive(splitP + sa)
                    else:
                        tSrc = xs.partition_S(sFa)
                        tD0 = ys.partition_D(wA0)
                        tD1 = ys.partition_D(wA1)
                        tD2 = ys.partition_D(wA2)
                        NGA = cute.size(tSrc.shape[1]) - (1 if TWO else 0)
                        NKA = cute.size(tSrc.shape[2])
                        rbig = cute.make_rmem_tensor(cute.make_layout(8 * NGA * NKA), Float32)
                        for j in cutlass.range(nkb):
                            st = j % NSB
                            sa = j % NSA
                            slot = owner
                            if const_expr(not ONE):
                                slot = _nth_slot(mask, (j0 + j) // KB2)
                            cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                            if j >= NSA:
                                cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                            for m_ in cutlass.range_constexpr(NGA):
                                for k_ in cutlass.range_constexpr(NKA):
                                    cute.autovec_copy(
                                        tSrc[None, m_, k_, st],
                                        cute.local_tile(rbig, (8,), (m_ * NKA + k_,)),
                                    )
                            for m_ in cutlass.range_constexpr(NGA):
                                for k_ in cutlass.range_constexpr(NKA):
                                    gi = m_ * NKA + k_
                                    if const_expr(not FLIP):
                                        if rs[m_] != slot:
                                            for q in cutlass.range_constexpr(8):
                                                rbig[gi * 8 + q] = Float32(0.0)
                                    for q in cutlass.range_constexpr(4):
                                        uh[q] = _cvt2(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                        um[q] = _cvt2(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                        ul[q] = _cvt2_last(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                    cute.autovec_copy(
                                        cute.recast_tensor(uh, BFloat16), tD0[None, m_, k_, sa]
                                    )
                                    cute.autovec_copy(
                                        cute.recast_tensor(um, BFloat16), tD1[None, m_, k_, sa]
                                    )
                                    cute.autovec_copy(
                                        cute.recast_tensor(ul, BFloat16), tD2[None, m_, k_, sa]
                                    )
                            cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(freeB + st)
                                if const_expr(TWO):
                                    cute.arch.mbarrier_arrive(splitP + sa, 0)
                                else:
                                    cute.arch.mbarrier_arrive(splitP + sa)
                elif warp < 14:
                    tSrc = xs.partition_S(sFb)
                    tD0 = ys.partition_D(wB0)
                    tD1 = ys.partition_D(wB1)
                    tD2 = ys.partition_D(wB2)
                    tSrcA = xs.partition_S(sFa)
                    tDA0 = ys.partition_D(wA0)
                    tDA1 = ys.partition_D(wA1)
                    tDA2 = ys.partition_D(wA2)
                    MA = cute.size(tSrcA.shape[1]) - 1
                    NKA2 = cute.size(tSrcA.shape[2])
                    NGB = cute.size(tSrc.shape[1])
                    NKB = cute.size(tSrc.shape[2])
                    OFB = NKA2 if TWO else 0
                    rbig = cute.make_rmem_tensor(cute.make_layout(8 * (OFB + NGB * NKB)), Float32)
                    for j in cutlass.range(nkb):
                        st = j % NSB
                        sa = j % NSA
                        cute.arch.mbarrier_wait(fullB + st, (j // NSB) % 2)
                        if j >= NSA:
                            cute.arch.mbarrier_wait(emptyP + sa, 1 - (j // NSA) % 2)
                        if const_expr(TWO):
                            for k_ in cutlass.range_constexpr(NKA2):
                                cute.autovec_copy(
                                    tSrcA[None, MA, k_, st], cute.local_tile(rbig, (8,), (k_,))
                                )
                        if const_expr(not PB):
                            for m_ in cutlass.range_constexpr(NGB):
                                for k_ in cutlass.range_constexpr(NKB):
                                    cute.autovec_copy(tSrc[None, m_, k_, st],
                                                      cute.local_tile(rbig, (8,), (OFB + m_ * NKB + k_,)))  # fmt: skip
                        if const_expr(FLIP and not ONE):
                            slot = _nth_slot(mask, (j0 + j) // KB2)
                            for m_ in cutlass.range_constexpr(NGB):
                                if rs[m_] != slot:
                                    for k_ in cutlass.range_constexpr(NKB):
                                        for q in cutlass.range_constexpr(8):
                                            rbig[(OFB + m_ * NKB + k_) * 8 + q] = Float32(0.0)
                        if const_expr(TWO):
                            slot = _nth_slot(mask, (j0 + j) // KB2)
                            for k_ in cutlass.range_constexpr(NKA2):
                                if rs[MA] != slot:
                                    for q in cutlass.range_constexpr(8):
                                        rbig[k_ * 8 + q] = Float32(0.0)
                                for q in cutlass.range_constexpr(4):
                                    uh[q] = _cvt2(
                                        cute.local_tile(rbig, (2,), (k_ * 4 + q,)), b2, w2
                                    )
                                    um[q] = _cvt2(
                                        cute.local_tile(rbig, (2,), (k_ * 4 + q,)), b2, w2
                                    )
                                    ul[q] = _cvt2_last(
                                        cute.local_tile(rbig, (2,), (k_ * 4 + q,)), b2, w2
                                    )
                                cute.autovec_copy(
                                    cute.recast_tensor(uh, BFloat16), tDA0[None, MA, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(um, BFloat16), tDA1[None, MA, k_, sa]
                                )
                                cute.autovec_copy(
                                    cute.recast_tensor(ul, BFloat16), tDA2[None, MA, k_, sa]
                                )
                        if const_expr(not PB):
                            for m_ in cutlass.range_constexpr(NGB):
                                for k_ in cutlass.range_constexpr(NKB):
                                    gi = OFB + m_ * NKB + k_
                                    for q in cutlass.range_constexpr(4):
                                        uh[q] = _cvt2(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                        um[q] = _cvt2(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                        ul[q] = _cvt2_last(
                                            cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2
                                        )
                                    cute.autovec_copy(
                                        cute.recast_tensor(uh, BFloat16), tD0[None, m_, k_, sa]
                                    )
                                    cute.autovec_copy(
                                        cute.recast_tensor(um, BFloat16), tD1[None, m_, k_, sa]
                                    )
                                    cute.autovec_copy(
                                        cute.recast_tensor(ul, BFloat16), tD2[None, m_, k_, sa]
                                    )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(freeB + st)
                            cute.arch.mbarrier_arrive(splitP + sa)
        if warp < 4:
            cute.arch.setmaxregister_increase(DG_REG_HI)
            R = cute.make_rmem_tensor(cute.make_layout(NW), Float32)
            for i in cutlass.range_constexpr(NW):
                R[i] = Float32(0.0)
            CW = 16 if NW == 128 else 32
            epi_tiler = ((128, CW),)
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if CW == 16 else tcgen05.Repetition.x32),
                Float32,
            )
            acc_epi0 = cute.zipped_divide(tCtAcc[(None, None, None, 0)], epi_tiler)
            tiled_ld = tcgen05.make_tmem_copy(ld_atom, acc_epi0[(None, 0)])
            thr_ld = tiled_ld.get_slice(tidx)
            thr_mma = tiled_mma.get_slice(v)
            gref = cute.make_tensor(mOut.iterator, cute.make_layout((128, NW), stride=(NW, 1)))
            gref_epi = cute.zipped_divide(thr_mma.partition_C(gref), epi_tiler)
            tRg = thr_ld.partition_D(gref_epi)
            frag0 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag1 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag2 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag3 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag = (frag0, frag1, frag2, frag3)
            nch = (nkb + TCP - 1) // TCP
            prw = cute.make_rmem_tensor(cute.make_layout(NW // KCL if KCL > 1 else 1), Int32)
            if const_expr(FLIP and KCL > 1):
                c0w = (tidx // (128 // KCL)) * (NW // KCL)
                for e in cutlass.range_constexpr(NW // KCL):
                    prw[e] = Int32(0)
                    if m0 + c0w + e < nvo:
                        prw[e] = mPerm[m0 + c0w + e]
            for cp in cutlass.range(nch):
                _promote(tiled_ld, thr_ld, tCtAcc, frag, R, tmemF + cp % 2, tmemE + cp % 2, (cp // 2) % 2, cp % 2, NW,
                         epi_tiler, CW, TWO)  # fmt: skip
            if const_expr(KCL > 1):
                RPK = 128 // KCL
                CPT = NW // KCL
                dst_r = tidx // RPK
                ds_atom = cute.make_copy_atom(
                    cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128
                )
                sval = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rbar = cute.arch.map_dsmem_ptr(redB, dst_r)
                kr = kz
                if const_expr(FLIP):
                    kr = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                for q in cutlass.range_constexpr(NW // 4):
                    for e in cutlass.range_constexpr(4):
                        sval[e] = R[q * 4 + e]
                    off = cute.assume(((kr * RPK + tidx % RPK) * RSR + q * 4), divby=4)
                    dst = cute.make_tensor(
                        cute.arch.map_dsmem_ptr(sRecv.iterator + off, dst_r), cute.make_layout(4)
                    )
                    cute.copy(ds_atom, sval, dst, mbar_ptr=rbar)
                cute.arch.mbarrier_wait(redB, 0)
                lr = tidx % RPK
                c0 = (tidx // RPK) * CPT
                acc4 = cute.make_rmem_tensor(cute.make_layout(CPT), Float32)
                rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for e in cutlass.range_constexpr(CPT):
                    acc4[e] = Float32(0.0)
                for src in cutlass.range_constexpr(KCL):
                    for q in cutlass.range_constexpr(CPT // 4):
                        cute.autovec_copy(
                            cute.local_tile(sRecv, (4,), (((src * RPK + lr) * RSR + c0) // 4 + q,)),
                            rv,
                        )
                        for e in cutlass.range_constexpr(4):
                            acc4[q * 4 + e] = acc4[q * 4 + e] + rv[e]
                if const_expr(FLIP):
                    dcol = nt * 128 + kr * RPK + lr
                    qf = bzh // KCL
                    for e in cutlass.range_constexpr(CPT):
                        crow2 = m0 + c0 + e
                        if crow2 < nvo:
                            row2 = prw[e]
                            oi = row2 * D + dcol
                            if nvo <= NW:
                                if qf == 0:
                                    mOut[oi] = acc4[e]
                                else:
                                    mOut2[oi + (qf - 1) * (M * D)] = acc4[e]
                            else:
                                mOut[oi] = acc4[e]
                                for zq in cutlass.range_constexpr(NKS - 1):
                                    mOut2[oi + zq * (M * D)] = Float32(0.0)
                else:
                    crow2 = m0 + kz * RPK + lr
                    nvo_epi = mNv[1]
                    if crow2 < nvo_epi:
                        row2 = mPerm[crow2]
                        ov2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for q in cutlass.range_constexpr(CPT // 4):
                            for e in cutlass.range_constexpr(4):
                                ov2[e] = acc4[q * 4 + e]
                            cute.autovec_copy(
                                ov2,
                                cute.local_tile(mOut, (4,), ((row2 * D + nt * NW + c0) // 4 + q,)),
                            )
            crow = m0 + tidx
            if const_expr(KCL == 1):
                nvo_epi = mNv[1]
                if crow < nvo_epi:
                    row = mPerm[crow]
                    ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    base4 = (row * D + nt * NW) // 4
                    for q in cutlass.range_constexpr(NW // 4):
                        for e in cutlass.range_constexpr(4):
                            ov[e] = R[q * 4 + e]
                        if kz == 0:
                            cute.autovec_copy(ov, cute.local_tile(mOut, (4,), (base4 + q,)))
                        else:
                            cute.autovec_copy(
                                ov,
                                cute.local_tile(
                                    mOut2, (4,), (base4 + (kz - 1) * ((M * D) // 4) + q,)
                                ),
                            )
    else:
        if const_expr(RS):
            if warp >= 14:
                _rsum_warp(
                    mPart,
                    mBd,
                    mRi,
                    mZ,
                    mEmean,
                    mEstd,
                    mErefs,
                    mEo,
                    mTerm,
                    mForces,
                    M,
                    K,
                    DS,
                    NTP,
                    e_mode,
                    clamp,
                    2 * (bxh + gdx * (byh + gdy * bzh)) + warp - 14,
                    2 * gdx * gdy * gdz,
                )
    if const_expr(EARLY):
        cute.arch.sync_threads()
        tmem.free(tmem_ptr)


QPS_TT = 256


@cute.kernel
def _k_qps(mQf: cute.Tensor, mQw: cute.Tensor, mLw: cute.Tensor, mNv: cute.Tensor, M: Int32, I: Int32,  # noqa: E741
           NCHQ: cutlass.Constexpr):  # fmt: skip
    """[Q | P] split pass, one CTA per row: an owned row's fp32 [Q | P] (2 I values, words [r 2 I, (r + 1) 2 I)) is replaced IN PLACE by its exact bf16 pieces hi (words r 2 I + [0, I)) and mid (words r 2 I + I + [0, I)), the lo piece goes to the lo plane (words r I + [0, I)); x = hi + mid + lo exactly (RN hi / mid, exact remainder lo)."""
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    I2 = I // 2
    C4 = I2
    sl = Int32(-1)
    nvo = mNv[1]
    if row < nvo:
        sl = Int32(1)
    elif row < M:
        if row < ((nvo + Int32(255)) // Int32(256)) * Int32(256):
            sl = Int32(0)
    xr = cute.make_rmem_tensor(cute.make_layout(4 * NCHQ), Float32)
    uh = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    um = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    ul = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    b2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
    w2 = cute.recast_tensor(b2, Int32)
    if sl > 0:
        for j in cutlass.range_constexpr(NCHQ):
            c = tid + j * QPS_TT
            if c < C4:
                cute.autovec_copy(
                    cute.local_tile(mQf, (4,), (row * I2 + c,)), cute.local_tile(xr, (4,), (j,))
                )
    cute.arch.sync_threads()
    if sl >= 0:
        for j in cutlass.range_constexpr(NCHQ):
            c = tid + j * QPS_TT
            if c < C4:
                if sl > 0:
                    for q in cutlass.range_constexpr(2):
                        uh[q] = _cvt2(cute.local_tile(xr, (2,), (j * 2 + q,)), b2, w2)
                        um[q] = _cvt2(cute.local_tile(xr, (2,), (j * 2 + q,)), b2, w2)
                        ul[q] = _cvt2_last(cute.local_tile(xr, (2,), (j * 2 + q,)), b2, w2)
                else:
                    for q in cutlass.range_constexpr(2):
                        uh[q] = Int32(0)
                        um[q] = Int32(0)
                        ul[q] = Int32(0)
                cute.autovec_copy(uh, cute.local_tile(mQw, (2,), (row * I + c,)))
                cute.autovec_copy(um, cute.local_tile(mQw, (2,), (row * I + I2 + c,)))
                cute.autovec_copy(ul, cute.local_tile(mLw, (2,), (row * I2 + c,)))


def _promote_mask(
    tiled_ld, thr_ld, tCtAcc, frag, R, full_bar, empty_bar, ph, b, NW, epi_tiler, mk, CW=32
):
    """``_promote`` (2-CTA) with a row mask: the buffer's main + correction are added into R only where mk = -1 (the row's owning slot is the chunk's slot); mk = 0 adds exact +0 (a bit-and select: garbage of rows of another slot, NaN included, never reaches R)."""
    NP = NW // CW
    G = 2 if NP <= 2 else 1
    cute.arch.mbarrier_wait(full_bar, ph)
    tm = thr_ld.partition_S(cute.zipped_divide(tCtAcc[(None, None, None, b * 2)], epi_tiler))
    tc = thr_ld.partition_S(cute.zipped_divide(tCtAcc[(None, None, None, b * 2 + 1)], epi_tiler))
    for g0 in range(0, NP, G):
        for q in range(G):
            cute.copy(tiled_ld, tm[(None, None, g0 + q)], frag[2 * q])
            cute.copy(tiled_ld, tc[(None, None, g0 + q)], frag[2 * q + 1])
        cute.arch.fence_view_async_tmem_load()
        if g0 + G >= NP:
            cute.arch.mbarrier_arrive(empty_bar, 0)
        for q in range(G):
            fm = frag[2 * q]
            fc = frag[2 * q + 1]
            for i in range(CW // 2):
                s0, s1 = cute.arch.add_packed_f32x2(
                    (fm[2 * i], fm[2 * i + 1]), (fc[2 * i], fc[2 * i + 1])
                )
                s0 = (s0.bitcast(Int32) & mk).bitcast(Float32)
                s1 = (s1.bitcast(Int32) & mk).bitcast(Float32)
                r = (g0 + q) * CW + 2 * i
                R[r], R[r + 1] = cute.arch.add_packed_f32x2((R[r], R[r + 1]), (s0, s1))


DGP_THREADS = 320


@cute.kernel
def _k_dgp(
    tiled_mma: cute.TiledMma,
    tma_a0: cpasync.TmaInfo,
    tma_a1: cpasync.TmaInfo,
    tma_a2: cpasync.TmaInfo,
    tma_b0: cpasync.TmaInfo,
    tma_b1: cpasync.TmaInfo,
    mOut: cute.Tensor,
    mOut2: cute.Tensor,
    mTab: cute.Tensor,
    mPerm: cute.Tensor,
    mNv: cute.Tensor,
    M: Int32,
    D: Int32,
    I: Int32,  # noqa: E741
    K: Int32,
    GR: Int32,
    UN: Int32,
    SMAX: Int32,
    TCBK: cutlass.Constexpr,
    TCP: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    NSA: cutlass.Constexpr,
    NSB: cutlass.Constexpr,
    DFAST: cutlass.Constexpr,
    SPLIT: cutlass.Constexpr,
):
    """dn'[pair rows, NW columns of D] = sum over the slots k present in the 256-row (compacted, slot-sorted) pair of [Q | P] [Wg[k] ; Wu[k]]^T restricted to the rows whose owning slot is k."""
    NKK = TCBK // 16
    NWS = NW // 2
    tidx, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bxh, _, _ = cute.arch.block_idx()
    v = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    f = bxh // 2
    NDT = D // NW
    KBI = I // TCBK
    KB2 = 2 * KBI
    NCS = (KB2 + TCP - 1) // TCP
    mma_tiler = (256, NW, TCBK)

    smem = utils.SmemAllocator()
    bars = smem.allocate_array(Int64, 3 * NSA + 2 * NSB + 4, byte_alignment=8)
    fullA = bars
    emptyA = bars + NSA
    splitB = bars + 2 * NSA
    fullB = bars + 3 * NSA
    freeB = bars + 3 * NSA + NSB
    tmemF = bars + 3 * NSA + 2 * NSB
    tmemE = tmemF + 2
    sRs = smem.allocate_tensor(Int32, cute.make_layout(128), byte_alignment=16)
    sMk = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    a_lay = tma_a0.smem_layout
    ASZ = cute.cosize(a_lay.outer)
    pA = smem.allocate_array(BFloat16, num_elems=3 * ASZ, byte_alignment=1024)
    sA0 = cute.make_tensor(cute.recast_ptr(pA, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer)
    sA1 = cute.make_tensor(
        cute.recast_ptr(pA + ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    sA2 = cute.make_tensor(
        cute.recast_ptr(pA + 2 * ASZ, swizzle_=a_lay.inner, dtype=BFloat16), a_lay.outer
    )
    b_lay = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, BFloat16, NSA)
    bw_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), BFloat16, NSA)
    BSZ = cute.cosize(b_lay.outer)
    pB = smem.allocate_array(BFloat16, num_elems=3 * BSZ, byte_alignment=1024)
    sB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer)
    sB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    sB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=b_lay.inner, dtype=BFloat16), b_lay.outer
    )
    wB0 = cute.make_tensor(cute.recast_ptr(pB, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer)
    wB1 = cute.make_tensor(
        cute.recast_ptr(pB + BSZ, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer
    )
    wB2 = cute.make_tensor(
        cute.recast_ptr(pB + 2 * BSZ, swizzle_=bw_lay.inner, dtype=BFloat16), bw_lay.outer
    )
    pFb = smem.allocate_array(Float32, num_elems=NSB * NWS * TCBK, byte_alignment=1024)
    fb_lay = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), Float32, NSB)
    sFb = cute.make_tensor(cute.recast_ptr(pFb, swizzle_=fb_lay.inner, dtype=Float32), fb_lay.outer)

    cute.arch.griddepcontrol_wait()
    nvo = mNv[1]
    NPI = _seg_count(mNv, K)
    T = NPI * NDT
    s = Int32(0)
    if const_expr(SPLIT):
        s = T % UN
        if 2 * s > UN:
            s = Int32(0)
        if s > SMAX:
            s = Int32(0)
    active = Int32(0)
    tile = Int32(0)
    kz = Int32(2)
    if f < T - s:
        active = Int32(1)
        tile = f
    elif f < T + s:
        active = Int32(1)
        e = f - (T - s)
        tile = T - s + e // 2
        kz = e % 2
    if const_expr(DFAST):
        nt = tile % NDT
        pr = tile // NDT
    else:
        grp = tile // (GR * NDT)
        wl = tile - grp * GR * NDT
        gsz = NPI - grp * GR
        if gsz > GR:
            gsz = GR
        if gsz < 1:
            gsz = Int32(1)
        pr = grp * GR + wl % gsz
        nt = wl // gsz
    pi = pr
    pr, islot = _seg_item(pi, mNv, K)
    if active != 0:
        rb = 2 * pr + v
        m0 = rb * 128
        mp = pr * 256
        if warp == 4:
            cpasync.prefetch_descriptor(tma_a0.atom)
            cpasync.prefetch_descriptor(tma_a1.atom)
            cpasync.prefetch_descriptor(tma_a2.atom)
            cpasync.prefetch_descriptor(tma_b0.atom)
            cpasync.prefetch_descriptor(tma_b1.atom)
        if warp == 0:
            with cute.arch.elect_one():
                for st in cutlass.range_constexpr(NSA):
                    cute.arch.mbarrier_init(fullA + st, 1)
                    cute.arch.mbarrier_init(emptyA + st, 1)
                    cute.arch.mbarrier_init(splitB + st, 4 * 2)
                for st in cutlass.range_constexpr(NSB):
                    cute.arch.mbarrier_init(fullB + st, 1)
                    cute.arch.mbarrier_init(freeB + st, 4)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(tmemF + b, 1)
                    cute.arch.mbarrier_init(tmemE + b, 128 * 2)
        if warp < 4:
            r_ = m0 + tidx
            sl = _cat_slot(mNv, r_, nvo, K)
            sRs[tidx] = sl
            bit = Int32(0)
            if sl >= 0:
                bit = Int32(1) << sl
            for lb in cutlass.range_constexpr(5):
                bit = bit | cute.arch.shuffle_sync_bfly(bit, offset=16 >> lb)
            if tidx % 32 == 0:
                sMk[tidx // 32] = bit
        if warp >= 6:
            r2 = mp + (1 - v) * 128 + (tidx - 192)
            sl2 = _cat_slot(mNv, r2, nvo, K)
            bit2 = Int32(0)
            if sl2 >= 0:
                bit2 = Int32(1) << sl2
            for lb in cutlass.range_constexpr(5):
                bit2 = bit2 | cute.arch.shuffle_sync_bfly(bit2, offset=16 >> lb)
            if tidx % 32 == 0:
                sMk[4 + (tidx - 192) // 32] = bit2
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        mask = Int32(1) << islot
        nsl = Int32(1)
        nkt = nsl * KB2
        j0 = Int32(0)
        j1 = nkt
        if kz != 2:
            half = ((nkt // 2) // TCP) * TCP
            if kz == 0:
                j1 = half
            else:
                j0 = half
        nkb = j1 - j0
        cid0 = (j0 // KB2) * NCS + (j0 - (j0 // KB2) * KB2) // TCP

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=DGP_THREADS)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_bar, is_two_cta=True)
        tmem.allocate(4 * NW)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 4))

        thr_mma = tiled_mma.get_slice(v)
        gA0 = cute.local_tile(tma_a0.tma_tensor, mma_tiler, (None, 0, None), proj=(1, None, 1))
        gA1 = cute.local_tile(tma_a1.tma_tensor, mma_tiler, (None, 0, None), proj=(1, None, 1))
        gA2 = cute.local_tile(tma_a2.tma_tensor, mma_tiler, (None, 0, None), proj=(1, None, 1))
        tCgA0 = thr_mma.partition_A(gA0)
        tCgA1 = thr_mma.partition_A(gA1)
        tCgA2 = thr_mma.partition_A(gA2)
        tAsA0, tAgA0 = cpasync.tma_partition(
            tma_a0.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA0, 0, 3),
            cute.group_modes(tCgA0, 0, 3),
        )
        tAsA1, tAgA1 = cpasync.tma_partition(
            tma_a1.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA1, 0, 3),
            cute.group_modes(tCgA1, 0, 3),
        )
        tAsA2, tAgA2 = cpasync.tma_partition(
            tma_a2.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA2, 0, 3),
            cute.group_modes(tCgA2, 0, 3),
        )
        gB0 = cute.local_tile(tma_b0.tma_tensor, (NWS, TCBK), (None, None))
        gB1 = cute.local_tile(tma_b1.tma_tensor, (NWS, TCBK), (None, None))
        tBsB0, tBgB0 = cpasync.tma_partition(
            tma_b0.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFb, 0, 2),
            cute.group_modes(gB0, 0, 2),
        )
        tBsB1, tBgB1 = cpasync.tma_partition(
            tma_b1.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sFb, 0, 2),
            cute.group_modes(gB1, 0, 2),
        )

        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        tmem.relinquish_alloc_permit()
        cute.arch.griddepcontrol_launch_dependents()

        TXA = 3 * 128 * TCBK * 2 * 2
        TXB = NWS * TCBK * 4
        brow = nt * 2 + v
        BPS = D // NWS
        if warp == 4:
            npre = nkb
            if npre > NSB:
                npre = NSB
            for g in cutlass.range(npre):
                gs = j0 + g
                sib = gs // KB2
                kbb = gs - sib * KB2
                slb = _nth_slot(mask, sib)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(fullB + g, TXB)
                if kbb < KBI:
                    cute.copy(tma_b0.atom, tBgB0[(None, slb * BPS + brow, kbb)], tBsB0[(None, g)],
                              tma_bar_ptr=fullB + g)  # fmt: skip
                else:
                    cute.copy(tma_b1.atom, tBgB1[(None, slb * BPS + brow, kbb - KBI)], tBsB1[(None, g)],
                              tma_bar_ptr=fullB + g)  # fmt: skip
            for g in cutlass.range(nkb):
                sa = g % NSA
                pa = (g // NSA) % 2
                if g >= NSA:
                    _spin_wait(emptyA + sa, 1 - pa)
                if v == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(fullA + sa, TXA)
                gs = j0 + g
                sia = gs // KB2
                kba = gs - sia * KB2
                cute.copy(
                    tma_a0.atom, tAgA0[(None, pr, kba)], tAsA0[(None, sa)], tma_bar_ptr=fullA + sa
                )
                cute.copy(
                    tma_a1.atom, tAgA1[(None, pr, kba)], tAsA1[(None, sa)], tma_bar_ptr=fullA + sa
                )
                cute.copy(
                    tma_a2.atom, tAgA2[(None, pr, kba)], tAsA2[(None, sa)], tma_bar_ptr=fullA + sa
                )
                gb = g - 1 + NSB
                if g >= 1:
                    if gb < nkb:
                        sb = (g - 1) % NSB
                        _spin_wait(freeB + sb, ((g - 1) // NSB) % 2)
                        gbs = j0 + gb
                        sib = gbs // KB2
                        kbb = gbs - sib * KB2
                        slb = _nth_slot(mask, sib)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(fullB + sb, TXB)
                        if kbb < KBI:
                            cute.copy(tma_b0.atom, tBgB0[(None, slb * BPS + brow, kbb)], tBsB0[(None, sb)],
                                      tma_bar_ptr=fullB + sb)  # fmt: skip
                        else:
                            cute.copy(tma_b1.atom, tBgB1[(None, slb * BPS + brow, kbb - KBI)], tBsB1[(None, sb)],
                                      tma_bar_ptr=fullB + sb)  # fmt: skip
        if warp == 5:
            tCrA0 = tiled_mma.make_fragment_A(sA0)
            tCrA1 = tiled_mma.make_fragment_A(sA1)
            tCrA2 = tiled_mma.make_fragment_A(sA2)
            tCrB0 = tiled_mma.make_fragment_B(sB0)
            tCrB1 = tiled_mma.make_fragment_B(sB1)
            tCrB2 = tiled_mma.make_fragment_B(sB2)
            nmma = nkb
            if v != 0:
                nmma = Int32(0)
            for g in cutlass.range(nmma):
                sa = g % NSA
                pa = (g // NSA) % 2
                gs = j0 + g
                si = gs // KB2
                w = gs - si * KB2
                c = si * NCS + w // TCP - cid0
                b = c % 2
                cont = (w % TCP) != 0
                if w % TCP == 0:
                    if c >= 2:
                        cute.arch.mbarrier_wait(tmemE + b, ((c // 2) - 1) % 2)
                _spin_wait(fullA + sa, pa)
                _spin_wait(splitB + sa, pa)
                accm = tCtAcc[(None, None, None, b * 2)]
                accc = tCtAcc[(None, None, None, b * 2 + 1)]
                for kk in cutlass.range_constexpr(NKK):
                    crd = (None, None, kk, sa)
                    if const_expr(kk == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, cont)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma, accc, tCrA2[crd], tCrB0[crd], accc)
                    cute.gemm(tiled_mma, accm, tCrA0[crd], tCrB0[crd], accm)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB2[crd], accc)
                    cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB1[crd], accc)
                    cute.gemm(tiled_mma, accc, tCrA1[crd], tCrB0[crd], accc)
                    cute.gemm(tiled_mma, accc, tCrA0[crd], tCrB1[crd], accc)
                with cute.arch.elect_one():
                    tcgen05.commit(emptyA + sa, 3, tcgen05.CtaGroup.TWO)
                if (w % TCP == TCP - 1) or (w == KB2 - 1) or (g == nkb - 1):
                    with cute.arch.elect_one():
                        tcgen05.commit(tmemF + b, 3, tcgen05.CtaGroup.TWO)
        if warp >= 6:
            sid_ = tidx - 192
            atom32 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
            )
            atom16 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
            )
            thr_l = cute.make_layout((128 // (TCBK // 8), TCBK // 8), stride=(TCBK // 8, 1))
            val_l = cute.make_layout((1, 8))
            v8f = cute.make_tiled_copy_tv(atom32, thr_l, val_l)
            v8h = cute.make_tiled_copy_tv(atom16, thr_l, val_l)
            xs = v8f.get_slice(sid_)
            ys = v8h.get_slice(sid_)
            tSrc = xs.partition_S(sFb)
            tD0 = ys.partition_D(wB0)
            tD1 = ys.partition_D(wB1)
            tD2 = ys.partition_D(wB2)
            NGB = cute.size(tSrc.shape[1])
            NKB = cute.size(tSrc.shape[2])
            rbig = cute.make_rmem_tensor(cute.make_layout(8 * NGB * NKB), Float32)
            uh = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            um = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            ul = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            b2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
            w2 = cute.recast_tensor(b2, Int32)
            for g in cutlass.range(nkb):
                st = g % NSB
                sa = g % NSA
                _spin_wait(fullB + st, (g // NSB) % 2)
                if g >= NSA:
                    _spin_wait(emptyA + sa, 1 - (g // NSA) % 2)
                for m_ in cutlass.range_constexpr(NGB):
                    for k_ in cutlass.range_constexpr(NKB):
                        cute.autovec_copy(
                            tSrc[None, m_, k_, st], cute.local_tile(rbig, (8,), (m_ * NKB + k_,))
                        )
                for m_ in cutlass.range_constexpr(NGB):
                    for k_ in cutlass.range_constexpr(NKB):
                        gi = m_ * NKB + k_
                        for q in cutlass.range_constexpr(4):
                            uh[q] = _cvt2(cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2)
                            um[q] = _cvt2(cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2)
                            ul[q] = _cvt2_last(cute.local_tile(rbig, (2,), (gi * 4 + q,)), b2, w2)
                        cute.autovec_copy(cute.recast_tensor(uh, BFloat16), tD0[None, m_, k_, sa])
                        cute.autovec_copy(cute.recast_tensor(um, BFloat16), tD1[None, m_, k_, sa])
                        cute.autovec_copy(cute.recast_tensor(ul, BFloat16), tD2[None, m_, k_, sa])
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(freeB + st)
                    cute.arch.mbarrier_arrive(splitB + sa, 0)
        if warp < 4:
            R = cute.make_rmem_tensor(cute.make_layout(NW), Float32)
            for i in cutlass.range_constexpr(NW):
                R[i] = Float32(0.0)
            CW = 16 if NW == 128 else 32
            epi_tiler = ((128, CW),)
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if CW == 16 else tcgen05.Repetition.x32),
                Float32,
            )
            acc_epi0 = cute.zipped_divide(tCtAcc[(None, None, None, 0)], epi_tiler)
            tiled_ld = tcgen05.make_tmem_copy(ld_atom, acc_epi0[(None, 0)])
            thr_ld = tiled_ld.get_slice(tidx)
            gref = cute.make_tensor(mOut.iterator, cute.make_layout((128, NW), stride=(NW, 1)))
            gref_epi = cute.zipped_divide(thr_mma.partition_C(gref), epi_tiler)
            tRg = thr_ld.partition_D(gref_epi)
            frag0 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag1 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag2 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag3 = cute.make_rmem_tensor(tRg[(None, None, 0)].shape, Float32)
            frag = (frag0, frag1, frag2, frag3)
            rsl = sRs[tidx]
            cl = Int32(0)
            for si in cutlass.range(nsl):
                slot = _nth_slot(mask, si)
                kb_lo = si * KB2
                if j0 > kb_lo:
                    kb_lo = j0
                kb_hi = (si + 1) * KB2
                if j1 < kb_hi:
                    kb_hi = j1
                kb_lo = kb_lo - si * KB2
                kb_hi = kb_hi - si * KB2
                if kb_hi > kb_lo:
                    mk = Int32(0)
                    if rsl == slot:
                        mk = Int32(-1)
                    nchs = (kb_hi + TCP - 1) // TCP - kb_lo // TCP
                    for cc in cutlass.range(nchs):
                        cp = cl + cc
                        _promote_mask(tiled_ld, thr_ld, tCtAcc, frag, R, tmemF + cp % 2, tmemE + cp % 2, (cp // 2) % 2,
                                      cp % 2, NW, epi_tiler, mk, CW)  # fmt: skip
                    cl = cl + nchs
            crow = m0 + tidx
            ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            if kz == 1:
                e2 = tile - (T - s)
                base4 = ((e2 * 256 + v * 128 + tidx) * NW) // 4
                for q in cutlass.range_constexpr(NW // 4):
                    for e in cutlass.range_constexpr(4):
                        ov[e] = R[q * 4 + e]
                    cute.autovec_copy(ov, cute.local_tile(mOut2, (4,), (base4 + q,)))
                if v == 0:
                    if tidx == 0:
                        mTab[pi * NDT + nt] = e2
            else:
                if crow < nvo:
                    if rsl == islot:
                        row = mPerm[crow]
                        base4 = (row * D + nt * NW) // 4
                        for q in cutlass.range_constexpr(NW // 4):
                            for e in cutlass.range_constexpr(4):
                                ov[e] = R[q * 4 + e]
                            cute.autovec_copy(ov, cute.local_tile(mOut, (4,), (base4 + q,)))
                if kz == 2:
                    if v == 0:
                        if tidx == 0:
                            mTab[pi * NDT + nt] = Int32(-1)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tmem.free(tmem_ptr)


RS_R = 32
RS_G = 8


@cute.jit
def _row_out(
    out: cute.Tensor,
    mBd: cute.Tensor,
    mRi: cute.Tensor,
    mZ: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mFmean: cute.Tensor,
    mFstd: cute.Tensor,
    mEo: cute.Tensor,
    mTerm: cute.Tensor,
    mForces: cute.Tensor,
    mSt: cute.Tensor,
    K: Int32,
    DS: Int32,
    e_mode: Int32,
    f_mode: Int32,
    clamp: Float32,
    OUT: cutlass.Constexpr,
    row: Int32,
    ds: Int32,
    k: Int32,
):
    """Row ``row`` < M of slot k from its summed head partials ``out``: + bias, the fp64 energy term, the gradient seed factor / e, forces and stress channels (``_k_rsum``'s per-row outputs)."""
    for o in cutlass.range_constexpr(OUT):
        out[o] = out[o] + mBd[k * OUT + o]
    e = out[0]
    term = Float64(0.0)
    gv = Float32(0.0)
    if ds >= 0:
        cell = k * DS + ds
        sig = mEstd[cell]
        mu = mEmean[cell]
        z = Int32(mZ[row])
        if z < 0:
            z = Int32(0)
        if z > ZMAX - 1:
            z = Int32(ZMAX - 1)
        eref = mErefs[cell * ZMAX + z]
        e64 = Float64(e)
        t = sig * e64 + mu
        g64 = sig
        if e_mode == 1:
            c64 = Float64(clamp)
            ec = e64
            g64 = Float64(0.0)
            if ec > c64:
                ec = c64
            if ec < Float64(0.0) - c64:
                ec = Float64(0.0) - c64
            ee = cute.math.exp(ec)
            ie = Float64(1.0) / ee
            t = sig * ((ee - ie) * Float64(0.5)) + mu
            if e64 <= c64:
                if e64 >= Float64(0.0) - c64:
                    g64 = sig * ((ee + ie) * Float64(0.5))
        term = t + eref
        if const_expr(OUT == 1):
            if k == mRi[row * 2 + 1]:
                gv = Float32(g64)
    if const_expr(OUT == 1):
        mEo[row * K + k] = gv
    else:
        mEo[row * K + k] = e
    mTerm[row * K + k] = term
    if const_expr(OUT >= 4):
        f0 = Float32(0.0)
        f1 = Float32(0.0)
        f2 = Float32(0.0)
        if ds >= 0:
            cell = k * DS + ds
            fs = Float32(mFstd[cell])
            fm = Float32(mFmean[cell])
            p0 = out[1]
            p1 = out[2]
            p2 = out[3]
            f0 = p0 * fs + fm
            f1 = p1 * fs + fm
            f2 = p2 * fs + fm
            if f_mode == 1:
                f0 = cute.math.sinh(p0) * fs + fm
                f1 = cute.math.sinh(p1) * fs + fm
                f2 = cute.math.sinh(p2) * fs + fm
            if f_mode == 2:
                rr = cute.math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
                sc = fs
                if rr > Float32(F_TINY):
                    sc = fs * cute.math.sinh(rr) / rr
                f0 = p0 * sc
                f1 = p1 * sc
                f2 = p2 * sc
        fb = (row * K + k) * 3
        mForces[fb] = f0
        mForces[fb + 1] = f1
        mForces[fb + 2] = f2
    if const_expr(OUT < 4):
        fb = (row * K + k) * 3
        mForces[fb] = Float32(0.0)
        mForces[fb + 1] = Float32(0.0)
        mForces[fb + 2] = Float32(0.0)
    if const_expr(OUT == 10):
        sb = (row * K + k) * 6
        for c in cutlass.range_constexpr(6):
            v = Float32(0.0)
            if ds >= 0:
                v = out[4 + c]
            mSt[sb + c] = v


@cute.jit
def _rsum_chunk(
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mRi: cute.Tensor,
    mZ: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mFmean: cute.Tensor,
    mFstd: cute.Tensor,
    mEo: cute.Tensor,
    mTerm: cute.Tensor,
    mForces: cute.Tensor,
    mSt: cute.Tensor,
    sred: cute.Tensor,
    M: Int32,
    K: Int32,
    DS: Int32,
    NTP: Int32,
    e_mode: Int32,
    f_mode: Int32,
    clamp: Float32,
    OUT: cutlass.Constexpr,
    bx: Int32,
    srel: Int32,
    k: Int32,
):
    """``_k_rsum``'s work for the RS_R-row chunk bx of slot k (group-relative slot srel)."""
    tid, _, _ = cute.arch.thread_idx()
    sub = tid // RS_R
    rl = tid % RS_R
    row = bx * RS_R + rl
    acc = cute.make_rmem_tensor(cute.make_layout(OUT), Float32)
    pv = cute.make_rmem_tensor(cute.make_layout(4 * OUT), Float32)
    for o in cutlass.range_constexpr(OUT):
        acc[o] = Float32(0.0)
    ds = Int32(-1)
    if row < M:
        ds = mRi[row * 2]
    ntp_r = NTP
    if ds < 0:
        ntp_r = Int32(0)
    for t0 in cutlass.range(sub, ntp_r, 4 * RS_G):
        for qq in cutlass.range_constexpr(4):
            for o in cutlass.range_constexpr(OUT):
                pv[qq * OUT + o] = Float32(0.0)
                if t0 + qq * RS_G < ntp_r:
                    pv[qq * OUT + o] = mPart[((srel * NTP + t0 + qq * RS_G) * OUT + o) * M + row]
        for qq in cutlass.range_constexpr(4):
            for o in cutlass.range_constexpr(OUT):
                acc[o] = acc[o] + pv[qq * OUT + o]
    for o in cutlass.range_constexpr(OUT):
        sred[(sub * RS_R + rl) * OUT + o] = acc[o]
    cute.arch.sync_threads()
    act = Int32(0)
    if sub == 0:
        if row < M:
            act = Int32(1)
    if act != 0:
        out = cute.make_rmem_tensor(cute.make_layout(OUT), Float32)
        for o in cutlass.range_constexpr(OUT):
            out[o] = sred[rl * OUT + o]
            for g in cutlass.range_constexpr(1, RS_G):
                out[o] = out[o] + sred[(g * RS_R + rl) * OUT + o]
        _row_out(
            out,
            mBd,
            mRi,
            mZ,
            mEmean,
            mEstd,
            mErefs,
            mFmean,
            mFstd,
            mEo,
            mTerm,
            mForces,
            mSt,
            K,
            DS,
            e_mode,
            f_mode,
            clamp,
            OUT,
            row,
            ds,
            k,
        )


@cute.jit
def _rsum_warp(
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mRi: cute.Tensor,
    mZ: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mEo: cute.Tensor,
    mTerm: cute.Tensor,
    mForces: cute.Tensor,
    M: Int32,
    K: Int32,
    DS: Int32,
    NTP: Int32,
    e_mode: Int32,
    clamp: Float32,
    gw: Int32,
    NWT: Int32,
):
    """Gradient mode row sums by ONE warp (a spare warp of another kernel; no CTA barrier): items (4 rows, slot k), q = gw, gw + NWT, ...; 8 lanes per row sum the slot's NTP head partials (tiles sub, sub + 8, ...), a fixed butterfly over the 8 lanes, then lane 0 of the row runs ``_row_out`` (OUT = 1)."""
    lane = cute.arch.lane_idx()
    sub = lane % 8
    rq = lane // 8
    ng4 = (M + 3) // 4
    nit = ng4 * K
    pv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    out = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    for q in cutlass.range(gw, nit, NWT):
        k = q // ng4
        row = (q - k * ng4) * 4 + rq
        ds = Int32(-1)
        if row < M:
            ds = mRi[row * 2]
        ntp_r = NTP
        if ds < 0:
            ntp_r = Int32(0)
        acc = Float32(0.0)
        for t0 in cutlass.range(sub, ntp_r, 32):
            for qq in cutlass.range_constexpr(4):
                pv[qq] = Float32(0.0)
                if t0 + qq * 8 < ntp_r:
                    pv[qq] = mPart[(k * NTP + t0 + qq * 8) * M + row]
            for qq in cutlass.range_constexpr(4):
                acc = acc + pv[qq]
        for lb in cutlass.range_constexpr(3):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=4 >> lb)
        if sub == 0:
            if row < M:
                out[0] = acc
                _row_out(
                    out,
                    mBd,
                    mRi,
                    mZ,
                    mEmean,
                    mEstd,
                    mErefs,
                    mEstd,
                    mEstd,
                    mEo,
                    mTerm,
                    mForces,
                    mForces,
                    K,
                    DS,
                    e_mode,
                    Int32(0),
                    clamp,
                    1,
                    row,
                    ds,
                    k,
                )


@cute.kernel
def _k_rsum(
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mRi: cute.Tensor,
    mZ: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mFmean: cute.Tensor,
    mFstd: cute.Tensor,
    mEo: cute.Tensor,
    mTerm: cute.Tensor,
    mForces: cute.Tensor,
    mSt: cute.Tensor,
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    M: Int32,
    K: Int32,
    DS: Int32,
    S: Int32,
    slot0: Int32,
    NTP: Int32,
    e_mode: Int32,
    f_mode: Int32,
    clamp: Float32,
    OUT: cutlass.Constexpr,
):
    """One thread per (row, slot of the group): out = bias + the head's NTP tile partials (fixed tile order); the row's e (fp32, for the gradient seed), its fp64 energy term sigma sinh(clamp(e)) + mu + ref[Z] (0 on padding); direct: the forces (fp32, exact 0 on padding) and the stress channels (0 on padding)."""
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    bx, by, _ = cute.arch.block_idx()
    smem = utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout(RS_G * RS_R * OUT), byte_alignment=16)
    _rsum_chunk(
        mPart,
        mBd,
        mRi,
        mZ,
        mEmean,
        mEstd,
        mErefs,
        mFmean,
        mFstd,
        mEo,
        mTerm,
        mForces,
        mSt,
        sred,
        M,
        K,
        DS,
        NTP,
        e_mode,
        f_mode,
        clamp,
        OUT,
        bx,
        by,
        slot0 + by,
    )


GT_TT = 256


@cute.jit
def _gtail_body(
    mX: cute.Tensor,
    mG: cute.Tensor,
    mOut: cute.Tensor,
    mOut2: cute.Tensor,
    mRi: cute.Tensor,
    mEo: cute.Tensor,
    mEstd: cute.Tensor,
    mInv: cute.Tensor,
    mTab: cute.Tensor,
    mNv: cute.Tensor,
    M: Int32,
    D: Int32,
    K: Int32,
    DS: Int32,
    e_mode: Int32,
    clamp: Float32,
    eps: Float32,
    SK: Int32,
    NDT: Int32,
    TPR: cutlass.Constexpr,
    NCH2: cutlass.Constexpr,
    TAIL: cutlass.Constexpr,
    NWD: cutlass.Constexpr,
    bx: Int32,
    LD: cutlass.Constexpr,
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    NTP: Int32,
    PG: cutlass.Constexpr = False,
    NPG: cutlass.Constexpr = 1,
    SKC: cutlass.Constexpr = 1,
    mSid: cute.Tensor = None,
    mDsid: cute.Tensor = None,
    mD2s: cute.Tensor = None,
    S: Int32 = 0,
):
    """``_k_gtail``'s body for row CTA bx."""
    NWR = TPR // 32
    tid, _, _ = cute.arch.thread_idx()
    rr = tid // TPR
    lt = tid % TPR
    row = bx * (GT_TT // TPR) + rr
    D4 = D // 4
    smem = utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout(3 * (GT_TT // 32)), byte_alignment=16)
    sG = smem.allocate_tensor(Float32, cute.make_layout(GT_TT // TPR), byte_alignment=16)
    ta = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    xr = cute.make_rmem_tensor(cute.make_layout(4 * NCH2), Float32)
    g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    dr = cute.make_rmem_tensor(cute.make_layout(4 * NCH2), Float32)
    for j in cutlass.range_constexpr(NCH2):
        c = lt + j * TPR
        for i in cutlass.range_constexpr(4):
            xr[j * 4 + i] = Float32(0.0)
            dr[j * 4 + i] = Float32(0.0)
        if row < M:
            if c < D4:
                cute.autovec_copy(
                    cute.local_tile(mX, (4,), (row * D4 + c,)), cute.local_tile(xr, (4,), (j,))
                )
    sl = Int32(-1)
    if row < M:
        svq = _sid(mSid, row, S)
        if svq >= 0:
            dsq = Int32(mDsid[svq])
            if dsq >= 0:
                if dsq < DS:
                    slq = Int32(mD2s[dsq])
                    if slq >= 0:
                        sl = slq
    sl2p = Int32(-1)
    _ds2p = Int32(0)
    bd2p = Float32(0.0)
    sg2p = Float64(0.0)
    if const_expr(PG):
        if tid < GT_TT // TPR:
            r2p = bx * (GT_TT // TPR) + tid
            if r2p < M:
                sv2 = _sid(mSid, r2p, S)
                if sv2 >= 0:
                    dq2 = Int32(mDsid[sv2])
                    if dq2 >= 0:
                        if dq2 < DS:
                            sq2 = Int32(mD2s[dq2])
                            if sq2 >= 0:
                                sl2p = sq2
                                _ds2p = dq2
                                bd2p = mBd[sq2]
                                sg2p = mEstd[sq2 * DS + dq2]
    cute.arch.griddepcontrol_wait()
    if const_expr(LD):
        cute.arch.griddepcontrol_launch_dependents()
    nskr = SK
    if SK <= 0:
        nskr = mNv[15]
    pgv = cute.make_rmem_tensor(cute.make_layout(NPG), Float32)
    if const_expr(PG):
        for u in cutlass.range_constexpr(NPG):
            pgv[u] = Float32(0.0)
            if sl >= 0:
                if lt + u * TPR < NTP:
                    pgv[u] = mPart[(sl * NTP + lt + u * TPR) * M + row]
    prq = Int32(0)
    ripq = Int32(0)
    if const_expr(TAIL):
        if sl >= 0:
            crow = mInv[row]
            prq = crow // 256
            ripq = crow - prq * 256
            prq = _seg_index(prq, sl, mNv, K)
    ss = Float32(0.0)
    sd = Float32(0.0)
    if sl >= 0:
        for j in cutlass.range_constexpr(NCH2):
            c = lt + j * TPR
            if c < D4:
                cute.autovec_copy(
                    cute.local_tile(mOut, (4,), (row * D4 + c,)), cute.local_tile(dr, (4,), (j,))
                )
                if const_expr(TAIL):
                    ntq = (c * 4) // NWD
                    e2 = mTab[prq * NDT + ntq]
                    if e2 >= 0:
                        cute.autovec_copy(cute.local_tile(mOut2, (4,), (((e2 * 256 + ripq) * NWD + c * 4 - ntq * NWD) // 4,)), ta)  # fmt: skip
                        for i in cutlass.range_constexpr(4):
                            dr[j * 4 + i] = dr[j * 4 + i] + ta[i]
                else:
                    tsk = cute.make_rmem_tensor(cute.make_layout(4 * SKC), Float32)
                    for sq in cutlass.range_constexpr(1, SKC):
                        if sq < nskr:
                            cute.autovec_copy(cute.local_tile(mOut2, (4,), (((sq - 1) * M + row) * D4 + c,)),
                                              cute.local_tile(tsk, (4,), (sq,)))  # fmt: skip
                    for sq in cutlass.range_constexpr(1, SKC):
                        if sq < nskr:
                            for i in cutlass.range_constexpr(4):
                                dr[j * 4 + i] = dr[j * 4 + i] + tsk[sq * 4 + i]
        for j in cutlass.range_constexpr(NCH2):
            c = lt + j * TPR
            for i in cutlass.range_constexpr(4):
                g4[i] = Float32(0.0)
            if c < D4:
                cute.autovec_copy(cute.local_tile(mG, (4,), (c,)), g4)
            for i in cutlass.range_constexpr(4):
                ss = ss + xr[j * 4 + i] * xr[j * 4 + i]
                sd = sd + xr[j * 4 + i] * (g4[i] * dr[j * 4 + i])
    ss = cute.arch.warp_reduction_sum(ss)
    sd = cute.arch.warp_reduction_sum(sd)
    tss = ss
    tsd = sd
    if const_expr(PG):
        pe = pgv[0]
        for u in cutlass.range_constexpr(1, NPG):
            pe = pe + pgv[u]
        pe = cute.arch.warp_reduction_sum(pe)
        if tid % 32 == 0:
            sred[(tid // 32) * 3] = ss
            sred[(tid // 32) * 3 + 1] = sd
            sred[(tid // 32) * 3 + 2] = pe
        cute.arch.sync_threads()
        if const_expr(NWR > 1):
            w0 = rr * NWR
            tss = sred[w0 * 3]
            tsd = sred[w0 * 3 + 1]
            for w in cutlass.range_constexpr(1, NWR):
                tss = tss + sred[(w0 + w) * 3]
                tsd = tsd + sred[(w0 + w) * 3 + 1]
        if tid < GT_TT // TPR:
            r2 = bx * (GT_TT // TPR) + tid
            gq = Float32(0.0)
            if r2 < M:
                if sl2p >= 0:
                    ev = sred[(tid * NWR) * 3 + 2]
                    for w in cutlass.range_constexpr(1, NWR):
                        ev = ev + sred[(tid * NWR + w) * 3 + 2]
                    ev = ev + bd2p
                    sig = sg2p
                    g64 = sig
                    if e_mode == 1:
                        c64 = Float64(clamp)
                        e64 = Float64(ev)
                        g64 = Float64(0.0)
                        if e64 <= c64:
                            if e64 >= Float64(0.0) - c64:
                                ee = cute.math.exp(e64)
                                ie = Float64(1.0) / ee
                                g64 = sig * ((ee + ie) * Float64(0.5))
                    gq = Float32(g64)
            sG[tid] = gq
        cute.arch.sync_threads()
    elif const_expr(NWR > 1):
        if tid % 32 == 0:
            sred[(tid // 32) * 2] = ss
            sred[(tid // 32) * 2 + 1] = sd
        cute.arch.sync_threads()
        w0 = rr * NWR
        tss = sred[w0 * 2]
        tsd = sred[w0 * 2 + 1]
        for w in cutlass.range_constexpr(1, NWR):
            tss = tss + sred[(w0 + w) * 2]
            tsd = tsd + sred[(w0 + w) * 2 + 1]
    if row < M:
        if sl >= 0:
            g = Float32(0.0)
            if const_expr(PG):
                g = sG[rr]
            else:
                g = mEo[row * K + sl]
            r = _rsqrt(tss / Float32(D) + eps)
            cb = r * ((g * tsd) / Float32(D))
            for j in cutlass.range_constexpr(NCH2):
                c = lt + j * TPR
                if c < D4:
                    cute.autovec_copy(cute.local_tile(mG, (4,), (c,)), g4)
                    for i in cutlass.range_constexpr(4):
                        dn = g * dr[j * 4 + i]
                        ta[i] = r * (g4[i] * dn - xr[j * 4 + i] * r * cb)
                    cute.autovec_copy(ta, cute.local_tile(mOut, (4,), (row * D4 + c,)))
        else:
            for i in cutlass.range_constexpr(4):
                ta[i] = Float32(0.0)
            for j in cutlass.range_constexpr(NCH2):
                c = lt + j * TPR
                if c < D4:
                    cute.autovec_copy(ta, cute.local_tile(mOut, (4,), (row * D4 + c,)))


@cute.kernel
def _k_gtail(
    mX: cute.Tensor,
    mG: cute.Tensor,
    mOut: cute.Tensor,
    mOut2: cute.Tensor,
    mRi: cute.Tensor,
    mEo: cute.Tensor,
    mEstd: cute.Tensor,
    mInv: cute.Tensor,
    mTab: cute.Tensor,
    mNv: cute.Tensor,
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    mTerm: cute.Tensor,
    mSt: cute.Tensor,
    mDsid: cute.Tensor,
    mSmean: cute.Tensor,
    mSstd: cute.Tensor,
    mEnergy: cute.Tensor,
    mStress: cute.Tensor,
    M: Int32,
    D: Int32,
    K: Int32,
    DS: Int32,
    e_mode: Int32,
    clamp: Float32,
    eps: Float32,
    SK: Int32,
    NDT: Int32,
    S: Int32,
    s_mode: Int32,
    s_pool: Int32,
    NG: Int32,
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mZ: cute.Tensor,
    mEmean: cute.Tensor,
    mErefs: cute.Tensor,
    mForces: cute.Tensor,
    mD2s: cute.Tensor,
    NTP: Int32,
    NGP: Int32,
    TPR: cutlass.Constexpr,
    NCH2: cutlass.Constexpr,
    TAIL: cutlass.Constexpr,
    NWD: cutlass.Constexpr,
    FSMALL: cutlass.Constexpr,
    EC: cutlass.Constexpr = False,
    RB: cutlass.Constexpr = 64,
    CL: cutlass.Constexpr = 1,
    NPG: cutlass.Constexpr = 1,
    NBE: cutlass.Constexpr = 1,
    SKC: cutlass.Constexpr = 1,
):
    """Gradient tail, TPR threads per row (GT_TT / TPR rows per CTA): g = the owning slot's sigma cosh(e) [|e| <= c] (rsum, fp64 rounded once), dn = g dn' (dn' = the dgrad's output, in place in dEdh), the final norm's backward -> dEdh; rows of no owning slot (padding, unowned dataset) are written as exact zeros without reading anything."""
    bx, _, _ = cute.arch.block_idx()
    if const_expr(EC):
        if bx < NGP:
            if bx < NG:
                _gtail_body(
                    mX,
                    mG,
                    mOut,
                    mOut2,
                    mRi,
                    mEo,
                    mEstd,
                    mInv,
                    mTab,
                    mNv,
                    M,
                    D,
                    K,
                    DS,
                    e_mode,
                    clamp,
                    eps,
                    SK,
                    NDT,
                    TPR,
                    NCH2,
                    TAIL,
                    NWD,
                    bx,
                    False,
                    mPart,
                    mBd,
                    NTP,
                    True,
                    NPG,
                    SKC,
                    mSid,
                    mDsid,
                    mD2s,
                    S,
                )
        else:
            q = bx - NGP
            kq = q // CL
            _rfc_body(
                mPart,
                mBd,
                mZ,
                mSid,
                mDsid,
                mEmean,
                mEstd,
                mErefs,
                mEstd,
                mEstd,
                mSmean,
                mSstd,
                mForces,
                mEnergy,
                mStress,
                M,
                K,
                DS,
                S,
                NTP,
                e_mode,
                Int32(0),
                s_mode,
                s_pool,
                clamp,
                1,
                RB,
                CL,
                GT_TT // RB,
                q - kq * CL,
                kq,
                NBE,
            )
    elif bx < NG:
        _gtail_body(
            mX,
            mG,
            mOut,
            mOut2,
            mRi,
            mEo,
            mEstd,
            mInv,
            mTab,
            mNv,
            M,
            D,
            K,
            DS,
            e_mode,
            clamp,
            eps,
            SK,
            NDT,
            TPR,
            NCH2,
            TAIL,
            NWD,
            bx,
            False,
            mPart,
            mBd,
            NTP,
            False,
            1,
            SKC,
            mSid,
            mDsid,
            mD2s,
            S,
        )
    else:
        q = bx - NG
        sq = q // K
        _fin_body(
            mSid,
            mBlk,
            mTerm,
            mSt,
            mDsid,
            mSmean,
            mSstd,
            mEnergy,
            mStress,
            M,
            S,
            K,
            DS,
            s_mode,
            s_pool,
            1,
            GT_TT,
            FSMALL,
            sq,
            q - sq * K,
        )


@cute.jit
def _two_sum(a: Float32, b: Float32):
    """a + b = s + e exactly (fp32 TwoSum, round to nearest; any operand order)."""
    s_ = a + b
    bb = s_ - a
    e = (a - (s_ - bb)) + (b - bb)
    return s_, e


@cute.jit
def _fin_body(
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    mTerm: cute.Tensor,
    mSt: cute.Tensor,
    mDsid: cute.Tensor,
    mSmean: cute.Tensor,
    mSstd: cute.Tensor,
    mEnergy: cute.Tensor,
    mStress: cute.Tensor,
    M: Int32,
    S: Int32,
    K: Int32,
    DS: Int32,
    s_mode: Int32,
    s_pool: Int32,
    OUT: cutlass.Constexpr,
    TF: cutlass.Constexpr,
    SMALL: cutlass.Constexpr,
    s: Int32,
    k: Int32,
):
    """``_k_fin``'s body for block (s, k) (also run by the gradient tail's extra CTAs)."""
    tid, _, _ = cute.arch.thread_idx()
    NWF = TF // 32
    lane = tid % 32
    wq = tid // 32
    smem = utils.SmemAllocator()
    hl = smem.allocate_tensor(Int32, cute.make_layout(1024), byte_alignment=16)
    wc = smem.allocate_tensor(Int32, cute.make_layout(NWF), byte_alignment=16)
    re = smem.allocate_tensor(Float64, cute.make_layout(NWF), byte_alignment=16)
    rc = smem.allocate_tensor(Int32, cute.make_layout(NWF), byte_alignment=16)
    rsh = smem.allocate_tensor(Float32, cute.make_layout(6 * NWF), byte_alignment=16)
    rsl = smem.allocate_tensor(Float32, cute.make_layout(6 * NWF), byte_alignment=16)
    eacc = Float64(0.0)
    cacc = Int32(0)
    sh = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    sl = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    for c in cutlass.range_constexpr(6):
        sh[c] = Float32(0.0)
        sl[c] = Float32(0.0)
    sv = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rv = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    tv = cute.make_rmem_tensor(cute.make_layout(4), Float64)
    stv = cute.make_rmem_tensor(cute.make_layout(24), Float32)
    if const_expr(SMALL):
        mrow = Int64(0)
        s16 = cute.make_rmem_tensor(cute.make_layout(16), Int32)
        for i0 in cutlass.range_constexpr(0, 64, 16):
            if tid + TF * i0 < M:
                for u in cutlass.range_constexpr(16):
                    r = tid + TF * (i0 + u)
                    s16[u] = Int32(-1)
                    if r < M:
                        s16[u] = _sid(mSid, r, S)
                for u in cutlass.range_constexpr(16):
                    if s16[u] == s:
                        mrow = mrow | (Int64(1) << (i0 + u))
                        cacc = cacc + Int32(1)
        cute.arch.griddepcontrol_wait()
        for gq in cutlass.range(16):
            bits = Int32((mrow >> (gq * 4)) & Int64(15))
            if bits != 0:
                for u in cutlass.range_constexpr(4):
                    rv[u] = tid + TF * (gq * 4 + u)
                    tv[u] = Float64(0.0)
                    if (bits >> u) & Int32(1) != 0:
                        tv[u] = mTerm[rv[u] * K + k]
                        if const_expr(OUT == 10):
                            for c in cutlass.range_constexpr(6):
                                stv[u * 6 + c] = mSt[(rv[u] * K + k) * 6 + c]
                for u in cutlass.range_constexpr(4):
                    if (bits >> u) & Int32(1) != 0:
                        eacc = eacc + tv[u]
                        if const_expr(OUT == 10):
                            for c in cutlass.range_constexpr(6):
                                hs, es = _two_sum(sh[c], stv[u * 6 + c])
                                sh[c] = hs
                                sl[c] = sl[c] + es
    else:
        cute.arch.griddepcontrol_wait()
        BPT = 1024 // TF
        NB = (M + 127) // 128
        hv = cute.make_rmem_tensor(cute.make_layout(BPT), Int32)
        cnt = Int32(0)
        for u in cutlass.range_constexpr(BPT):
            b = tid * BPT + u
            hv[u] = Int32(0)
            if b < NB:
                if mBlk[b * 2] <= s:
                    if mBlk[b * 2 + 1] >= s:
                        hv[u] = Int32(1)
            cnt = cnt + hv[u]
        inc = cnt
        for lb in cutlass.range_constexpr(5):
            o = cute.arch.shuffle_sync_up(inc, offset=1 << lb)
            if lane >= (1 << lb):
                inc = inc + o
        if lane == 31:
            wc[wq] = inc
        cute.arch.sync_threads()
        wb = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(NWF):
            t_ = wc[w]
            tot = tot + t_
            if w < wq:
                wb = wb + t_
        pos = wb + inc - cnt
        for u in cutlass.range_constexpr(BPT):
            if hv[u] != 0:
                hl[pos] = tid * BPT + u
                pos = pos + 1
        cute.arch.sync_threads()
        NH = tot * 128
        for j0 in cutlass.range(0, NH, 4 * TF):
            for u in cutlass.range_constexpr(4):
                j = j0 + u * TF + tid
                sv[u] = Int32(-1)
                rv[u] = Int32(0)
                if j < NH:
                    r = hl[j // 128] * 128 + j % 128
                    if r < M:
                        rv[u] = r
                        sv[u] = _sid(mSid, r, S)
            for u in cutlass.range_constexpr(4):
                tv[u] = Float64(0.0)
                if sv[u] == s:
                    tv[u] = mTerm[rv[u] * K + k]
                    if const_expr(OUT == 10):
                        for c in cutlass.range_constexpr(6):
                            stv[u * 6 + c] = mSt[(rv[u] * K + k) * 6 + c]
            for u in cutlass.range_constexpr(4):
                if sv[u] == s:
                    eacc = eacc + tv[u]
                    cacc = cacc + Int32(1)
                    if const_expr(OUT == 10):
                        for c in cutlass.range_constexpr(6):
                            hs, es = _two_sum(sh[c], stv[u * 6 + c])
                            sh[c] = hs
                            sl[c] = sl[c] + es
    eacc = cute.arch.warp_reduction_sum(eacc)
    cacc = cute.arch.warp_reduction_sum(cacc)
    if const_expr(OUT == 10):
        for c in cutlass.range_constexpr(6):
            h = sh[c]
            lsum = sl[c]
            for lb in cutlass.range_constexpr(5):
                oh = cute.arch.shuffle_sync_bfly(h, offset=16 >> lb)
                ol = cute.arch.shuffle_sync_bfly(lsum, offset=16 >> lb)
                h, eh = _two_sum(h, oh)
                lsum = (lsum + ol) + eh
            sh[c] = h
            sl[c] = lsum
    if lane == 0:
        re[wq] = eacc
        rc[wq] = cacc
        if const_expr(OUT == 10):
            for c in cutlass.range_constexpr(6):
                rsh[wq * 6 + c] = sh[c]
                rsl[wq * 6 + c] = sl[c]
    cute.arch.sync_threads()
    if tid == 0:
        et = re[0]
        for w in cutlass.range_constexpr(1, NWF):
            et = et + re[w]
        mEnergy[s * K + k] = et
    if tid < 6:
        v = Float64(0.0)
        if const_expr(OUT == 10):
            nc = rc[0]
            for w in cutlass.range_constexpr(1, NWF):
                nc = nc + rc[w]
            if nc > 0:
                h = rsh[tid]
                lsum = rsl[tid]
                for w in cutlass.range_constexpr(1, NWF):
                    h, eh = _two_sum(h, rsh[w * 6 + tid])
                    lsum = (lsum + rsl[w * 6 + tid]) + eh
                n = Float64(nc)
                ds = Int32(mDsid[s])
                cell = k * DS + ds
                ssd = mSstd[cell]
                smu = mSmean[cell]
                q = Float64(h) + Float64(lsum)
                if s_pool == 1:
                    q = q / n
                v = q * ssd + smu
                if s_mode == 1:
                    ee = cute.math.exp(q)
                    v = ((ee - Float64(1.0) / ee) * Float64(0.5)) * ssd + smu
        mStress[(k * S + s) * 6 + tid] = Float32(v)


@cute.kernel
def _k_fin(
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    mTerm: cute.Tensor,
    mSt: cute.Tensor,
    mDsid: cute.Tensor,
    mSmean: cute.Tensor,
    mSstd: cute.Tensor,
    mEnergy: cute.Tensor,
    mStress: cute.Tensor,
    M: Int32,
    S: Int32,
    K: Int32,
    DS: Int32,
    s_mode: Int32,
    s_pool: Int32,
    OUT: cutlass.Constexpr,
    TF: cutlass.Constexpr,
    SMALL: cutlass.Constexpr = False,
):
    """One CTA per (sample, slot): the fp64 sum of the sample's per-atom energy terms (and, EFS, its stress channels and atom count) in a fixed order -> energy[s, k]; EFS: the pooled channels through the stress normalizer's undo -> stress[k, s] (0 for an atom-less sample)."""
    s, k, _ = cute.arch.block_idx()
    _fin_body(
        mSid,
        mBlk,
        mTerm,
        mSt,
        mDsid,
        mSmean,
        mSstd,
        mEnergy,
        mStress,
        M,
        S,
        K,
        DS,
        s_mode,
        s_pool,
        OUT,
        TF,
        SMALL,
        s,
        k,
    )


RC_S = 16
RC_M = 1024
RC_CM = 2048
RC_DM = 2048


@cute.jit
def _rfc_body(
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mZ: cute.Tensor,
    mSid: cute.Tensor,
    mDsid: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mFmean: cute.Tensor,
    mFstd: cute.Tensor,
    mSmean: cute.Tensor,
    mSstd: cute.Tensor,
    mForces: cute.Tensor,
    mEnergy: cute.Tensor,
    mStress: cute.Tensor,
    M: Int32,
    K: Int32,
    DS: Int32,
    S: Int32,
    NTP: Int32,
    e_mode: Int32,
    f_mode: Int32,
    s_mode: Int32,
    s_pool: Int32,
    clamp: Float32,
    OUT: cutlass.Constexpr,
    RB: cutlass.Constexpr,
    CL: cutlass.Constexpr,
    NL: cutlass.Constexpr,
    cr: Int32,
    k: Int32,
    NB: cutlass.Constexpr,
):
    """``_k_rfc``'s body for rank cr of slot k's cluster (also the energy CTAs of the gradient tail, OUT = 1: forces zeros, stress zeros)."""
    SQ = (RC_S + CL - 1) // CL
    tid, _, _ = cute.arch.thread_idx()
    rl = tid % RB
    g = tid // RB
    row = cr * RB + rl
    smem = utils.SmemAllocator()
    bar = smem.allocate_array(Int64, 1, byte_alignment=8)
    rbuf = smem.allocate_tensor(Float64, cute.make_layout(CL * SQ * 8), byte_alignment=16)
    fin = smem.allocate_tensor(Float64, cute.make_layout(SQ * 8), byte_alignment=16)
    sTm = smem.allocate_tensor(Float64, cute.make_layout(RB), byte_alignment=16)
    sSm = smem.allocate_tensor(Int32, cute.make_layout(RB), byte_alignment=16)
    sSt = smem.allocate_tensor(
        Float32, cute.make_layout(6 * RB if OUT == 10 else 1), byte_alignment=16
    )
    red = smem.allocate_tensor(Float32, cute.make_layout(NL * RB * OUT), byte_alignment=16)
    nown = Int32(0)
    if cr < S:
        nown = (S - cr + Int32(CL - 1)) // Int32(CL)
    if const_expr(CL > 1):
        if tid == 0:
            cute.arch.mbarrier_init(bar, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(bar, nown * (CL * 64))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    sv = Int32(-1)
    z = Int32(0)
    if row < M:
        sv = _sid(mSid, row, S)
        if g == 0:
            z = Int32(mZ[row])
    ds = Int32(-1)
    if sv >= 0:
        ds = Int32(mDsid[sv])
    sig = Float64(0.0)
    mu = Float64(0.0)
    eref = Float64(0.0)
    fs = Float32(0.0)
    fm = Float32(0.0)
    bia = cute.make_rmem_tensor(cute.make_layout(OUT), Float32)
    if g == 0:
        for o in cutlass.range_constexpr(OUT):
            bia[o] = mBd[k * OUT + o]
        if ds >= 0:
            cell = k * DS + ds
            sig = mEstd[cell]
            mu = mEmean[cell]
            if z < 0:
                z = Int32(0)
            if z > ZMAX - 1:
                z = Int32(ZMAX - 1)
            eref = mErefs[cell * ZMAX + z]
            if const_expr(OUT >= 4):
                fs = Float32(mFstd[cell])
                fm = Float32(mFmean[cell])
    ssd = Float64(0.0)
    smu = Float64(0.0)
    if const_expr(OUT == 10):
        if tid < nown * 6:
            qs = cr + (tid // 6) * CL
            cs_ = k * DS + Int32(mDsid[qs])
            ssd = mSstd[cs_]
            smu = mSmean[cs_]
    cute.arch.griddepcontrol_wait()
    acc = cute.make_rmem_tensor(cute.make_layout(OUT), Float32)
    pv = cute.make_rmem_tensor(cute.make_layout(4 * OUT), Float32)
    for o in cutlass.range_constexpr(OUT):
        acc[o] = Float32(0.0)
    ntp_r = NTP
    if ds < 0:
        ntp_r = Int32(0)
    for b4 in cutlass.range_constexpr(NB):
        for qq in cutlass.range_constexpr(4):
            for o in cutlass.range_constexpr(OUT):
                pv[qq * OUT + o] = Float32(0.0)
                if g + (b4 * 4 + qq) * NL < ntp_r:
                    pv[qq * OUT + o] = mPart[
                        ((k * NTP + g + (b4 * 4 + qq) * NL) * OUT + o) * M + row
                    ]
        for qq in cutlass.range_constexpr(4):
            for o in cutlass.range_constexpr(OUT):
                acc[o] = acc[o] + pv[qq * OUT + o]
    for o in cutlass.range_constexpr(OUT):
        red[(g * RB + rl) * OUT + o] = acc[o]
    cute.arch.sync_threads()
    if g == 0:
        tm = Float64(0.0)
        out = cute.make_rmem_tensor(cute.make_layout(OUT), Float32)
        for o in cutlass.range_constexpr(OUT):
            out[o] = red[rl * OUT + o]
            for g2 in cutlass.range_constexpr(1, NL):
                out[o] = out[o] + red[(g2 * RB + rl) * OUT + o]
            out[o] = out[o] + bia[o]
        if ds >= 0:
            e64 = Float64(out[0])
            t = sig * e64 + mu
            if e_mode == 1:
                c64 = Float64(clamp)
                ec = e64
                if ec > c64:
                    ec = c64
                if ec < Float64(0.0) - c64:
                    ec = Float64(0.0) - c64
                ee = cute.math.exp(ec)
                ie = Float64(1.0) / ee
                t = sig * ((ee - ie) * Float64(0.5)) + mu
            tm = t + eref
        if row < M:
            f0 = Float32(0.0)
            f1 = Float32(0.0)
            f2 = Float32(0.0)
            if const_expr(OUT >= 4):
                if ds >= 0:
                    p0 = out[1]
                    p1 = out[2]
                    p2 = out[3]
                    f0 = p0 * fs + fm
                    f1 = p1 * fs + fm
                    f2 = p2 * fs + fm
                    if f_mode == 1:
                        f0 = cute.math.sinh(p0) * fs + fm
                        f1 = cute.math.sinh(p1) * fs + fm
                        f2 = cute.math.sinh(p2) * fs + fm
                    if f_mode == 2:
                        rr = cute.math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
                        sc = fs
                        if rr > Float32(F_TINY):
                            sc = fs * cute.math.sinh(rr) / rr
                        f0 = p0 * sc
                        f1 = p1 * sc
                        f2 = p2 * sc
            fb = (row * K + k) * 3
            mForces[fb] = f0
            mForces[fb + 1] = f1
            mForces[fb + 2] = f2
        sTm[rl] = tm
        sSm[rl] = sv
        if const_expr(OUT == 10):
            for c in cutlass.range_constexpr(6):
                v = Float32(0.0)
                if ds >= 0:
                    v = out[4 + c]
                sSt[c * RB + rl] = v
    cute.arch.sync_threads()
    sq = tid // 16
    j = tid % 16
    et = Float64(0.0)
    cnt = Int32(0)
    sh = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    sl = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    for c in cutlass.range_constexpr(6):
        sh[c] = Float32(0.0)
        sl[c] = Float32(0.0)
    if (tid // 32) * 2 < S:
        if sq < S:
            for r16 in cutlass.range_constexpr(RB // 16):
                r = j + 16 * r16
                if sSm[r] == sq:
                    et = et + sTm[r]
                    cnt = cnt + Int32(1)
                    if const_expr(OUT == 10):
                        for c in cutlass.range_constexpr(6):
                            hs, es = _two_sum(sh[c], sSt[c * RB + r])
                            sh[c] = hs
                            sl[c] = sl[c] + es
        for lb in cutlass.range_constexpr(4):
            et = et + cute.arch.shuffle_sync_bfly(et, offset=8 >> lb)
            cnt = cnt + cute.arch.shuffle_sync_bfly(cnt, offset=8 >> lb)
            if const_expr(OUT == 10):
                for c in cutlass.range_constexpr(6):
                    oh = cute.arch.shuffle_sync_bfly(sh[c], offset=8 >> lb)
                    ol = cute.arch.shuffle_sync_bfly(sl[c], offset=8 >> lb)
                    hs, eh = _two_sum(sh[c], oh)
                    sh[c] = hs
                    sl[c] = (sl[c] + ol) + eh
        if j == 0:
            if sq < S:
                orank = sq % CL
                oq = sq // CL
                vals = cute.make_rmem_tensor(cute.make_layout(8), Float64)
                vals[0] = et
                for c in cutlass.range_constexpr(6):
                    vals[1 + c] = Float64(0.0)
                    if const_expr(OUT == 10):
                        vals[1 + c] = Float64(sh[c]) + Float64(sl[c])
                vals[7] = Float64(cnt)
                if const_expr(CL > 1):
                    ds_atom = cute.make_copy_atom(
                        cpasync.CopyDsmemStoreOp(), Float64, num_bits_per_copy=64
                    )
                    svv = cute.make_rmem_tensor(cute.make_layout(1), Float64)
                    obar = cute.arch.map_dsmem_ptr(bar, orank)
                    for v in cutlass.range_constexpr(8):
                        svv[0] = vals[v]
                        dst = cute.make_tensor(cute.arch.map_dsmem_ptr(rbuf.iterator + ((cr * SQ + oq) * 8 + v), orank),
                                               cute.make_layout(1))  # fmt: skip
                        cute.copy(ds_atom, svv, dst, mbar_ptr=obar)
                else:
                    for v in cutlass.range_constexpr(8):
                        rbuf[oq * 8 + v] = vals[v]
    if const_expr(CL > 1):
        cute.arch.mbarrier_wait(bar, 0)
    else:
        cute.arch.sync_threads()
    if tid < nown * 8:
        q = tid // 8
        v8 = tid % 8
        a = rbuf[q * 8 + v8]
        for c2 in cutlass.range_constexpr(1, CL):
            a = a + rbuf[(c2 * SQ + q) * 8 + v8]
        fin[q * 8 + v8] = a
    cute.arch.sync_threads()
    if tid < nown:
        mEnergy[(cr + tid * CL) * K + k] = fin[tid * 8]
    if tid < nown * 6:
        q = tid // 6
        ch = tid % 6
        vv = Float32(0.0)
        if const_expr(OUT == 10):
            n = fin[q * 8 + 7]
            if n > Float64(0.0):
                q32 = Float32(fin[q * 8 + 1 + ch])
                if s_pool == 1:
                    q32 = q32 * _rcp(Float32(n))
                if s_mode == 1:
                    q32 = cute.math.sinh(q32)
                vv = q32 * Float32(ssd) + Float32(smu)
        mStress[(k * S + cr + q * CL) * 6 + ch] = vv


@cute.kernel
def _k_rfc(
    mPart: cute.Tensor,
    mBd: cute.Tensor,
    mZ: cute.Tensor,
    mSid: cute.Tensor,
    mDsid: cute.Tensor,
    mEmean: cute.Tensor,
    mEstd: cute.Tensor,
    mErefs: cute.Tensor,
    mFmean: cute.Tensor,
    mFstd: cute.Tensor,
    mSmean: cute.Tensor,
    mSstd: cute.Tensor,
    mForces: cute.Tensor,
    mEnergy: cute.Tensor,
    mStress: cute.Tensor,
    M: Int32,
    K: Int32,
    DS: Int32,
    S: Int32,
    NTP: Int32,
    e_mode: Int32,
    f_mode: Int32,
    s_mode: Int32,
    s_pool: Int32,
    clamp: Float32,
    OUT: cutlass.Constexpr,
    RB: cutlass.Constexpr,
    CL: cutlass.Constexpr,
    NL: cutlass.Constexpr,
    NB: cutlass.Constexpr,
):
    """Direct mode, M <= RC_DM, S <= RC_S: grid (CL, K), one (CL, 1, 1) cluster per slot (``_rfc_body``)."""
    cr, k, _ = cute.arch.block_idx()
    _rfc_body(
        mPart,
        mBd,
        mZ,
        mSid,
        mDsid,
        mEmean,
        mEstd,
        mErefs,
        mFmean,
        mFstd,
        mSmean,
        mSstd,
        mForces,
        mEnergy,
        mStress,
        M,
        K,
        DS,
        S,
        NTP,
        e_mode,
        f_mode,
        s_mode,
        s_pool,
        clamp,
        OUT,
        RB,
        CL,
        NL,
        cr,
        k,
        NB,
    )


def _tc_stages(nw, tcbk):
    a_st = 3 * 128 * tcbk * 2
    p_st = 3 * nw * tcbk * 2
    f_st = nw * tcbk * 4
    nsa = max(2, min(6, (TC_SMEM - 4 * f_st) // (a_st + p_st)))
    nsb = max(2, min(8, (TC_SMEM - nsa * (a_st + p_st)) // f_st))
    return nsa, nsb


def _make_tc_host(OUT, GRAD, TCBK, TCP, HN, MX, TWO, CMP=False):
    NW = 2 * HN
    NWS = NW // 2 if TWO else NW
    TC_SPLIT = _tc_split(NW, TWO)
    TC_THREADS = TC_BASE + TC_SPLIT
    TC_NSA, TC_NSB = _tc_stages(NWS, TCBK)

    @cute.jit
    def host(
        mA0: cute.Tensor,
        mA1: cute.Tensor,
        mA2: cute.Tensor,
        mB0: cute.Tensor,
        mB1: cute.Tensor,
        mWd: cute.Tensor,
        mPart: cute.Tensor,
        mQP: cute.Tensor,
        mMc: cute.Tensor,
        mMv: cute.Tensor,
        mRi: cute.Tensor,
        mNv: cute.Tensor,
        mPerm: cute.Tensor,
        M: Int32,
        D: Int32,
        I: Int32,  # noqa: E741
        K: Int32,
        slot0: Int32,
        s: Float32,
        GP: Int32,
        gx: Int32,
        gy: Int32,
        gz: Int32,
        stream,
    ):
        D_ = cute.assume(D, divby=128)
        I_ = cute.assume(I, divby=128)
        M_ = cute.assume(M, divby=16)
        la = cute.make_layout((M_, D_), stride=(D_, 1))
        A0 = cute.make_tensor(mA0.iterator, la)
        A1 = cute.make_tensor(mA1.iterator, la)
        A2 = cute.make_tensor(mA2.iterator, la)
        B0 = cute.make_tensor(mB0.iterator, cute.make_layout((I_, K * D_), stride=(1, I_)))
        B1 = cute.make_tensor(mB1.iterator, cute.make_layout((I_, K * D_), stride=(1, I_)))
        b_tile = (HN, TCBK)
        b_sl = cute.make_layout((HN, TCBK), stride=(1, HN))
        cg = tcgen05.CtaGroup.TWO if TWO else tcgen05.CtaGroup.ONE
        mt_ = 256 if TWO else 128
        op = tcgen05.MmaF16BF16Op(BFloat16, Float32, (mt_, NW, 16), cg, tcgen05.OperandSource.SMEM,
                                  OperandMajorMode.K, OperandMajorMode.MN)  # fmt: skip
        tiled_mma = cute.make_tiled_mma(op)
        if const_expr((not TWO) and MERGE_ON):
            op2 = tcgen05.MmaF16BF16Op(BFloat16, Float32, (mt_, 2 * NW, 16), cg, tcgen05.OperandSource.SMEM,
                                       OperandMajorMode.K, OperandMajorMode.MN)  # fmt: skip
            tiled_mma2 = cute.make_tiled_mma(op2)
        else:
            tiled_mma2 = tiled_mma
        mma_tiler = (mt_, NW, TCBK)
        a_l = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16, TC_NSA)
        if const_expr(TWO):
            cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            ta0 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, A0, a_l, mma_tiler, tiled_mma, cl_vmnk.shape
            )
            ta1 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, A1, a_l, mma_tiler, tiled_mma, cl_vmnk.shape
            )
            ta2 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, A2, a_l, mma_tiler, tiled_mma, cl_vmnk.shape
            )
        else:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            ta0 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A0, a_l, mma_tiler, tiled_mma)
            ta1 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A1, a_l, mma_tiler, tiled_mma)
            ta2 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A2, a_l, mma_tiler, tiled_mma)
        tma_opb = cpasync.CopyBulkTensorTileG2SOp()
        tb0 = cpasync.make_tiled_tma_atom(tma_opb, B0, b_sl, b_tile)
        tb1 = cpasync.make_tiled_tma_atom(tma_opb, B1, b_sl, b_tile)
        if const_expr(TWO):
            _k_tc(tiled_mma, tiled_mma2, ta0, ta1, ta2, ta0, ta1, ta2, tb0, tb1, mWd, mPart, mQP, mB0, mB1, mMc, mMv,
                  mRi, mNv, mPerm, M, D, I, slot0, s, GP, OUT, GRAD, TCBK, TCP, HN, TC_NSA, TC_NSB, MX, TWO, CMP).launch(
                grid=[gx, gy, gz], block=[TC_THREADS, 1, 1], cluster=[2, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1
            )  # fmt: skip
        else:
            HALF = HALF_ON
            if const_expr(HALF):
                hl = sm100_utils.make_smem_layout(OperandMajorMode.K, (64, TCBK), BFloat16, 1)
                hls = cute.slice_(hl, (None, None, 0))
                tmah = cpasync.CopyBulkTensorTileG2SOp()
                th0 = cpasync.make_tiled_tma_atom(tmah, A0, hls, (64, TCBK))
                th1 = cpasync.make_tiled_tma_atom(tmah, A1, hls, (64, TCBK))
                th2 = cpasync.make_tiled_tma_atom(tmah, A2, hls, (64, TCBK))
            else:
                th0 = ta0
                th1 = ta1
                th2 = ta2
            _k_tc(tiled_mma, tiled_mma2, ta0, ta1, ta2, th0, th1, th2, tb0, tb1, mWd, mPart, mQP, mB0, mB1, mMc, mMv,
                  mRi, mNv, mPerm, M, D, I, slot0, s, GP, OUT, GRAD, TCBK, TCP, HN, TC_NSA, TC_NSB, MX, TWO, CMP,
                  HALF).launch(
                grid=[gx, gy, gz], block=[TC_THREADS, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1
            )  # fmt: skip

    return host


DG_EARLY_ON = True
DG_NW = 128
DG_NSA = 2
DG_NSB = 3
DG_TCP = 16
DG_BK = 32
DG_NSA2 = 4
DG_NSB2 = 3
DG_NSB64 = 2
DGF_EARLY_ON = True
DGF_TA = True
DGF_NSA = 5
DGF_NSB = 4
PGT_ON = True
RFC_ON = True
TB_DIRECT = False
NM_TB_ON = True
MRS_ON = True
DG_PB_ON = True
SEG_ON = True


def _make_dg_host(
    TCBK,
    TCP,
    NW,
    NSA,
    NSB,
    TWO,
    PB=False,
    KCL=1,
    RS=False,
    SKIP=False,
    ONE=False,
    TA=False,
    SEG=False,
):
    NWS = NW // 2 if TWO else NW

    @cute.jit
    def host(
        mQP: cute.Tensor,
        mB0: cute.Tensor,
        mB1: cute.Tensor,
        mP0: cute.Tensor,
        mP1: cute.Tensor,
        mP2: cute.Tensor,
        mOut: cute.Tensor,
        mOut2: cute.Tensor,
        mRi: cute.Tensor,
        mPerm: cute.Tensor,
        mNv: cute.Tensor,
        M: Int32,
        D: Int32,
        I: Int32,  # noqa: E741
        K: Int32,
        GR: Int32,
        gx: Int32,
        gy: Int32,
        gz: Int32,
        mPart: cute.Tensor,
        mBd: cute.Tensor,
        mZ: cute.Tensor,
        mEmean: cute.Tensor,
        mEstd: cute.Tensor,
        mErefs: cute.Tensor,
        mEo: cute.Tensor,
        mTerm: cute.Tensor,
        mForces: cute.Tensor,
        DS: Int32,
        NTP: Int32,
        e_mode: Int32,
        clamp: Float32,
        stream,
    ):
        D_ = cute.assume(D, divby=128)
        I_ = cute.assume(I, divby=128)
        M_ = cute.assume(M, divby=16)
        QP = cute.make_tensor(mQP.iterator, cute.make_layout((M_, 2 * I_), stride=(2 * I_, 1)))
        B0 = cute.make_tensor(mB0.iterator, cute.make_layout((K * D_, I_), stride=(I_, 1)))
        B1 = cute.make_tensor(mB1.iterator, cute.make_layout((K * D_, I_), stride=(I_, 1)))
        cg = tcgen05.CtaGroup.TWO if TWO else tcgen05.CtaGroup.ONE
        op = tcgen05.MmaF16BF16Op(BFloat16, Float32, (256 if TWO else 128, NW, 16), cg,
                                  tcgen05.OperandSource.TMEM if TA else tcgen05.OperandSource.SMEM,
                                  OperandMajorMode.K, OperandMajorMode.K)  # fmt: skip
        tiled_mma = cute.make_tiled_mma(op)
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        fa_l = sm100_utils.make_smem_layout(OperandMajorMode.K, (128, TCBK), Float32, 1)
        fb_l = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), Float32, 1)
        ta = cpasync.make_tiled_tma_atom(
            tma_op, QP, cute.slice_(fa_l, (None, None, 0)), (128, TCBK)
        )
        if const_expr(SKIP):
            fa_h = sm100_utils.make_smem_layout(OperandMajorMode.K, (64, TCBK), Float32, 1)
            tah = cpasync.make_tiled_tma_atom(
                tma_op, QP, cute.slice_(fa_h, (None, None, 0)), (64, TCBK)
            )
        else:
            tah = ta
        tb0 = cpasync.make_tiled_tma_atom(
            tma_op, B0, cute.slice_(fb_l, (None, None, 0)), (NWS, TCBK)
        )
        tb1 = cpasync.make_tiled_tma_atom(
            tma_op, B1, cute.slice_(fb_l, (None, None, 0)), (NWS, TCBK)
        )
        tp0 = tb0
        tp1 = tb0
        tp2 = tb0
        if const_expr(PB):
            lp = cute.make_layout((2 * K * D_, I_), stride=(I_, 1))
            P0 = cute.make_tensor(cute.recast_ptr(mP0.iterator, dtype=BFloat16), lp)
            P1 = cute.make_tensor(cute.recast_ptr(mP1.iterator, dtype=BFloat16), lp)
            P2 = cute.make_tensor(cute.recast_ptr(mP2.iterator, dtype=BFloat16), lp)
            bw1 = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), BFloat16, 1)
            bw1s = cute.slice_(bw1, (None, None, 0))
            tp0 = cpasync.make_tiled_tma_atom(tma_op, P0, bw1s, (NWS, TCBK))
            tp1 = cpasync.make_tiled_tma_atom(tma_op, P1, bw1s, (NWS, TCBK))
            tp2 = cpasync.make_tiled_tma_atom(tma_op, P2, bw1s, (NWS, TCBK))
        if const_expr(TWO):
            _k_dg(
                tiled_mma,
                ta,
                tah,
                tb0,
                tb1,
                tp0,
                tp1,
                tp2,
                mOut,
                mOut2,
                mRi,
                mPerm,
                mNv,
                M,
                D,
                I,
                K,
                GR,
                mPart,
                mBd,
                mZ,
                mEmean,
                mEstd,
                mErefs,
                mEo,
                mTerm,
                mForces,
                DS,
                NTP,
                e_mode,
                clamp,
                TCBK,
                TCP,
                NW,
                NSA,
                NSB,
                TWO,
                PB,
                1,
                RS,
                False,
                ONE,
                False,
                SEG,
            ).launch(
                grid=[gx, gy, gz],
                block=[DG_THREADS, 1, 1],
                cluster=[2, 1, 1],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )
        elif const_expr(KCL > 1):
            _k_dg(
                tiled_mma,
                ta,
                tah,
                tb0,
                tb1,
                tp0,
                tp1,
                tp2,
                mOut,
                mOut2,
                mRi,
                mPerm,
                mNv,
                M,
                D,
                I,
                K,
                GR,
                mPart,
                mBd,
                mZ,
                mEmean,
                mEstd,
                mErefs,
                mEo,
                mTerm,
                mForces,
                DS,
                NTP,
                e_mode,
                clamp,
                TCBK,
                TCP,
                NW,
                NSA,
                NSB,
                TWO,
                False,
                KCL,
                RS,
                SKIP,
                ONE,
                TA,
            ).launch(
                grid=[gx, gy, gz],
                block=[DG_THREADS, 1, 1],
                cluster=[1, 1, KCL],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )
        else:
            _k_dg(
                tiled_mma,
                ta,
                tah,
                tb0,
                tb1,
                tp0,
                tp1,
                tp2,
                mOut,
                mOut2,
                mRi,
                mPerm,
                mNv,
                M,
                D,
                I,
                K,
                GR,
                mPart,
                mBd,
                mZ,
                mEmean,
                mEstd,
                mErefs,
                mEo,
                mTerm,
                mForces,
                DS,
                NTP,
                e_mode,
                clamp,
                TCBK,
                TCP,
                NW,
                NSA,
                NSB,
                TWO,
                False,
                1,
                RS,
                SKIP,
                ONE,
                TA,
            ).launch(
                grid=[gx, gy, gz],
                block=[DG_THREADS, 1, 1],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )

    return host


def _make_dgf_host(
    TCBK, TCP, NW, NSA, NSB, TWO, PB=False, KCL=1, RS=False, FLIP=False, NKS=2, ONE=False, TA=False
):
    NWS = NW // 2 if TWO else NW

    @cute.jit
    def host(
        mQP: cute.Tensor,
        mB0: cute.Tensor,
        mB1: cute.Tensor,
        mP0: cute.Tensor,
        mP1: cute.Tensor,
        mP2: cute.Tensor,
        mOut: cute.Tensor,
        mOut2: cute.Tensor,
        mRi: cute.Tensor,
        mPerm: cute.Tensor,
        mNv: cute.Tensor,
        M: Int32,
        D: Int32,
        I: Int32,  # noqa: E741
        K: Int32,
        GR: Int32,
        gx: Int32,
        gy: Int32,
        gz: Int32,
        mPart: cute.Tensor,
        mBd: cute.Tensor,
        mZ: cute.Tensor,
        mEmean: cute.Tensor,
        mEstd: cute.Tensor,
        mErefs: cute.Tensor,
        mEo: cute.Tensor,
        mTerm: cute.Tensor,
        mForces: cute.Tensor,
        DS: Int32,
        NTP: Int32,
        e_mode: Int32,
        clamp: Float32,
        stream,
    ):
        D_ = cute.assume(D, divby=128)
        I_ = cute.assume(I, divby=128)
        M_ = cute.assume(M, divby=16)
        QP = cute.make_tensor(mQP.iterator, cute.make_layout((M_, 2 * I_), stride=(2 * I_, 1)))
        B0 = cute.make_tensor(mB0.iterator, cute.make_layout((K * D_, I_), stride=(I_, 1)))
        B1 = cute.make_tensor(mB1.iterator, cute.make_layout((K * D_, I_), stride=(I_, 1)))
        cg = tcgen05.CtaGroup.TWO if TWO else tcgen05.CtaGroup.ONE
        op = tcgen05.MmaF16BF16Op(BFloat16, Float32, (256 if TWO else 128, NW, 16), cg,
                                  tcgen05.OperandSource.TMEM if TA else tcgen05.OperandSource.SMEM,
                                  OperandMajorMode.K, OperandMajorMode.K)  # fmt: skip
        tiled_mma = cute.make_tiled_mma(op)
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        fa_l = sm100_utils.make_smem_layout(OperandMajorMode.K, (128, TCBK), Float32, 1)
        fb_l = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), Float32, 1)
        if const_expr(FLIP):
            ta = cpasync.make_tiled_tma_atom(
                tma_op, B0, cute.slice_(fa_l, (None, None, 0)), (128, TCBK)
            )
            tb0 = cpasync.make_tiled_tma_atom(
                tma_op, B1, cute.slice_(fa_l, (None, None, 0)), (128, TCBK)
            )
            tb1 = cpasync.make_tiled_tma_atom(
                tma_op, QP, cute.slice_(fb_l, (None, None, 0)), (NWS, TCBK)
            )
        else:
            ta = cpasync.make_tiled_tma_atom(
                tma_op, QP, cute.slice_(fa_l, (None, None, 0)), (128, TCBK)
            )
            tb0 = cpasync.make_tiled_tma_atom(
                tma_op, B0, cute.slice_(fb_l, (None, None, 0)), (NWS, TCBK)
            )
            tb1 = cpasync.make_tiled_tma_atom(
                tma_op, B1, cute.slice_(fb_l, (None, None, 0)), (NWS, TCBK)
            )
        tp0 = tb0
        tp1 = tb0
        tp2 = tb0
        if const_expr(PB):
            lp = cute.make_layout((2 * K * D_, I_), stride=(I_, 1))
            P0 = cute.make_tensor(cute.recast_ptr(mP0.iterator, dtype=BFloat16), lp)
            P1 = cute.make_tensor(cute.recast_ptr(mP1.iterator, dtype=BFloat16), lp)
            P2 = cute.make_tensor(cute.recast_ptr(mP2.iterator, dtype=BFloat16), lp)
            bw1 = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), BFloat16, 1)
            bw1s = cute.slice_(bw1, (None, None, 0))
            tp0 = cpasync.make_tiled_tma_atom(tma_op, P0, bw1s, (NWS, TCBK))
            tp1 = cpasync.make_tiled_tma_atom(tma_op, P1, bw1s, (NWS, TCBK))
            tp2 = cpasync.make_tiled_tma_atom(tma_op, P2, bw1s, (NWS, TCBK))
        if const_expr(TWO):
            _k_dgf(
                tiled_mma,
                ta,
                tb0,
                tb1,
                tp0,
                tp1,
                tp2,
                mOut,
                mOut2,
                mRi,
                mPerm,
                mNv,
                M,
                D,
                I,
                K,
                GR,
                mPart,
                mBd,
                mZ,
                mEmean,
                mEstd,
                mErefs,
                mEo,
                mTerm,
                mForces,
                DS,
                NTP,
                e_mode,
                clamp,
                TCBK,
                TCP,
                NW,
                NSA,
                NSB,
                TWO,
                PB,
                1,
                RS,
                FLIP,
                NKS,
                ONE,
            ).launch(
                grid=[gx, gy, gz],
                block=[DG_THREADS, 1, 1],
                cluster=[2, 1, 1],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )
        elif const_expr(KCL > 1):
            _k_dgf(
                tiled_mma,
                ta,
                tb0,
                tb1,
                tp0,
                tp1,
                tp2,
                mOut,
                mOut2,
                mRi,
                mPerm,
                mNv,
                M,
                D,
                I,
                K,
                GR,
                mPart,
                mBd,
                mZ,
                mEmean,
                mEstd,
                mErefs,
                mEo,
                mTerm,
                mForces,
                DS,
                NTP,
                e_mode,
                clamp,
                TCBK,
                TCP,
                NW,
                NSA,
                NSB,
                TWO,
                False,
                KCL,
                RS,
                FLIP,
                NKS,
                ONE,
                TA,
            ).launch(
                grid=[gx, gy, gz],
                block=[DG_THREADS, 1, 1],
                cluster=[1, 1, KCL],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )
        else:
            _k_dgf(
                tiled_mma,
                ta,
                tb0,
                tb1,
                tp0,
                tp1,
                tp2,
                mOut,
                mOut2,
                mRi,
                mPerm,
                mNv,
                M,
                D,
                I,
                K,
                GR,
                mPart,
                mBd,
                mZ,
                mEmean,
                mEstd,
                mErefs,
                mEo,
                mTerm,
                mForces,
                DS,
                NTP,
                e_mode,
                clamp,
                TCBK,
                TCP,
                NW,
                NSA,
                NSB,
                TWO,
                False,
                1,
                RS,
                FLIP,
                NKS,
                ONE,
            ).launch(
                grid=[gx, gy, gz],
                block=[DG_THREADS, 1, 1],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )

    return host


DGP_NW = 128
DGP_TCP = 16


def _make_dgp_host(TCBK, TCP, NW, NSA, NSB, DFAST, SPLIT):
    NWS = NW // 2

    @cute.jit
    def host(
        mQf: cute.Tensor,
        mQf1: cute.Tensor,
        mLo: cute.Tensor,
        mB0: cute.Tensor,
        mB1: cute.Tensor,
        mOut: cute.Tensor,
        mOut2: cute.Tensor,
        mTab: cute.Tensor,
        mPerm: cute.Tensor,
        mNv: cute.Tensor,
        M: Int32,
        D: Int32,
        I: Int32,  # noqa: E741
        K: Int32,
        GR: Int32,
        UN: Int32,
        SMAX: Int32,
        gx: Int32,
        stream,
    ):
        D_ = cute.assume(D, divby=128)
        I_ = cute.assume(I, divby=128)
        M_ = cute.assume(M, divby=16)
        la = cute.make_layout((M_, 2 * I_), stride=(4 * I_, 1))
        A0 = cute.make_tensor(cute.recast_ptr(mQf.iterator, dtype=BFloat16), la)
        A1 = cute.make_tensor(cute.recast_ptr(mQf1.iterator, dtype=BFloat16), la)
        A2 = cute.make_tensor(cute.recast_ptr(mLo.iterator, dtype=BFloat16),
                              cute.make_layout((M_, 2 * I_), stride=(2 * I_, 1)))  # fmt: skip
        B0 = cute.make_tensor(mB0.iterator, cute.make_layout((K * D_, I_), stride=(I_, 1)))
        B1 = cute.make_tensor(mB1.iterator, cute.make_layout((K * D_, I_), stride=(I_, 1)))
        op = tcgen05.MmaF16BF16Op(BFloat16, Float32, (256, NW, 16), tcgen05.CtaGroup.TWO,
                                  tcgen05.OperandSource.SMEM, OperandMajorMode.K, OperandMajorMode.K)  # fmt: skip
        tiled_mma = cute.make_tiled_mma(op)
        mma_tiler = (256, NW, TCBK)
        a_l = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, BFloat16, NSA)
        cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        ta0 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A0, a_l, mma_tiler, tiled_mma, cl_vmnk.shape)
        ta1 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A1, a_l, mma_tiler, tiled_mma, cl_vmnk.shape)
        ta2 = cute.nvgpu.make_tiled_tma_atom_A(tma_op, A2, a_l, mma_tiler, tiled_mma, cl_vmnk.shape)
        tma_opb = cpasync.CopyBulkTensorTileG2SOp()
        fb_l = sm100_utils.make_smem_layout(OperandMajorMode.K, (NWS, TCBK), Float32, 1)
        tb0 = cpasync.make_tiled_tma_atom(
            tma_opb, B0, cute.slice_(fb_l, (None, None, 0)), (NWS, TCBK)
        )
        tb1 = cpasync.make_tiled_tma_atom(
            tma_opb, B1, cute.slice_(fb_l, (None, None, 0)), (NWS, TCBK)
        )
        _k_dgp(tiled_mma, ta0, ta1, ta2, tb0, tb1, mOut, mOut2, mTab, mPerm, mNv, M, D, I, K, GR, UN, SMAX, TCBK, TCP,
               NW, NSA, NSB, DFAST, SPLIT).launch(
            grid=[gx, 1, 1], block=[DGP_THREADS, 1, 1], cluster=[2, 1, 1], stream=stream, use_pdl=True,
            min_blocks_per_mp=1,
        )  # fmt: skip

    return host


def _f(dtype, align=16):
    return make_fake_tensor(dtype, (cute.sym_int(),), stride=(1,), assumed_align=align)


_CACHE: dict = {}


def _compile(name, *key):
    k = (name,) + key
    fn = _CACHE.get(k)
    if fn is not None:
        return fn
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    i1 = Int32(1)
    f1 = Float32(1.0)
    if name == "norm":
        TNRM, NCH1, MX, ZO, CMP, EXACT, CMPL, CNU, NBL, KC, TB = key

        @cute.jit
        def host(mX, mG, mSid, mDsid, mD2s, mNp, mMc, mMv, mRi, mZo, mBlk, mBoff, mPerm, mInv, mNv, M: Int32, D: Int32,
                 S: Int32, K: Int32, eps: Float32, gx: Int32, DSN: Int32, stream):  # fmt: skip
            _k_norm(mX, mG, mSid, mDsid, mD2s, mNp, mMc, mMv, mRi, mZo, mBlk, mBoff, mPerm, mInv, mNv, M, D, S, K, eps,
                    TNRM, NCH1, MX, ZO, CMP, EXACT, CMPL, CNU, NBL, KC, DSN, TB).launch(grid=[gx, 1, 1], block=[NM_TT, 1, 1], stream=stream,
                                                                 use_pdl=CMP and not CMPL)  # fmt: skip

        fn = cute.compile(host, _f(Float32), _f(Float32), _f(Int64, 8), _f(Int64, 8), _f(Int64, 8), _f(Int32),
                          _f(Int32, 4), _f(Float32), _f(Int32, 16), _f(Float32), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4),
                          _f(Int32, 4), _f(Int32, 4), i1, i1, i1, i1, f1, i1, i1, stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "tc":
        OUT, GRAD, TCBK, TCP, HN, MX, TWO, CMP = key
        fn = cute.compile(_make_tc_host(OUT, GRAD, TCBK, TCP, HN, MX, TWO, CMP), _f(BFloat16), _f(BFloat16),
                          _f(BFloat16), _f(Float32), _f(Float32), _f(Float32, 4), _f(Float32), _f(Float32),
                          _f(Int32, 4), _f(Float32), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4), i1, i1, i1, i1, i1,
                          f1, i1, i1, i1, i1, stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "tcp":
        OUT, GRAD, TCBK, TCP, HN, MX, TWO, CMP, PRE, NOSCAN = key
        fn = cute.compile(_make_tcp_host(OUT, GRAD, TCBK, TCP, HN, MX, TWO, CMP, PRE, NOSCAN), _f(BFloat16), _f(BFloat16),
                          _f(BFloat16), _f(Float32), _f(Float32), _f(Int32, 16), _f(Int32, 16), _f(Int32, 16),
                          _f(Float32, 4), _f(Float32), _f(Float32),
                          _f(Int32, 4), _f(Float32), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4), i1, i1, i1,
                          i1, i1, f1, i1, i1, i1, i1, i1, stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "dg":
        TCBK, TCP, NW, NSA, NSB, TWO, PB, KCL, RS, SKIP, ONE, TA, SEG = (key + (False,))[:13]
        fn = cute.compile(_make_dg_host(TCBK, TCP, NW, NSA, NSB, TWO, PB, KCL, RS, SKIP, ONE, TA, SEG), _f(Float32), _f(Float32),
                          _f(Float32), _f(Int32, 16), _f(Int32, 16), _f(Int32, 16),
                          _f(Float32), _f(Float32), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4), i1, i1, i1, i1, i1, i1,
                          i1, i1, _f(Float32), _f(Float32, 4), _f(Int64, 8), _f(Float64, 8), _f(Float64, 8),
                          _f(Float64, 8), _f(Float32), _f(Float64, 8), _f(Float32, 4), i1, i1, i1, f1, stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "dgf":
        TCBK, TCP, NW, NSA, NSB, TWO, PB, KCL, RS, FLIP, NKS, ONE, TA = key
        fn = cute.compile(_make_dgf_host(TCBK, TCP, NW, NSA, NSB, TWO, PB, KCL, RS, FLIP, NKS, ONE, TA), _f(Float32), _f(Float32),
                          _f(Float32), _f(Int32, 16), _f(Int32, 16), _f(Int32, 16),
                          _f(Float32), _f(Float32), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4), i1, i1, i1, i1, i1, i1,
                          i1, i1, _f(Float32), _f(Float32, 4), _f(Int64, 8), _f(Float64, 8), _f(Float64, 8),
                          _f(Float64, 8), _f(Float32), _f(Float64, 8), _f(Float32, 4), i1, i1, i1, f1, stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "wsplit":
        (WF,) = key

        @cute.jit
        def host(mWg, mWu, mP0, mP1, mP2, KDI8: Int32, DI: Int32, gx: Int32, stream):  # fmt: skip
            _k_wsplit(mWg, mWu, mP0, mP1, mP2, KDI8, DI, WF).launch(grid=[gx, 1, 1], block=[WS_TT, 1, 1],
                                                                   stream=stream, use_pdl=True)  # fmt: skip

        fn = cute.compile(host, _f(Float32, 16), _f(Float32, 16), _f(Int32, 16), _f(Int32, 16), _f(Int32, 16), i1, i1,
                          i1, stream, options="--enable-tvm-ffi")  # fmt: skip
    elif name == "scan":
        (KC,) = key

        @cute.jit
        def host(mCnt, mBoff, mNv, M: Int32, stream):  # fmt: skip
            _k_scan(mCnt, mBoff, mNv, M, KC).launch(
                grid=[1, 1, 1], block=[SC_T, 1, 1], stream=stream, use_pdl=True
            )

        fn = cute.compile(
            host, _f(Int32, 4), _f(Int32, 4), _f(Int32, 4), i1, stream, options="--enable-tvm-ffi"
        )
    elif name == "rows":
        (KC,) = key

        @cute.jit
        def host(mSid, mDsid, mD2s, mRi, mBlk, mCnt, M: Int32, S: Int32, gx: Int32, stream):  # fmt: skip
            _k_rows(mSid, mDsid, mD2s, mRi, mBlk, mCnt, M, S, KC).launch(grid=[gx, 1, 1], block=[RW_T, 1, 1],
                                                                         stream=stream)  # fmt: skip

        fn = cute.compile(host, _f(Int64, 8), _f(Int64, 8), _f(Int64, 8), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4),
                          i1, i1, i1, stream, options="--enable-tvm-ffi")  # fmt: skip
    elif name == "dgp":
        TCBK, TCP, NW, NSA, NSB, DFAST, SPLIT = key
        fn = cute.compile(_make_dgp_host(TCBK, TCP, NW, NSA, NSB, DFAST, SPLIT), _f(Float32), _f(Float32),
                          _f(Float32), _f(Float32), _f(Float32), _f(Float32), _f(Float32), _f(Int32, 4), _f(Int32, 4),
                          _f(Int32, 4), i1, i1, i1, i1, i1, i1, i1, i1, stream, options="--enable-tvm-ffi")  # fmt: skip
    elif name == "qps":
        (NCHQ,) = key

        @cute.jit
        def host(mQf, mQw, mLw, mNv, M: Int32, I: Int32, gx: Int32, stream):  # fmt: skip  # noqa: E741
            _k_qps(mQf, mQw, mLw, mNv, M, I, NCHQ).launch(grid=[gx, 1, 1], block=[QPS_TT, 1, 1], stream=stream,
                                                         use_pdl=True)  # fmt: skip

        fn = cute.compile(host, _f(Float32), _f(Int32), _f(Int32), _f(Int32, 4), i1, i1, i1, stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "rsum":
        (OUT,) = key

        @cute.jit
        def host(mPart, mBd, mRi, mZ, mEmean, mEstd, mErefs, mFmean, mFstd, mEo, mTerm, mForces, mSt, mSid, mBlk,
                 M: Int32, K: Int32, DS: Int32, S: Int32, slot0: Int32, NTP: Int32, e_mode: Int32, f_mode: Int32,
                 clamp: Float32, gx: Int32, gy: Int32, stream):  # fmt: skip
            _k_rsum(mPart, mBd, mRi, mZ, mEmean, mEstd, mErefs, mFmean, mFstd, mEo, mTerm, mForces, mSt, mSid, mBlk,
                    M, K, DS, S, slot0, NTP, e_mode, f_mode, clamp, OUT).launch(
                grid=[gx, gy, 1], block=[RS_R * RS_G, 1, 1], stream=stream, use_pdl=True
            )  # fmt: skip

        fn = cute.compile(host, _f(Float32), _f(Float32, 4), _f(Int32, 4), _f(Int64, 8), _f(Float64, 8),
                          _f(Float64, 8), _f(Float64, 8), _f(Float64, 8), _f(Float64, 8), _f(Float32),
                          _f(Float64, 8), _f(Float32, 4), _f(Float32), _f(Int64, 8), _f(Int32, 4),
                          i1, i1, i1, i1, i1, i1, i1, i1, f1, i1, i1, stream, options="--enable-tvm-ffi")  # fmt: skip
    elif name == "gtail":
        TT, NCH2, TAIL, FSM, EC, RB, CL, NPG, NBE, SKC = key

        @cute.jit
        def host(mX, mG, mOut, mOut2, mRi, mEo, mEstd, mInv, mTab, mNv, mSid, mBlk, mTerm, mSt, mDsid, mSmean, mSstd,
                 mEnergy, mStress, M: Int32, D: Int32, K: Int32, DS: Int32, e_mode: Int32, clamp: Float32, eps: Float32,
                 SK: Int32, NDT: Int32, S: Int32, s_mode: Int32, s_pool: Int32, NG: Int32, gx: Int32, mPart, mBd, mZ,
                 mEmean, mErefs, mForces, mD2s, NTP: Int32, NGP: Int32, stream):  # fmt: skip
            if const_expr(EC):
                _k_gtail(mX, mG, mOut, mOut2, mRi, mEo, mEstd, mInv, mTab, mNv, mSid, mBlk, mTerm, mSt, mDsid, mSmean,
                         mSstd, mEnergy, mStress, M, D, K, DS, e_mode, clamp, eps, SK, NDT, S, s_mode, s_pool, NG, mPart,
                         mBd, mZ, mEmean, mErefs, mForces, mD2s, NTP, NGP, TT, NCH2, TAIL, DGP_NW, FSM, EC, RB, CL,
                         NPG, NBE, SKC).launch(grid=[gx, 1, 1], block=[GT_TT, 1, 1], cluster=[CL, 1, 1], stream=stream,
                                     use_pdl=True)  # fmt: skip
            else:
                _k_gtail(mX, mG, mOut, mOut2, mRi, mEo, mEstd, mInv, mTab, mNv, mSid, mBlk, mTerm, mSt, mDsid, mSmean,
                         mSstd, mEnergy, mStress, M, D, K, DS, e_mode, clamp, eps, SK, NDT, S, s_mode, s_pool, NG, mPart,
                         mBd, mZ, mEmean, mErefs, mForces, mD2s, NTP, NGP, TT, NCH2, TAIL, DGP_NW, FSM, False, 64, 1,
                         1, 1, SKC).launch(
                    grid=[gx, 1, 1], block=[GT_TT, 1, 1], stream=stream, use_pdl=True)  # fmt: skip

        fn = cute.compile(host, _f(Float32), _f(Float32), _f(Float32), _f(Float32), _f(Int32, 4), _f(Float32),
                          _f(Float64, 8), _f(Int32, 4), _f(Int32, 4), _f(Int32, 4), _f(Int64, 8), _f(Int32, 4),
                          _f(Float64, 8), _f(Float32), _f(Int64, 8), _f(Float64, 8), _f(Float64, 8), _f(Float64, 8),
                          _f(Float32), i1, i1, i1, i1, i1, f1, f1, i1, i1, i1, i1, i1, i1, i1, _f(Float32),
                          _f(Float32, 4), _f(Int64, 8), _f(Float64, 8), _f(Float64, 8), _f(Float32, 4), _f(Int64, 8), i1, i1,
                          stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "fin":
        OUT, TF, SMALL = key

        @cute.jit
        def host(mSid, mBlk, mTerm, mSt, mDsid, mSmean, mSstd, mEnergy, mStress, M: Int32, S: Int32, K: Int32,
                 DS: Int32, s_mode: Int32, s_pool: Int32, gx: Int32, gy: Int32, stream):  # fmt: skip
            _k_fin(mSid, mBlk, mTerm, mSt, mDsid, mSmean, mSstd, mEnergy, mStress, M, S, K, DS, s_mode, s_pool, OUT,
                   TF, SMALL).launch(grid=[gx, gy, 1], block=[TF, 1, 1], stream=stream, use_pdl=True)  # fmt: skip

        fn = cute.compile(host, _f(Int64, 8), _f(Int32, 4), _f(Float64, 8), _f(Float32), _f(Int64, 8), _f(Float64, 8),
                          _f(Float64, 8), _f(Float64, 8), _f(Float32), i1, i1, i1, i1, i1, i1, i1, i1, stream,
                          options="--enable-tvm-ffi")  # fmt: skip
    elif name == "rfc":
        OUT, RB, CL, NB = key

        @cute.jit
        def host(mPart, mBd, mZ, mSid, mDsid, mEmean, mEstd, mErefs, mFmean, mFstd, mSmean, mSstd, mForces, mEnergy,
                 mStress, M: Int32, K: Int32, DS: Int32, S: Int32, NTP: Int32, e_mode: Int32, f_mode: Int32,
                 s_mode: Int32, s_pool: Int32, clamp: Float32, stream):  # fmt: skip
            _k_rfc(mPart, mBd, mZ, mSid, mDsid, mEmean, mEstd, mErefs, mFmean, mFstd, mSmean, mSstd, mForces, mEnergy,
                   mStress, M, K, DS, S, NTP, e_mode, f_mode, s_mode, s_pool, clamp, OUT, RB, CL, 512 // RB,
                   NB).launch(
                grid=[CL, K, 1], block=[512, 1, 1], cluster=[CL, 1, 1], stream=stream, use_pdl=True
            )  # fmt: skip

        fn = cute.compile(host, _f(Float32), _f(Float32, 4), _f(Int64, 8), _f(Int64, 8), _f(Int64, 8), _f(Float64, 8),
                          _f(Float64, 8), _f(Float64, 8), _f(Float64, 8), _f(Float64, 8), _f(Float64, 8),
                          _f(Float64, 8), _f(Float32, 4), _f(Float64, 8), _f(Float32),
                          i1, i1, i1, i1, i1, i1, i1, i1, i1, f1, stream, options="--enable-tvm-ffi")  # fmt: skip
    else:
        raise KeyError(name)
    _CACHE[k] = fn
    return fn


def _al(n):
    return (n + 255) // 256 * 256


_SMS: dict = {}


def _sms(dev) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SMS.get(idx)
    if n is None:
        n = _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return n


FLIP_M = 256
FLIP_ON = True
FLIP_MS = True
FLIP_MS_SEGX = 2.0


def _maxcl(sms, kcl):
    """Split-K clusters of ``kcl`` CTAs co-resident in one wave at one CTA per SM, from the device's SM count: a cluster lives inside one GPC, so the usable share of the SMs shrinks as clusters grow (GPC packing loss)."""
    return max(1, int(sms * (7 if kcl <= 4 else 5.2) / 8) // kcl)


DCMP_ON = True
SEG_DEV = True
GT_W128 = True
TC_CMP_M = 256


def _flip_ok(m, d, s_n, od, sms):
    """Gradient mode, M <= FLIP_M: the transposed dgrad (``_k_dgf``) when its grid (one cluster per D tile and 64-row tile) fits one wave with clusters of >= 4 CTAs."""
    if not FLIP_ON or od != 1 or m > FLIP_M or d > 2048:
        return False
    dt = d // 128
    if dt * 2 * (-(-m // 128)) > _maxcl(sms, 4):
        return False
    if m <= 128:
        return s_n >= 2 or (dt & (dt - 1)) != 0 or dt >= 8
    return s_n >= 2


def _flip_plan(m, d, sms):
    """(K cluster size, K splits) of the transposed dgrad: one block of <= 64 owned rows splits K over NKS clusters (the first writes the output, the others workspace slabs the tail adds in order); 8-CTA clusters when every D tile's two K halves fit one wave of them, else 4-CTA clusters and three K splits when those fit one wave."""
    dt = d // 128
    nq = 2 * (-(-m // 128))
    if dt * max(nq, 2) <= _maxcl(sms, 8):
        return 8, 2
    if m <= 128 and dt * 3 <= _maxcl(sms, 4):
        return 4, 3
    return 4, 2


def run(
    x, g_final, w_gate, w_up, w_down, b_down, e_mean, e_std, e_refs, f_mean, f_std, s_mean, s_std, dataset_to_slot,
    Z, sid, dataset_id, workspace, eps, down_scale, atom_clamp, e_mode, f_mode, s_mode, s_pool,
    energy, forces, stress, dEdh,
):  # fmt: skip
    m, d = int(x.shape[0]), int(x.shape[1])
    k_, i = int(w_gate.shape[0]), int(w_gate.shape[2])
    od = int(w_down.shape[2])
    ds_n = int(e_mean.shape[1])
    s_n = int(dataset_id.shape[0])
    grad = od == 1
    eps, s, clamp = float(eps), float(down_scale), float(atom_clamp)
    e_mode, f_mode, s_mode, s_pool = int(e_mode), int(f_mode), int(s_mode), int(s_pool)
    ws = workspace
    sms = _sms(x.device)
    if m < 48:
        raise ValueError(f"postlayer_mid sm100: m={m} rows is below the kernel floor (48 rows)")
    wsb = int(ws.shape[0])
    off = 0

    def take(nbytes):
        nonlocal off
        o = off
        off = _al(off + nbytes)
        return ws[o : o + nbytes]

    mc = take(8 * m).view(torch.int32)
    mv = take(8 * m).view(torch.float32)
    ri = take(8 * m).view(torch.int32)
    blk = take(8 * (-(-m // 128))).view(torch.int32)
    eo = take(4 * m * k_).view(torch.float32)
    term = take(8 * m * k_).view(torch.float64)
    st = take(24 * m * k_ if od == 10 else 16).view(torch.float32)
    boff = take(4 * NCAT * (-(-m // 128))).view(torch.int32)
    bcnt = take(4 * NCAT * (-(-m // 128))).view(torch.int32)
    nvb = take(64).view(torch.int32)
    perm = take(4 * m).view(torch.int32)
    inv = take(4 * m).view(torch.int32)
    qp = take(8 * m * i if grad else 16).view(torch.float32)
    mt0 = -(-m // 128)
    t64q = (i // 64) * k_
    one3 = bool(
        mt0 == 3 and d <= 1024 and -(-mt0 * t64q // sms) < -(-((mt0 + 1) // 2) * t64q // (sms // 2))
    )
    two0 = TWO_ON and mt0 >= 2 and not one3
    units0 = sms // 2 if two0 else sms
    tiles64 = ((mt0 + (mt0 % 2)) // 2 if two0 else mt0) * (i // 64) * k_
    one_shot = OS32_ON and mt0 == 1 and tiles64 > units0
    hn = 32 if (2 * tiles64 <= units0 or one_shot) else 64
    mx = (2 if (d > 1024 or m <= 64) else 1) if MX_ON else 0
    nt = i // hn
    ntp = 2 * nt if grad else nt
    per_slot = 4 * ntp * od * m
    avail = wsb - off - _al(6 * m * d) - 2048
    grp = max(1, min(k_, avail // per_slot))
    lo_off = off
    part = take(per_slot * grp).view(torch.float32)
    np_b = take(6 * m * d)
    npk = np_b.view(torch.int32)
    nb16 = np_b.view(torch.bfloat16)
    npv = tuple(nb16[p * m * d : (p + 1) * m * d] for p in range(3))
    if not (off <= wsb):
        raise AssertionError("workspace too small")
    pbytes = 4 * k_ * d * i
    pre = bool(PRE_ON and TWO_ON and m >= PRE_M and 3 * pbytes <= PRE_MAXB
               and wsb - off >= 3 * _al(pbytes))  # fmt: skip
    if pre:
        pw = tuple(take(pbytes).view(torch.int32) for _ in range(3))
    else:
        pw = (npk, npk, npk)
    tcp_h = HEAD_TCP_ONE if m <= 128 else HEAD_TCP
    mt = -(-m // 128)
    two = TWO_ON and mt >= 2 and not one3
    mtp = mt + (mt % 2) if two else mt
    d4 = d // 4
    tnrm = 128 if (d4 > 256 or m <= 512) else 32
    nch1 = max(1, -(-d4 // tnrm))
    sidf = sid.view(-1)
    dsid = dataset_id.view(-1)
    d2s = dataset_to_slot.view(-1)
    xf = x.view(-1)
    cmp = PERSIST_HEAD and (
        grad or (m >= 16384 and (mtp // 2 if two else mt) * nt > (sms // 2 if two else sms))
    )
    if DCMP_ON and not grad and m <= 2048 and int(Z.shape[0]) >= 2:
        tr = 256 if two else 128
        if (-(-m // tr) * tr - m) + 64 * int(Z.shape[0]) > tr:
            cmp = PERSIST_HEAD
    cmpl = cmp and m <= 2048 and (m // (NM_TT // tnrm)) * m <= 600_000
    if cmp and not cmpl:
        nb_ = -(-m // 128)
        _compile("rows", k_)(sidf, dsid, d2s, ri, blk, bcnt, m, s_n, nb_)
        _compile("scan", k_)(bcnt, boff, nvb, m)
    if (d4 < 256 and (m <= 512 or (cmp and m <= 1024))) or (d4 == 256 and cmp and m <= 1024):
        tnrm = 64
        nch1 = max(1, -(-d4 // tnrm))
    cnu = -(-m // NM_TT) if cmpl else 8
    nbl = -(-m // 128) if cmpl else 16
    tb = NM_TB_ON and (cmp or TB_DIRECT) and s_n <= NM_TB and ds_n <= NM_TB
    _compile("norm", tnrm, nch1, mx, not grad, cmp, d4 % tnrm == 0, cmpl, cnu, nbl, k_, tb)(
        xf, g_final, sidf, dsid, d2s, npk, mc, mv, ri, dEdh.view(-1), blk, boff, perm, inv, nvb, m, d, s_n, k_, eps,
        -(-m // (NM_TT // tnrm)), ds_n,
    )  # fmt: skip
    wg = w_gate.view(-1)
    wu = w_up.view(-1)
    if pre:
        kdi8 = k_ * d * i // 8
        _compile("wsplit", False)(wg, wu, *pw, kdi8, d * i, -(-kdi8 // WS_TT))
    wd = w_down.view(-1)
    bd = b_down.view(-1)
    zf = Z.view(-1)
    ff = forces.view(-1)
    mrs_c = MRS_ON and grad and grp >= k_ and not pre
    pgt_c = PGT_ON and grad and grp >= k_ and not pre and s_n <= RC_S and m <= RC_CM
    nmt_h = mtp // 2 if two else mt
    units_h = sms // 2 if two else sms
    tiles_h = nmt_h * nt * grp
    tc_cmp_h = cmp and m <= TC_CMP_M
    tcp_h_active = (cmp and not tc_cmp_h) or (PERSIST_HEAD and tiles_h > units_h)
    live_part_b = per_slot * grp // 2 if (grad and tcp_h_active) else per_slot * grp
    dgp_off = lo_off + _al(live_part_b) if pgt_c else lo_off
    tcp_h_exact = (cmp and not tc_cmp_h) or (PERSIST_HEAD and tiles_h > units_h and not one_shot)
    slab_off = (
        (lo_off + _al(per_slot * grp // 2 if (grad and tcp_h_exact) else per_slot * grp))
        if pgt_c
        else lo_off
    )
    use_dgp = (
        grad and two and d % DGP_NW == 0 and wsb - dgp_off >= 4 * m * i and (d >= 1024 or m <= 8192)
    )
    dg_plan = None
    nq_f = 2 * mt
    dg_flip = bool(not pre and _flip_ok(m, d, s_n, od, sms))
    kcl_f, nks_f = _flip_plan(m, d, sms)
    while nks_f > 2 and lo_off + _al(per_slot * grp) + 4 * m * d * (nks_f - 1) > wsb:
        nks_f -= 1
    if FLIP_MS and not dg_flip and not pre and grad and s_n >= 2 and m > FLIP_M and d <= 2048:
        nq_m = 2 * mt
        seg_x = (mtp // 2 + min(k_, s_n) - 1) / (m / 256)
        kfit = [q for q in (8, 4, 2) if nq_m * (d // 128) * q <= sms]
        if seg_x > FLIP_MS_SEGX and kfit:
            dg_flip = True
            kcl_f, nks_f = kfit[0], 1
    if dg_flip:
        dg_plan = (64, nks_f, 8)
        use_dgp = False
    dg_one = bool(grad and s_n == 1 and m <= 1024)
    mrs = mrs_c and not use_dgp and dg_plan is not None and dg_plan[2] > 1
    pgt = pgt_c and not mrs
    gp = 8 if two else 16
    rfc = (
        RFC_ON
        and (not grad)
        and grp >= k_
        and s_n <= RC_S
        and (m <= RC_M or (m <= RC_DM and d <= 1024))
    )
    for g0 in range(0, k_, grp):
        nsl = min(grp, k_ - g0)
        nmt = mtp // 2 if two else mt
        units = sms // 2 if two else sms
        tiles = nmt * nt * nsl
        ntp_g = 2 * nt if grad else nt
        tc_cmp = cmp and m <= TC_CMP_M
        if (cmp and not tc_cmp) or (PERSIST_HEAD and tiles > units and not one_shot):
            ntp_g = nt
            rounds = -(-tiles // units)
            workers = -(-tiles // rounds)
            _compile("tcp", od, grad, TC_BK, tcp_h, hn, mx, two, cmp, pre, (not cmp and m <= 2048))(
                *npv, wg, wu, *pw, wd, part, qp, mc, mv, ri, blk, nvb, perm, m, d, i, k_, g0, s,
                workers * (2 if two else 1), nmt, nt, tiles, gp,
            )  # fmt: skip
        else:
            if not (not (cmp and not tc_cmp)):
                raise AssertionError(
                    "postlayer_mid head selector: the one-shot head cannot take compacted rows beyond TC_CMP_M"
                )
            _compile("tc", od, grad, TC_BK, tcp_h, hn, mx, two, tc_cmp)(
                *npv, wg, wu, wd, part, qp, mc, mv, ri, nvb, perm, m, d, i, k_, g0, s, gp, mtp, nt, nsl,
            )  # fmt: skip
        if rfc:
            rb = 128 if (m <= 128 and od == 4) else (32 if m <= 128 else (64 if m <= 512 else 128))
            _compile("rfc", od, rb, -(-m // rb), -(-ntp_g // (4 * (512 // rb))))(
                part, bd, zf, sidf, dsid, e_mean.view(-1), e_std.view(-1), e_refs.view(-1), f_mean.view(-1),
                f_std.view(-1), s_mean.view(-1), s_std.view(-1), ff, energy.view(-1), stress.view(-1),
                m, k_, ds_n, s_n, ntp_g, e_mode, f_mode, s_mode, s_pool, clamp,
            )  # fmt: skip
            continue
        if mrs or pgt:
            continue
        _compile("rsum", od)(
            part, bd, ri, zf, e_mean.view(-1), e_std.view(-1), e_refs.view(-1), f_mean.view(-1), f_std.view(-1),
            eo, term, ff, st, sidf, blk, m, k_, ds_n, s_n, g0, ntp_g, e_mode, f_mode, clamp, -(-m // RS_R), nsl,
        )  # fmt: skip
    fin_tab = (
        sidf,
        blk,
        term,
        st,
        dsid,
        s_mean.view(-1),
        s_std.view(-1),
        energy.view(-1),
        stress.view(-1),
    )
    if use_dgp:
        dout = dEdh.view(-1)
        lo = ws[dgp_off : dgp_off + 4 * m * i]
        qpi = qp.view(torch.int32)
        nchq = max(1, -(-(2 * i // 4) // QPS_TT))
        _compile("qps", nchq)(qp, qpi, lo.view(torch.int32), nvb, m, i, m)
        dfast = m >= 32768
        ndt = d // DGP_NW
        units = sms // 2
        npr = mtp // 2
        split = (2 * i // TC_BK) % DGP_TCP == 0 and i >= 512
        o2 = _al(dgp_off + 4 * m * i)
        tab_b = 4 * (npr + k_ - 1) * ndt
        o3 = _al(o2 + tab_b)
        smax = min(units // 2, (wsb - o3) // (256 * DGP_NW * 4)) if o3 <= wsb else 0
        if smax <= 0:
            split = False
            smax = 0
        if not (o2 + tab_b <= wsb):
            raise AssertionError("workspace too small for the dgrad tile table")
        tab = ws[o2 : o2 + tab_b].view(torch.int32)
        slab = ws[o3 : o3 + smax * 256 * DGP_NW * 4].view(torch.float32) if split else dout
        gx = 2 * ((npr + k_ - 1) * ndt + units)
        _compile("dgp", TC_BK, DGP_TCP, DGP_NW, 5, 4, dfast, split)(qp, qp[i:], lo.view(torch.float32), wg, wu, dout,
                                                                   slab, tab, perm, nvb, m, d, i, k_, 4, units, smax,
                                                                   gx)  # fmt: skip
        d4 = d // 4
        tpr = 32 if d4 <= 256 else (64 if d4 <= 512 else 128)
        if m <= 2048 and d4 <= 256:
            tpr = 128 if m <= 512 else 64
        if GT_W128 and 256 < d4 <= 512:
            tpr = 128
        nch2 = max(1, -(-d4 // tpr))
        ng = -(-m // (GT_TT // tpr))
        if pgt:
            rb = 64 if m <= 512 else (128 if m <= 1024 else 256)
            cl = -(-m // rb)
            ngp = -(-ng // cl) * cl
            _compile("gtail", tpr, nch2, True, m <= 64 * 256, True, rb, cl, -(-ntp_g // tpr),
                     -(-ntp_g // (4 * (GT_TT // rb))), 1)(
                xf, g_final, dout, slab, ri, eo, e_std.view(-1), inv, tab, nvb, *fin_tab, m, d, k_, ds_n, e_mode,
                clamp, eps, 1, ndt, s_n, s_mode, s_pool, ng, ngp + k_ * cl, part, bd, zf, e_mean.view(-1),
                e_refs.view(-1), ff, d2s, ntp_g, ngp,
            )  # fmt: skip
        else:
            _compile("gtail", tpr, nch2, True, m <= 64 * 256, False, 64, 1, 1, 1, 1)(
                xf, g_final, dout, slab, ri, eo, e_std.view(-1), inv, tab, nvb, *fin_tab, m, d, k_, ds_n, e_mode,
                clamp, eps, 1, ndt, s_n, s_mode, s_pool, ng, ng + s_n * k_, part, bd, zf, e_mean.view(-1),
                e_refs.view(-1), ff, d2s, ntp_g, ng,
            )  # fmt: skip
    elif grad:
        dout = dEdh.view(-1)
        dunits = sms // 2 if two else sms
        dtiles = (mtp // 2 if two else mt) * (d // DG_NW)
        sk = 1
        dg_nw = DG_NW
        kcl = 1
        if dg_plan is not None:
            dg_nw, sk, kcl = dg_plan
        elif dtiles < 4 * dunits:
            e1 = dtiles / (dunits * -(-dtiles // dunits))
            e2 = 2 * dtiles / (dunits * -(-2 * dtiles // dunits))
            if e2 > 1.08 * e1:
                sk = 2
        seg_density = (mtp // 2 + min(k_, s_n) - 1) / (m / 256)
        seg = bool(
            SEG_ON
            and two
            and dg_plan is not None
            and kcl == 1
            and s_n >= 2
            and k_ >= 2
            and not dg_one
            and not dg_flip
            and (d > 768 or seg_density > 2.0)
        )
        seg_dev = bool(seg and SEG_DEV)
        if seg_dev:
            nslab_ = (wsb - slab_off) // _al(4 * m * d)
            nkb2 = (2 * i) // DG_BK
            sk = max(1, min(8, nslab_ + 1, nkb2 // 8, -(-dunits // (d // dg_nw))))
        if dg_flip:
            flip_off = lo_off + _al(per_slot * grp)
            if not (flip_off + 4 * m * d * (nks_f - 1) <= wsb):
                raise AssertionError("workspace too small for the transposed dgrad's slabs")
            dout2 = ws[flip_off : flip_off + 4 * m * d * (nks_f - 1)].view(torch.float32)
        elif kcl > 1 and sk == 1:
            dout2 = dout
        elif dg_plan is not None and sk > 1:
            dout2 = ws[slab_off : slab_off + 4 * m * d * (sk - 1)].view(torch.float32)
        else:
            dout2 = np_b.view(torch.float32)[: m * d] if sk > 1 else dout
        if dg_flip:
            ta_f = DGF_TA and kcl_f > 1
            _compile("dgf", TC_BK, 32, 64, DGF_NSA if ta_f else DG_NSA + 1, DGF_NSB if ta_f else DG_NSB, False, False,
                     kcl_f, mrs, True, nks_f, dg_one, ta_f)(
                qp, wg, wu, npk, npk, npk, dout, dout2, ri, perm, nvb, m, d, i, k_, 8, d // 128, 1,
                max(nq_f, nks_f) * kcl_f,
                part, bd, zf, e_mean.view(-1), e_std.view(-1), e_refs.view(-1), eo, term, ff, ds_n, ntp_g, e_mode, clamp,
            )  # fmt: skip
        elif kcl > 1:
            ta_d = DGF_TA
            _compile("dg", TC_BK, DG_TCP, 64, DGF_NSA if ta_d else DG_NSA + 1, DGF_NSB if ta_d else DG_NSB, False, False,
                     kcl, mrs, m <= 128, dg_one, ta_d)(
                qp, wg, wu, npk, npk, npk, dout, dout2, ri, perm, nvb, m, d, i, k_, 8, mt, d // 64, kcl * sk,
                part, bd, zf, e_mean.view(-1), e_std.view(-1), e_refs.view(-1), eo, term, ff, ds_n, ntp_g, e_mode, clamp,
            )  # fmt: skip
        elif two:
            pb = DG_PB_ON and not mrs and not pgt
            pwd = pw
            if pb and not pre:
                reg = wsb - lo_off
                pb = sk == 1 and 3 * _al(pbytes) <= min(reg, _al(per_slot * grp) + 6 * m * d)
                if pb:
                    pwd = tuple(ws[lo_off + q * _al(pbytes):lo_off + q * _al(pbytes) + pbytes].view(torch.int32)
                                for q in range(3))  # fmt: skip
                    kdi8 = k_ * d * i // 8
                    _compile("wsplit", True)(wg, wu, *pwd, kdi8, d * i, -(-kdi8 // WS_TT))
            if not pb:
                pwd = (npk, npk, npk)
            nsb2 = DG_NSB2 + (1 if pb else 0) + (DG_NSB64 if dg_nw == 64 and not pb else 0)
            _compile("dg", DG_BK, DG_TCP * TC_BK // DG_BK, dg_nw, DG_NSA2, nsb2, True, pb, 1,
                     mrs, False, dg_one and not pb, False, seg)(
                qp, wg, wu, *pwd, dout, dout2, ri, perm, nvb, m, d, i, k_, dunits if seg_dev else 4,
                2 * (mtp // 2 + k_ - 1) if seg else mtp, d // dg_nw, sk,
                part, bd, zf, e_mean.view(-1), e_std.view(-1), e_refs.view(-1), eo, term, ff, ds_n, ntp_g, e_mode, clamp,
            )  # fmt: skip
        else:
            ta_1 = DGF_TA and dg_nw == 64
            _compile("dg", TC_BK, DG_TCP, dg_nw, DGF_NSA if ta_1 else DG_NSA, DGF_NSB if ta_1 else DG_NSB, False, False, 1,
                     mrs, m <= 128, dg_one, ta_1)(
                qp, wg, wu, npk, npk, npk, dout, dout2, ri, perm, nvb, m, d, i, k_, 8, mt, d // dg_nw, sk,
                part, bd, zf, e_mean.view(-1), e_std.view(-1), e_refs.view(-1), eo, term, ff, ds_n, ntp_g, e_mode, clamp,
            )  # fmt: skip
        d4 = d // 4
        tpr = 32 if d4 <= 256 else (64 if d4 <= 512 else 128)
        if m <= 2048 and d4 <= 256:
            tpr = 128 if m <= 512 else 64
        if GT_W128 and 256 < d4 <= 512:
            tpr = 128
        nch2 = max(1, -(-d4 // tpr))
        ng = -(-m // (GT_TT // tpr))
        if pgt:
            rb = 64 if m <= 512 else (128 if m <= 1024 else 256)
            cl = -(-m // rb)
            ngp = -(-ng // cl) * cl
            _compile("gtail", tpr, nch2, False, m <= 64 * 256, True, rb, cl, -(-ntp_g // tpr),
                     -(-ntp_g // (4 * (GT_TT // rb))), sk)(
                xf, g_final, dout, dout2, ri, eo, e_std.view(-1), inv, nvb, nvb, *fin_tab, m, d, k_, ds_n, e_mode, clamp,
                eps, 0 if seg_dev else sk, 1, s_n, s_mode, s_pool, ng, ngp + k_ * cl, part, bd, zf, e_mean.view(-1), e_refs.view(-1), ff, d2s,
                ntp_g, ngp,
            )  # fmt: skip
        else:
            _compile("gtail", tpr, nch2, False, m <= 64 * 256, False, 64, 1, 1, 1, sk)(
                xf, g_final, dout, dout2, ri, eo, e_std.view(-1), inv, nvb, nvb, *fin_tab, m, d, k_, ds_n, e_mode, clamp,
                eps, 0 if seg_dev else sk, 1, s_n, s_mode, s_pool, ng, ng + s_n * k_, part, bd, zf, e_mean.view(-1), e_refs.view(-1), ff, d2s,
                ntp_g, ng,
            )  # fmt: skip
    if not grad and not rfc:
        _compile("fin", od, 256, m <= 64 * 256)(
            sidf, blk, term, st, dsid, s_mean.view(-1), s_std.view(-1), energy.view(-1), stress.view(-1),
            m, s_n, k_, ds_n, s_mode, s_pool, s_n, k_,
        )  # fmt: skip
