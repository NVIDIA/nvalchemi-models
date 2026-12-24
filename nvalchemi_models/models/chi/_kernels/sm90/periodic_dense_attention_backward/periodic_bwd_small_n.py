# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused periodic dense-head attention BACKWARD over contract-v3 tile tables (default class, bf16 operands), CuTe DSL / Hopper."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import periodic_bwd_large_n
import torch
from cutlass import Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
EMPTY = -1.0e30
RT, CT, DH = 128, 32, 128
LO_SCALE = 65536.0
THREADS = 256
SR = 32
BF16 = cutlass.BFloat16
F16 = cutlass.Float16


def setup(context):
    axes = context["axes"] if isinstance(context, dict) else context.axes
    if int(axes["N"]) > 4096:
        return periodic_bwd_large_n.setup(context)
    return {"state": None, "input_buffers": {}}


def _smem_layout(dtype, rows, cols, k_major):
    """Swizzled WGMMA operand layout of logical shape (rows, cols)."""
    if k_major:
        atom = warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, dtype, cols), dtype
        )
        return cute.tile_to_shape(atom, (rows, cols), order=(0, 1))
    atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(LayoutEnum.COL_MAJOR, dtype, rows), dtype
    )
    return cute.tile_to_shape(atom, (rows, cols), order=(1, 0))


def _transpose_view(a):
    shape = (a.shape[1], a.shape[0])
    return cute.composition(a, cute.make_ordered_layout(shape, order=(1, 0)))


@cute.jit
def _gemm(tiled_mma, acc, tA, tB, accumulate):
    warpgroup.fence()
    mma_atom = cute.make_mma_atom(tiled_mma.op)
    mma_atom.set(warpgroup.Field.ACCUMULATE, accumulate)
    for k in cutlass.range_constexpr(cute.size(tA.shape[2])):
        cute.gemm(mma_atom, acc, tA[None, None, k], tB[None, None, k], acc)
        mma_atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _step_sync(ns: cutlass.Constexpr[int], at: cutlass.Constexpr[int], ob: cutlass.Constexpr[bool]):
    """Consumer pipeline barriers."""
    if const_expr(at == 3 or (at == 0 and ob)):
        warpgroup.wait_group(0)
        cute.arch.cp_async_wait_group(0 if at == 3 else ns - 2)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()
    if const_expr(at == 1 and not ob):
        cute.arch.cp_async_wait_group(ns - 1)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()
    if const_expr(at == 2 and not ob):
        warpgroup.wait_group(0)
        cute.arch.sync_threads()


@cute.jit
def _lower_bound(arr, lo, hi, key):
    """first index i in [lo, hi) with arr[i] >= key (hi if none)."""
    lo_, hi_ = Int32(lo), Int32(hi)
    while lo_ < hi_:
        mid = (lo_ + hi_) // 2
        if arr[mid] < key:
            lo_ = mid + 1
        else:
            hi_ = mid
    return lo_


def _aligned(t):
    """Promise the compiler that every non-leading stride is a multiple of 8 elements (16 B for bf16)."""
    strides = tuple(
        cute.assume(s, divby=8) if not isinstance(s, int) else s for s in t.stride[:-1]
    ) + (t.stride[-1],)
    return cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=strides))


def _perm_rows(g, nt):
    """View of a (32 nt, n) tile whose row 32 u + 8q + 2j + e is row 32 u + 2q + 8j + e: the column order of the P / dx planes."""
    rs = g.stride[0]
    return cute.make_tensor(
        g.iterator,
        cute.make_layout(
            ((2, 4, 4, nt), g.shape[1]), stride=((rs, 8 * rs, 2 * rs, 32 * rs), g.stride[1])
        ),
    )


def _ws_view(t):
    """Workspace (slots, HD, 128, 32) view with static tile modes (the copies need static tile shapes)."""
    s0 = cute.assume(t.stride[0], divby=8)
    return cute.make_tensor(
        t.iterator,
        cute.make_layout(
            (t.shape[0], t.shape[1], 2, RT, CT), stride=(s0, 2 * RT * CT, RT * CT, CT, 1)
        ),
    )


RH = 64
NPH = RH * CT
E_CAP_H = 2080
TK = 128
EU = 4
RG = 4
KR = 8
if not (KR % EU == 0):
    raise AssertionError()
US = 2 * NPH


def _pm(i):
    """Accumulator fragment index i (cols 2q + e + 8j, rows +8k) -> index in the 16 B row-chunk store fragment (cols permuted to 8q + 2j + e)."""
    return (i % 2) + 2 * (i // 4) + 8 * ((i // 2) % 2)


def _tile_smem():
    """k_tile storage: Q | dO and K | V operand buffers (the next head's prefetched once consumed), the per-pair exchange planes."""

    @cute.struct
    class TileSmem:
        sA: cute.struct.Align[cute.struct.MemRange[BF16, 2 * RH * DH], 1024]
        sB: cute.struct.Align[cute.struct.MemRange[BF16, 2 * CT * DH], 1024]
        sU: cute.struct.Align[cute.struct.MemRange[Float32, US + 2], 16]
        mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 8]
        sAcc: cute.struct.Align[cute.struct.MemRange[Float32, 2 * E_CAP_H], 16]
        sTB: cute.struct.Align[cute.struct.MemRange[Float32, 2 * E_CAP_H], 16]
        sPairs: cute.struct.Align[cute.struct.MemRange[Int32, E_CAP_H], 16]
        sWsum: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]

    return TileSmem


_TS = _tile_smem()


@cute.jit
def _cvt_rows(mQ, mK, mdO, mQ16, mK16, mdO16, bx, h, tidx):
    atom_ld = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BF16, num_bits_per_copy=128)
    atom_st = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F16, num_bits_per_copy=128)
    thr_l = cute.make_ordered_layout((TK // 16, 16), order=(1, 0))
    cp_ld = cute.make_tiled_copy_tv(atom_ld, thr_l, cute.make_layout((1, 8))).get_slice(tidx)
    cp_st = cute.make_tiled_copy_tv(atom_st, thr_l, cute.make_layout((1, 8))).get_slice(tidx)
    frs = []
    for src_t in (mQ[(h, None, None)], mK[(h, None, None)], mdO[(None, h, None)]):
        ts = cp_ld.partition_S(cute.local_tile(src_t, (SR, DH), (bx, 0)))
        fr = cute.make_rmem_tensor_like(ts, BF16)
        cute.copy(cp_ld, ts, fr)
        frs.append(fr)
    for fr, dst_t in zip(frs, (mQ16, mK16, mdO16)):
        fr16 = cute.make_rmem_tensor_like(fr, F16)
        fr16.store(fr.load().to(F16))
        cute.copy(
            cp_st,
            fr16,
            cp_st.partition_D(cute.local_tile(dst_t[(h, None, None)], (SR, DH), (bx, 0))),
        )


NB = 16


@cute.struct
class PreSmem:
    sW: cute.struct.Align[cute.struct.MemRange[Int32, 20], 16]


@cute.jit
def _ecode(p, pv, pn, p0):
    """Entry of pair p of the half tile (pv / pn: pairs of the previous / next entry, -1 if none): exchange slot of its pair (owner thread T, accumulator element i: slot i * TK + T) | 0x1000 first entry of its pair | 0x2000 its last | row << 16."""
    pl = p - p0
    code = (
        ((pl & 1) + ((pl >> 7) & 2) + ((pl >> 1) & 12)) * TK
        + ((pl >> 9) << 5)
        + ((pl >> 3) & 28)
        + ((pl >> 1) & 3)
    ) | ((pl >> 5) << 16)
    if pv != p:
        code = code | Int32(0x1000)
    if pn != p:
        code = code | Int32(0x2000)
    return code


@cute.jit
def _pair_start(mPair, eh0, ne, key):
    """First entry index j >= key of the half tile (from eh0, sorted by pair) that starts a pair (ne if none)."""
    j = Int32(key)
    go = Int32(0)
    if j > 0:
        if j < ne:
            if mPair[eh0 + j] == mPair[eh0 + j - 1]:
                go = Int32(1)
    while go != 0:
        j = j + 1
        go = Int32(0)
        if j < ne:
            if mPair[eh0 + j] == mPair[eh0 + j - 1]:
                go = Int32(1)
    return j


@cute.jit
def _prep(mOff, mPair, mCnt, mCode, mRec, mDlb, mDt, mDb, hb, cape, chunk, tidx):
    """Table setup of half tile hb: its entry range, the warp-confined balanced assignment (warp w of the producer takes the entries of its accumulator rows 16w .. 16w + 15, i.e."""
    t, half = hb // 2, hb % 2
    nnz, n_ent = mCnt[0], mCnt[1]
    warp, lane = tidx // 32, tidx % 32
    e0, e1 = mOff[t].to(Int32), mOff[t + 1].to(Int32)
    if t < nnz:
        sW = utils.SmemAllocator().allocate(PreSmem).sW.get_tensor(cute.make_layout(20))
        if tidx < 5:
            sW[tidx] = e1 - e0
        cute.arch.sync_threads()
        for base in cutlass.range(e0, e1, TK * NB, unroll=1):
            pk, pv = [], []
            for k in cutlass.range_constexpr(NB):
                e = base + k * TK + tidx
                v, vp = Int32(2 * NPH), Int32(-1)
                if e < e1:
                    v = mPair[e]
                if lane == 0:
                    if e > e0:
                        if e <= e1:
                            vp = mPair[e - 1]
                pk.append(cutlass.min(cutlass.max(((v - half * NPH) >> 9) + 1, Int32(0)), Int32(5)))
                pv.append(cutlass.max(((vp - half * NPH) >> 9) + 1, Int32(0)))
            for k in cutlass.range_constexpr(NB):
                e = base + k * TK + tidx
                bp = cute.arch.shuffle_sync_up(pk[k], 1)
                if lane == 0:
                    bp = pv[k]
                if e < e1:
                    for w in cutlass.range(bp, pk[k], unroll=1):
                        sW[w] = e - e0
        cute.arch.sync_threads()
        tw = [sW[w] for w in range(5)]
        eh0 = e0 + tw[0]
        eh1 = e0 + tw[4]
        ne = eh1 - eh0
        wE0 = tw[0]
        wE1 = tw[1]
        for w in cutlass.range_constexpr(1, 4):
            if warp == w:
                wE0 = tw[w]
                wE1 = tw[w + 1]
        wne = wE1 - wE0
        wE0 = wE0 - tw[0]
        jl = _pair_start(mPair, eh0, ne, wE0 + (lane * wne + 31) // 32)
        jh = cute.arch.shuffle_sync_down(jl, 1)
        if lane == 31:
            jh = _pair_start(mPair, eh0, ne, wE0 + wne)
        mRec[(hb, tidx, 0)] = jl
        mRec[(hb, tidx, 1)] = jh
        mRec[(hb, tidx, 2)] = ne
        mRec[(hb, tidx, 3)] = eh0
        for base in cutlass.range(eh0, eh1, TK * 4, unroll=1):
            ld = []
            for k in cutlass.range_constexpr(4):
                e = base + k * TK + tidx
                p, pa, pb = Int32(-1), Int32(-1), Int32(-1)
                if e < eh1:
                    p = mPair[e]
                    if lane == 0:
                        if e > eh0:
                            pa = mPair[e - 1]
                    if lane == 31:
                        if e + 1 < eh1:
                            pb = mPair[e + 1]
                ld.append((p, pa, pb))
            for k in cutlass.range_constexpr(4):
                p, pa, pb = ld[k]
                pv = cute.arch.shuffle_sync_up(p, 1)
                pn = cute.arch.shuffle_sync_down(p, 1)
                if lane == 0:
                    pv = pa
                if lane == 31:
                    pn = pb
                if base + k * TK + tidx < eh1:
                    mCode[base + k * TK + tidx] = _ecode(p, pv, pn, half * NPH)
    for e in cutlass.range(
        cutlass.max(hb * chunk, n_ent) + tidx, cutlass.min((hb + 1) * chunk, cape), TK
    ):
        mDt[e] = Float32(0.0)
        mDb[e] = Float32(0.0)
    if t >= nnz:
        for i in cutlass.range(tidx, RH * CT, TK):
            mDlb[(t, half * RH + i // CT, i % CT)] = Float32(0.0)


@cute.kernel
def k_pre(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mO: cute.Tensor,
    mdO: cute.Tensor,
    mLSE: cute.Tensor,
    mQ16: cute.Tensor,
    mK16: cute.Tensor,
    mdO16: cute.Tensor,
    mStats: cute.Tensor,
    mWP: cute.Tensor,
    mWX: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCnt: cute.Tensor,
    mCode: cute.Tensor,
    mRec: cute.Tensor,
    mDlb: cute.Tensor,
    mDt: cute.Tensor,
    mDb: cute.Tensor,
    n: Int32,
    hd: Int32,
    capt: Int32,
    cape: Int32,
    chunk: Int32,
    cvt: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    stat_ctas = (n // SR) * hd
    lead = Int32(0)
    if n <= 1024:
        lead = cutlass.min(stat_ctas, Int32(128))
    if bid < lead:
        bid = bid + 2 * capt
    elif bid < lead + 2 * capt:
        bid = bid - lead
    if bid < 2 * capt:
        _prep(mOff, mPair, mCnt, mCode, mRec, mDlb, mDt, mDb, bid, cape, chunk, tidx)
    else:
        r = bid - 2 * capt
        bx = r % (n // SR)
        h = r // (n // SR)
        warp, lane = tidx // 32, tidx % 32
        frg = []
        for rr in cutlass.range_constexpr(SR // 4):
            row = bx * SR + warp * (SR // 4) + rr
            fo, fd = cute.make_rmem_tensor(4, Float32), cute.make_rmem_tensor(4, BF16)
            cute.copy(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128),
                cute.local_tile(mO[(row, h, None)], (4,), (lane,)),
                fo,
            )
            cute.copy(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BF16, num_bits_per_copy=64),
                cute.local_tile(mdO[(row, h, None)], (4,), (lane,)),
                fd,
            )
            frg.append((fo, fd))
        for rr in cutlass.range_constexpr(SR // 4):
            fo, fd = frg[rr]
            acc = cute.arch.warp_reduction_sum(
                fo[0] * fd[0].to(Float32)
                + fo[1] * fd[1].to(Float32)
                + fo[2] * fd[2].to(Float32)
                + fo[3] * fd[3].to(Float32)
            )
            row = bx * SR + warp * (SR // 4) + rr
            if lane == 0:
                mStats[(h, row, 0)] = mLSE[(h, row)] * Float32(LOG2E)
                mStats[(h, row, 1)] = acc
        if const_expr(cvt):
            _cvt_rows(mQ, mK, mdO, mQ16, mK16, mdO16, bx, h, tidx)
        zsize = hd * 2 * RT * CT
        for linear in cutlass.range(r * TK + tidx, zsize, (n // SR) * hd * TK):
            rem = linear
            cc = rem % CT
            rem = rem // CT
            rr = rem % RT
            rem = rem // RT
            mWP[(capt, rem // 2, rem % 2, rr, cc)] = mWP.element_type(0.0)
            mWX[(capt, rem // 2, rem % 2, rr, cc)] = mWX.element_type(0.0)


@cute.jit
def launch_pre(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mO: cute.Tensor,
    mdO: cute.Tensor,
    mLSE: cute.Tensor,
    mQ16: cute.Tensor,
    mK16: cute.Tensor,
    mdO16: cute.Tensor,
    mStats: cute.Tensor,
    mWP: cute.Tensor,
    mWX: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCnt: cute.Tensor,
    mCode: cute.Tensor,
    mRec: cute.Tensor,
    mDlb: cute.Tensor,
    mDt: cute.Tensor,
    mDb: cute.Tensor,
    n: Int32,
    hd: Int32,
    capt: Int32,
    cape: Int32,
    chunk: Int32,
    cvt: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    mQ, mK, mO, mdO, mQ16, mK16, mdO16 = (_aligned(x) for x in (mQ, mK, mO, mdO, mQ16, mK16, mdO16))
    mWP, mWX = _ws_view(mWP), _ws_view(mWX)
    k_pre(
        mQ,
        mK,
        mO,
        mdO,
        mLSE,
        mQ16,
        mK16,
        mdO16,
        mStats,
        mWP,
        mWX,
        mOff,
        mPair,
        mCnt,
        mCode,
        mRec,
        mDlb,
        mDt,
        mDb,
        n,
        hd,
        capt,
        cape,
        chunk,
        cvt,
    ).launch(
        grid=(2 * capt + (n // SR) * hd, 1, 1),
        block=(TK, 1, 1),
        smem=PreSmem.size_in_bytes(),
        stream=stream,
    )


def _g2s_copy_t(nthreads, cols, dtype=BF16, stream_l2=False):
    """Tiled cp.async copy; stream_l2 selects .cg so streamed planes do not displace reused operands in L1."""
    op = (
        cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
        if stream_l2
        else cpasync.CopyG2SOp()
    )
    atom = cute.make_copy_atom(op, dtype, num_bits_per_copy=128)
    tpr = cols // 8
    thr = cute.make_ordered_layout((nthreads // tpr, tpr), order=(1, 0))
    val = cute.make_layout((1, 8))
    return cute.make_tiled_copy_tv(atom, thr, val)


@cute.jit
def _load_t(tiled_copy, gX, sX, tidx):
    """cp.async the full (rows, cols) gmem tile gX into sX (N % 128 == 0: every tile is full)."""
    thr_copy = tiled_copy.get_slice(tidx)
    cute.copy(tiled_copy, thr_copy.partition_S(gX), thr_copy.partition_D(sX))


@cute.jit
def _cap(x):
    """c2 = cap(x) log2 e, the logit cap's odd-tanh form (exactly x log2 e inside the knee |x| <= 8)."""
    xc = cute.arch.fmin(cute.arch.fmax(x, Float32(-8.0)), Float32(8.0))
    ex = cute.math.exp2((x - xc) * Float32(LOG2E), approx=True, ftz=True)
    th = Float32(1.0) - Float32(2.0) * cute.arch.rcp_approx(Float32(1.0) + ex)
    return (xc + Float32(2.0) * th) * Float32(LOG2E)


@cute.jit
def _ld2(sCG, s):
    """The (c2 | sum P, gd | sum t P) float pair of exchange slot s: one 8-byte shared load."""
    v = cute.make_rmem_tensor(2, Float32)
    cute.copy(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64),
        cute.make_tensor(sCG.iterator + cute.assume(s * 2, divby=2), cute.make_layout(2)),
        v,
    )
    return v[0], v[1]


@cute.jit
def _st2(sCG, s, x, y):
    """Store the float pair (x, y) to exchange slot s: one 8-byte shared store."""
    v = cute.make_rmem_tensor(2, Float32)
    v[0] = x
    v[1] = y
    cute.copy(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64),
        v,
        cute.make_tensor(sCG.iterator + cute.assume(s * 2, divby=2), cute.make_layout(2)),
    )


@cute.jit
def _pw(
    accS,
    accP,
    sCG,
    tidx,
    emask,
    LA,
    DA,
    LB,
    DB,
    scale,
    part: cutlass.Constexpr[int],
    fast: cutlass.Constexpr[bool],
):
    """Per pair, part 0 (S): c2 (logit cap); part 1 (dP): gd."""
    for i in cutlass.range_constexpr(cute.size(accS)):
        L, Dv = (LB, DB) if (i // 2) % 2 == 1 else (LA, DA)
        s = i * TK + tidx
        if const_expr(part == 0):
            if const_expr(fast):
                c2 = accS[i] * (scale * Float32(LOG2E))
            else:
                c2 = _cap(accS[i] * scale)
            accS[i] = c2
        else:
            accP[i] = accP[i] - Dv
            if (emask & (1 << i)) != 0:
                _st2(sCG, s, accS[i], accP[i] * L)


@cute.jit
def _asm(
    accS,
    accP,
    lbr,
    dlb_acc,
    sCG,
    tidx,
    emask,
    scale,
    frs,
    LA,
    LB,
    SA,
    SB,
    fast: cutlass.Constexpr[bool],
    xlo: cutlass.Constexpr[bool],
):
    """Per pair: P = core + entry sum, dx = gd (core + t-weighted entry sum) cap' scale as fp16 (hi; 2^16-scaled lo); dlb."""
    for i in cutlass.range_constexpr(cute.size(accS)):
        cp = Float32(1.0)
        if const_expr(not fast):
            cx = accS[i] * Float32(LN2)
            th = (cx - cute.arch.fmin(cute.arch.fmax(cx, Float32(-8.0)), Float32(8.0))) * Float32(
                0.5
            )
            cp = Float32(1.0) - th * th
        gd = accP[i]
        pc = cute.math.exp2(
            accS[i] + (lbr[i] - (LB if (i // 2) % 2 == 1 else LA)), approx=True, ftz=True
        )
        ps, ts = _ld2(sCG, i * TK + tidx)
        sc = SB if (i // 2) % 2 == 1 else SA
        dlb_acc[i] = dlb_acc[i] + gd * pc
        pv = pc + ps * sc
        xv = gd * (pc + ts * sc) * cp * scale
        ph = pv.to(frs[0].element_type)
        xh = xv.to(frs[0].element_type)
        frs[0][_pm(i)] = ph
        frs[1][_pm(i)] = xh
        if const_expr(len(frs) == 4):
            if const_expr(not xlo):
                frs[2][_pm(i)] = ((pv - ph.to(Float32)) * Float32(LO_SCALE)).to(F16)
            frs[3][_pm(i)] = ((xv - xh.to(Float32)) * Float32(LO_SCALE)).to(F16)


@cute.jit
def _tma_ops(tmas, views, idx, h, rblk, b, mbar, warp):
    """Warp 0 issues the TMA loads of head h for operands idx (0 Q / 1 dO: 64 rows; 2 K / 3 V: 32 rows), completing on mbar."""
    if warp == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                mbar, sum(RH if i < 2 else CT for i in idx) * DH * 2
            )
        for i in idx:
            cute.copy(
                tmas[i],
                views[i][1][(None, rblk if i < 2 else b, 0, h)],
                views[i][0],
                tma_bar_ptr=mbar,
            )


@cute.jit
def _stage(mCode, mT, mB, sTB, sPairs, sAcc, sFlag, eh0, nec, tidx, nb: cutlass.Constexpr[int]):
    """Stage the first nec = min(ne, E_CAP_H) (code, (t, b)) of the half tile, zero their cotangent sums, flag the slots of the pairs with entries (loads first)."""
    for base in cutlass.range(0, nec, TK * nb, unroll=1):
        ld = []
        for k in cutlass.range_constexpr(nb):
            ck, tk, bk = Int32(0), Float32(0.0), Float32(0.0)
            if base + k * TK + tidx < nec:
                e = eh0 + base + k * TK + tidx
                ck, tk, bk = mCode[e], mT[e], mB[e]
            ld.append((ck, tk, bk))
        for k in cutlass.range_constexpr(nb):
            i = base + k * TK + tidx
            if i < nec:
                sPairs[i] = ld[k][0]
                _st2(sTB, i, ld[k][1], ld[k][2])
                _st2(sAcc, i, Float32(0.0), Float32(0.0))
                if (ld[k][0] & 0x1000) != 0:
                    sFlag[ld[k][0] & 0xFFF] = Int32(1)


@cute.kernel
def k_tile(
    tma_q: cute.CopyAtom,
    tQ: cute.Tensor,
    tma_do: cute.CopyAtom,
    tdO: cute.Tensor,
    tma_k: cute.CopyAtom,
    tK: cute.Tensor,
    tma_v: cute.CopyAtom,
    tV: cute.Tensor,
    mStats: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mLb: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mCnt: cute.Tensor,
    mCode: cute.Tensor,
    mRec: cute.Tensor,
    mWP: cute.Tensor,
    mWX: cute.Tensor,
    mDlbG: cute.Tensor,
    mDtG: cute.Tensor,
    mDbG: cute.Tensor,
    n: Int32,
    hd: Int32,
    ntr: Int32,
    scale: Float32,
    use_lo: cutlass.Constexpr[bool],
    xlo: cutlass.Constexpr[bool],
    hsplit: cutlass.Constexpr[int],
    stream_st: cutlass.Constexpr[bool],
    rg_order: cutlass.Constexpr[bool],
    kr: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    lane = tidx % 32
    nrg = (ntr + RG - 1) // RG
    g = bz // nrg
    a = (bz % nrg) * RG + bx // 2
    half = bx % 2
    t = bx // 2
    live = Int32(0)
    if const_expr(rg_order):
        dense_order = mCnt[0] * 4 >= ntr * (n // CT) * 3
        if dense_order:
            if a < ntr:
                if by < mRp[a + 1] - mRp[a]:
                    t = mRp[a] + by
                    live = Int32(1)
        else:
            lin = bx + 2 * RG * (by + (n // CT) * (bz % nrg))
            t = lin // 2
            half = lin % 2
            if t < mCnt[0]:
                live = Int32(1)
            rpv = Int32(0)
            if lane < ntr:
                if mRp[lane + 1] <= t:
                    rpv = Int32(1)
            a = cute.arch.popc(cute.arch.vote_ballot_sync(rpv != 0))
    else:
        g = by
        if t < mCnt[0]:
            live = Int32(1)
        rpv = Int32(0)
        if lane < ntr:
            if mRp[lane + 1] <= t:
                rpv = Int32(1)
        a = cute.arch.popc(cute.arch.vote_ballot_sync(rpv != 0))
    bid = 2 * t + half
    mDlb, mDt, mDb = mDlbG[(g, None, None, None)], mDtG[(g, None)], mDbG[(g, None)]
    h0 = g * (hd // hsplit)
    h1 = h0 + hd // hsplit
    if live != 0:
        b = mCols[t]
        smem = utils.SmemAllocator()
        st = smem.allocate(_TS)
        lq = _smem_layout(BF16, RH, DH, True)
        lk = _smem_layout(BF16, CT, DH, True)
        sQ = st.sA.get_tensor(lq.outer, swizzle=lq.inner)
        sK = st.sB.get_tensor(lk.outer, swizzle=lk.inner)
        sdO = cute.make_tensor(cute.recast_ptr(st.sA.data_ptr() + RH * DH, lq.inner), lq.outer)
        sV = cute.make_tensor(cute.recast_ptr(st.sB.data_ptr() + CT * DH, lk.inner), lk.outer)
        uptr = st.sU.data_ptr()
        sAcc = st.sAcc.get_tensor(cute.make_layout(2 * E_CAP_H))
        sTB = st.sTB.get_tensor(cute.make_layout(2 * E_CAP_H))
        sPairs = st.sPairs.get_tensor(cute.make_layout(E_CAP_H))
        sU = cute.make_tensor(cute.recast_ptr(uptr, dtype=Float32), cute.make_layout(US))
        sCG = cute.make_tensor(sU.iterator, cute.make_layout((2, NPH), stride=(1, 2)))
        sFlag = cute.make_tensor(cute.recast_ptr(uptr, dtype=Int32), cute.make_layout(NPH))
        sWsum = st.sWsum.get_tensor(cute.make_layout(8))

        row0 = a * RT + half * RH
        rblk = a * 2 + half
        mbar = st.mbar.data_ptr()
        mbar_e = mbar + 1
        warp = cute.arch.make_warp_uniform(tidx // 32)
        for i in cutlass.range_constexpr(NPH // TK):
            sFlag[i * TK + tidx] = Int32(0)
        if tidx == 0:
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init(mbar_e, TK // 32)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        tmas = (tma_q, tma_do, tma_k, tma_v)
        views = [
            cpasync.tma_partition(
                tmas[i],
                0,
                cute.make_layout(1),
                cute.group_modes(sd, 0, 2),
                cute.group_modes(
                    cute.local_tile(src, (RH if i < 2 else CT, DH), (None, None, None)), 0, 2
                ),
            )
            for i, (src, sd) in enumerate(((tQ, sQ), (tdO, sdO), (tK, sK), (tV, sV)))
        ]
        _tma_ops(tmas, views, (0, 1, 2, 3), h0, rblk, b, mbar, warp)
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BF16,
            BF16,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            (1, TK // 128, 1),
            (RH, CT * 128 // TK),
        )
        wg_mma = tiled_mma.get_slice(cute.arch.make_warp_uniform(tidx // 128) * 128)
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = wg_mma.make_fragment_A(wg_mma.partition_A(sQ))
        tSrK = wg_mma.make_fragment_B(wg_mma.partition_B(sK))
        tPrdO = wg_mma.make_fragment_A(wg_mma.partition_A(sdO))
        tPrV = wg_mma.make_fragment_B(wg_mma.partition_B(sV))
        acc_shape = tiled_mma.partition_shape_C((RH, CT))
        accS = cute.make_rmem_tensor(acc_shape, Float32)
        accP = cute.make_rmem_tensor(acc_shape, Float32)
        cC = thr_mma.partition_C(cute.make_identity_tensor((RH, CT)))
        nel = cute.size(accS)
        lbr = cute.make_rmem_tensor(nel, Float32)
        for i in cutlass.range_constexpr(nel):
            lbr[i] = mLb[(t, half * RH + cC[i][0], cC[i][1])]
        rAc = cutlass.min(row0 + cC[0][0], n - 1)
        rBc = cutlass.min(row0 + cC[2][0], n - 1)

        cute.arch.griddepcontrol_wait()
        j_lo = mRec[(bid, tidx, 0)]
        j_hi = mRec[(bid, tidx, 1)]
        ne = mRec[(bid, tidx, 2)]
        eh0 = mRec[(bid, tidx, 3)]
        rT = cute.make_rmem_tensor(kr, Float32)
        rB = cute.make_rmem_tensor(kr, Float32)
        rC = cute.make_rmem_tensor(kr, Int32)
        rAB = cute.make_rmem_tensor(kr, Float32)
        rAT = cute.make_rmem_tensor(kr, Float32)
        kact = []
        for k in cutlass.range_constexpr(kr):
            rT[k], rB[k], rC[k], rAB[k], rAT[k] = (
                Float32(0.0),
                Float32(EMPTY),
                Int32(NPH),
                Float32(0.0),
                Float32(0.0),
            )
            if j_lo + k < j_hi:
                rT[k] = mT[eh0 + j_lo + k]
                rB[k] = mB[eh0 + j_lo + k]
                rC[k] = mCode[eh0 + j_lo + k]
            if const_expr(k % EU == 0):
                kact.append(cute.arch.vote_any_sync(j_lo + k < j_hi))
        nec = cutlass.min(ne, E_CAP_H)
        if ne > TK * 4:
            _stage(mCode, mT, mB, sTB, sPairs, sAcc, sFlag, eh0, nec, tidx, 17)
        else:
            _stage(mCode, mT, mB, sTB, sPairs, sAcc, sFlag, eh0, nec, tidx, 4)
        cta_tail = ne > E_CAP_H
        if cta_tail:
            for j in cutlass.range(nec + tidx, ne, TK):
                c = mCode[eh0 + j]
                if (c & 0x1000) != 0:
                    sFlag[c & 0xFFF] = Int32(1)
        if tidx == 0:
            _st2(sCG, NPH, Float32(0.0), Float32(0.0))
        cute.arch.sync_threads()
        emask = Int32(0)
        for i in cutlass.range_constexpr(NPH // TK):
            if sFlag[i * TK + tidx] != 0:
                emask = emask | Int32(1 << i)
        dlb_acc = cute.make_rmem_tensor(nel, Float32)
        atom_w = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), mWP.element_type, num_bits_per_copy=128
        )
        if const_expr(stream_st):
            atom_w = cute.make_copy_atom(
                cute.nvgpu.CopyR2GOp(),
                mWP.element_type,
                num_bits_per_copy=128,
                store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
            )
        copy_w = cute.make_tiled_copy_tv(
            atom_w, cute.make_ordered_layout((8, 4), order=(1, 0)), cute.make_layout((1, 8))
        )
        thr_w = copy_w.get_slice(tidx % 32)
        dW = [
            thr_w.partition_D(
                cute.local_tile(
                    (mWP if pl % 2 == 0 else mWX)[(t, h0, pl // 2, None, None)],
                    (16, CT),
                    (half * 4 + warp, 0),
                )
            )
            for pl in range(4 if use_lo else 2)
        ]
        frs = [cute.make_rmem_tensor_like(d, mWP.element_type) for d in dW]
        my_live = Int32(0)
        if emask != 0:
            my_live = Int32(1)
        for i in cutlass.range_constexpr(nel):
            dlb_acc[i] = Float32(0.0)
            if lbr[i] > Float32(0.5 * EMPTY):
                my_live = Int32(1)
        warp_live = cute.arch.vote_any_sync(my_live != 0)
        if tidx % 32 == 0:
            wl = Int32(0)
            if warp_live:
                wl = Int32(1)
            sWsum[4 + tidx // 32] = wl
        cute.arch.sync_threads()
        cta_live = (sWsum[4] + sWsum[5] + sWsum[6] + sWsum[7]) > 0
        for i in cutlass.range_constexpr(nel):
            if (emask & (1 << i)) == 0:
                _st2(sCG, i * TK + tidx, Float32(0.0), Float32(0.0))
        LA, DA = _ld2(mStats, h0 * n + rAc)
        LB, DB = _ld2(mStats, h0 * n + rBc)

        hend = h0
        if cta_live:
            hend = h1
        for h in cutlass.range(h0, hend, unroll=1):
            cute.arch.mbarrier_wait(mbar, (h - h0) % 2)
            _gemm(tiled_mma, accS, tSrQ, tSrK, False)
            _gemm(tiled_mma, accP, tPrdO, tPrV, False)
            SA = cute.math.exp2(cute.arch.fmin(-LA, Float32(126.0)), approx=True, ftz=True)
            SB = cute.math.exp2(cute.arch.fmin(-LB, Float32(126.0)), approx=True, ftz=True)
            hn = cutlass.min(h + 1, h1 - 1)
            LAn, DAn = _ld2(mStats, hn * n + rAc)
            LBn, DBn = _ld2(mStats, hn * n + rBc)
            warpgroup.wait_group(1)
            mx = Float32(0.0)
            for i in cutlass.range_constexpr(nel):
                mx = cute.arch.fmax(mx, cute.arch.fmax(accS[i], -accS[i]))
            knee = cute.arch.vote_all_sync(mx * scale <= Float32(8.0))
            if warp_live:
                if knee:
                    _pw(accS, accP, sCG, tidx, emask, LA, DA, LB, DB, scale, 0, True)
                else:
                    _pw(accS, accP, sCG, tidx, emask, LA, DA, LB, DB, scale, 0, False)
            warpgroup.wait_group(0)
            if lane == 0:
                cute.arch.mbarrier_arrive(mbar_e)
            if warp_live:
                _pw(accS, accP, sCG, tidx, emask, SA, DA, SB, DB, scale, 1, True)
            cute.arch.sync_warp()
            if h + 1 < h1:
                if warp == 0:
                    cute.arch.mbarrier_wait(mbar_e, (h - h0) % 2)
                _tma_ops(tmas, views, (0, 1, 2, 3), h + 1, rblk, b, mbar, warp)
            run_p = Float32(0.0)
            run_t = Float32(0.0)
            for kb in cutlass.range_constexpr(kr // EU):
                if kact[kb]:
                    ld = []
                    for u in cutlass.range_constexpr(EU):
                        code = rC[kb * EU + u]
                        c2e, gde = _ld2(sCG, code & 0xFFF)
                        ld.append((c2e, gde, rB[kb * EU + u]))
                    for u in cutlass.range_constexpr(EU):
                        k = kb * EU + u
                        c2e, gde, xb = ld[u]
                        keep = Float32(1.0) - ((rC[k] >> 12) & 1).to(Float32)
                        pe = cute.math.exp2(rT[k] * c2e + xb, approx=True, ftz=True)
                        run_p = run_p * keep + pe
                        run_t = run_t * keep + rT[k] * pe
                        v = gde * pe
                        rAB[k] = rAB[k] + v
                        rAT[k] = rAT[k] + v * c2e
                        if (rC[k] & 0x2000) != 0:
                            _st2(sCG, rC[k] & 0xFFF, run_p, run_t)
            if cta_tail:
                for j in cutlass.range(j_lo + kr, j_hi, unroll=1):
                    code = Int32(0)
                    te = Float32(0.0)
                    be = Float32(0.0)
                    if j < nec:
                        code = sPairs[j]
                        te, be = _ld2(sTB, j)
                    else:
                        code, te, be = mCode[eh0 + j], mT[eh0 + j], mB[eh0 + j]
                    slot = code & 0xFFF
                    c2e, gde = _ld2(sCG, slot)
                    pe = cute.math.exp2(te * c2e + be, approx=True, ftz=True)
                    keep = Float32(1.0) - ((code >> 12) & 1).to(Float32)
                    run_p = run_p * keep + pe
                    run_t = run_t * keep + te * pe
                    v = gde * pe
                    if j < E_CAP_H:
                        ab, at = _ld2(sAcc, j)
                        _st2(sAcc, j, ab + v, at + v * c2e)
                    elif h == h0:
                        mDb[eh0 + j] = v
                        mDt[eh0 + j] = v * c2e
                    else:
                        mDb[eh0 + j] = mDb[eh0 + j] + v
                        mDt[eh0 + j] = mDt[eh0 + j] + v * c2e
                    if (code & 0x2000) != 0:
                        _st2(sCG, slot, run_p, run_t)
            else:
                for jb in cutlass.range(j_lo + kr, j_hi, EU, unroll=1):
                    ld = []
                    for u in cutlass.range_constexpr(EU):
                        j = cutlass.min(jb + u, j_hi - 1)
                        code = sPairs[j]
                        slot = code & 0xFFF
                        c2e, gde = _ld2(sCG, slot)
                        te, be = _ld2(sTB, j)
                        ab, at = _ld2(sAcc, j)
                        ld.append((code, c2e, gde, te, be, ab, at))
                    for u in cutlass.range_constexpr(EU):
                        code, c2e, gde, te, xb, ab, at = ld[u]
                        keep = Float32(1.0) - ((code >> 12) & 1).to(Float32)
                        pe = cute.math.exp2(te * c2e + xb, approx=True, ftz=True)
                        run_p = run_p * keep + pe
                        run_t = run_t * keep + te * pe
                        v = gde * pe
                        if jb + u < j_hi:
                            _st2(sAcc, jb + u, ab + v, at + v * c2e)
                            if (code & 0x2000) != 0:
                                _st2(sCG, code & 0xFFF, run_p, run_t)
            cute.arch.sync_warp()
            if warp_live:
                if knee:
                    _asm(
                        accS,
                        accP,
                        lbr,
                        dlb_acc,
                        sCG,
                        tidx,
                        emask,
                        scale,
                        frs,
                        LA,
                        LB,
                        SA,
                        SB,
                        True,
                        xlo,
                    )
                else:
                    _asm(
                        accS,
                        accP,
                        lbr,
                        dlb_acc,
                        sCG,
                        tidx,
                        emask,
                        scale,
                        frs,
                        LA,
                        LB,
                        SA,
                        SB,
                        False,
                        xlo,
                    )
            else:
                for fr in frs:
                    fr.fill(0.0)
            for pl in cutlass.range_constexpr(len(frs)):
                if const_expr(not xlo or pl != 2):
                    cute.copy(
                        copy_w,
                        frs[pl],
                        cute.make_tensor(
                            dW[pl].iterator + cute.assume((h - h0) * (2 * RT * CT), divby=8),
                            dW[pl].layout,
                        ),
                    )
            LA = LAn
            DA = DAn
            LB = LBn
            DB = DBn
        if not cta_live:
            cute.arch.mbarrier_wait(mbar, 0)
            for fr in frs:
                fr.fill(0.0)
            for h in cutlass.range(h0, h1, unroll=1):
                for pl in cutlass.range_constexpr(len(frs)):
                    if const_expr(not xlo or pl != 2):
                        mW = mWP if pl % 2 == 0 else mWX
                        cute.copy(
                            copy_w,
                            frs[pl],
                            thr_w.partition_D(
                                cute.local_tile(
                                    mW[(t, h, pl // 2, None, None)], (16, CT), (half * 4 + warp, 0)
                                )
                            ),
                        )
        cute.arch.griddepcontrol_launch_dependents()

        for i in cutlass.range_constexpr(nel):
            crd = cC[i]
            mDlb[(t, half * RH + crd[0], crd[1])] = dlb_acc[i] * Float32(LN2)
        for k in cutlass.range_constexpr(kr):
            if j_lo + k < j_hi:
                if j_lo + k < E_CAP_H:
                    _st2(sAcc, j_lo + k, rAB[k], rAT[k])
                else:
                    mDb[eh0 + j_lo + k] = rAB[k]
                    mDt[eh0 + j_lo + k] = rAT[k]
        cute.arch.sync_threads()
        nes = cutlass.min(ne, E_CAP_H)
        for i in cutlass.range(tidx, nes, TK):
            ab, at = _ld2(sAcc, i)
            mDb[eh0 + i] = ab * Float32(LN2)
            mDt[eh0 + i] = at * Float32(LN2)
        for i in cutlass.range(E_CAP_H + tidx, ne, TK):
            mDb[eh0 + i] = mDb[eh0 + i] * Float32(LN2)
            mDt[eh0 + i] = mDt[eh0 + i] * Float32(LN2)
    else:
        cute.arch.griddepcontrol_wait()


@cute.jit
def launch_tile(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mdO: cute.Tensor,
    mStats: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mLb: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mCnt: cute.Tensor,
    mCode: cute.Tensor,
    mRec: cute.Tensor,
    mWP: cute.Tensor,
    mWX: cute.Tensor,
    mDlb: cute.Tensor,
    mDt: cute.Tensor,
    mDb: cute.Tensor,
    n: Int32,
    hd: Int32,
    ntr: Int32,
    capt: Int32,
    scale: Float32,
    use_lo: cutlass.Constexpr[bool],
    xlo: cutlass.Constexpr[bool],
    hsplit: cutlass.Constexpr[int],
    stream_st: cutlass.Constexpr[bool],
    rg_order: cutlass.Constexpr[bool],
    kr: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    mWP, mWX = _ws_view(mWP), _ws_view(mWX)
    g2s, lq, lk = (
        cpasync.CopyBulkTensorTileG2SOp(),
        _smem_layout(BF16, RH, DH, True),
        _smem_layout(BF16, CT, DH, True),
    )

    def rdh(m, r, d, hh):
        return cute.make_tensor(
            m.iterator,
            cute.make_layout(
                (m.shape[r], m.shape[d], m.shape[hh]),
                stride=(m.stride[r], m.stride[d], m.stride[hh]),
            ),
        )

    tma_q, tQ = cpasync.make_tiled_tma_atom(g2s, rdh(mQ, 1, 2, 0), lq, (RH, DH))
    tma_do, tdO = cpasync.make_tiled_tma_atom(g2s, rdh(mdO, 0, 2, 1), lq, (RH, DH))
    tma_k, tK = cpasync.make_tiled_tma_atom(g2s, rdh(mK, 1, 2, 0), lk, (CT, DH))
    tma_v, tV = cpasync.make_tiled_tma_atom(g2s, rdh(mV, 1, 2, 0), lk, (CT, DH))
    k_tile(
        tma_q,
        tQ,
        tma_do,
        tdO,
        tma_k,
        tK,
        tma_v,
        tV,
        mStats,
        mRp,
        mCols,
        mLb,
        mT,
        mB,
        mCnt,
        mCode,
        mRec,
        mWP,
        mWX,
        mDlb,
        mDt,
        mDb,
        n,
        hd,
        ntr,
        scale,
        use_lo,
        xlo,
        hsplit,
        stream_st,
        rg_order,
        kr,
    ).launch(
        grid=(2 * RG, (n + CT - 1) // CT, (ntr + RG - 1) // RG * hsplit)
        if rg_order
        else (2 * capt, hsplit, 1),
        block=(TK, 1, 1),
        smem=_TS.size_in_bytes(),
        stream=stream,
        min_blocks_per_mp=2,
        use_pdl=True,
    )


def _dq_cfg(dqn, lo):
    """k_dq (pipeline stages, kept tiles of 32 columns per stage): K = 96 (hi/lo: 64; one-plane 128-column CTAs: 64) per MMA step."""
    return ((3, 2) if lo else (2, 3)) if dqn == 64 or lo else (2, 2)


_DQS = {}


def _fp(buf, S, name, dtype):
    """Typed pointer to field `name` of struct S laid out at the shared byte buffer buf."""
    return cute.recast_ptr(buf + S._offsets[name], dtype=dtype)


def _dq_smem(nwg, dqn, lo):
    """Shared storage of k_dq for (64 nwg)-row x dqn-column CTAs (lo: with the dx lo plane buffers)."""
    key = (nwg, dqn, lo)
    NS2, KT = _dq_cfg(dqn, lo)
    if key not in _DQS:

        @cute.struct
        class DqSmem:
            sXh: cute.struct.Align[cute.struct.MemRange[F16, NS2 * 64 * nwg * KT * CT], 1024]
            sXl: cute.struct.Align[
                cute.struct.MemRange[F16, NS2 * 64 * nwg * KT * CT if lo else 8], 1024
            ]
            sKb: cute.struct.Align[cute.struct.MemRange[F16, NS2 * KT * CT * dqn], 1024]
            sCol: cute.struct.Align[cute.struct.MemRange[Int32, 1024], 16]

        _DQS[key] = DqSmem
    return _DQS[key]


@cute.jit
def _dq_body(buf, mK, mWX, mRp, mCols, mdQ, n, use_lo, nwg, dqn, bid, h, dsp, zslot):
    """dQ[rq-row block, dqn head-dim columns, h] = sum over the kept tiles of the row tile: dx (rq x 32) @ K_b (32 x dqn); rq = 64 nwg rows (one warpgroup per 64 rows, sharing the K tiles); KT kept tiles per step (an odd count pads with the zero slot's plane against a valid K tile)."""
    tidx, _, _ = cute.arch.thread_idx()
    dt = mWX.element_type
    rq = 64 * nwg
    nt = 128 * nwg
    sub = 2 // nwg
    a = bid // sub
    wg = cute.arch.make_warp_uniform(tidx // 128)
    S = _dq_smem(nwg, dqn, use_lo)
    NS2, KT = _dq_cfg(dqn, use_lo)
    kc = KT * CT
    lx = _smem_layout(dt, rq, kc, True)
    lkb = _smem_layout(dt, dqn, kc, False)
    sXh = [
        cute.make_tensor(cute.recast_ptr(_fp(buf, S, "sXh", dt) + s * rq * kc, lx.inner), lx.outer)
        for s in range(NS2)
    ]
    sXl = sXh
    if const_expr(use_lo):
        sXl = [
            cute.make_tensor(
                cute.recast_ptr(_fp(buf, S, "sXl", dt) + s * rq * kc, lx.inner), lx.outer
            )
            for s in range(NS2)
        ]
    sKb = [
        cute.make_tensor(
            cute.recast_ptr(_fp(buf, S, "sKb", dt) + s * kc * dqn, lkb.inner), lkb.outer
        )
        for s in range(NS2)
    ]

    tiled_mma = sm90_utils.make_trivial_tiled_mma(
        dt,
        dt,
        cute.nvgpu.OperandMajorMode.K,
        cute.nvgpu.OperandMajorMode.MN,
        Float32,
        (nwg, 1, 1),
        (64, dqn),
    )
    wg_mma = tiled_mma.get_slice(wg * 128)
    thr_mma = tiled_mma.get_slice(tidx)
    tAh = [wg_mma.make_fragment_A(wg_mma.partition_A(sXh[s])) for s in range(NS2)]
    tAl = [wg_mma.make_fragment_A(wg_mma.partition_A(sXl[s])) for s in range(NS2)]
    tB = [wg_mma.make_fragment_B(wg_mma.partition_B(sKb[s])) for s in range(NS2)]
    acc = cute.make_rmem_tensor(tiled_mma.partition_shape_C((rq, dqn)), Float32)
    acc.fill(0.0)
    acc_lo = acc
    if const_expr(use_lo):
        acc_lo = cute.make_rmem_tensor(tiled_mma.partition_shape_C((rq, dqn)), Float32)
        acc_lo.fill(0.0)

    copy_x = _g2s_copy_t(nt, CT, dt, True)
    copy_k = _g2s_copy_t(nt, dqn, dt)
    thr_x = copy_x.get_slice(tidx)

    sCol = cute.make_tensor(_fp(buf, S, "sCol", Int32), cute.make_layout(1024))
    t0 = mRp[a]
    t1 = mRp[a + 1]
    cnt = t1 - t0
    for i in cutlass.range(tidx, cnt, nt):
        sCol[i] = mCols[t0 + i]
    cute.arch.sync_threads()
    cute.arch.griddepcontrol_wait()
    nst = (cnt + KT - 1) // KT
    for it in cutlass.range(nst + NS2 - 1, unroll=1):
        _step_sync(NS2, 0, use_lo)
        if it < nst:
            stg = it % NS2
            for s in cutlass.range_constexpr(NS2):
                if stg == s:
                    for u in cutlass.range_constexpr(KT):
                        j = it * KT + u
                        idx = t0 + j
                        b = sCol[cutlass.min(j, cnt - 1)]
                        if j >= cnt:
                            idx = zslot
                        gXh = cute.local_tile(
                            mWX[(idx, h, 0, None, None)], (rq, CT), (bid % sub, 0)
                        )
                        gK = _perm_rows(
                            cute.local_tile(mK[(h, None, None)], (CT, dqn), (b, dsp)), 1
                        )
                        cute.copy(
                            copy_x,
                            thr_x.partition_S(gXh),
                            thr_x.partition_D(cute.local_tile(sXh[s], (rq, CT), (0, u))),
                        )
                        if const_expr(use_lo):
                            gXl = cute.local_tile(
                                mWX[(idx, h, 1, None, None)], (rq, CT), (bid % sub, 0)
                            )
                            cute.copy(
                                copy_x,
                                thr_x.partition_S(gXl),
                                thr_x.partition_D(cute.local_tile(sXl[s], (rq, CT), (0, u))),
                            )
                        _load_t(
                            copy_k,
                            gK,
                            cute.local_tile(_transpose_view(sKb[s]), (CT, dqn), (u, 0)),
                            tidx,
                        )
        cute.arch.cp_async_commit_group()
        ct = it - (NS2 - 1)
        if ct >= 0:
            _step_sync(NS2, 1, use_lo)
            stg = ct % NS2
            for s in cutlass.range_constexpr(NS2):
                if stg == s:
                    _gemm(tiled_mma, acc, tAh[s], tB[s], True)
                    if const_expr(use_lo):
                        _gemm(tiled_mma, acc_lo, tAl[s], tB[s], True)
            _step_sync(NS2, 2, use_lo)
    _step_sync(NS2, 3, use_lo)
    out = cute.make_rmem_tensor_like(acc, BF16)
    if const_expr(use_lo):
        out.store((acc.load() + acc_lo.load() * Float32(1.0 / LO_SCALE)).to(BF16))
    else:
        out.store(acc.load().to(BF16))
    _store_tile(
        out, buf, thr_mma, tidx, cute.local_tile(mdQ[(h, None, None)], (rq, dqn), (bid, dsp))
    )


RS = 64

_DKVS = {}


def _dkv_smem(ns, ncb, lo):
    """Shared storage of k_dkv: ns pipeline stages of (64 rows of dO / Q, 64 rows x ncb column tiles of P / dx (+ lo planes))."""
    key = (ns, ncb, lo)
    if key not in _DKVS:

        @cute.struct
        class DkvSmem:
            sB: cute.struct.Align[cute.struct.MemRange[F16, ns * RS * DH], 1024]
            sAh: cute.struct.Align[cute.struct.MemRange[F16, ns * RS * ncb * CT], 1024]
            sAl: cute.struct.Align[cute.struct.MemRange[F16, ns * RS * ncb * CT if lo else 8], 1024]
            sList: cute.struct.Align[cute.struct.MemRange[Int32, 5 * 256], 16]
            sWsum: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]
            sCount: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]

        _DKVS[key] = DkvSmem
    return _DKVS[key]


@cute.jit
def _dkv_stage(
    copy_q,
    copy_x,
    thr_x,
    mB,
    mA,
    sB,
    sAh,
    sAl,
    sList,
    li,
    sub,
    a,
    h,
    stg,
    wg,
    tidx,
    ns,
    ncb,
    lo_mode,
    which,
):
    """cp.async one k_dkv step into stage stg: 64 rows of dO / Q (mB) and the P / dx planes (mA) of the ncb column tiles."""
    gB = cute.local_tile(mB[(h, None, None)], (RS, DH), (a * (RT // RS) + sub, 0))
    for s in cutlass.range_constexpr(ns):
        if stg == s:
            _load_t(copy_q, gB, _transpose_view(sB[s]), tidx)
            for jj in cutlass.range_constexpr(ncb // 2):
                j = wg * (ncb // 2) + jj
                tj = sList[(li, j)]
                gAh = cute.local_tile(mA[(tj, h, 0, None, None)], (RS, CT), (sub, 0))
                cute.copy(
                    copy_x,
                    thr_x.partition_S(gAh),
                    thr_x.partition_D(cute.local_tile(_transpose_view(sAh[s]), (RS, CT), (0, j))),
                )
                if const_expr(lo_mode == 1):
                    gAl = cute.local_tile(mA[(tj, h, 1, None, None)], (RS, CT), (sub, 0))
                    cute.copy(
                        copy_x,
                        thr_x.partition_S(gAl),
                        thr_x.partition_D(
                            cute.local_tile(_transpose_view(sAl[s]), (RS, CT), (0, j))
                        ),
                    )
                elif const_expr(lo_mode == 2):
                    if which == 1:
                        gAl = cute.local_tile(mA[(tj, h, 1, None, None)], (RS, CT), (sub, 0))
                        cute.copy(
                            copy_x,
                            thr_x.partition_S(gAl),
                            thr_x.partition_D(
                                cute.local_tile(_transpose_view(sAl[s]), (RS, CT), (0, j))
                            ),
                        )


@cute.jit
def _dkv_body(
    buf, mQ, mdO, mWP, mWX, mRp, mCols, mdK, mdV, n, ntr, ntc, zslot, lo_mode, ns, ncb, bp, h, which
):
    """Per ncb consecutive column tiles and head: dV = sum P^T dO, dK = sum dx^T Q over the touching row tiles (64-row steps)."""
    tidx, _, _ = cute.arch.thread_idx()
    dt = mWX.element_type
    wg = cute.arch.make_warp_uniform(tidx // 128)
    lane = tidx % 32
    warp = tidx // 32
    mc = ncb * CT
    use_lo = lo_mode != 0
    S = _dkv_smem(ns, ncb, use_lo)
    lqo = _smem_layout(dt, DH, RS, False)
    lp = _smem_layout(dt, mc, RS, False)
    sB = [
        cute.make_tensor(cute.recast_ptr(_fp(buf, S, "sB", dt) + s * RS * DH, lqo.inner), lqo.outer)
        for s in range(ns)
    ]
    sAh = [
        cute.make_tensor(cute.recast_ptr(_fp(buf, S, "sAh", dt) + s * RS * mc, lp.inner), lp.outer)
        for s in range(ns)
    ]
    sAl = sAh
    if const_expr(use_lo):
        sAl = [
            cute.make_tensor(
                cute.recast_ptr(_fp(buf, S, "sAl", dt) + s * RS * mc, lp.inner), lp.outer
            )
            for s in range(ns)
        ]
    sList = cute.make_tensor(
        _fp(buf, S, "sList", Int32), cute.make_layout((256, ncb + 1), stride=(ncb + 1, 1))
    )
    sWsum = cute.make_tensor(_fp(buf, S, "sWsum", Int32), cute.make_layout(8))
    sCount = cute.make_tensor(_fp(buf, S, "sCount", Int32), cute.make_layout(1))

    b0 = bp * ncb
    found = Int32(0)
    tl = cute.make_rmem_tensor(ncb, Int32)
    for j in cutlass.range_constexpr(ncb):
        tl[j] = zslot
    if tidx < ntr:
        hi = mRp[tidx + 1]
        i = _lower_bound(mCols, mRp[tidx], hi, b0)
        for j in cutlass.range_constexpr(ncb):
            if i < hi:
                if mCols[i] == b0 + j:
                    tl[j] = i
                    found = Int32(1)
                    i = i + 1
    ballot = cute.arch.vote_ballot_sync(found != 0)
    lt_mask = (Int32(1) << lane) - 1
    rank = cute.arch.popc(ballot & lt_mask)
    if lane == 0:
        sWsum[warp] = cute.arch.popc(ballot)
    cute.arch.sync_threads()
    pre = Int32(0)
    for w in cutlass.range_constexpr(8):
        if w < warp:
            pre = pre + sWsum[w]
    if found != 0:
        for j in cutlass.range_constexpr(ncb):
            sList[(pre + rank, j)] = tl[j]
        sList[(pre + rank, ncb)] = tidx
    if tidx == 0:
        cnt = Int32(0)
        for w in cutlass.range_constexpr(8):
            cnt = cnt + sWsum[w]
        sCount[0] = cnt
    cute.arch.sync_threads()
    nsub = RT // RS
    nsteps = sCount[0] * nsub
    cute.arch.griddepcontrol_wait()

    if const_expr(ncb == 2):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            dt,
            dt,
            cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN,
            Float32,
            (1, 2, 1),
            (64, 64),
        )
    else:
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            dt,
            dt,
            cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN,
            Float32,
            (2, 1, 1),
            (64, DH),
        )
    wg_mma = tiled_mma.get_slice(wg * 128)
    thr_mma = tiled_mma.get_slice(tidx)
    tAh = [wg_mma.make_fragment_A(wg_mma.partition_A(sAh[s])) for s in range(ns)]
    tAl = [wg_mma.make_fragment_A(wg_mma.partition_A(sAl[s])) for s in range(ns)]
    tB = [wg_mma.make_fragment_B(wg_mma.partition_B(sB[s])) for s in range(ns)]
    acc = cute.make_rmem_tensor(tiled_mma.partition_shape_C((mc, DH)), Float32)
    acc.fill(0.0)
    accl = acc
    if const_expr(use_lo):
        accl = cute.make_rmem_tensor(tiled_mma.partition_shape_C((mc, DH)), Float32)
        accl.fill(0.0)

    copy_q = _g2s_copy_t(THREADS, DH, dt)
    copy_x = _g2s_copy_t(128, CT, dt, True)
    thr_x = copy_x.get_slice(tidx % 128)

    for it in cutlass.range(nsteps + ns - 1, unroll=1):
        _step_sync(ns, 0, use_lo)
        if it < nsteps:
            li = sCount[0] - 1 - it // nsub
            sub = it % nsub
            a = sList[(li, ncb)]
            stg = it % ns
            if which == 0:
                _dkv_stage(
                    copy_q,
                    copy_x,
                    thr_x,
                    mdO,
                    mWP,
                    sB,
                    sAh,
                    sAl,
                    sList,
                    li,
                    sub,
                    a,
                    h,
                    stg,
                    wg,
                    tidx,
                    ns,
                    ncb,
                    lo_mode,
                    which,
                )
            else:
                _dkv_stage(
                    copy_q,
                    copy_x,
                    thr_x,
                    mQ,
                    mWX,
                    sB,
                    sAh,
                    sAl,
                    sList,
                    li,
                    sub,
                    a,
                    h,
                    stg,
                    wg,
                    tidx,
                    ns,
                    ncb,
                    lo_mode,
                    which,
                )
        cute.arch.cp_async_commit_group()
        ct = it - (ns - 1)
        if ct >= 0:
            _step_sync(ns, 1, use_lo)
            stg = ct % ns
            for s in cutlass.range_constexpr(ns):
                if stg == s:
                    warpgroup.fence()
                    mma_atom = cute.make_mma_atom(tiled_mma.op)
                    mma_atom.set(warpgroup.Field.ACCUMULATE, True)
                    for k in cutlass.range_constexpr(cute.size(tAh[s].shape[2])):
                        cute.gemm(mma_atom, acc, tAh[s][None, None, k], tB[s][None, None, k], acc)
                        if const_expr(lo_mode == 1):
                            cute.gemm(
                                mma_atom, accl, tAl[s][None, None, k], tB[s][None, None, k], accl
                            )
                        elif const_expr(lo_mode == 2):
                            if which == 1:
                                cute.gemm(
                                    mma_atom,
                                    accl,
                                    tAl[s][None, None, k],
                                    tB[s][None, None, k],
                                    accl,
                                )
                    warpgroup.commit_group()
            _step_sync(ns, 2, use_lo)
    _step_sync(ns, 3, use_lo)
    out = cute.make_rmem_tensor_like(acc, BF16)
    if const_expr(lo_mode == 1):
        out.store((acc.load() + accl.load() * Float32(1.0 / LO_SCALE)).to(BF16))
    elif const_expr(lo_mode == 2):
        if which == 1:
            out.store((acc.load() + accl.load() * Float32(1.0 / LO_SCALE)).to(BF16))
        else:
            out.store(acc.load().to(BF16))
    else:
        out.store(acc.load().to(BF16))
    if which == 0:
        _store_tile(
            out,
            buf,
            thr_mma,
            tidx,
            _perm_rows(cute.local_tile(mdV[(h, None, None)], (mc, DH), (bp, 0)), ncb),
        )
    else:
        _store_tile(
            out,
            buf,
            thr_mma,
            tidx,
            _perm_rows(cute.local_tile(mdK[(h, None, None)], (mc, DH), (bp, 0)), ncb),
        )


@cute.jit
def _store_tile(out, buf, thr_mma, tidx, gO):
    """bf16 output tile through the (drained) pipeline buffers: fragment stores in logical row order (row stride cols + 8: conflict-free), one barrier, then 16 B row-contiguous stores to gO (gO may permute rows)."""
    rows, cols = cute.size(gO.shape[0]), cute.size(gO.shape[1])
    sT = cute.make_tensor(
        cute.recast_ptr(buf, dtype=BF16), cute.make_layout((rows, cols), stride=(cols + 8, 1))
    )
    cute.autovec_copy(out, thr_mma.partition_C(sT))
    cute.arch.sync_threads()
    cp = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BF16, num_bits_per_copy=128),
        cute.make_ordered_layout((THREADS * 8 // cols, cols // 8), order=(1, 0)),
        cute.make_layout((1, 8)),
    )
    thr = cp.get_slice(tidx)
    cute.copy(cp, thr.partition_S(sT), thr.partition_D(gO))


@cute.kernel
def k_cons(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mdO: cute.Tensor,
    mWP: cute.Tensor,
    mWX: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mdQ: cute.Tensor,
    mdK: cute.Tensor,
    mdV: cute.Tensor,
    n: Int32,
    hd: Int32,
    ntr: Int32,
    ntc: Int32,
    zslot: Int32,
    lo_mode: cutlass.Constexpr[int],
    ns: cutlass.Constexpr[int],
    ncb: cutlass.Constexpr[int],
    dqn: cutlass.Constexpr[int],
    roles: cutlass.Constexpr[int],
):
    """The consumers (roles bit 0: dK / dV, bit 1: dQ) in one launch: dK / dV CTAs (the longer ones) first, then the dQ CTAs."""
    bid, _, _ = cute.arch.block_idx()
    nbp = (ntc + ncb - 1) // ncb
    nkv = nbp * hd * 2 * (roles & 1)
    buf = utils.SmemAllocator().allocate(
        _cons_smem(ns, ncb, dqn, lo_mode, roles), byte_alignment=1024
    )
    if const_expr(roles & 1):
        if bid < nkv:
            _dkv_body(
                buf,
                mQ,
                mdO,
                mWP,
                mWX,
                mRp,
                mCols,
                mdK,
                mdV,
                n,
                ntr,
                ntc,
                zslot,
                lo_mode,
                ns,
                ncb,
                bid % nbp,
                (bid // nbp) % hd,
                bid // (nbp * hd),
            )
    if const_expr(roles & 2):
        if bid >= nkv:
            r = bid - nkv
            nds = DH // dqn
            _dq_body(
                buf,
                mK,
                mWX,
                mRp,
                mCols,
                mdQ,
                n,
                lo_mode == 1,
                2,
                dqn,
                ntr - 1 - (r // nds) % ntr,
                r // (nds * ntr),
                r % nds,
                zslot,
            )


def _cons_smem(ns, ncb, dqn, lo_mode, roles):
    return max(
        _dkv_smem(ns, ncb, lo_mode != 0).size_in_bytes() * (roles & 1),
        _dq_smem(2, dqn, lo_mode == 1).size_in_bytes() * (roles >> 1),
    )


@cute.jit
def launch_cons(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mdO: cute.Tensor,
    mWP: cute.Tensor,
    mWX: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mdQ: cute.Tensor,
    mdK: cute.Tensor,
    mdV: cute.Tensor,
    n: Int32,
    hd: Int32,
    ntr: Int32,
    ntc: Int32,
    zslot: Int32,
    lo_mode: cutlass.Constexpr[int],
    ns: cutlass.Constexpr[int],
    ncb: cutlass.Constexpr[int],
    minb: cutlass.Constexpr[int],
    dqn: cutlass.Constexpr[int],
    roles: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    mQ, mK, mdO, mdQ, mdK, mdV = (_aligned(x) for x in (mQ, mK, mdO, mdQ, mdK, mdV))
    mWP, mWX = _ws_view(mWP), _ws_view(mWX)
    k_cons(
        mQ,
        mK,
        mdO,
        mWP,
        mWX,
        mRp,
        mCols,
        mdQ,
        mdK,
        mdV,
        n,
        hd,
        ntr,
        ntc,
        zslot,
        lo_mode,
        ns,
        ncb,
        dqn,
        roles,
    ).launch(
        grid=(
            (ntc + ncb - 1) // ncb * hd * 2 * (roles & 1) + ntr * hd * (DH // dqn) * (roles >> 1),
            1,
            1,
        ),
        block=(THREADS, 1, 1),
        smem=_cons_smem(ns, ncb, dqn, lo_mode, roles) + 1024,
        stream=stream,
        min_blocks_per_mp=minb,
        use_pdl=True,
    )


@cute.kernel
def k_gsum(
    mP: cute.Tensor,
    mDlb: cute.Tensor,
    mDt: cute.Tensor,
    mDb: cute.Tensor,
    mCnt: cute.Tensor,
    na: Int32,
    ne: Int32,
    ng: cutlass.Constexpr[int],
):
    """Table cotangents of the head-split producer: the per-group partials summed in group order (deterministic); tiles beyond nnz and entries beyond n_ent were zero-filled by k_pre."""
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    i = bid * THREADS + tidx
    lim = mCnt[0] * (RT * CT)
    if i >= na:
        lim = na + (i - na) // ne * ne + mCnt[1]
    if i < lim:
        if i < na + 2 * ne:
            acc = mP[(0, i)]
            for gg in cutlass.range_constexpr(1, ng):
                acc = acc + mP[(gg, i)]
            if i < na:
                mDlb[i] = acc
            elif i < na + ne:
                mDt[i - na] = acc
            else:
                mDb[i - na - ne] = acc


@cute.jit
def launch_gsum(
    mP: cute.Tensor,
    mDlb: cute.Tensor,
    mDt: cute.Tensor,
    mDb: cute.Tensor,
    mCnt: cute.Tensor,
    na: Int32,
    ne: Int32,
    ng: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    k_gsum(mP, mDlb, mDt, mDb, mCnt, na, ne, ng).launch(
        grid=((na + 2 * ne + THREADS - 1) // THREADS, 1, 1),
        block=(THREADS, 1, 1),
        stream=stream,
        use_pdl=True,
    )


_COMPILED = {}
_ARENA = {}
_retired = []


def _dl(t, leading):
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=leading)


def _get_ws(key, shape, dtype, device):
    numel = 1
    for d in shape:
        numel *= int(d)
    k = (key, dtype, str(device))
    buf = _ARENA.get(k)
    if buf is None or buf.numel() < numel:
        if buf is not None:
            _retired.append(buf)
        buf = _ARENA[k] = torch.empty(
            1 << max(int(numel) - 1, 0).bit_length(), dtype=dtype, device=device
        )
    return buf[: max(numel, 1)][:numel].view(shape)


def _compile(name, fn, *args):
    c = _COMPILED.get(name)
    if c is None:
        c = cute.compile(fn, *args)
        _COMPILED[name] = c
    return c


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
    nl, p_, hd, n, dh = q.shape
    if n > 4096:
        return periodic_bwd_large_n.run(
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
        )
    if not (dh == DH and q.dtype == torch.bfloat16 and do.dtype == torch.bfloat16):
        raise ValueError()
    capt = pt_cols.shape[2]
    cape = pt_pair.shape[2]
    ntr = (n + RT - 1) // RT
    ntc = (n + CT - 1) // CT
    if not (ntr <= 256):
        raise AssertionError("row tiles must fit the per-CTA list (N <= 32768)")
    if not (n % RT == 0):
        raise AssertionError("the fast route loads full 128-row / 32-column tiles (N % 128 == 0)")
    dev = q.device
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    stats = _get_ws("stats", (hd, n, 2), torch.float32, dev)
    chunk = (cape + 2 * capt - 1) // (2 * capt)
    use_lo = n >= 4096 or q.stride()[3] != DH
    lo_mode = 2 if n < 4096 and q.stride()[3] != DH else int(use_lo)
    pdt = torch.float16 if use_lo else torch.bfloat16
    wp = _get_ws("wp", (capt + 1, hd, 2, RT, CT), pdt, dev)
    wx = _get_ws("wx", (capt + 1, hd, 2, RT, CT), pdt, dev)
    code = _get_ws("code", (cape,), torch.int32, dev)
    rec = _get_ws("rec", (2 * capt, TK, 4), torch.int32, dev)
    if use_lo:
        q16 = _get_ws("q16", (hd, n, DH), torch.float16, dev)
        k16 = _get_ws("k16", (hd, n, DH), torch.float16, dev)
        do16 = _get_ws("do16", (hd, n, DH), torch.float16, dev)
    for li in range(nl):
        for pk in range(p_):
            mq, mk, mv = (_dl(x[li, pk], 2) for x in (q, k, v))
            mo, mdo, mlse, mst = (
                _dl(o[li, pk], 2),
                _dl(do[li, pk], 2),
                _dl(lse[li, pk], 1),
                _dl(stats, 2),
            )
            mrp = _dl(pt_rowptr[li, pk], 0)
            mcols = _dl(pt_cols[li, pk], 0)
            mlb = _dl(pt_lb[li, pk], 2)
            moff = _dl(pt_off[li, pk], 0)
            mpair = _dl(pt_pair[li, pk], 0)
            mt = _dl(pt_t[li, pk], 0)
            mb = _dl(pt_b[li, pk], 0)
            mcnt = _dl(pt_counts[li, pk], 0)
            mwp, mwx, mcode, mrec = _dl(wp, 4), _dl(wx, 4), _dl(code, 0), _dl(rec, 2)
            mdq, mdk, mdv = (_dl(x[li, pk], 2) for x in (dq, dk, dv))
            hsplit = hd if n <= 512 else 1
            na = capt * RT * CT
            odlb, odt, odb = _dl(dlb[li, pk], 2), _dl(dent_t[li, pk], 0), _dl(dent_b[li, pk], 0)
            if hsplit > 1:
                part = _get_ws("part", (hsplit, na + 2 * cape), torch.float32, dev)
                mdlb, mdt, mdb = (
                    _dl(part[:, :na].view(hsplit, capt, RT, CT), 3),
                    _dl(part[:, na : na + cape], 1),
                    _dl(part[:, na + cape :], 1),
                )
            else:
                mdlb, mdt, mdb = (
                    _dl(dlb[li, pk][None], 3),
                    _dl(dent_t[li, pk][None], 1),
                    _dl(dent_b[li, pk][None], 1),
                )
            if use_lo:
                mq16, mk16, mdo16 = (_dl(x, 2) for x in (q16, k16, do16))
            else:
                mq16, mk16, mdo16 = mq, mk, _dl(do[li, pk].permute(1, 0, 2), 2)
            args_s = (
                mq,
                mk,
                mo,
                mdo,
                mlse,
                mq16,
                mk16,
                mdo16,
                mst,
                mwp,
                mwx,
                moff,
                mpair,
                mcnt,
                mcode,
                mrec,
                odlb,
                odt,
                odb,
                Int32(n),
                Int32(hd),
                Int32(capt),
                Int32(cape),
                Int32(chunk),
                use_lo,
                stream,
            )
            _compile(("pre", use_lo), launch_pre, *args_s)(*(args_s[:-2] + (stream,)))
            args_t = (
                mq,
                mk,
                mv,
                mdo,
                mst,
                mrp,
                mcols,
                mlb,
                mt,
                mb,
                mcnt,
                mcode,
                mrec,
                mwp,
                mwx,
                mdlb,
                mdt,
                mdb,
                Int32(n),
                Int32(hd),
                Int32(ntr),
                Int32(capt),
                Float32(float(scale)),
                use_lo,
                lo_mode == 2,
                hsplit,
                n >= 2048,
                n > 2048,
                KR if n > 2048 else KR + 4,
                stream,
            )
            _compile(
                ("tile", use_lo, lo_mode == 2, hsplit, n >= 2048, n > 2048, n > 2048),
                launch_tile,
                *args_t,
            )(*(args_t[:-7] + (stream,)))
            if hsplit > 1:
                args_g = (
                    _dl(part, 1),
                    _dl(dlb[li, pk].view(-1), 0),
                    odt,
                    odb,
                    mcnt,
                    Int32(na),
                    Int32(cape),
                    hsplit,
                    stream,
                )
                _compile(("gsum", hsplit), launch_gsum, *args_g)(*(args_g[:-2] + (stream,)))
            cfg = (
                (((3, 2, 2) if n > 1024 else (3, 4, 1)) if use_lo else (2, 4, 2))
                if n > 512
                else ((3, 2, 2) if use_lo else (2, 2, 3))
            ) + ((64,) if n <= 2048 else (128,))
            cfgs = [cfg + (3,)] if not (use_lo and n > 1024) else [cfg + (1,), (3, 2, 1, 128, 2)]
            for c in cfgs:
                args_c = (
                    (
                        mq16,
                        mk16,
                        mdo16,
                        mwp,
                        mwx,
                        mrp,
                        mcols,
                        mdq,
                        mdk,
                        mdv,
                        Int32(n),
                        Int32(hd),
                        Int32(ntr),
                        Int32(ntc),
                        Int32(capt),
                        lo_mode,
                    )
                    + c
                    + (stream,)
                )
                _compile(("cons", lo_mode) + c, launch_cons, *args_c)(*(args_c[:-7] + (stream,)))
