# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rectangular dense-head tile-pair CSR in CuTe DSL."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Int32, Uint8
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

TILE = 128
EMPTY_SMIN = 1 << 30
RN = cute.math.RoundingMode.NEAREST_EVEN
INF = float("inf")

MODE_P1 = 1
MODE_P2 = 2
MODE_P3 = 3
MODE_P12 = 5
MODE_P2B = 6
MODE_P3ONE = 7
MODE_P3BITS = 12
MODE_P3ONEB = 15
MODE_P1_MACRO = 16
PWMAX = 256

S_TC_MAX = 32

USE_PDL = False

NT_P1 = 96
P2_EARLY_CC = 0
P2_WARPS = 2048
P2_CTA_CAP = 150
P2_CC_MAX = 8
P2B_MIN_WARPS = 6144
P2B_NWR = 4
NT_P3 = 128
P3B_NT_NARROW = 64
P3_R = 2
P3_R1_MAX = 600
P3_WMAX = 128


@cute.jit
def _warp_incl_scan(v: Int32, lane: Int32) -> Int32:
    for o in cutlass.range_constexpr(5):
        nb = cute.arch.shuffle_sync_up(v, offset=1 << o)
        if lane >= (1 << o):
            v = v + nb
    return v


@cute.jit
def _sum_tail(gCnt: cute.Tensor, start: Int32, lim: Int32, NT: cutlass.Constexpr[int]) -> Int32:
    """Sum a thread-strided count tail with eight independent loads per loop iteration."""
    part = Int32(0)
    for i0 in cutlass.range(start, lim, 8 * NT):
        vs = []
        for u in cutlass.range_constexpr(8):
            i = i0 + u * NT
            vs.append(gCnt[i if i < lim else 0])
        for u in cutlass.range_constexpr(8):
            part = part + (vs[u] if i0 + u * NT < lim else Int32(0))
    return part


@cute.jit
def _gap(lo_a: Float32, hi_a: Float32, lo_b: Float32, hi_b: Float32) -> Float32:
    """``max(max(lo_a - hi_b, 0), max(lo_b - hi_a, 0))`` (torch's clamp_min / maximum)."""
    g1 = cute.arch.fmax(lo_a - hi_b, Float32(0.0))
    g2 = cute.arch.fmax(lo_b - hi_a, Float32(0.0))
    return cute.arch.fmax(g1, g2)


@cute.jit
def _fmax3(a: Float32, b: Float32, c: Float32) -> Float32:
    """``max(a, b, c)`` (exact; operands are never NaN here)."""
    return cute.arch.fmax(cute.arch.fmax(a, b), c)


@cute.jit
def _keep2(
    rlo0: Float32,
    rlo1: Float32,
    rlo2: Float32,
    rhi0: Float32,
    rhi1: Float32,
    rhi2: Float32,
    rsmin: Int32,
    rsmax: Int32,
    alo0: Float32,
    blo0: Float32,
    alo1: Float32,
    blo1: Float32,
    alo2: Float32,
    blo2: Float32,
    ahi0: Float32,
    bhi0: Float32,
    ahi1: Float32,
    bhi1: Float32,
    ahi2: Float32,
    bhi2: Float32,
    asmin: Int32,
    bsmin: Int32,
    asmax: Int32,
    bsmax: Int32,
    cutoff: Float32,
):
    """The branch-free pair test of one row against two columns ``A`` / ``B`` at once: every subtract, square and add is the reference's ``.rn`` operation on the column pair (packed f32x2, never contracted), each axis gap is ``max(lo_r - hi_c, lo_c - hi_r, 0)`` (== torch's clamp_min / maximum: max is exact and no operand is NaN), then ``sqrt.rn((gx^2 + gz^2) + gy^2) < cutoff`` per column (a zero sum takes sqrt(1) and is replaced by the exact sqrt(0) = 0)."""
    z = Float32(0.0)
    gxa = _fmax3(rlo0 - ahi0, alo0 - rhi0, z)
    gxb = _fmax3(rlo0 - bhi0, blo0 - rhi0, z)
    sxa = cute.math.mul(gxa, gxa, rounding=RN)
    sxb = cute.math.mul(gxb, gxb, rounding=RN)
    gza = _fmax3(rlo2 - ahi2, alo2 - rhi2, z)
    gzb = _fmax3(rlo2 - bhi2, blo2 - rhi2, z)
    sza = cute.math.mul(gza, gza, rounding=RN)
    szb = cute.math.mul(gzb, gzb, rounding=RN)
    ta = cute.math.add(sxa, sza, rounding=RN)
    tb = cute.math.add(sxb, szb, rounding=RN)
    gya = _fmax3(rlo1 - ahi1, alo1 - rhi1, z)
    gyb = _fmax3(rlo1 - bhi1, blo1 - rhi1, z)
    sya = cute.math.mul(gya, gya, rounding=RN)
    syb = cute.math.mul(gyb, gyb, rounding=RN)
    qa = cute.math.add(ta, sya, rounding=RN)
    qb = cute.math.add(tb, syb, rounding=RN)
    sha = (rsmin <= asmax) & (asmin <= rsmax)
    shb = (rsmin <= bsmax) & (bsmin <= rsmax)
    usea = sha & (qa != z)
    useb = shb & (qb != z)
    da = cute.math.sqrt(qa if usea else Float32(1.0), rounding=RN)
    db = cute.math.sqrt(qb if useb else Float32(1.0), rounding=RN)
    da = da if usea else z
    db = db if useb else z
    return sha & (da < cutoff), shb & (db < cutoff)


@cute.jit
def _keep2_noshare(
    rlo0: Float32,
    rlo1: Float32,
    rlo2: Float32,
    rhi0: Float32,
    rhi1: Float32,
    rhi2: Float32,
    alo0: Float32,
    blo0: Float32,
    alo1: Float32,
    blo1: Float32,
    alo2: Float32,
    blo2: Float32,
    ahi0: Float32,
    bhi0: Float32,
    ahi1: Float32,
    bhi1: Float32,
    ahi2: Float32,
    bhi2: Float32,
    cutoff: Float32,
):
    """Original RN distance arithmetic after a warp-uniform sample-overlap proof."""
    z = Float32(0.0)
    x1a = rlo0 - ahi0
    x1b = rlo0 - bhi0
    x2a = alo0 - rhi0
    x2b = blo0 - rhi0
    y1a = rlo1 - ahi1
    y1b = rlo1 - bhi1
    y2a = alo1 - rhi1
    y2b = blo1 - rhi1
    z1a = rlo2 - ahi2
    z1b = rlo2 - bhi2
    z2a = alo2 - rhi2
    z2b = blo2 - rhi2
    gxa = _fmax3(x1a, x2a, z)
    gxb = _fmax3(x1b, x2b, z)
    gya = _fmax3(y1a, y2a, z)
    gyb = _fmax3(y1b, y2b, z)
    gza = _fmax3(z1a, z2a, z)
    gzb = _fmax3(z1b, z2b, z)
    sxa = cute.math.mul(gxa, gxa, rounding=RN)
    sxb = cute.math.mul(gxb, gxb, rounding=RN)
    sya = cute.math.mul(gya, gya, rounding=RN)
    syb = cute.math.mul(gyb, gyb, rounding=RN)
    sza = cute.math.mul(gza, gza, rounding=RN)
    szb = cute.math.mul(gzb, gzb, rounding=RN)
    ta = cute.math.add(sxa, sza, rounding=RN)
    tb = cute.math.add(sxb, szb, rounding=RN)
    qa = cute.math.add(ta, sya, rounding=RN)
    qb = cute.math.add(tb, syb, rounding=RN)
    usea = qa != z
    useb = qb != z
    da = cute.math.sqrt(qa if usea else Float32(1.0), rounding=RN)
    db = cute.math.sqrt(qb if useb else Float32(1.0), rounding=RN)
    da = da if usea else z
    db = db if useb else z
    return da < cutoff, db < cutoff


@cute.jit
def _keep_bf(
    rlo0: Float32,
    rlo1: Float32,
    rlo2: Float32,
    rhi0: Float32,
    rhi1: Float32,
    rhi2: Float32,
    rsmin: Int32,
    rsmax: Int32,
    clo0: Float32,
    clo1: Float32,
    clo2: Float32,
    chi0: Float32,
    chi1: Float32,
    chi2: Float32,
    csmin: Int32,
    csmax: Int32,
    cutoff: Float32,
) -> Boolean:
    """The pair test, branch-free (so the unrolled column loop interleaves): sample ranges overlap and ``sqrt((gx^2 + gz^2) + gy^2) < cutoff`` with ``.rn`` multiply / add / sqrt, never contracted."""
    share = (rsmin <= csmax) & (csmin <= rsmax)
    gx = _gap(rlo0, rhi0, clo0, chi0)
    gy = _gap(rlo1, rhi1, clo1, chi1)
    gz = _gap(rlo2, rhi2, clo2, chi2)
    sx = cute.math.mul(gx, gx, rounding=RN)
    sy = cute.math.mul(gy, gy, rounding=RN)
    sz = cute.math.mul(gz, gz, rounding=RN)
    q = cute.math.add(cute.math.add(sx, sz, rounding=RN), sy, rounding=RN)
    use = share & (q != Float32(0.0))
    d = cute.math.sqrt(q if use else Float32(1.0), rounding=RN)
    d = d if use else Float32(0.0)
    return share & (d < cutoff)


@cute.jit
def _keep_macro_cheb(
    rlo0: Float32,
    rlo1: Float32,
    rlo2: Float32,
    rhi0: Float32,
    rhi1: Float32,
    rhi2: Float32,
    rsmin: Int32,
    rsmax: Int32,
    clo0: Float32,
    clo1: Float32,
    clo2: Float32,
    chi0: Float32,
    chi1: Float32,
    chi2: Float32,
    csmin: Int32,
    csmax: Int32,
    cutoff: Float32,
) -> Boolean:
    """Conservative axis gate, disabled when squared gaps can underflow."""
    share = (rsmin <= csmax) & (csmin <= rsmax)
    overlap = (
        (rlo0 <= chi0)
        & (clo0 <= rhi0)
        & (rlo1 <= chi1)
        & (clo1 <= rhi1)
        & (rlo2 <= chi2)
        & (clo2 <= rhi2)
    )
    return share & ((cutoff <= Float32(1.0842021724855044e-19)) | overlap)


@cute.jit
def _mode_p1(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mDl: cute.Tensor,
    gF: cute.Tensor,
    gI: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    NR: Int32,
    NC: Int32,
    NT: cutlass.Constexpr[int],
    ZERO: cutlass.Constexpr[int],
):
    """Warp per box slot (one memory round trip); while its loads are in flight every thread takes its grid-stride share of zeroing the ballot words / row counts P2 accumulates into."""
    NW = NT // 32
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    WC = (TC + 31) // 32
    FR = NR // TILE
    nslot = TC + (1 if NR - FR * TILE != 0 else 0)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_launch_dependents()
    t = bid * NW + warp
    tc_ = t if t < nslot else nslot - 1
    start = tc_ * TILE
    end = start + TILE
    if end > NC:
        end = NC
    if tc_ == TC:
        start = FR * TILE
        end = NR
    ii = []
    am = []
    dl = []
    sd = []
    px = []
    py = []
    pz = []
    for k in cutlass.range_constexpr(TILE // 32):
        i = start + k * 32 + lane
        ic = i if i < NC else NC - 1
        ii.append(i)
        am.append(mAm[ic])
        dl.append(mDl[ic])
        sd.append(mSid[ic])
        px.append(mPos[ic, 0])
        py.append(mPos[ic, 1])
        pz.append(mPos[ic, 2])
    gt = bid * NT + tid
    gs = nblk * NT
    if cutlass.const_expr(ZERO == 1):
        gBitsFlat = cute.make_tensor(gBits.iterator, cute.make_layout(TR * WC))
        for k in cutlass.range(gt, TR * WC, gs):
            gBitsFlat[k] = Int32(0)
        for k in cutlass.range(gt, TR, gs):
            gCnt[k] = Int32(0)
    lo0 = Float32(INF)
    lo1 = Float32(INF)
    lo2 = Float32(INF)
    hi0 = Float32(-INF)
    hi1 = Float32(-INF)
    hi2 = Float32(-INF)
    smin = Int32(2147483647)
    smax = Int32(-2147483648)
    for k in cutlass.range_constexpr(TILE // 32):
        live = (ii[k] < end) & (am[k] != Int32(0)) & (dl[k] > Int32(0))
        lo0 = cute.arch.fmin(lo0, px[k] if live else Float32(INF))
        lo1 = cute.arch.fmin(lo1, py[k] if live else Float32(INF))
        lo2 = cute.arch.fmin(lo2, pz[k] if live else Float32(INF))
        hi0 = cute.arch.fmax(hi0, px[k] if live else Float32(-INF))
        hi1 = cute.arch.fmax(hi1, py[k] if live else Float32(-INF))
        hi2 = cute.arch.fmax(hi2, pz[k] if live else Float32(-INF))
        sl = sd[k] if live else Int32(EMPTY_SMIN)
        sh = sd[k] if live else Int32(-1)
        smin = sl if sl < smin else smin
        smax = sh if sh > smax else smax
    blo, bhi, field = _p1_scatter_extrema(lo0, lo1, lo2, hi0, hi1, hi2, lane)
    smin = cute.arch.warp_redux_sync(smin, "min")
    smax = cute.arch.warp_redux_sync(smax, "max")
    bg = t >> 5
    bl = t & 31
    if (lane < 3) & (t < nslot):
        gF[bg, field, bl] = blo
        gF[bg, field + 3, bl] = bhi
    if (lane == 0) & (t < nslot):
        gI[bg, 0, bl] = smin
        gI[bg, 1, bl] = smax


@cute.jit
def _mode_p1_macro(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mDl: cute.Tensor,
    gF: cute.Tensor,
    gI: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    gMF: cute.Tensor,
    gMI: cute.Tensor,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    NT: cutlass.Constexpr[int],
    ZERO: cutlass.Constexpr[int],
):
    """256-thread P1: eight tile boxes and one conservative eight-tile macro box per CTA."""
    NW = NT // 32
    smem = cutlass.utils.SmemAllocator()
    sF = smem.allocate_tensor(Float32, cute.make_layout((6, 8), stride=(8, 1)), byte_alignment=16)
    sI = smem.allocate_tensor(Int32, cute.make_layout((2, 8), stride=(8, 1)), byte_alignment=16)
    sPos4 = smem.allocate_tensor(
        Float32, cute.make_layout((NW, 96, 4), stride=(384, 4, 1)), byte_alignment=16
    )
    sPos12 = cute.make_tensor(sPos4.iterator, cute.make_layout((NW, 32, 12), stride=(384, 12, 1)))
    g2s_atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=128)
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    WC = (TC + 31) // 32
    MC = (TC + 7) // 8
    FR = NR // TILE
    nslot = TC + (1 if NR - FR * TILE != 0 else 0)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_launch_dependents()
    t = bid * NW + warp
    tc_ = t if t < nslot else nslot - 1
    start = tc_ * TILE
    end = start + TILE
    if end > NC:
        end = NC
    if tc_ == TC:
        start = FR * TILE
        end = NR
    mP12 = cute.make_tensor(mPos.iterator, cute.make_layout((NC // 4, 12), stride=(12, 1)))
    mP4 = cute.make_tensor(mPos.iterator, cute.make_layout((NC * 3 // 4, 4), stride=(4, 1)))
    mA4 = cute.make_tensor(mAm.iterator, cute.make_layout((NC // 4, 4), stride=(4, 1)))
    mS4 = cute.make_tensor(mSid.iterator, cute.make_layout((NC // 4, 4), stride=(4, 1)))
    mD4 = cute.make_tensor(mDl.iterator, cute.make_layout((NC // 4, 4), stride=(4, 1)))
    i0 = start + 4 * lane
    rP = cute.make_rmem_tensor(cute.make_layout(12), Float32)
    rA = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rS = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rD = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    full_tile = start + TILE <= NC
    if full_tile:
        base4 = (start * 3) >> 2
        for k in cutlass.range_constexpr(3):
            vec = lane + 32 * k
            cute.copy(g2s_atom, mP4[base4 + vec, None], sPos4[warp, vec, None])
    cute.arch.cp_async_commit_group()
    if i0 + 4 <= NC:
        q = i0 >> 2
        if not full_tile:
            cute.autovec_copy(mP12[q, None], rP)
        cute.autovec_copy(mA4[q, None], rA)
        cute.autovec_copy(mS4[q, None], rS)
        cute.autovec_copy(mD4[q, None], rD)
    else:
        for j in cutlass.range_constexpr(4):
            ic = i0 + j
            if ic > NC - 1:
                ic = NC - 1
            rA[j] = mAm[ic]
            rS[j] = mSid[ic]
            rD[j] = mDl[ic]
            rP[3 * j] = mPos[ic, 0]
            rP[3 * j + 1] = mPos[ic, 1]
            rP[3 * j + 2] = mPos[ic, 2]
    gt = bid * NT + tid
    gs = nblk * NT
    if cutlass.const_expr(ZERO == 1):
        gBitsFlat = cute.make_tensor(gBits.iterator, cute.make_layout(TR * WC))
        for k in cutlass.range(gt, TR * WC, gs):
            gBitsFlat[k] = Int32(0)
        for k in cutlass.range(gt, TR, gs):
            gCnt[k] = Int32(0)
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_warp()
    if full_tile:
        cute.autovec_copy(sPos12[warp, lane, None], rP)
    lo0 = Float32(INF)
    lo1 = Float32(INF)
    lo2 = Float32(INF)
    hi0 = Float32(-INF)
    hi1 = Float32(-INF)
    hi2 = Float32(-INF)
    smin = Int32(2147483647)
    smax = Int32(-2147483648)
    for k in cutlass.range_constexpr(4):
        live = ((i0 + k) < end) & (rA[k] != Int32(0)) & (rD[k] > Int32(0))
        lo0 = cute.arch.fmin(lo0, rP[3 * k] if live else Float32(INF))
        lo1 = cute.arch.fmin(lo1, rP[3 * k + 1] if live else Float32(INF))
        lo2 = cute.arch.fmin(lo2, rP[3 * k + 2] if live else Float32(INF))
        hi0 = cute.arch.fmax(hi0, rP[3 * k] if live else Float32(-INF))
        hi1 = cute.arch.fmax(hi1, rP[3 * k + 1] if live else Float32(-INF))
        hi2 = cute.arch.fmax(hi2, rP[3 * k + 2] if live else Float32(-INF))
        sl = rS[k] if live else Int32(EMPTY_SMIN)
        sh = rS[k] if live else Int32(-1)
        smin = sl if sl < smin else smin
        smax = sh if sh > smax else smax
    blo, bhi, field = _p1_scatter_extrema(lo0, lo1, lo2, hi0, hi1, hi2, lane)
    smin = cute.arch.warp_redux_sync(smin, "min")
    smax = cute.arch.warp_redux_sync(smax, "max")
    if lane < 3:
        sF[field, warp] = blo if t < TC else Float32(INF)
        sF[field + 3, warp] = bhi if t < TC else Float32(-INF)
    if lane == 0:
        sI[0, warp] = smin if t < TC else Int32(EMPTY_SMIN)
        sI[1, warp] = smax if t < TC else Int32(-1)
    cute.arch.sync_threads()
    if (lane < 3) & (t == TC) & (t < nslot):
        bg = t >> 5
        bl = t & 31
        gF[bg, field, bl] = blo
        gF[bg, field + 3, bl] = bhi
    if (lane == 0) & (t == TC) & (t < nslot):
        bg = t >> 5
        bl = t & 31
        gI[bg, 0, bl] = smin
        gI[bg, 1, bl] = smax

    if warp < 2:
        tile = lane & 7
        mf = lane >> 3
        fs = mf + 3 * warp
        safe_fs = fs if mf < 3 else 0
        value = sF[safe_fs, tile]
        dest = bid * NW + tile
        if (mf < 3) & (dest < TC):
            bg = dest >> 5
            bl = dest & 31
            gF[bg, fs, bl] = value
        expanded = Float32(0.0)
        if warp == 0:
            for k in cutlass.range_constexpr(3):
                value = cute.arch.fmin(value, cute.arch.shuffle_sync_bfly(value, 1 << k))
            expanded = cute.math.add(value, -cutoff, rounding=cute.math.RoundingMode.DOWN)
        else:
            for k in cutlass.range_constexpr(3):
                value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, 1 << k))
            expanded = cute.math.add(value, cutoff, rounding=cute.math.RoundingMode.UP)
        if (tile == 0) & (mf < 3) & (bid < MC):
            gMF[bid, fs] = expanded
    if warp == 2:
        tile = lane & 7
        sf = lane >> 3
        value_i = sI[sf & 1, tile]
        dest = bid * NW + tile
        if (sf < 2) & (dest < TC):
            bg = dest >> 5
            bl = dest & 31
            gI[bg, sf, bl] = value_i
        ms0 = cute.arch.warp_redux_sync(value_i if sf == 0 else Int32(2147483647), "min")
        ms1 = cute.arch.warp_redux_sync(value_i if sf == 1 else Int32(-2147483648), "max")
        if (lane == 0) & (bid < MC):
            gMI[bid, 0] = ms0
            gMI[bid, 1] = ms1


@cute.jit
def _macro_keep(gMF: cute.Tensor, gMI: cute.Tensor, rm: Int32, cm: Int32, cutoff: Float32):
    """Conservative exact pair test on column macros, also valid for ragged owned rows."""
    return _keep_bf(
        gMF[rm, 0],
        gMF[rm, 1],
        gMF[rm, 2],
        gMF[rm, 3],
        gMF[rm, 4],
        gMF[rm, 5],
        gMI[rm, 0],
        gMI[rm, 1],
        gMF[cm, 0],
        gMF[cm, 1],
        gMF[cm, 2],
        gMF[cm, 3],
        gMF[cm, 4],
        gMF[cm, 5],
        gMI[cm, 0],
        gMI[cm, 1],
        cutoff,
    )


@cute.jit
def _mode_p12(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mDl: cute.Tensor,
    mCols: cute.Tensor,
    mFill4: cute.Tensor,
    gBits: cute.Tensor,
    gCntP: cute.Tensor,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    R: cutlass.Constexpr[int],
    C: cutlass.Constexpr[int],
):
    """Boxes and pair ballots in ONE launch (the two-launch P12 + P3 configuration)."""
    NW = R + C
    NT = NW * 32
    cb, rb, _ = cute.arch.block_idx()
    ncb, nrb, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    WC = (TC + 31) // 32
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.utils.SmemAllocator()
    sF = smem.allocate_tensor(Float32, cute.make_layout((NW, 6), stride=(1, NW)), byte_alignment=16)
    sI = smem.allocate_tensor(Int32, cute.make_layout((NW, 2), stride=(1, NW)), byte_alignment=16)

    start = Int32(0)
    end = Int32(0)
    if warp < R:
        a = rb * R + warp
        if a < TR:
            start = a * TILE
            end = start + TILE
            if end > NR:
                end = NR
    else:
        b = cb * C + (warp - R)
        if b < TC:
            start = b * TILE
            end = start + TILE
            if end > NC:
                end = NC
    mP12 = cute.make_tensor(mPos.iterator, cute.make_layout((NC // 4, 12), stride=(12, 1)))
    mA4 = cute.make_tensor(mAm.iterator, cute.make_layout((NC // 4, 4), stride=(4, 1)))
    mS4 = cute.make_tensor(mSid.iterator, cute.make_layout((NC // 4, 4), stride=(4, 1)))
    mD4 = cute.make_tensor(mDl.iterator, cute.make_layout((NC // 4, 4), stride=(4, 1)))
    blo, bhi, field, smin, smax = _tile_box_scatter(
        mPos, mAm, mSid, mDl, mP12, mA4, mS4, mD4, start, end, NC, lane
    )
    g = rb * ncb + cb
    G = nrb * ncb
    n4 = (TR * TC) // 4
    neg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    neg.fill(-1)
    for k in cutlass.range(g * NT + tid, n4, G * NT):
        cute.autovec_copy(neg, mFill4[k, None])
    if (g == 0) & (tid < TR * TC - 4 * n4):
        mCols[4 * n4 + tid] = Int32(-1)
    if lane < 3:
        sF[warp, field] = blo
        sF[warp, field + 3] = bhi
    if lane == 0:
        sI[warp, 0] = smin
        sI[warp, 1] = smax
    cute.arch.sync_threads()

    RPW = 32 // C
    cl = lane % C
    cg = cb * C + cl
    for pair_batch in cutlass.range_constexpr((R + NW * RPW - 1) // (NW * RPW)):
        row_start = warp * RPW + NW * RPW * pair_batch
        if row_start < R:
            r = row_start + lane // C
            rr = r if r < R else R - 1
            a = rb * R + r
            kp = _keep_bf(
                sF[rr, 0],
                sF[rr, 1],
                sF[rr, 2],
                sF[rr, 3],
                sF[rr, 4],
                sF[rr, 5],
                sI[rr, 0],
                sI[rr, 1],
                sF[R + cl, 0],
                sF[R + cl, 1],
                sF[R + cl, 2],
                sF[R + cl, 3],
                sF[R + cl, 4],
                sF[R + cl, 5],
                sI[R + cl, 0],
                sI[R + cl, 1],
                cutoff,
            )
            bal = cute.arch.vote_ballot_sync(kp & (r < R) & (a < TR) & (cg < TC))
            store_row = row_start + lane
            store_a = rb * R + store_row
            if (lane < RPW) & (store_row < R) & (store_a < TR):
                if cutlass.const_expr(C == 32):
                    gBits[store_a, cb] = bal
                elif cutlass.const_expr(C == 16):
                    row_bits = bal >> (lane * 16)
                    gBits16 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=cutlass.Uint16),
                        cute.make_layout(TR * WC * 2),
                    )
                    gBits16[store_a * WC * 2 + cb] = cutlass.Uint16(row_bits)
                    if (cb == ncb - 1) & ((cb & 1) == 0):
                        gBits16[store_a * WC * 2 + cb + 1] = cutlass.Uint16(0)
                else:
                    row_bits = bal >> (lane * 8)
                    gBits8 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=Uint8), cute.make_layout(TR * WC * 4)
                    )
                    gBits8[store_a * WC * 4 + cb] = Uint8(row_bits)
                    if cb == ncb - 1:
                        for tail_byte in cutlass.range_constexpr(1, 4):
                            if (cb & 3) + tail_byte < 4:
                                gBits8[store_a * WC * 4 + cb + tail_byte] = Uint8(0)


@cute.jit
def _keep_lane(
    valid: Boolean,
    group_any: Boolean,
    rlo0: Float32,
    rlo1: Float32,
    rlo2: Float32,
    rhi0: Float32,
    rhi1: Float32,
    rhi2: Float32,
    rsmin: Int32,
    rsmax: Int32,
    clo0: Float32,
    clo1: Float32,
    clo2: Float32,
    chi0: Float32,
    chi1: Float32,
    chi2: Float32,
    csmin: Int32,
    csmax: Int32,
    cutoff: Float32,
) -> Boolean:
    """This lane's pair test (same arithmetic as ``_keep_s``); ``group_any`` is one warp-uniform vote shared by all columns of the CTA, so the distance is skipped when no lane overlaps any column sample range."""
    share = valid & (rsmin <= csmax) & (csmin <= rsmax)
    kp = Boolean(False)
    if group_any:
        gx = _gap(rlo0, rhi0, clo0, chi0)
        gy = _gap(rlo1, rhi1, clo1, chi1)
        gz = _gap(rlo2, rhi2, clo2, chi2)
        sx = cute.math.mul(gx, gx, rounding=RN)
        sy = cute.math.mul(gy, gy, rounding=RN)
        sz = cute.math.mul(gz, gz, rounding=RN)
        q = cute.math.add(cute.math.add(sx, sz, rounding=RN), sy, rounding=RN)
        d = Float32(0.0)
        if q != Float32(0.0):
            d = cute.math.sqrt(q, rounding=RN)
        kp = share & (d < cutoff)
    return kp


@cute.jit
def _p1_scatter_extrema(
    lo0: Float32,
    lo1: Float32,
    lo2: Float32,
    hi0: Float32,
    hi1: Float32,
    hi2: Float32,
    lane: Int32,
):
    """Reduce the three coordinates while scattering their ownership among lane subgroups."""
    odd = (lane & 1) != 0
    half = (lane & 2) != 0
    l0 = lo2 if odd else lo0
    ls0 = lo0 if odd else lo2
    l1 = Float32(INF) if odd else lo1
    ls1 = lo1 if odd else Float32(INF)
    h0 = hi2 if odd else hi0
    hs0 = hi0 if odd else hi2
    h1 = Float32(-INF) if odd else hi1
    hs1 = hi1 if odd else Float32(-INF)
    l0 = cute.arch.fmin(l0, cute.arch.shuffle_sync_bfly(ls0, 1))
    l1 = cute.arch.fmin(l1, cute.arch.shuffle_sync_bfly(ls1, 1))
    h0 = cute.arch.fmax(h0, cute.arch.shuffle_sync_bfly(hs0, 1))
    h1 = cute.arch.fmax(h1, cute.arch.shuffle_sync_bfly(hs1, 1))
    lo = l1 if half else l0
    ls = l0 if half else l1
    hi = h1 if half else h0
    hs = h0 if half else h1
    lo = cute.arch.fmin(lo, cute.arch.shuffle_sync_bfly(ls, 2))
    hi = cute.arch.fmax(hi, cute.arch.shuffle_sync_bfly(hs, 2))
    for o in cutlass.range_constexpr(2, 5):
        lo = cute.arch.fmin(lo, cute.arch.shuffle_sync_bfly(lo, 1 << o))
        hi = cute.arch.fmax(hi, cute.arch.shuffle_sync_bfly(hi, 1 << o))
    field = ((lane & 1) << 1) | ((lane >> 1) & 1)
    return lo, hi, field


@cute.jit
def _tile_box_scatter(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mDl: cute.Tensor,
    mP12: cute.Tensor,
    mA4: cute.Tensor,
    mS4: cute.Tensor,
    mD4: cute.Tensor,
    start: Int32,
    end: Int32,
    NC: Int32,
    lane: Int32,
):
    """Box and sample range of the live atoms in ``[start, end)`` (``start % 4 == 0``, ``end - start <= 128``), warp-cooperative: lane ``l`` loads atoms ``start + 4 l .. start + 4 l + 3`` with one 16 B load per int array and three for the positions (clamped scalar loads only for a quad that crosses ``NC``)."""
    i0 = start + 4 * lane
    rP = cute.make_rmem_tensor(cute.make_layout(12), Float32)
    rA = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rS = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rD = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    if i0 + 4 <= NC:
        q = i0 >> 2
        cute.autovec_copy(mP12[q, None], rP)
        cute.autovec_copy(mA4[q, None], rA)
        cute.autovec_copy(mS4[q, None], rS)
        cute.autovec_copy(mD4[q, None], rD)
    else:
        for j in cutlass.range_constexpr(4):
            ic = i0 + j
            if ic > NC - 1:
                ic = NC - 1
            rA[j] = mAm[ic]
            rS[j] = mSid[ic]
            rD[j] = mDl[ic]
            rP[3 * j] = mPos[ic, 0]
            rP[3 * j + 1] = mPos[ic, 1]
            rP[3 * j + 2] = mPos[ic, 2]
    lo0 = Float32(INF)
    lo1 = Float32(INF)
    lo2 = Float32(INF)
    hi0 = Float32(-INF)
    hi1 = Float32(-INF)
    hi2 = Float32(-INF)
    smin = Int32(2147483647)
    smax = Int32(-2147483648)
    for j in cutlass.range_constexpr(4):
        live = (i0 + j < end) & (rA[j] != Int32(0)) & (rD[j] > Int32(0))
        px = rP[3 * j]
        py = rP[3 * j + 1]
        pz = rP[3 * j + 2]
        sd = rS[j]
        lo0 = cute.arch.fmin(lo0, px if live else Float32(INF))
        lo1 = cute.arch.fmin(lo1, py if live else Float32(INF))
        lo2 = cute.arch.fmin(lo2, pz if live else Float32(INF))
        hi0 = cute.arch.fmax(hi0, px if live else Float32(-INF))
        hi1 = cute.arch.fmax(hi1, py if live else Float32(-INF))
        hi2 = cute.arch.fmax(hi2, pz if live else Float32(-INF))
        sl = sd if live else Int32(EMPTY_SMIN)
        sh = sd if live else Int32(-1)
        smin = sl if sl < smin else smin
        smax = sh if sh > smax else smax
    blo, bhi, field = _p1_scatter_extrema(lo0, lo1, lo2, hi0, hi1, hi2, lane)
    smin = cute.arch.warp_redux_sync(smin, "min")
    smax = cute.arch.warp_redux_sync(smax, "max")
    return blo, bhi, field, smin, smax


@cute.jit
def _mode_p2(
    mCols: cute.Tensor,
    mFill4: cute.Tensor,
    gF: cute.Tensor,
    gI: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    gMF: cute.Tensor,
    gMI: cute.Tensor,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    CC: cutlass.Constexpr[int],
    LEAN: cutlass.Constexpr[int],
    MACRO: cutlass.Constexpr[bool],
):
    """CTA (x, y) = ``32 NWR`` rows (lane = row: its box in registers) x columns ``[CC y, CC y + CC)`` (``CC`` a power of two <= 64; their boxes in shared memory, read warp-uniformly)."""
    EARLY = LEAN >> 2
    LEAN = LEAN & 3
    rb, cb, _ = cute.arch.block_idx()
    nthr, _, _ = cute.arch.block_dim()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    FR = NR // TILE
    WC = (TC + 31) // 32

    smem = cutlass.utils.SmemAllocator()
    sCF = smem.allocate_tensor(
        Float32, cute.make_layout((8, CC), stride=(CC, 1)), byte_alignment=16
    )
    sCI = smem.allocate_tensor(Int32, cute.make_layout((2, CC), stride=(CC, 1)), byte_alignment=16)
    a = rb * nthr + tid
    ra = a
    if a >= FR:
        ra = TC
    if a >= TR:
        ra = 0
    nrb, ncb, _ = cute.arch.grid_dim()
    g = cb * nrb + rb
    n4 = (TR * TC) // 4
    neg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    neg.fill(-1)
    if cutlass.const_expr(LEAN == 1 or LEAN == 3):
        for k in cutlass.range(g * nthr + tid, n4, nrb * ncb * nthr, unroll=1):
            cute.autovec_copy(neg, mFill4[k, None])
    else:
        FCH = (n4 + nrb * ncb - 1) // (nrb * ncb)
        kend = g * FCH + FCH
        if kend > n4:
            kend = n4
        for k in cutlass.range(g * FCH + tid, kend, nthr):
            cute.autovec_copy(neg, mFill4[k, None])
    if (g == 0) & (tid < TR * TC - 4 * n4):
        mCols[4 * n4 + tid] = Int32(-1)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    rbg = ra >> 5
    rbl = ra & 31
    rlo0 = gF[rbg, 0, rbl]
    rlo1 = gF[rbg, 1, rbl]
    rlo2 = gF[rbg, 2, rbl]
    rhi0 = gF[rbg, 3, rbl]
    rhi1 = gF[rbg, 4, rbl]
    rhi2 = gF[rbg, 5, rbl]
    rsmin = gI[rbg, 0, rbl]
    rsmax = gI[rbg, 1, rbl]
    c0 = cb * CC
    if cutlass.const_expr(LEAN == 1 or LEAN == 2):
        if warp == 0:
            for kq in cutlass.range_constexpr((CC * 8 + 31) // 32):
                q = lane + 32 * kq
                if q < CC * 8:
                    j = q // CC
                    col = q - j * CC
                    cg = c0 + col
                    cs = cg if cg < TC else TC - 1
                    sbg = cs >> 5
                    sbl = cs & 31
                    if j < 6:
                        sCF[j, col] = gF[sbg, j, sbl]
                    if j >= 6:
                        sCI[j - 6, col] = gI[sbg, j - 6, sbl]
    else:
        for q in cutlass.range(tid, CC * 8, nthr):
            j = q // CC
            col = q - j * CC
            cg = c0 + col
            cs = cg if cg < TC else TC - 1
            sbg = cs >> 5
            sbl = cs & 31
            if j < 6:
                sCF[j, col] = gF[sbg, j, sbl]
            if j >= 6:
                sCI[j - 6, col] = gI[sbg, j - 6, sbl]
    cute.arch.sync_threads()

    if cutlass.const_expr(USE_PDL):
        if cutlass.const_expr(EARLY == 1 or CC <= P2_EARLY_CC):
            cute.arch.griddepcontrol_launch_dependents()
    vrow = a < TR
    if cutlass.const_expr(CC >= 8 and CC <= 32):
        jcol = lane if lane < CC else CC - 1
        cmin = cute.arch.warp_redux_sync(sCI[0, jcol] if lane < CC else Int32(EMPTY_SMIN), "min")
        cmax = cute.arch.warp_redux_sync(sCI[1, jcol] if lane < CC else Int32(-1), "max")
    else:
        cmin = Int32(EMPTY_SMIN)
        cmax = Int32(-1)
        for j in cutlass.range_constexpr(CC):
            sj0 = sCI[0, j]
            sj1 = sCI[1, j]
            cmin = sj0 if sj0 < cmin else cmin
            cmax = sj1 if sj1 > cmax else cmax
    group_any = cute.arch.vote_any_sync(vrow & (rsmin <= cmax) & (cmin <= rsmax))
    if cutlass.const_expr(MACRO):
        MC = (TC + 7) // 8
        rm = a >> 3
        coarse = Boolean(False)
        if rm < MC:
            coarse = _macro_keep(gMF, gMI, rm, c0 >> 3, cutoff)
        group_any = group_any & cute.arch.vote_any_sync(coarse & vrow)
    word = Int32(0)
    cnt = Int32(0)
    gBits8 = cute.make_tensor(
        cute.recast_ptr(gBits.iterator, dtype=Uint8), cute.make_layout(TR * WC * 4)
    )
    ng = (CC + 7) >> 3
    if cutlass.const_expr(CC == 2 or CC == 4 or CC == 8):
        sCF2 = cute.make_tensor(sCF.iterator, cute.make_layout((8, CC // 2, 2), stride=(CC, 2, 1)))
        sCI2 = cute.make_tensor(sCI.iterator, cute.make_layout((2, CC // 2, 2), stride=(CC, 2, 1)))
        bits = Int32(0)
        if group_any:
            for jp in cutlass.range_constexpr(CC // 2):
                ca = 2 * jp
                cbx = ca + 1
                rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                ri = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(2, 1)), Int32)
                for f in cutlass.range_constexpr(6):
                    cute.autovec_copy(sCF2[f, jp, None], rv[f, None])
                for f in cutlass.range_constexpr(2):
                    cute.autovec_copy(sCI2[f, jp, None], ri[f, None])
                ka, kb = _keep2(
                    rlo0,
                    rlo1,
                    rlo2,
                    rhi0,
                    rhi1,
                    rhi2,
                    rsmin,
                    rsmax,
                    rv[0, 0],
                    rv[0, 1],
                    rv[1, 0],
                    rv[1, 1],
                    rv[2, 0],
                    rv[2, 1],
                    rv[3, 0],
                    rv[3, 1],
                    rv[4, 0],
                    rv[4, 1],
                    rv[5, 0],
                    rv[5, 1],
                    ri[0, 0],
                    ri[0, 1],
                    ri[1, 0],
                    ri[1, 1],
                    cutoff,
                )
                bits = bits | (Int32(1 << ca) if ka & (c0 + ca < TC) else Int32(0))
                bits = bits | (Int32(2 << ca) if kb & (c0 + cbx < TC) else Int32(0))
        word = bits << (c0 & 31)
        if vrow & (word != Int32(0)):
            if cutlass.const_expr(CC == 8):
                gBits8[a * WC * 4 + (c0 >> 3)] = Uint8(bits)
            else:
                cute.arch.atomic_or(gBits.iterator + (a * WC + (c0 >> 5)), word)
            cnt = cute.arch.popc(bits)
        ng = 0
    for g in cutlass.range(0, ng):
        bits8 = Int32(0)
        for j in cutlass.range_constexpr(8):
            col = g * 8 + j
            if col < CC:
                kp = _keep_lane(
                    vrow & (c0 + col < TC),
                    group_any,
                    rlo0,
                    rlo1,
                    rlo2,
                    rhi0,
                    rhi1,
                    rhi2,
                    rsmin,
                    rsmax,
                    sCF[0, col],
                    sCF[1, col],
                    sCF[2, col],
                    sCF[3, col],
                    sCF[4, col],
                    sCF[5, col],
                    sCI[0, col],
                    sCI[1, col],
                    cutoff,
                )
                bits8 = bits8 | (Int32(1 << j) if kp else Int32(0))
        sh = (c0 + g * 8) & 31
        word = word | (bits8 << sh)
        if (sh == 24) | (g == ng - 1):
            wi = (c0 + g * 8) >> 5
            if vrow & (word != Int32(0)):
                if cutlass.const_expr(CC == 8):
                    gBits8[a * WC * 4 + ((c0 + g * 8) >> 3)] = Uint8(bits8)
                elif cutlass.const_expr(CC >= 32):
                    gBits[a, wi] = word
                else:
                    cute.arch.atomic_or(gBits.iterator + (a * WC + wi), word)
                cnt = cnt + cute.arch.popc(word)
            word = Int32(0)
    if cutlass.const_expr(USE_PDL):
        if cutlass.const_expr(EARLY == 0 and CC > P2_EARLY_CC):
            cute.arch.griddepcontrol_launch_dependents()
    if vrow & (cnt != Int32(0)):
        cute.arch.atomic_add(gCnt.iterator + a, cnt)


@cute.jit
def _select_active_lane(mask: cutlass.Uint32, rank: Int32) -> Int32:
    """Select a set-bit lane by zero-based rank with five bounded partitions."""
    rest = mask
    remaining = rank
    source = Int32(0)
    for bit in cutlass.range_constexpr(5):
        width = 16 >> bit
        low_count = Int32(cute.arch.popc(rest & cutlass.Uint32((1 << width) - 1)))
        take_high = remaining >= low_count
        remaining = remaining - low_count if take_high else remaining
        rest = (rest >> width) if take_high else rest
        source = source + (Int32(width) if take_high else Int32(0))
    return source


@cute.jit
def _mode_p2b_macro_groups(
    mCols,
    mFill4,
    gF,
    gI,
    gBits,
    gCnt,
    gMF,
    gMI,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    NWR: cutlass.Constexpr[int],
    CSW: cutlass.Constexpr[int],
    BGROUP: cutlass.Constexpr[int] = 1,
    DTR: Int32 = 0,
    DTC: Int32 = 0,
    DWC: Int32 = 0,
    DMC: Int32 = 0,
    DBG: Int32 = 0,
    DFR: Int32 = 0,
    DFULL: Int32 = 0,
):
    """Exact macro8 gates and owned-block symmetry."""
    NT = NWR * 32
    cb, rb, _ = cute.arch.block_idx()
    ncb, nrb, _ = cute.arch.grid_dim()
    if (ncb & (ncb - 1)) == 0:
        cb = (cb * 37 + rb * 17) & (ncb - 1)
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR, TC, WC, MC = DTR, DTC, DWC, DMC
    FR, FULL_BLOCKS = DFR, DFULL
    smem = cutlass.utils.SmemAllocator()
    sF = smem.allocate_tensor(
        Float32, cute.make_layout((6, CSW), stride=(CSW, 1)), byte_alignment=16
    )
    sI = smem.allocate_tensor(Int32, cute.make_layout((2, CSW), stride=(CSW, 1)), byte_alignment=16)
    sF2 = cute.make_tensor(sF.iterator, cute.make_layout((6, CSW // 2, 2), stride=(CSW, 2, 1)))
    sI2 = cute.make_tensor(sI.iterator, cute.make_layout((2, CSW // 2, 2), stride=(CSW, 2, 1)))
    MGROUPS = CSW // 8
    sMacro = smem.allocate_tensor(
        Int32, cute.make_layout((MGROUPS, 8), stride=(8, 1)), byte_alignment=16
    )
    sMacroF = cute.recast_tensor(sMacro, Float32)
    skip = ((rb * NWR + NWR - 1) < FULL_BLOCKS) & (((cb * CSW + CSW - 1) >> 5) < rb * NWR)
    if skip:
        g = rb * ncb + cb
        n4 = (TR * TC) >> 2
        neg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        neg.fill(-1)
        fill_atom = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            Int32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        for k in cutlass.range(g * NT + tid, n4, nrb * ncb * NT, unroll=1):
            cute.copy(fill_atom, neg, mFill4[k, None])
        if (g == 0) & (tid < TR * TC - 4 * n4):
            mCols[4 * n4 + tid] = Int32(-1)
    else:
        c0 = cb * CSW
        NSTAGE = (CSW * 8 + NT - 1) // NT
        staged = cute.make_rmem_tensor(cute.make_layout(NSTAGE), Int32)
        staged.fill(0)
        gFi = cute.recast_tensor(gF, Int32)
        sFi = cute.recast_tensor(sF, Int32)
        for k in cutlass.range_constexpr(NSTAGE):
            q = tid + k * NT
            f = q // CSW
            c = q % CSW
            cs = c0 + c
            cs = cs if cs < TC else TC - 1
            if q < CSW * 8:
                if f < 6:
                    staged[k] = gFi[cs >> 5, f, cs & 31]
                else:
                    staged[k] = gI[cs >> 5, f - 6, cs & 31]
        MSTAGE = (MGROUPS * 8 + NT - 1) // NT
        macro_staged = cute.make_rmem_tensor(cute.make_layout(MSTAGE), Int32)
        macro_staged.fill(0)
        gMFi = cute.recast_tensor(gMF, Int32)
        for k in cutlass.range_constexpr(MSTAGE):
            q = tid + k * NT
            mg = q >> 3
            mf = q & 7
            cm = (c0 >> 3) + mg
            cm = cm if cm < MC else MC - 1
            if q < MGROUPS * 8:
                if mf < 6:
                    macro_staged[k] = gMFi[cm, mf]
                else:
                    macro_staged[k] = gMI[cm, mf - 6]
        a = (rb * NWR + warp) * 32 + lane
        valid = a < TR
        ra = a
        if a >= FR:
            ra = TC
        if a >= TR:
            ra = 0
        rg = ra >> 5
        rl = ra & 31
        r0 = gF[rg, 0, rl]
        r1 = gF[rg, 1, rl]
        r2 = gF[rg, 2, rl]
        r3 = gF[rg, 3, rl]
        r4 = gF[rg, 4, rl]
        r5 = gF[rg, 5, rl]
        rm0 = gI[rg, 0, rl]
        rm1 = gI[rg, 1, rl]
        g = rb * ncb + cb
        n4 = (TR * TC) >> 2
        neg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        neg.fill(-1)
        fill_atom = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            Int32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        for k in cutlass.range(g * NT + tid, n4, nrb * ncb * NT, unroll=1):
            cute.copy(fill_atom, neg, mFill4[k, None])
        if (g == 0) & (tid < TR * TC - 4 * n4):
            mCols[4 * n4 + tid] = Int32(-1)
        for k in cutlass.range_constexpr(NSTAGE):
            q = tid + k * NT
            f = q // CSW
            c = q % CSW
            if q < CSW * 8:
                if f < 6:
                    sFi[f, c] = staged[k]
                else:
                    sI[f - 6, c] = staged[k]
        for k in cutlass.range_constexpr(MSTAGE):
            q = tid + k * NT
            if q < MGROUPS * 8:
                sMacro[q >> 3, q & 7] = macro_staged[k]
        cute.arch.sync_threads()
        gB8 = cute.make_tensor(
            cute.recast_ptr(gBits.iterator, dtype=Uint8), cute.make_layout(TR * WC * 4)
        )
        count = Int32(0)
        allbits = Int32(0)
        for group in cutlass.range(0, CSW // 8, 1, unroll=1):
            cg = c0 + group * 8
            row_block = rb * NWR + warp
            col_block = cg >> 5
            owned_pair = (row_block < FULL_BLOCKS) & (col_block < FULL_BLOCKS)
            forward = (
                (col_block >= row_block) | (row_block >= FULL_BLOCKS) | (col_block >= FULL_BLOCKS)
            )
            coarse = Boolean(False)
            if valid & (cg < TC) & ((a >> 3) < MC) & forward:
                coarse = _keep_macro_cheb(
                    r0,
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                    rm0,
                    rm1,
                    sMacroF[group, 0],
                    sMacroF[group, 1],
                    sMacroF[group, 2],
                    sMacroF[group, 3],
                    sMacroF[group, 4],
                    sMacroF[group, 5],
                    sMacro[group, 6],
                    sMacro[group, 7],
                    cutoff,
                )
            coarse_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(coarse & valid))
            nactive = Int32(cute.arch.popc(coarse_mask))
            any_coarse = nactive != Int32(0)
            bits = Int32(0)
            if any_coarse:
                if nactive <= Int32(8):
                    compact_rank = lane & 7
                    source = _select_active_lane(coarse_mask, compact_rank)
                    source = source if compact_rank < nactive else Int32(0)
                    cr0 = cute.arch.shuffle_sync(r0, source)
                    cr1 = cute.arch.shuffle_sync(r1, source)
                    cr2 = cute.arch.shuffle_sync(r2, source)
                    cr3 = cute.arch.shuffle_sync(r3, source)
                    cr4 = cute.arch.shuffle_sync(r4, source)
                    cr5 = cute.arch.shuffle_sync(r5, source)
                    cm0 = cute.arch.shuffle_sync(rm0, source)
                    cm1 = cute.arch.shuffle_sync(rm1, source)
                    cp = group * 4 + (lane >> 3)
                    rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                    ri = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(2, 1)), Int32)
                    for f in cutlass.range_constexpr(6):
                        cute.autovec_copy(sF2[f, cp, None], rv[f, None])
                    for f in cutlass.range_constexpr(2):
                        cute.autovec_copy(sI2[f, cp, None], ri[f, None])
                    ka, kb = _keep2(
                        cr0,
                        cr1,
                        cr2,
                        cr3,
                        cr4,
                        cr5,
                        cm0,
                        cm1,
                        rv[0, 0],
                        rv[0, 1],
                        rv[1, 0],
                        rv[1, 1],
                        rv[2, 0],
                        rv[2, 1],
                        rv[3, 0],
                        rv[3, 1],
                        rv[4, 0],
                        rv[4, 1],
                        rv[5, 0],
                        rv[5, 1],
                        ri[0, 0],
                        ri[0, 1],
                        ri[1, 0],
                        ri[1, 1],
                        cutoff,
                    )
                    ca = cg + (lane >> 3) * 2
                    compact_bits = (
                        Int32(1) if ka & (compact_rank < nactive) & (ca < TC) else Int32(0)
                    ) | (Int32(2) if kb & (compact_rank < nactive) & (ca + 1 < TC) else Int32(0))
                    other8 = cute.arch.shuffle_sync_bfly(compact_bits, offset=8)
                    four_bits = compact_bits | (other8 << 2)
                    other16 = cute.arch.shuffle_sync_bfly(four_bits, offset=16)
                    compact_byte = (four_bits | (other16 << 4)) if lane < 8 else Int32(0)
                    row_rank = Int32(
                        cute.arch.popc(coarse_mask & cutlass.Uint32(cute.arch.lanemask_lt()))
                    )
                    row_rank = row_rank if row_rank < 8 else Int32(0)
                    restored = cute.arch.shuffle_sync(compact_byte, row_rank)
                    bits = restored if coarse & valid else Int32(0)
                elif nactive <= Int32(16):
                    compact_rank = lane & 15
                    source = _select_active_lane(coarse_mask, compact_rank)
                    source = source if compact_rank < nactive else Int32(0)
                    cr0 = cute.arch.shuffle_sync(r0, source)
                    cr1 = cute.arch.shuffle_sync(r1, source)
                    cr2 = cute.arch.shuffle_sync(r2, source)
                    cr3 = cute.arch.shuffle_sync(r3, source)
                    cr4 = cute.arch.shuffle_sync(r4, source)
                    cr5 = cute.arch.shuffle_sync(r5, source)
                    cm0 = cute.arch.shuffle_sync(rm0, source)
                    cm1 = cute.arch.shuffle_sync(rm1, source)
                    compact_bits = Int32(0)
                    for jp in cutlass.range_constexpr(2):
                        cp = group * 4 + (lane >> 4) * 2 + jp
                        rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                        ri = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(2, 1)), Int32)
                        for f in cutlass.range_constexpr(6):
                            cute.autovec_copy(sF2[f, cp, None], rv[f, None])
                        for f in cutlass.range_constexpr(2):
                            cute.autovec_copy(sI2[f, cp, None], ri[f, None])
                        ka, kb = _keep2(
                            cr0,
                            cr1,
                            cr2,
                            cr3,
                            cr4,
                            cr5,
                            cm0,
                            cm1,
                            rv[0, 0],
                            rv[0, 1],
                            rv[1, 0],
                            rv[1, 1],
                            rv[2, 0],
                            rv[2, 1],
                            rv[3, 0],
                            rv[3, 1],
                            rv[4, 0],
                            rv[4, 1],
                            rv[5, 0],
                            rv[5, 1],
                            ri[0, 0],
                            ri[0, 1],
                            ri[1, 0],
                            ri[1, 1],
                            cutoff,
                        )
                        ca = cg + (lane >> 4) * 4 + 2 * jp
                        pair = (
                            Int32(1) if ka & (compact_rank < nactive) & (ca < TC) else Int32(0)
                        ) | (
                            Int32(2) if kb & (compact_rank < nactive) & (ca + 1 < TC) else Int32(0)
                        )
                        compact_bits = compact_bits | (pair << (2 * jp))
                    other = cute.arch.shuffle_sync_bfly(compact_bits, offset=16)
                    compact_byte = (compact_bits | (other << 4)) if lane < 16 else Int32(0)
                    row_rank = Int32(
                        cute.arch.popc(coarse_mask & cutlass.Uint32(cute.arch.lanemask_lt()))
                    )
                    row_rank = row_rank if row_rank < 16 else Int32(0)
                    restored = cute.arch.shuffle_sync(compact_byte, row_rank)
                    bits = restored if coarse & valid else Int32(0)
                else:
                    for jp in cutlass.range_constexpr(4):
                        cp = group * 4 + jp
                        rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                        ri = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(2, 1)), Int32)
                        for f in cutlass.range_constexpr(6):
                            cute.autovec_copy(sF2[f, cp, None], rv[f, None])
                        for f in cutlass.range_constexpr(2):
                            cute.autovec_copy(sI2[f, cp, None], ri[f, None])
                        ka, kb = _keep2(
                            r0,
                            r1,
                            r2,
                            r3,
                            r4,
                            r5,
                            rm0,
                            rm1,
                            rv[0, 0],
                            rv[0, 1],
                            rv[1, 0],
                            rv[1, 1],
                            rv[2, 0],
                            rv[2, 1],
                            rv[3, 0],
                            rv[3, 1],
                            rv[4, 0],
                            rv[4, 1],
                            rv[5, 0],
                            rv[5, 1],
                            ri[0, 0],
                            ri[0, 1],
                            ri[1, 0],
                            ri[1, 1],
                            cutoff,
                        )
                        pair = (Int32(1) if ka & (cg + 2 * jp < TC) else Int32(0)) | (
                            Int32(2) if kb & (cg + 2 * jp + 1 < TC) else Int32(0)
                        )
                        bits = bits | (pair << (2 * jp))
            allbits = allbits | (bits << (group * 8))
            count = count + cute.arch.popc(bits)
            if owned_pair & (col_block > row_block) & any_coarse:
                my_reverse = Int32(0)
                for j in cutlass.range_constexpr(8):
                    reverse = cute.arch.vote_ballot_sync(((bits >> j) & Int32(1)) != Int32(0))
                    my_reverse = reverse if lane == j else my_reverse
                if (lane < 8) & (my_reverse != Int32(0)):
                    gBits[cg + lane, row_block] = my_reverse
                    cute.arch.atomic_add(gCnt.iterator + cg + lane, cute.arch.popc(my_reverse))
        if valid & (allbits != Int32(0)):
            if cutlass.const_expr(BGROUP == 4):
                word_slot = (a >> 2) * (WC * 4) + (c0 >> 5) * 4 + (a & 3)
            else:
                word_slot = a * WC + (c0 >> 5)
            if cutlass.const_expr(CSW == 16):
                gB16 = cute.make_tensor(
                    cute.recast_ptr(gBits.iterator, dtype=cutlass.Uint16),
                    cute.make_layout(TR * WC * 2),
                )
                gB16[word_slot * 2 + ((c0 >> 4) & 1)] = cutlass.Uint16(allbits)
            elif cutlass.const_expr(CSW == 32):
                gBits[a, c0 >> 5] = allbits
            else:
                gB8[word_slot * 4 + ((c0 >> 3) & 3)] = Uint8(allbits)
            cute.arch.atomic_add(gCnt.iterator + a, count)


@cute.jit
def _mode_p2b_old(
    mCols: cute.Tensor,
    mFill4: cute.Tensor,
    gF: cute.Tensor,
    gI: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    gMF: cute.Tensor,
    gMI: cute.Tensor,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    NWR: cutlass.Constexpr[int],
    CSW: cutlass.Constexpr[int],
    MACRO: cutlass.Constexpr[bool],
):
    """CTA (x, y) = rows ``[32 NWR y, 32 NWR y + 32 NWR)`` (warp = 32 rows, lane = row: its box in registers) x column tiles ``[CSW x, CSW x + CSW)`` (their boxes in shared memory, read warp-uniformly)."""
    NT = NWR * 32
    cb, rb, _ = cute.arch.block_idx()
    ncb, nrb, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    FR = NR // TILE
    WC = (TC + 31) // 32
    smem = cutlass.utils.SmemAllocator()
    sCF = smem.allocate_tensor(
        Float32, cute.make_layout((8, CSW), stride=(CSW, 1)), byte_alignment=16
    )
    sCI = smem.allocate_tensor(
        Int32, cute.make_layout((2, CSW), stride=(CSW, 1)), byte_alignment=16
    )
    sCF2 = cute.make_tensor(sCF.iterator, cute.make_layout((8, CSW // 2, 2), stride=(CSW, 2, 1)))
    sCI2 = cute.make_tensor(sCI.iterator, cute.make_layout((2, CSW // 2, 2), stride=(CSW, 2, 1)))

    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    a = (rb * NWR + warp) * 32 + lane
    vrow = a < TR
    ra = a
    if a >= FR:
        ra = TC
    if a >= TR:
        ra = 0
    rbg = ra >> 5
    rbl = ra & 31
    rlo0 = gF[rbg, 0, rbl]
    rlo1 = gF[rbg, 1, rbl]
    rlo2 = gF[rbg, 2, rbl]
    rhi0 = gF[rbg, 3, rbl]
    rhi1 = gF[rbg, 4, rbl]
    rhi2 = gF[rbg, 5, rbl]
    rsmin = gI[rbg, 0, rbl]
    rsmax = gI[rbg, 1, rbl]
    c0 = cb * CSW
    NSTAGE = (CSW * 8 + NT - 1) // NT
    staged = cute.make_rmem_tensor(cute.make_layout(NSTAGE), Int32)
    staged.fill(0)
    gFi = cute.recast_tensor(gF, Int32)
    sCFi = cute.recast_tensor(sCF, Int32)
    for k in cutlass.range_constexpr(NSTAGE):
        q = tid + k * NT
        f = q // CSW
        c = q % CSW
        cs = c0 + c
        cs = cs if cs < TC else TC - 1
        if q < CSW * 8:
            if f < 6:
                staged[k] = gFi[cs >> 5, f, cs & 31]
            else:
                staged[k] = gI[cs >> 5, f - 6, cs & 31]

    g = rb * ncb + cb
    n4 = (TR * TC) >> 2
    neg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    neg.fill(-1)
    for k in cutlass.range(g * NT + tid, n4, nrb * ncb * NT):
        cute.autovec_copy(neg, mFill4[k, None])
    if (g == 0) & (tid < TR * TC - 4 * n4):
        mCols[4 * n4 + tid] = Int32(-1)
    for k in cutlass.range_constexpr(NSTAGE):
        q = tid + k * NT
        f = q // CSW
        c = q % CSW
        if q < CSW * 8:
            if f < 6:
                sCFi[f, c] = staged[k]
            else:
                sCI[f - 6, c] = staged[k]
    cute.arch.sync_threads()

    all_share = Boolean(False)
    if cutlass.const_expr(CSW == 16 and not MACRO):
        cj = lane if lane < CSW else CSW - 1
        cok = (lane < CSW) & (c0 + lane < TC)
        common_lo = sCI[0, cj] if cok else Int32(-2147483648)
        common_hi = sCI[1, cj] if cok else Int32(2147483647)
        common_lo = cute.arch.warp_redux_sync(common_lo, "max")
        common_hi = cute.arch.warp_redux_sync(common_hi, "min")
        all_share = cute.arch.vote_all_sync(
            (a >= TR) | ((rsmin <= common_hi) & (common_lo <= rsmax))
        )
    gate = Boolean(True)
    if not all_share:
        gmin = cute.arch.warp_redux_sync(rsmin if vrow else Int32(EMPTY_SMIN), "min")
        gmax = cute.arch.warp_redux_sync(rsmax if vrow else Int32(-1), "max")
        cmin = Int32(EMPTY_SMIN)
        cmax = Int32(-1)
        for k in cutlass.range_constexpr((CSW + 31) // 32):
            j = k * 32 + lane
            jc = j if j < CSW else CSW - 1
            ok = (j < CSW) & (c0 + j < TC)
            v0 = sCI[0, jc]
            v1 = sCI[1, jc]
            cmin = v0 if (ok & (v0 < cmin)) else cmin
            cmax = v1 if (ok & (v1 > cmax)) else cmax
        cmin = cute.arch.warp_redux_sync(cmin, "min")
        cmax = cute.arch.warp_redux_sync(cmax, "max")
        gate = (gmin <= cmax) & (cmin <= gmax)
        if cutlass.const_expr(MACRO):
            MC = (TC + 7) // 8
            rm = a >> 3
            coarse = Boolean(False)
            if rm < MC:
                coarse = _macro_keep(gMF, gMI, rm, c0 >> 3, cutoff)
            gate = gate & cute.arch.vote_any_sync(coarse & vrow)
    cnt = Int32(0)
    if gate:
        for sub in cutlass.range_constexpr((CSW + 31) // 32):
            NB = CSW - 32 * sub if CSW - 32 * sub < 32 else 32
            bits = Int32(0)
            if all_share:
                for jp in cutlass.range_constexpr(NB // 2):
                    ca = 32 * sub + 2 * jp
                    rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                    for f in cutlass.range_constexpr(6):
                        cute.autovec_copy(sCF2[f, ca >> 1, None], rv[f, None])
                    ka, kb = _keep2_noshare(
                        rlo0,
                        rlo1,
                        rlo2,
                        rhi0,
                        rhi1,
                        rhi2,
                        rv[0, 0],
                        rv[0, 1],
                        rv[1, 0],
                        rv[1, 1],
                        rv[2, 0],
                        rv[2, 1],
                        rv[3, 0],
                        rv[3, 1],
                        rv[4, 0],
                        rv[4, 1],
                        rv[5, 0],
                        rv[5, 1],
                        cutoff,
                    )
                    kab = (Int32(1) if ka & (c0 + ca < TC) else Int32(0)) | (
                        Int32(2) if kb & (c0 + ca + 1 < TC) else Int32(0)
                    )
                    bits = bits | (kab << (2 * jp))
            else:
                for jp in cutlass.range(0, NB // 2, unroll=1):
                    ca = 32 * sub + 2 * jp
                    rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                    ri = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(2, 1)), Int32)
                    for f in cutlass.range_constexpr(6):
                        cute.autovec_copy(sCF2[f, ca >> 1, None], rv[f, None])
                    for f in cutlass.range_constexpr(2):
                        cute.autovec_copy(sCI2[f, ca >> 1, None], ri[f, None])
                    ka, kb = _keep2(
                        rlo0,
                        rlo1,
                        rlo2,
                        rhi0,
                        rhi1,
                        rhi2,
                        rsmin,
                        rsmax,
                        rv[0, 0],
                        rv[0, 1],
                        rv[1, 0],
                        rv[1, 1],
                        rv[2, 0],
                        rv[2, 1],
                        rv[3, 0],
                        rv[3, 1],
                        rv[4, 0],
                        rv[4, 1],
                        rv[5, 0],
                        rv[5, 1],
                        ri[0, 0],
                        ri[0, 1],
                        ri[1, 0],
                        ri[1, 1],
                        cutoff,
                    )
                    kab = (Int32(1) if ka & (c0 + ca < TC) else Int32(0)) | (
                        Int32(2) if kb & (c0 + ca + 1 < TC) else Int32(0)
                    )
                    bits = bits | (kab << (2 * jp))
            if vrow & (bits != Int32(0)):
                if cutlass.const_expr(CSW >= 32):
                    gBits[a, (c0 >> 5) + sub] = bits
                elif cutlass.const_expr(CSW == 16):
                    gBits16 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=cutlass.Uint16),
                        cute.make_layout(TR * WC * 2),
                    )
                    gBits16[a * WC * 2 + (c0 >> 4)] = cutlass.Uint16(bits)
                elif cutlass.const_expr(CSW == 8):
                    gBits8 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=Uint8), cute.make_layout(TR * WC * 4)
                    )
                    gBits8[a * WC * 4 + (c0 >> 3)] = Uint8(bits)
                else:
                    cute.arch.atomic_or(gBits.iterator + (a * WC + (c0 >> 5)), bits << (c0 & 31))
                cnt = cnt + cute.arch.popc(bits)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_launch_dependents()
    if vrow & (cnt != Int32(0)):
        cute.arch.atomic_add(gCnt.iterator + a, cnt)


@cute.jit
def _mode_p2b_half(
    mCols: cute.Tensor,
    mFill4: cute.Tensor,
    gF: cute.Tensor,
    gI: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    gMF: cute.Tensor,
    gMI: cute.Tensor,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    NWR: cutlass.Constexpr[int],
    CSW: cutlass.Constexpr[int],
    MACRO: cutlass.Constexpr[bool],
):
    """One warp owns sixteen rows twice: low/high half-warps split CSW columns, then a half-warp shuffle joins each row's bits."""
    NT = NWR * 32
    PAIR_UNROLL = 2 if CSW == 8 else (4 if CSW == 16 else 1)
    cb, rb, _ = cute.arch.block_idx()
    ncb, nrb, _ = cute.arch.grid_dim()
    raw_rb = rb
    if cutlass.const_expr(CSW == 16 and NWR == 4):
        rb = (rb + cb) % nrb
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    FR = NR // TILE
    WC = (TC + 31) // 32
    smem = cutlass.utils.SmemAllocator()
    sCF = smem.allocate_tensor(
        Float32, cute.make_layout((8, CSW), stride=(CSW, 1)), byte_alignment=16
    )
    sCI = smem.allocate_tensor(
        Int32, cute.make_layout((2, CSW), stride=(CSW, 1)), byte_alignment=16
    )
    sCF2 = cute.make_tensor(sCF.iterator, cute.make_layout((8, CSW // 2, 2), stride=(CSW, 2, 1)))
    sCI2 = cute.make_tensor(sCI.iterator, cute.make_layout((2, CSW // 2, 2), stride=(CSW, 2, 1)))

    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    a = (rb * NWR + warp) * 16 + (lane & 15)
    vrow = a < TR
    ra = a
    if a >= FR:
        ra = TC
    if a >= TR:
        ra = 0
    rbg = ra >> 5
    rbl = ra & 31
    rlo0 = gF[rbg, 0, rbl]
    rlo1 = gF[rbg, 1, rbl]
    rlo2 = gF[rbg, 2, rbl]
    rhi0 = gF[rbg, 3, rbl]
    rhi1 = gF[rbg, 4, rbl]
    rhi2 = gF[rbg, 5, rbl]
    rsmin = gI[rbg, 0, rbl]
    rsmax = gI[rbg, 1, rbl]
    c0 = cb * CSW
    NSTAGE = (CSW * 8 + NT - 1) // NT
    staged = cute.make_rmem_tensor(cute.make_layout(NSTAGE), Int32)
    staged.fill(0)
    gFi = cute.recast_tensor(gF, Int32)
    sCFi = cute.recast_tensor(sCF, Int32)
    for k in cutlass.range_constexpr(NSTAGE):
        q = tid + k * NT
        f = q // CSW
        c = q % CSW
        cs = c0 + c
        cs = cs if cs < TC else TC - 1
        if q < CSW * 8:
            if f < 6:
                staged[k] = gFi[cs >> 5, f, cs & 31]
            else:
                staged[k] = gI[cs >> 5, f - 6, cs & 31]

    g = raw_rb * ncb + cb
    n4 = (TR * TC) >> 2
    neg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    neg.fill(-1)
    for k in cutlass.range(g * NT + tid, n4, nrb * ncb * NT):
        cute.autovec_copy(neg, mFill4[k, None])
    if (g == 0) & (tid < TR * TC - 4 * n4):
        mCols[4 * n4 + tid] = Int32(-1)
    for k in cutlass.range_constexpr(NSTAGE):
        q = tid + k * NT
        f = q // CSW
        c = q % CSW
        if q < CSW * 8:
            if f < 6:
                sCFi[f, c] = staged[k]
            else:
                sCI[f - 6, c] = staged[k]
    cute.arch.sync_threads()

    all_share = Boolean(False)
    if cutlass.const_expr((CSW == 16 or CSW == 32) and not MACRO):
        cj = lane if lane < CSW else CSW - 1
        cok = (lane < CSW) & (c0 + lane < TC)
        common_lo = sCI[0, cj] if cok else Int32(-2147483648)
        common_hi = sCI[1, cj] if cok else Int32(2147483647)
        common_lo = cute.arch.warp_redux_sync(common_lo, "max")
        common_hi = cute.arch.warp_redux_sync(common_hi, "min")
        all_share = cute.arch.vote_all_sync(
            (a >= TR) | ((rsmin <= common_hi) & (common_lo <= rsmax))
        )
    gate = Boolean(True)
    if not all_share:
        gmin = cute.arch.warp_redux_sync(rsmin if vrow else Int32(EMPTY_SMIN), "min")
        gmax = cute.arch.warp_redux_sync(rsmax if vrow else Int32(-1), "max")
        cmin = Int32(EMPTY_SMIN)
        cmax = Int32(-1)
        for k in cutlass.range_constexpr((CSW + 31) // 32):
            j = k * 32 + lane
            jc = j if j < CSW else CSW - 1
            ok = (j < CSW) & (c0 + j < TC)
            v0 = sCI[0, jc]
            v1 = sCI[1, jc]
            cmin = v0 if (ok & (v0 < cmin)) else cmin
            cmax = v1 if (ok & (v1 > cmax)) else cmax
        cmin = cute.arch.warp_redux_sync(cmin, "min")
        cmax = cute.arch.warp_redux_sync(cmax, "max")
        gate = (gmin <= cmax) & (cmin <= gmax)
        if cutlass.const_expr(MACRO):
            MC = (TC + 7) // 8
            rm = a >> 3
            coarse = Boolean(False)
            if rm < MC:
                coarse = _macro_keep(gMF, gMI, rm, c0 >> 3, cutoff)
            gate = gate & cute.arch.vote_any_sync(coarse & vrow)
    cnt = Int32(0)
    if gate:
        for sub in cutlass.range_constexpr((CSW + 31) // 32):
            NB = CSW // 2
            bits = Int32(0)
            if all_share:
                for jp in cutlass.range_constexpr(NB // 2):
                    ca = (lane >> 4) * (CSW // 2) + 2 * jp
                    rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                    for f in cutlass.range_constexpr(6):
                        cute.autovec_copy(sCF2[f, ca >> 1, None], rv[f, None])
                    ka, kb = _keep2_noshare(
                        rlo0,
                        rlo1,
                        rlo2,
                        rhi0,
                        rhi1,
                        rhi2,
                        rv[0, 0],
                        rv[0, 1],
                        rv[1, 0],
                        rv[1, 1],
                        rv[2, 0],
                        rv[2, 1],
                        rv[3, 0],
                        rv[3, 1],
                        rv[4, 0],
                        rv[4, 1],
                        rv[5, 0],
                        rv[5, 1],
                        cutoff,
                    )
                    kab = (Int32(1) if ka & (c0 + ca < TC) else Int32(0)) | (
                        Int32(2) if kb & (c0 + ca + 1 < TC) else Int32(0)
                    )
                    bits = bits | (kab << (2 * jp))
            else:
                for jp in cutlass.range(0, NB // 2, unroll=PAIR_UNROLL):
                    ca = (lane >> 4) * (CSW // 2) + 2 * jp
                    rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                    ri = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(2, 1)), Int32)
                    for f in cutlass.range_constexpr(6):
                        cute.autovec_copy(sCF2[f, ca >> 1, None], rv[f, None])
                    for f in cutlass.range_constexpr(2):
                        cute.autovec_copy(sCI2[f, ca >> 1, None], ri[f, None])
                    ka, kb = _keep2(
                        rlo0,
                        rlo1,
                        rlo2,
                        rhi0,
                        rhi1,
                        rhi2,
                        rsmin,
                        rsmax,
                        rv[0, 0],
                        rv[0, 1],
                        rv[1, 0],
                        rv[1, 1],
                        rv[2, 0],
                        rv[2, 1],
                        rv[3, 0],
                        rv[3, 1],
                        rv[4, 0],
                        rv[4, 1],
                        rv[5, 0],
                        rv[5, 1],
                        ri[0, 0],
                        ri[0, 1],
                        ri[1, 0],
                        ri[1, 1],
                        cutoff,
                    )
                    kab = (Int32(1) if ka & (c0 + ca < TC) else Int32(0)) | (
                        Int32(2) if kb & (c0 + ca + 1 < TC) else Int32(0)
                    )
                    bits = bits | (kab << (2 * jp))
            other = cute.arch.shuffle_sync_bfly(bits, offset=16)
            bits = (bits | (other << (CSW // 2))) if lane < 16 else Int32(0)
            if vrow & (bits != Int32(0)):
                if cutlass.const_expr(CSW >= 32):
                    gBits[a, (c0 >> 5) + sub] = bits
                elif cutlass.const_expr(CSW == 16):
                    gBits16 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=cutlass.Uint16),
                        cute.make_layout(TR * WC * 2),
                    )
                    gBits16[a * WC * 2 + (c0 >> 4)] = cutlass.Uint16(bits)
                elif cutlass.const_expr(CSW == 8):
                    gBits8 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=Uint8), cute.make_layout(TR * WC * 4)
                    )
                    gBits8[a * WC * 4 + (c0 >> 3)] = Uint8(bits)
                else:
                    cute.arch.atomic_or(gBits.iterator + (a * WC + (c0 >> 5)), bits << (c0 & 31))
                cnt = cnt + cute.arch.popc(bits)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_launch_dependents()
    if vrow & (cnt != Int32(0)):
        cute.arch.atomic_add(gCnt.iterator + a, cnt)


@cute.jit
def _mode_p2b_octant(
    mCols: cute.Tensor,
    mFill4: cute.Tensor,
    gF: cute.Tensor,
    gI: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    gMF: cute.Tensor,
    gMI: cute.Tensor,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    NWR: cutlass.Constexpr[int],
    CSW: cutlass.Constexpr[int],
    MACRO: cutlass.Constexpr[bool],
    DTR: Int32 = 0,
    DTC: Int32 = 0,
    DWC: Int32 = 0,
    DFR: Int32 = 0,
):
    """CSW32: one warp owns four rows across eight four-lane groups."""
    NT = NWR * 32
    PAIR_UNROLL = 2
    cb, rb, _ = cute.arch.block_idx()
    ncb, nrb, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR, TC, WC, FR = DTR, DTC, DWC, DFR
    smem = cutlass.utils.SmemAllocator()
    sCF = smem.allocate_tensor(
        Float32, cute.make_layout((8, CSW), stride=(CSW, 1)), byte_alignment=16
    )
    sCI = smem.allocate_tensor(
        Int32, cute.make_layout((2, CSW), stride=(CSW, 1)), byte_alignment=16
    )
    sCF2 = cute.make_tensor(sCF.iterator, cute.make_layout((8, CSW // 2, 2), stride=(CSW, 2, 1)))
    sCI2 = cute.make_tensor(sCI.iterator, cute.make_layout((2, CSW // 2, 2), stride=(CSW, 2, 1)))
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    a = (rb * NWR + warp) * 4 + (lane & 3)
    vrow = a < TR
    ra = a
    if a >= FR:
        ra = TC
    if a >= TR:
        ra = 0
    rbg = ra >> 5
    rbl = ra & 31
    rlo0 = gF[rbg, 0, rbl]
    rlo1 = gF[rbg, 1, rbl]
    rlo2 = gF[rbg, 2, rbl]
    rhi0 = gF[rbg, 3, rbl]
    rhi1 = gF[rbg, 4, rbl]
    rhi2 = gF[rbg, 5, rbl]
    rsmin = gI[rbg, 0, rbl]
    rsmax = gI[rbg, 1, rbl]
    c0 = cb * CSW
    NSTAGE = (CSW * 8 + NT - 1) // NT
    staged = cute.make_rmem_tensor(cute.make_layout(NSTAGE), Int32)
    staged.fill(0)
    gFi = cute.recast_tensor(gF, Int32)
    sCFi = cute.recast_tensor(sCF, Int32)
    for k in cutlass.range_constexpr(NSTAGE):
        q = tid + k * NT
        f = q // CSW
        c = q % CSW
        cs = c0 + c
        cs = cs if cs < TC else TC - 1
        if q < CSW * 8:
            if f < 6:
                staged[k] = gFi[cs >> 5, f, cs & 31]
            else:
                staged[k] = gI[cs >> 5, f - 6, cs & 31]

    g = rb * ncb + cb
    fill_ctas = nrb * ncb
    n4 = (TR * TC) >> 2
    neg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    neg.fill(-1)
    for k in cutlass.range(g * NT + tid, n4, fill_ctas * NT):
        cute.autovec_copy(neg, mFill4[k, None])
    if (g == 0) & (tid < TR * TC - 4 * n4):
        mCols[4 * n4 + tid] = Int32(-1)
    for k in cutlass.range_constexpr(NSTAGE):
        q = tid + k * NT
        f = q // CSW
        c = q % CSW
        if q < CSW * 8:
            if f < 6:
                sCFi[f, c] = staged[k]
            else:
                sCI[f - 6, c] = staged[k]
    cute.arch.sync_threads()

    all_share = Boolean(False)
    if cutlass.const_expr((CSW == 16 or CSW == 32) and not MACRO):
        cj = lane if lane < CSW else CSW - 1
        cok = (lane < CSW) & (c0 + lane < TC)
        common_lo = sCI[0, cj] if cok else Int32(-2147483648)
        common_hi = sCI[1, cj] if cok else Int32(2147483647)
        common_lo = cute.arch.warp_redux_sync(common_lo, "max")
        common_hi = cute.arch.warp_redux_sync(common_hi, "min")
        all_share = cute.arch.vote_all_sync(
            (a >= TR) | ((rsmin <= common_hi) & (common_lo <= rsmax))
        )
    gate = Boolean(True)
    if not all_share:
        gmin = cute.arch.warp_redux_sync(rsmin if vrow else Int32(EMPTY_SMIN), "min")
        gmax = cute.arch.warp_redux_sync(rsmax if vrow else Int32(-1), "max")
        cmin = Int32(EMPTY_SMIN)
        cmax = Int32(-1)
        for k in cutlass.range_constexpr((CSW + 31) // 32):
            j = k * 32 + lane
            jc = j if j < CSW else CSW - 1
            ok = (j < CSW) & (c0 + j < TC)
            v0 = sCI[0, jc]
            v1 = sCI[1, jc]
            cmin = v0 if (ok & (v0 < cmin)) else cmin
            cmax = v1 if (ok & (v1 > cmax)) else cmax
        cmin = cute.arch.warp_redux_sync(cmin, "min")
        cmax = cute.arch.warp_redux_sync(cmax, "max")
        gate = (gmin <= cmax) & (cmin <= gmax)
        if cutlass.const_expr(MACRO):
            MC = (TC + 7) // 8
            rm = a >> 3
            coarse = Boolean(False)
            if rm < MC:
                coarse = _macro_keep(gMF, gMI, rm, c0 >> 3, cutoff)
            gate = gate & cute.arch.vote_any_sync(coarse & vrow)
    cnt = Int32(0)
    bits = Int32(0)
    if gate:
        for sub in cutlass.range_constexpr((CSW + 31) // 32):
            NB = CSW // 8
            bits = Int32(0)
            if all_share:
                for jp in cutlass.range_constexpr(NB // 2):
                    ca = (lane >> 2) * (CSW // 8) + 2 * jp
                    rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                    for f in cutlass.range_constexpr(6):
                        cute.autovec_copy(sCF2[f, ca >> 1, None], rv[f, None])
                    ka, kb = _keep2_noshare(
                        rlo0,
                        rlo1,
                        rlo2,
                        rhi0,
                        rhi1,
                        rhi2,
                        rv[0, 0],
                        rv[0, 1],
                        rv[1, 0],
                        rv[1, 1],
                        rv[2, 0],
                        rv[2, 1],
                        rv[3, 0],
                        rv[3, 1],
                        rv[4, 0],
                        rv[4, 1],
                        rv[5, 0],
                        rv[5, 1],
                        cutoff,
                    )
                    kab = (Int32(1) if ka & (c0 + ca < TC) else Int32(0)) | (
                        Int32(2) if kb & (c0 + ca + 1 < TC) else Int32(0)
                    )
                    bits = bits | (kab << (2 * jp))
            else:
                for jp in cutlass.range(0, NB // 2, unroll=PAIR_UNROLL):
                    ca = (lane >> 2) * (CSW // 8) + 2 * jp
                    rv = cute.make_rmem_tensor(cute.make_layout((6, 2), stride=(2, 1)), Float32)
                    ri = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(2, 1)), Int32)
                    for f in cutlass.range_constexpr(6):
                        cute.autovec_copy(sCF2[f, ca >> 1, None], rv[f, None])
                    for f in cutlass.range_constexpr(2):
                        cute.autovec_copy(sCI2[f, ca >> 1, None], ri[f, None])
                    ka, kb = _keep2(
                        rlo0,
                        rlo1,
                        rlo2,
                        rhi0,
                        rhi1,
                        rhi2,
                        rsmin,
                        rsmax,
                        rv[0, 0],
                        rv[0, 1],
                        rv[1, 0],
                        rv[1, 1],
                        rv[2, 0],
                        rv[2, 1],
                        rv[3, 0],
                        rv[3, 1],
                        rv[4, 0],
                        rv[4, 1],
                        rv[5, 0],
                        rv[5, 1],
                        ri[0, 0],
                        ri[0, 1],
                        ri[1, 0],
                        ri[1, 1],
                        cutoff,
                    )
                    kab = (Int32(1) if ka & (c0 + ca < TC) else Int32(0)) | (
                        Int32(2) if kb & (c0 + ca + 1 < TC) else Int32(0)
                    )
                    bits = bits | (kab << (2 * jp))
            other4 = cute.arch.shuffle_sync_bfly(bits, offset=4)
            bits8 = (bits | (other4 << 4)) if (lane & 4) == 0 else Int32(0)
            other8 = cute.arch.shuffle_sync_bfly(bits8, offset=8)
            bits16 = (bits8 | (other8 << 8)) if (lane & 12) == 0 else Int32(0)
            other16 = cute.arch.shuffle_sync_bfly(bits16, offset=16)
            bits = (bits16 | (other16 << 16)) if lane < 4 else Int32(0)
            if vrow & (bits != Int32(0)):
                if cutlass.const_expr(CSW >= 32):
                    gBits[a, (c0 >> 5) + sub] = bits
                elif cutlass.const_expr(CSW == 16):
                    gBits16 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=cutlass.Uint16),
                        cute.make_layout(TR * WC * 2),
                    )
                    gBits16[a * WC * 2 + (c0 >> 4)] = cutlass.Uint16(bits)
                elif cutlass.const_expr(CSW == 8):
                    gBits8 = cute.make_tensor(
                        cute.recast_ptr(gBits.iterator, dtype=Uint8), cute.make_layout(TR * WC * 4)
                    )
                    gBits8[a * WC * 4 + (c0 >> 3)] = Uint8(bits)
                else:
                    cute.arch.atomic_or(gBits.iterator + (a * WC + (c0 >> 5)), bits << (c0 & 31))
                cnt = cnt + cute.arch.popc(bits)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_launch_dependents()
    if vrow & (cnt != Int32(0)):
        cute.arch.atomic_add(gCnt.iterator + a, cnt)


@cute.jit
def _mode_p2b(
    mCols,
    mFill4,
    gF,
    gI,
    gBits,
    gCnt,
    gMF,
    gMI,
    NR: Int32,
    NC: Int32,
    cutoff: Float32,
    NWR: cutlass.Constexpr[int],
    CSW: cutlass.Constexpr[int],
    MACRO: cutlass.Constexpr[bool],
    BGROUP: cutlass.Constexpr[int] = 1,
    DTR: Int32 = 0,
    DTC: Int32 = 0,
    DWC: Int32 = 0,
    DMC: Int32 = 0,
    DBG: Int32 = 0,
    DFR: Int32 = 0,
    DFULL: Int32 = 0,
):
    if cutlass.const_expr(MACRO):
        _mode_p2b_macro_groups(
            mCols,
            mFill4,
            gF,
            gI,
            gBits,
            gCnt,
            gMF,
            gMI,
            NR,
            NC,
            cutoff,
            NWR,
            CSW,
            BGROUP,
            DTR,
            DTC,
            DWC,
            DMC,
            DBG,
            DFR,
            DFULL,
        )
    elif cutlass.const_expr(CSW == 32):
        _mode_p2b_octant(
            mCols,
            mFill4,
            gF,
            gI,
            gBits,
            gCnt,
            gMF,
            gMI,
            NR,
            NC,
            cutoff,
            NWR,
            CSW,
            MACRO,
            DTR,
            DTC,
            DWC,
            DFR,
        )
    elif cutlass.const_expr(CSW == 16 or (CSW == 8 and NWR == 3)):
        _mode_p2b_half(
            mCols, mFill4, gF, gI, gBits, gCnt, gMF, gMI, NR, NC, cutoff, NWR, CSW, MACRO
        )
    else:
        _mode_p2b_old(mCols, mFill4, gF, gI, gBits, gCnt, gMF, gMI, NR, NC, cutoff, NWR, CSW, MACRO)


@cute.jit
def _mode_p3_split_words(
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    gScratch: cute.Tensor,
    NR: Int32,
    NC: Int32,
    NT: cutlass.Constexpr[int],
    PACK: cutlass.Constexpr[int],
    CPR: cutlass.Constexpr[int],
):
    """Four-warp packing with paired16-bit chunk-count scans and compact64-bit shared records."""
    NW = NT // 32
    CP = CPR & 255
    R3 = CPR >> 8
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + 127) // 128
    TC = (NC + 127) // 128
    WC = (TC + 31) // 32
    PRE = (PACK - 1) % 4 + 1
    lt = cute.arch.lanemask_lt()
    a0 = bid * R3
    row = warp & 1
    seg = warp >> 1
    aw = a0 + row
    al = a0 + lane
    CHSEG = (WC + 63) // 64
    wstart = seg * CHSEG * 32
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    sPack = smem.allocate_tensor(
        Int32, cute.make_layout((4, P3_WMAX // 2, 2), stride=(P3_WMAX, 2, 1)), byte_alignment=16
    )
    sNz = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    sTotal = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    wpre = []
    for k in cutlass.range_constexpr(2):
        wi = wstart + k * 32 + lane
        wd = Int32(0)
        if (k < CHSEG) & (aw < TR) & (wi < WC):
            wd = gBits[aw, wi]
        wpre.append(wd)
    if cutlass.const_expr(CP == 0):
        cv = Int32(0)
        if (lane < R3) & (al < TR):
            cv = gCnt[al]
        part = Int32(0)
        if (TR * WC) % 4 == 0:
            co = 8 * (((TC + 32) // 32) * 32) + TR * WC
            cq = cute.make_tensor(
                gScratch.iterator + cute.assume(co, divby=4),
                cute.make_layout((TR // 4, 4), stride=(4, 1)),
            )
            rQ = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            for qi in cutlass.range(tid, a0 // 4, NT, unroll=1):
                cute.autovec_copy(cq[qi, None], rQ)
                part = part + (rQ[0] + rQ[1]) + (rQ[2] + rQ[3])
            if tid < a0 % 4:
                part = part + gCnt[(a0 & -4) + tid]
        else:
            for k in cutlass.range_constexpr(PRE):
                i = tid + k * NT
                v = gCnt[i if i < TR else TR - 1]
                part = part + (v if i < a0 else Int32(0))
            part = part + _sum_tail(gCnt, tid + PRE * NT, a0, NT)
        part = cute.arch.warp_redux_sync(part, "add")
    else:
        NCB = (TC + CP - 1) // CP
        TOT = TR * NCB
        LIM = a0 * NCB
        j = LIM + lane
        cpart = gCnt[j if j < TOT else TOT - 1]
        part = Int32(0)
        for k in cutlass.range_constexpr(PRE):
            i = tid + k * NT
            v = gCnt[i if i < TOT else TOT - 1]
            part = part + (v if i < LIM else Int32(0))
        part = part + _sum_tail(gCnt, tid + PRE * NT, LIM, NT)
        part = cute.arch.warp_redux_sync(part, "add")
        cv = Int32(0)
        for r in cutlass.range_constexpr(R3):
            cr = cute.arch.warp_redux_sync(
                cpart if (lane >= r * NCB) & (lane < (r + 1) * NCB) & (j < TOT) else Int32(0), "add"
            )
            cv = cr if lane == r else cv
    if lane == 0:
        sRed[warp] = part
    cvm = cv if (lane < R3) & (al < TR) else Int32(0)
    if cutlass.const_expr(R3 == 1):
        inc = cute.arch.shuffle_sync(cvm, 0)
    elif cutlass.const_expr(R3 == 2):
        prev_row_count = cute.arch.shuffle_sync_up(cvm, offset=1)
        inc = cvm + (prev_row_count if lane > 0 else Int32(0))
    else:
        inc = _warp_incl_scan(cvm, lane)
    off = Int32(0)
    nzc = Int32(0)
    scan_inc0 = Int32(0)
    scan_inc1 = Int32(0)
    if aw < TR:
        if CHSEG == 2:
            scan_pc0 = Int32(cute.arch.popc(wpre[0]))
            scan_pc1 = Int32(cute.arch.popc(wpre[1]))
            scan_packed_pc = scan_pc0 | (scan_pc1 << 16)
            scan_packed_inc = _warp_incl_scan(scan_packed_pc, lane)
            scan_inc0 = scan_packed_inc & Int32(65535)
            scan_inc1 = scan_packed_inc >> 16
        else:
            scan_inc0 = _warp_incl_scan(Int32(cute.arch.popc(wpre[0])), lane)
            scan_inc1 = Int32(0)
        for k in cutlass.range_constexpr(2):
            if k < CHSEG:
                wi = wstart + k * 32 + lane
                wd = wpre[k]
                pc = cute.arch.popc(wd)
                inc2 = scan_inc0 if k == 0 else scan_inc1
                nzm = cute.arch.vote_ballot_sync(wd != Int32(0))
                slot = nzc + cute.arch.popc(nzm & lt)
                wordbase = off + inc2 - pc
                if wd != Int32(0):
                    pair = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                    pair[0] = wd
                    pair[1] = wordbase | (wi << 18)
                    cute.autovec_copy(pair, sPack[warp, slot, None])
                nzc = nzc + cute.arch.popc(nzm)
                off = off + cute.arch.shuffle_sync(inc2, 31)
    if lane == 0:
        sNz[warp] = nzc
        sTotal[warp] = off
    cute.arch.sync_threads()
    sv = sRed[lane if lane < NW else 0]
    S = cute.arch.warp_redux_sync(sv if lane < NW else Int32(0), "add")
    if (warp == 0) & (lane < R3) & (al < TR):
        mRp[al + 1] = S + inc
    if (bid == 0) & (tid == 0):
        mRp[0] = Int32(0)
    for si in cutlass.range_constexpr(4):
        rowbase = S + cute.arch.shuffle_sync(inc - cvm, si & 1)
        if cutlass.const_expr(si >= 2):
            rowbase = rowbase + sTotal[si & 1]
        for k in cutlass.range(warp, sNz[si], NW):
            pair = cute.make_rmem_tensor(cute.make_layout(2), Int32)
            cute.autovec_copy(sPack[si, k, None], pair)
            wd = pair[0]
            meta = pair[1]
            dst = rowbase + (meta & Int32(8191)) + cute.arch.popc(wd & lt)
            col = (meta >> 13) + lane
            if ((wd >> lane) & Int32(1)) != Int32(0):
                mCols[dst] = col


@cute.jit
def _mode_p3(
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    NR: Int32,
    NC: Int32,
    NT: cutlass.Constexpr[int],
    PACK: cutlass.Constexpr[int],
    CPR: cutlass.Constexpr[int],
):
    """CTA = ``R3`` rows."""
    NW = NT // 32
    CP = CPR & 255
    R3 = CPR >> 8
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    WC = (TC + 31) // 32
    PRE = (PACK - 1) % 4 + 1
    WPRE = (PACK - 1) // 4 + 1
    lt = cute.arch.lanemask_lt()

    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    sLW = smem.allocate_tensor(
        Int32, cute.make_layout((R3, P3_WMAX), stride=(P3_WMAX, 1)), byte_alignment=16
    )
    sLB = smem.allocate_tensor(
        Int32, cute.make_layout((R3, P3_WMAX), stride=(P3_WMAX, 1)), byte_alignment=16
    )
    sLI = smem.allocate_tensor(
        Int32, cute.make_layout((R3, P3_WMAX), stride=(P3_WMAX, 1)), byte_alignment=16
    )
    sNz = smem.allocate_tensor(Int32, cute.make_layout(R3), byte_alignment=16)
    a0 = bid * R3
    aw = a0 + warp
    _awc = aw if aw < TR else TR - 1
    al = a0 + lane
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    wpre = []
    for k in cutlass.range_constexpr(WPRE):
        wi = k * 32 + lane
        wd = Int32(0)
        if (warp < R3) & (aw < TR) & (wi < WC):
            wd = gBits[aw, wi]
        wpre.append(wd)
    if cutlass.const_expr(CP == 0):
        cv = gCnt[al if al < TR else TR - 1]
        part = Int32(0)
        for k in cutlass.range_constexpr(PRE):
            i = tid + k * NT
            v = gCnt[i if i < TR else TR - 1]
            part = part + (v if i < a0 else Int32(0))
        part = part + _sum_tail(gCnt, tid + PRE * NT, a0, NT)
        part = cute.arch.warp_redux_sync(part, "add")
    else:
        NCB = (TC + CP - 1) // CP
        TOT = TR * NCB
        LIM = a0 * NCB
        j = LIM + lane
        cpart = gCnt[j if j < TOT else TOT - 1]
        part = Int32(0)
        for k in cutlass.range_constexpr(PRE):
            i = tid + k * NT
            v = gCnt[i if i < TOT else TOT - 1]
            part = part + (v if i < LIM else Int32(0))
        part = part + _sum_tail(gCnt, tid + PRE * NT, LIM, NT)
        part = cute.arch.warp_redux_sync(part, "add")
        cv = Int32(0)
        for r in cutlass.range_constexpr(R3):
            cr = cute.arch.warp_redux_sync(
                cpart if (lane >= r * NCB) & (lane < (r + 1) * NCB) & (j < TOT) else Int32(0), "add"
            )
            cv = cr if lane == r else cv
    if lane == 0:
        sRed[warp] = part
    cvm = cv if (lane < R3) & (al < TR) else Int32(0)
    if cutlass.const_expr(R3 == 1):
        inc = cute.arch.shuffle_sync(cvm, 0)
    else:
        inc = _warp_incl_scan(cvm, lane)
    if warp < R3:
        if aw < TR:
            off = Int32(0)
            if cutlass.const_expr(R3 > 1):
                off = cute.arch.shuffle_sync(inc - cvm, warp)
            nzc = Int32(0)
            for k in cutlass.range_constexpr(WPRE):
                wi = k * 32 + lane
                wd = wpre[k] if wi < WC else Int32(0)
                pc = cute.arch.popc(wd)
                inc2 = _warp_incl_scan(pc, lane)
                nzm = cute.arch.vote_ballot_sync(wd != Int32(0))
                if wd != Int32(0):
                    slot = nzc + cute.arch.popc(nzm & lt)
                    sLW[warp, slot] = wd
                    sLB[warp, slot] = off + inc2 - pc
                    sLI[warp, slot] = wi
                nzc = nzc + cute.arch.popc(nzm)
                off = off + cute.arch.shuffle_sync(inc2, 31)
            for ch in cutlass.range(WPRE * 32, WC, 32):
                wi = ch + lane
                wd = Int32(0)
                if wi < WC:
                    wd = gBits[aw, wi]
                pc = cute.arch.popc(wd)
                inc2 = _warp_incl_scan(pc, lane)
                nzm = cute.arch.vote_ballot_sync(wd != Int32(0))
                if wd != Int32(0):
                    slot = nzc + cute.arch.popc(nzm & lt)
                    sLW[warp, slot] = wd
                    sLB[warp, slot] = off + inc2 - pc
                    sLI[warp, slot] = wi
                nzc = nzc + cute.arch.popc(nzm)
                off = off + cute.arch.shuffle_sync(inc2, 31)
            if lane == 0:
                sNz[warp] = nzc
        else:
            if lane == 0:
                sNz[warp] = Int32(0)
    cute.arch.sync_threads()
    sv = sRed[lane if lane < NW else 0]
    S = cute.arch.warp_redux_sync(sv if lane < NW else Int32(0), "add")
    if (warp == 0) & (lane < R3) & (al < TR):
        mRp[al + 1] = S + inc
    if (bid == 0) & (tid == 0):
        mRp[0] = Int32(0)
    for r in cutlass.range_constexpr(R3):
        for k in cutlass.range(warp, sNz[r], NW):
            wd = sLW[r, k]
            dst = S + sLB[r, k] + cute.arch.popc(wd & lt)
            col = sLI[r, k] * 32 + lane
            if ((wd >> lane) & Int32(1)) != Int32(0):
                mCols[dst] = col


@cute.jit
def _mode_p3_one(
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    NR: Int32,
    NC: Int32,
    NT: cutlass.Constexpr[int],
    PACK: cutlass.Constexpr[int],
    CPX: cutlass.Constexpr[int],
):
    """P3 for one row per CTA and ``WC <= 32`` ballot words (TC <= 1024): lane = word."""
    NW = NT // 32
    TPW = PACK // 1000
    PACK = PACK % 1000
    RONE = (CPX >> 8) + 1
    CP = CPX & 255
    bid, _, _ = cute.arch.block_idx()
    a = bid * RONE
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    WC = (TC + 31) // 32
    PRE = (PACK - 1) % 4 + 1
    lt = cute.arch.lanemask_lt()
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    NCB = 1
    if cutlass.const_expr(CP > 0):
        NCB = (TC + CP - 1) // CP
    TOT = TR * NCB
    LIM = a * NCB
    jc = LIM + lane
    cpart = gCnt[jc if jc < TOT else TOT - 1]
    wd = gBits[a, lane if lane < WC else WC - 1]
    a1 = a + 1
    a1c = a1 if a1 < TR else TR - 1
    jc1 = LIM + NCB + lane
    cpart1 = gCnt[jc1 if jc1 < TOT else TOT - 1]
    wd1 = gBits[a1c, lane if lane < WC else WC - 1]
    part = Int32(0)
    for k in cutlass.range_constexpr(PRE):
        i = tid + k * NT
        v = gCnt[i if i < TOT else TOT - 1]
        part = part + (v if i < LIM else Int32(0))
    part = part + _sum_tail(gCnt, tid + PRE * NT, LIM, NT)
    part = cute.arch.warp_redux_sync(part, "add")
    if lane == 0:
        sRed[warp] = part
    wd = wd if lane < WC else Int32(0)
    wd1 = wd1 if (lane < WC) & (a1 < TR) else Int32(0)
    pc = cute.arch.popc(wd)
    pc1 = cute.arch.popc(wd1)
    cnt = cute.arch.warp_redux_sync(cpart if (lane < NCB) & (jc < TOT) else Int32(0), "add")
    cnt1 = Int32(0)
    if cutlass.const_expr(RONE == 2):
        cnt1 = cute.arch.warp_redux_sync(
            cpart1 if (lane < NCB) & (jc1 < TOT) & (a1 < TR) else Int32(0), "add"
        )
    wts = []
    offs = []
    wts1 = []
    offs1 = []
    for i in cutlass.range_constexpr(TPW):
        t = warp + NW * i
        wts.append(cute.arch.shuffle_sync(wd, t))
        offs.append(cute.arch.warp_redux_sync(pc if lane < t else Int32(0), "add"))
        if cutlass.const_expr(RONE == 2):
            wts1.append(cute.arch.shuffle_sync(wd1, t))
            offs1.append(cute.arch.warp_redux_sync(pc1 if lane < t else Int32(0), "add"))
    cute.arch.sync_threads()
    sv = sRed[lane if lane < NW else 0]
    S = cute.arch.warp_redux_sync(sv if lane < NW else Int32(0), "add")
    if tid == 0:
        mRp[a + 1] = S + cnt
        if cutlass.const_expr(RONE == 2):
            if a1 < TR:
                mRp[a1 + 1] = S + cnt + cnt1
        if a == 0:
            mRp[0] = Int32(0)
    for i in cutlass.range_constexpr(TPW):
        wt = wts[i]
        if ((wt >> lane) & Int32(1)) != Int32(0):
            mCols[S + offs[i] + cute.arch.popc(wt & lt)] = (warp + NW * i) * 32 + lane
        if cutlass.const_expr(RONE == 2):
            wt1 = wts1[i]
            if ((wt1 >> lane) & Int32(1)) != Int32(0):
                mCols[S + cnt + offs1[i] + cute.arch.popc(wt1 & lt)] = (warp + NW * i) * 32 + lane


@cute.jit
def _mode_p3_bits(
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    gBits: cute.Tensor,
    NR: Int32,
    NC: Int32,
    NT: cutlass.Constexpr[int],
    PACK: cutlass.Constexpr[int],
):
    """Barrier-free P12 packer: every warp derives the row prefix directly from the compact ballot words."""
    NW = NT // 32
    TPW = PACK // 1000
    PRE = PACK % 1000
    a, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    WC = (TC + 31) // 32
    lt = cute.arch.lanemask_lt()
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    TOT = TR * WC
    LIM = a * WC
    gBitsFlat = cute.make_tensor(gBits.iterator, cute.make_layout(TOT))
    pv = []
    for k in cutlass.range_constexpr(PRE):
        i = lane + 32 * k
        pv.append(gBitsFlat[i if i < TOT else TOT - 1])
    wd = gBits[a, lane if lane < WC else WC - 1]
    for k in cutlass.range(tid, 1 if a == 0 else 0, NT):
        mRp[k] = Int32(0)
    part = Int32(0)
    for k in cutlass.range_constexpr(PRE):
        part = part + (cute.arch.popc(pv[k]) if lane + 32 * k < LIM else Int32(0))
    S = cute.arch.warp_redux_sync(part, "add")
    wd = wd if lane < WC else Int32(0)
    pc = cute.arch.popc(wd)
    cnt = cute.arch.warp_redux_sync(pc, "add")
    if tid == 0:
        mRp[a + 1] = S + cnt
    for i in cutlass.range_constexpr(TPW):
        t = warp + NW * i
        wt = cute.arch.shuffle_sync(wd, t)
        off = cute.arch.warp_redux_sync(pc if lane < t else Int32(0), "add")
        if ((wt >> lane) & Int32(1)) != Int32(0):
            mCols[S + off + cute.arch.popc(wt & lt)] = t * 32 + lane


@cute.jit
def _mode_p3_one_b(
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    gBits: cute.Tensor,
    gCnt: cute.Tensor,
    NR: Int32,
    NC: Int32,
    NT: cutlass.Constexpr[int],
    PACK: cutlass.Constexpr[int],
    CP: cutlass.Constexpr[int],
    DTR: Int32,
    DTC: Int32,
    DWC: Int32,
):
    """P3 for one row per CTA and ``WC <= 32`` ballot words (TC <= 1024): lane = word."""
    NW = NT // 32
    TPWX = (PACK >> 4) & 15
    TPW = TPWX + 1 if TPWX > 0 else 32 // NW
    a, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    TR, _TC, WC = DTR, DTC, DWC
    PRE = ((PACK & 15) - 1) % 4 + 1
    BIG = (PACK >> 8) & 1
    W2 = (PACK >> 9) & 1
    lt = cute.arch.lanemask_lt()
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()
    wd = gBits[a, lane if lane < WC else WC - 1]
    wd = wd if lane < WC else Int32(0)
    pc = cute.arch.popc(wd)
    wd1 = Int32(0)
    pc1 = Int32(0)
    if cutlass.const_expr(W2 == 1):
        w1 = 32 + lane
        wd1 = gBits[a, w1 if w1 < WC else WC - 1]
        wd1 = wd1 if w1 < WC else Int32(0)
        pc1 = cute.arch.popc(wd1)
    pct = pc + pc1
    first32_count = Int32(0)
    if cutlass.const_expr(W2 == 1 and 32 % NW == 0):
        first32_count = cute.arch.warp_redux_sync(pc, "add")
    S = Int32(0)
    cnt = Int32(0)
    if cutlass.const_expr(CP > 0 and BIG == 1):
        gBitsFlat = cute.make_tensor(gBits.iterator, cute.make_layout(TR * WC))
        LIMW = a * WC
        part = Int32(0)
        for k in cutlass.range_constexpr(PRE):
            i = tid + k * NT
            v = gBitsFlat[i if i < LIMW else 0]
            part = part + (cute.arch.popc(v) if i < LIMW else Int32(0))
        for i in cutlass.range(tid + PRE * NT, LIMW, NT):
            part = part + cute.arch.popc(gBitsFlat[i])
        part = cute.arch.warp_redux_sync(part, "add")
        if lane == 0:
            sRed[warp] = part
        cnt = cute.arch.warp_redux_sync(pct, "add")
    elif cutlass.const_expr(CP > 0):
        gBitsFlat = cute.make_tensor(gBits.iterator, cute.make_layout(TR * WC))
        LIMW = a * WC
        part = Int32(0)
        for k in cutlass.range_constexpr(PWMAX // 32):
            i = k * 32 + lane
            v = gBitsFlat[i if i < LIMW else 0]
            part = part + (cute.arch.popc(v) if i < LIMW else Int32(0))
        S = cute.arch.warp_redux_sync(part, "add")
        cnt = cute.arch.warp_redux_sync(pct, "add")
    else:
        TOT = TR
        LIM = a
        part = Int32(0)
        for k in cutlass.range_constexpr(PRE):
            i = tid + k * NT
            v = gCnt[i if i < TOT else TOT - 1]
            part = part + (v if i < LIM else Int32(0))
        part = part + _sum_tail(gCnt, tid + PRE * NT, LIM, NT)
        part = cute.arch.warp_redux_sync(part, "add")
        if lane == 0:
            sRed[warp] = part
        cnt = cute.arch.warp_redux_sync(pct, "add")
    wts = []
    offs = []
    for i in cutlass.range_constexpr(TPW):
        t = warp + NW * i
        if cutlass.const_expr(W2 == 1 and 32 % NW == 0):
            if cutlass.const_expr(i < 32 // NW):
                src_lane = warp + NW * i
                wts.append(cute.arch.shuffle_sync(wd, src_lane))
                offs.append(cute.arch.warp_redux_sync(pc if lane < src_lane else Int32(0), "add"))
            else:
                src_lane = warp + NW * (i - 32 // NW)
                wts.append(cute.arch.shuffle_sync(wd1, src_lane))
                offs.append(
                    first32_count
                    + cute.arch.warp_redux_sync(pc1 if lane < src_lane else Int32(0), "add")
                )
        elif cutlass.const_expr(W2 == 1):
            wt0 = cute.arch.shuffle_sync(wd, t & 31)
            wt1 = cute.arch.shuffle_sync(wd1, t & 31)
            wts.append(wt0 if t < 32 else wt1)
            offs.append(
                cute.arch.warp_redux_sync(
                    (pc if lane < t else Int32(0)) + (pc1 if lane + 32 < t else Int32(0)), "add"
                )
            )
        else:
            wt = cute.arch.shuffle_sync(wd, t & 31)
            wts.append(wt if t < WC else Int32(0))
            offs.append(cute.arch.warp_redux_sync(pc if lane < t else Int32(0), "add"))
    if cutlass.const_expr(CP == 0 or BIG == 1):
        cute.arch.sync_threads()
        sv = sRed[lane if lane < NW else 0]
        S = cute.arch.warp_redux_sync(sv if lane < NW else Int32(0), "add")
    if tid == 0:
        mRp[a + 1] = S + cnt
        if a == 0:
            mRp[0] = Int32(0)
    for i in cutlass.range_constexpr(TPW):
        wt = wts[i]
        if ((warp + NW * i) < WC) & (((wt >> lane) & Int32(1)) != Int32(0)):
            mCols[S + offs[i] + cute.arch.popc(wt & lt)] = (warp + NW * i) * 32 + lane


@cute.kernel
def _tile_csr_kernel(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mDl: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    gScratch: cute.Tensor,
    NR: Int32,
    cutoff: Float32,
    MODE: cutlass.Constexpr[int],
    NT: cutlass.Constexpr[int],
    CW: cutlass.Constexpr[int],
    CX: cutlass.Constexpr[int],
    MACRO: cutlass.Constexpr[bool],
    BGROUP: cutlass.Constexpr[int] = 1,
    DTR: Int32 = 0,
    DTC: Int32 = 0,
    DWC: Int32 = 0,
    DMC: Int32 = 0,
    DBG: Int32 = 0,
    DFR: Int32 = 0,
    DFULL: Int32 = 0,
):
    NC = cute.size(mAm, mode=[0])
    if cutlass.const_expr(
        (MODE == MODE_P2B and (MACRO or CW == 32)) or (MODE == MODE_P3ONEB and MACRO)
    ):
        TR, TC, WC, MC, BG = DTR, DTC, DWC, DMC, DBG
    else:
        TR = (NR + (TILE - 1)) // TILE
        TC = (NC + (TILE - 1)) // TILE
        WC = (TC + 31) // 32
        MC = (TC + 7) // 8
        BG = (TC + 32) // 32
    BC = BG * 32
    o = 6 * BC
    gF_layout = cute.make_layout((BG, 6, 32), stride=(192, 32, 1))
    gI_layout = cute.make_layout((BG, 2, 32), stride=(64, 32, 1))
    gF = cute.make_tensor(cute.recast_ptr(gScratch.iterator, dtype=Float32), gF_layout)
    gI = cute.make_tensor(gScratch.iterator + o, gI_layout)
    o = o + 2 * BC
    if cutlass.const_expr(BGROUP == 4):
        bits_layout = cute.make_layout(((4, TR // 4), WC), stride=((1, 4 * WC), 4))
    else:
        bits_layout = cute.make_layout((TR, WC), stride=(WC, 1))
    gBits = cute.make_tensor(gScratch.iterator + o, bits_layout)
    NCBX = 1
    if cutlass.const_expr((CX & 255) > 0):
        NCBX = (TC + (CX & 255) - 1) // (CX & 255)
    gCnt = cute.make_tensor(gScratch.iterator + o + TR * WC, cute.make_layout(TR * NCBX))
    macro_off = o + TR * WC + TR
    gMF = cute.make_tensor(
        cute.recast_ptr(gScratch.iterator + macro_off, dtype=Float32),
        cute.make_layout((MC, 6), stride=(6, 1)),
    )
    gMI = cute.make_tensor(
        gScratch.iterator + macro_off + 6 * MC, cute.make_layout((MC, 2), stride=(2, 1))
    )
    if cutlass.const_expr(MODE == MODE_P1_MACRO):
        _mode_p1_macro(mPos, mAm, mSid, mDl, gF, gI, gBits, gCnt, gMF, gMI, NR, NC, cutoff, NT, CW)
    if cutlass.const_expr(MODE == MODE_P3ONEB):
        _mode_p3_one_b(mRp, mCols, gBits, gCnt, NR, NC, NT, CW, CX & 255, TR, TC, WC)
    if cutlass.const_expr(MODE == MODE_P1):
        _mode_p1(mPos, mAm, mSid, mDl, gF, gI, gBits, gCnt, NR, NC, NT, CW)
    if cutlass.const_expr(MODE == MODE_P2):
        mFill4 = cute.make_tensor(
            mCols.iterator, cute.make_layout(((TR * TC) // 4, 4), stride=(4, 1))
        )
        _mode_p2(mCols, mFill4, gF, gI, gBits, gCnt, gMF, gMI, NR, NC, cutoff, CW, CX, MACRO)
    if cutlass.const_expr(MODE == MODE_P2B):
        mFill4 = cute.make_tensor(
            mCols.iterator, cute.make_layout(((TR * TC) // 4, 4), stride=(4, 1))
        )
        _mode_p2b(
            mCols,
            mFill4,
            gF,
            gI,
            gBits,
            gCnt,
            gMF,
            gMI,
            NR,
            NC,
            cutoff,
            NT,
            CW,
            MACRO,
            BGROUP,
            DTR,
            DTC,
            DWC,
            DMC,
            DBG,
            DFR,
            DFULL,
        )
    if cutlass.const_expr(MODE == MODE_P3ONE):
        _mode_p3_one(mRp, mCols, gBits, gCnt, NR, NC, NT, CW, CX)
    if cutlass.const_expr(MODE == MODE_P3BITS):
        _mode_p3_bits(mRp, mCols, gBits, NR, NC, NT, CW)
    if cutlass.const_expr(MODE == MODE_P3):
        if cutlass.const_expr((CX >> 8) == 2 and NT == 128 and ((CW - 1) // 4 + 1) == 2):
            _mode_p3_split_words(mRp, mCols, gBits, gCnt, gScratch, NR, NC, NT, CW, CX)
        else:
            _mode_p3(mRp, mCols, gBits, gCnt, NR, NC, NT, CW, CX)
    if cutlass.const_expr(MODE == MODE_P12):
        mFill4 = cute.make_tensor(
            mCols.iterator, cute.make_layout(((TR * TC) // 4, 4), stride=(4, 1))
        )
        _mode_p12(mPos, mAm, mSid, mDl, mCols, mFill4, gBits, gCnt, NR, NC, cutoff, NT, CX & 255)


@cute.jit
def _host_multi(
    mPos,
    mAm,
    mSid,
    mDl,
    mRp,
    mCols,
    gScratch,
    NR: Int32,
    cutoff: Float32,
    stream,
    P1X: cutlass.Constexpr[int],
    CCX: cutlass.Constexpr[int],
    P3TX: cutlass.Constexpr[int],
    P3X: cutlass.Constexpr[int],
    R3X: cutlass.Constexpr[int],
    P3ONEX: cutlass.Constexpr[int],
):
    NC = cute.size(mAm, mode=[0])
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    nslot = TC + 1
    nrw = (TR + 31) // 32
    nrb = (nrw + 15) // 16
    if nrw > 16:
        nrb = (nrw + 11) // 12
    if (TC >= 1024) & (TC < 2048):
        nrb = (nrw + 1) // 2
    NWR = (nrw + nrb - 1) // nrb
    CC = Int32(CCX)
    NCB = (TC + CC - 1) // CC
    if cutlass.const_expr(P1X == 256):
        g1 = (nslot + 7) // 8
        _tile_csr_kernel(
            mPos, mAm, mSid, mDl, mRp, mCols, gScratch, NR, cutoff, MODE_P1_MACRO, 256, 1, 0, False
        ).launch(grid=[g1, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        g1 = (nslot + (P1X // 32) - 1) // (P1X // 32)
        _tile_csr_kernel(
            mPos, mAm, mSid, mDl, mRp, mCols, gScratch, NR, cutoff, MODE_P1, P1X, 1, 0, False
        ).launch(grid=[g1, 1, 1], block=[P1X, 1, 1], stream=stream)
    _tile_csr_kernel(
        mPos,
        mAm,
        mSid,
        mDl,
        mRp,
        mCols,
        gScratch,
        NR,
        cutoff,
        MODE_P2,
        32,
        CCX,
        P3ONEX >> 2,
        P1X == 256,
    ).launch(grid=[nrb, NCB, 1], block=[NWR * 32, 1, 1], stream=stream, use_pdl=USE_PDL)
    g3 = (TR + R3X - 1) // R3X
    P3K = P3ONEX & 3
    if cutlass.const_expr(P3K == 2):
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P3ONE,
            P3TX,
            P3X,
            1 << 8,
            False,
        ).launch(grid=[(TR + 1) // 2, 1, 1], block=[P3TX, 1, 1], stream=stream, use_pdl=USE_PDL)
    elif cutlass.const_expr(R3X == 1 and P3K == 1):
        _tile_csr_kernel(
            mPos, mAm, mSid, mDl, mRp, mCols, gScratch, NR, cutoff, MODE_P3ONE, P3TX, P3X, 0, False
        ).launch(grid=[TR, 1, 1], block=[P3TX, 1, 1], stream=stream, use_pdl=USE_PDL)
    else:
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P3,
            P3TX,
            P3X,
            R3X << 8,
            False,
        ).launch(grid=[g3, 1, 1], block=[P3TX, 1, 1], stream=stream, use_pdl=USE_PDL)


@cute.jit
def _host_multib(
    mPos,
    mAm,
    mSid,
    mDl,
    mRp,
    mCols,
    gScratch,
    NR: Int32,
    cutoff: Float32,
    stream,
    P1X: cutlass.Constexpr[int],
    NWRX: cutlass.Constexpr[int],
    CSWX: cutlass.Constexpr[int],
    P3X: cutlass.Constexpr[int],
    R3X: cutlass.Constexpr[int],
    P3ONEX: cutlass.Constexpr[int],
    BGROUPX: cutlass.Constexpr[int] = 1,
    P3NTX: cutlass.Constexpr[int] = NT_P3,
):
    NC = cute.size(mAm, mode=[0])
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    nslot = TC + 1
    if cutlass.const_expr(P1X == 256):
        g1 = (nslot + 7) // 8
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P1_MACRO,
            256,
            1,
            0,
            False,
            BGROUPX,
        ).launch(grid=[g1, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        g1 = (nslot + (P1X // 32) - 1) // (P1X // 32)
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P1,
            P1X,
            1,
            0,
            False,
            BGROUPX,
        ).launch(grid=[g1, 1, 1], block=[P1X, 1, 1], stream=stream)
    if cutlass.const_expr(P1X != 256 and CSWX == 32):
        nrb = (TR + 4 * NWRX - 1) // (4 * NWRX)
    elif cutlass.const_expr(P1X != 256 and (CSWX == 16 or (CSWX == 8 and NWRX == 3))):
        nrb = (TR + 16 * NWRX - 1) // (16 * NWRX)
    else:
        nrb = (TR + 32 * NWRX - 1) // (32 * NWRX)
    if cutlass.const_expr(P1X == 256):
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P2B,
            NWRX,
            CSWX,
            0,
            True,
            BGROUPX,
            Int32(TR),
            Int32(TC),
            Int32((TC + 31) // 32),
            Int32((TC + 7) // 8),
            Int32((TC + 32) // 32),
            Int32(NR // 128),
            Int32(NR // 4096),
        ).launch(
            grid=[(TC + CSWX - 1) // CSWX, nrb, 1],
            block=[NWRX * 32, 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )
    elif cutlass.const_expr(CSWX == 32):
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P2B,
            NWRX,
            CSWX,
            0,
            False,
            BGROUPX,
            Int32(TR),
            Int32(TC),
            Int32((TC + 31) // 32),
            Int32((TC + 7) // 8),
            Int32((TC + 32) // 32),
            Int32(NR // 128),
            Int32(NR // 4096),
        ).launch(
            grid=[(TC + CSWX - 1) // CSWX, nrb, 1],
            block=[NWRX * 32, 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )
    else:
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P2B,
            NWRX,
            CSWX,
            0,
            False,
            BGROUPX,
        ).launch(
            grid=[(TC + CSWX - 1) // CSWX, nrb, 1],
            block=[NWRX * 32, 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )
    g3 = (TR + R3X - 1) // R3X
    if cutlass.const_expr(R3X == 1 and P3ONEX == 2):
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P3ONEB,
            P3NTX,
            P3X,
            0,
            True,
            BGROUPX,
            Int32(TR),
            Int32(TC),
            Int32((TC + 31) // 32),
            Int32((TC + 7) // 8),
            Int32((TC + 32) // 32),
            Int32(NR // 128),
            Int32(NR // 4096),
        ).launch(grid=[TR, 1, 1], block=[P3NTX, 1, 1], stream=stream, use_pdl=USE_PDL)
    elif cutlass.const_expr(R3X == 1 and P3ONEX == 1):
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P3ONE,
            NT_P3,
            P3X,
            0,
            False,
            BGROUPX,
        ).launch(grid=[TR, 1, 1], block=[NT_P3, 1, 1], stream=stream, use_pdl=USE_PDL)
    else:
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P3,
            NT_P3,
            P3X,
            R3X << 8,
            False,
            BGROUPX,
        ).launch(grid=[g3, 1, 1], block=[NT_P3, 1, 1], stream=stream, use_pdl=USE_PDL)


@cute.jit
def _host_p12(
    mPos,
    mAm,
    mSid,
    mDl,
    mRp,
    mCols,
    gScratch,
    NR: Int32,
    cutoff: Float32,
    stream,
    RX: cutlass.Constexpr[int],
    CX: cutlass.Constexpr[int],
    P3X: cutlass.Constexpr[int],
    R3X: cutlass.Constexpr[int],
    P3TX: cutlass.Constexpr[int] = NT_P3,
):
    NC = cute.size(mAm, mode=[0])
    TR = (NR + (TILE - 1)) // TILE
    TC = (NC + (TILE - 1)) // TILE
    _tile_csr_kernel(
        mPos, mAm, mSid, mDl, mRp, mCols, gScratch, NR, cutoff, MODE_P12, RX, CX, CX, False
    ).launch(
        grid=[(TC + CX - 1) // CX, (TR + RX - 1) // RX, 1],
        block=[(RX + CX) * 32, 1, 1],
        stream=stream,
    )
    g3 = (TR + R3X - 1) // R3X
    if cutlass.const_expr(R3X == 1):
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P3BITS,
            P3TX,
            P3X,
            CX,
            False,
        ).launch(grid=[TR, 1, 1], block=[P3TX, 1, 1], stream=stream, use_pdl=USE_PDL)
    else:
        _tile_csr_kernel(
            mPos,
            mAm,
            mSid,
            mDl,
            mRp,
            mCols,
            gScratch,
            NR,
            cutoff,
            MODE_P3,
            NT_P3,
            P3X,
            CX | (R3X << 8),
            False,
        ).launch(grid=[g3, 1, 1], block=[NT_P3, 1, 1], stream=stream, use_pdl=USE_PDL)


_CACHE: dict = {}


def _compiled(cfg):
    """cfg: ("q", R, C, P3 pack, P3 rows) P12 + P3; ("m", P1 threads, CC, P3 threads, P3 pack, P3 rows) P1 + P2 + P3; ("b", P1 threads, row-warps, columns per warp, P3 pack, P3 rows) P1 + P2B + P3."""
    fn = _CACHE.get(cfg)
    if fn is None:
        n, r1, rc, ss = (cute.sym_int() for _ in range(4))
        fpos = make_fake_tensor(Float32, (n, 3), stride=(3, 1), assumed_align=16)
        fam = make_fake_tensor(Int32, (n,), stride=(1,), assumed_align=16)
        fsid = make_fake_tensor(Int32, (n,), stride=(1,), assumed_align=16)
        fdl = make_fake_tensor(Int32, (n,), stride=(1,), assumed_align=16)
        frp = make_fake_tensor(Int32, (r1,), stride=(1,), assumed_align=16)
        fcols = make_fake_tensor(Int32, (rc,), stride=(1,), assumed_align=16)
        fscratch = make_fake_tensor(Int32, (ss,), stride=(1,), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        args = (fpos, fam, fsid, fdl, frp, fcols, fscratch, Int32(1), Float32(1.0), stream)
        kind = cfg[0]
        if kind == "b":
            fn = cute.compile(
                _host_multib,
                *args,
                cfg[1],
                cfg[2],
                cfg[3],
                cfg[4],
                cfg[5],
                cfg[6],
                cfg[7] if len(cfg) > 7 else 1,
                cfg[8] if len(cfg) > 8 else NT_P3,
                options="--enable-tvm-ffi",
            )
        elif kind == "q":
            fn = cute.compile(
                _host_p12, *args, cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], options="--enable-tvm-ffi"
            )
        elif kind == "m":
            fn = cute.compile(
                _host_multi,
                *args,
                cfg[1],
                cfg[2],
                cfg[3],
                cfg[4],
                cfg[5],
                cfg[6],
                options="--enable-tvm-ffi",
            )
        else:
            raise ValueError(f"tile_csr_rect: unknown launch configuration kind {kind!r}")
        _CACHE[cfg] = fn
    return fn


def _p12_shape(tr: int, tc: int):
    """(R, C, P3 rows per CTA) of the two-launch P12 + P3 configuration, or None: each P12 CTA re-reads the atoms of its R + C tiles, so it pays off only while that redundancy stays small."""
    if tr * tc <= 8192 and tc <= 128:
        return (8 if tr >= 64 else 4, 8, 1)
    return None


def _p3_pack(tr: int, wc: int, ncb: int, one: bool, nt: int = NT_P3) -> int:
    p3pre = min(4, (tr * ncb + nt - 1) // nt)
    p3wpre = min(2, (wc + 31) // 32)
    pack = p3pre + 4 * (p3wpre - 1)
    if one:
        pack += 1000 * ((wc + nt // 32 - 1) // (nt // 32))
    return pack


def _p3_pack_bits(tr: int, wc: int, nt: int = NT_P3) -> int:
    tpw = (wc + nt // 32 - 1) // (nt // 32)
    return 1000 * tpw + (tr * wc + 31) // 32


def _p3_pack_b(
    tr: int, wc: int, ncb: int, nt: int = NT_P3, one: bool = False, big: bool = False
) -> int:
    p3pre = min(4, (tr * ncb + nt - 1) // nt)
    p3wpre = min(2, (wc + 31) // 32)
    code = p3pre + 4 * (p3wpre - 1)
    if one and wc <= 64:
        nw = nt // 32
        code |= ((wc + nw - 1) // nw - 1) << 4
        if wc > 32:
            code |= 1 << 9
    if big:
        code |= 1 << 8
    return code


def _plan(nc: int, nr: int):
    """(compiled launcher, scratch length; -1: no scratch operand) for a (NC, NR) shape."""
    tr = (nr + TILE - 1) // TILE
    tc = (nc + TILE - 1) // TILE
    wc = (tc + 31) // 32
    boxcap = ((tc + 32) // 32) * 32
    macro_words = 8 * ((tc + 7) // 8) if tc >= 2048 else 0
    p12 = None if tc <= S_TC_MAX else _p12_shape(tr, tc)
    if p12 is not None:
        r, c, r3 = p12
        ncb = (tc + c - 1) // c
        p3t = (192 if wc <= 2 and tr >= 64 else 128) if r3 == 1 else NT_P3
        cfg = (
            "q",
            r,
            c,
            _p3_pack_bits(tr, wc, p3t) if r3 == 1 else _p3_pack(tr, wc, ncb, False),
            r3,
            p3t,
        )
        return _compiled(cfg), 8 * boxcap + tr * wc + tr * ncb
    if S_TC_MAX < tc < 1024 and wc <= 32 and (nr == nc or tc < 512):
        p3nt = P3B_NT_NARROW if wc <= 8 else NT_P3
        narrow_mid_square = nr == nc and 96 <= tc <= 192
        cfg = (
            "b",
            128 if tc > 384 else (64 if narrow_mid_square else NT_P1),
            2 if narrow_mid_square else 4,
            32,
            _p3_pack_b(tr, wc, 1, p3nt, True),
            1,
            2,
            1,
            p3nt,
        )
        return _compiled(cfg), 8 * boxcap + tr * wc + tr
    if 1024 <= tc < 2048 and tr <= 512:
        cfg = ("b", 96, 8, 32, _p3_pack_b(tr, wc, 1, NT_P3, True), 1, 2)
        return _compiled(cfg), 8 * boxcap + tr * wc + tr + macro_words
    nrw = (tr + 31) // 32
    if nrw * ((tc + 7) // 8) >= P2B_MIN_WARPS:
        nwr = P2B_NWR
        one = tr <= P3_R1_MAX and wc <= 32
        cfg = (
            "b",
            256 if tc >= 2048 else NT_P1,
            nwr,
            16 if tc >= 2048 else 8,
            _p3_pack(tr, wc, 1, one),
            1 if tr <= P3_R1_MAX else P3_R,
            1 if wc <= 32 else 0,
            4 if tc >= 2048 and tr % 4 == 0 else 1,
        )
        return _compiled(cfg), 8 * boxcap + tr * wc + tr + macro_words
    nrb = (nrw + 15) // 16
    if nrw > 16:
        nrb = (nrw + 11) // 12
    cc = 1
    while cc < P2_CC_MAX and nrw * tc >= cc * P2_WARPS:
        cc *= 2
    if cc == 1 and nrb * tc > P2_CTA_CAP:
        cc = 2
    medium_rect = 384 <= tr < 640 and 640 <= tc < 896
    compact_rect = 96 <= tr < 192 and 192 <= tc < 320
    short_wide_rect = 192 <= tr < 384 and 384 <= tc < 640
    if medium_rect:
        cc = 4
    p1 = 128 if medium_rect else (64 if compact_rect or short_wide_rect else NT_P1)
    if tc >= 2048:
        p1 = 256
    p3t = 192 if short_wide_rect else (128 if compact_rect else NT_P3)
    one = tr <= P3_R1_MAX and wc <= 32
    p3one = 2 if medium_rect else (1 if wc <= 32 else 0)
    if medium_rect:
        p3one += 8
    elif short_wide_rect:
        p3one += 16
    cfg = (
        "m",
        p1,
        cc,
        p3t,
        _p3_pack(tr, wc, 1, one or medium_rect, p3t),
        1 if tr <= P3_R1_MAX else P3_R,
        p3one,
    )
    return _compiled(cfg), 8 * boxcap + tr * wc + tr + macro_words


_PLANS: dict = {}


def run(pos, am32, sid, dl32, dense_cutoff, n_rows, tile_rowptr, tile_cols) -> None:
    key = (pos.shape[0], n_rows)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _plan(int(pos.shape[0]), int(n_rows))
        _PLANS[key] = plan
    fn, ns = plan
    if ns < 0:
        fn(pos, am32, sid, dl32, tile_rowptr, tile_cols, n_rows, dense_cutoff)
    else:
        scratch = torch.empty(ns, dtype=torch.int32, device=pos.device)
        fn(pos, am32, sid, dl32, tile_rowptr, tile_cols, scratch, n_rows, dense_cutoff)
