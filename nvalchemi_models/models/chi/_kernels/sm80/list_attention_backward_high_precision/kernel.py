# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Int64
from list_bwd_six_term_dense import NTD as DNT
from list_bwd_six_term_dense import k_dcls, k_dmma, k_sort128

DH_ = 128
NB_ = 64
CD_ = 24
NCH = 19
HARD = -1.0e4
NEG = -1.0e30

BQ = 64
BK = 32
NTD = 256
PQ = 132
PP = 36
CHS = 52
DBQ = 32
DBK = 32
CHE = 128
CHE2G = 48
CHE2 = 64


@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


def _log2ceil(n):
    L = 0
    while (1 << L) < n:
        L += 1
    return L


def row_threads_half(HL, wide=False):
    return max(row_threads(HL, wide) // 2, 256) if HL == 4 else row_threads(HL, wide) // 2


def row_threads(HL, wide=False):
    if wide:
        return max(768, 32 * HL)
    if HL == 12:
        return 384
    if HL == 4:
        return 256
    return max(32 * HL, 512)


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + Int64(off_elems) * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def lds4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)), frag)


@cute.jit
def atadd(t: cute.Tensor, off, v):
    cute.arch.atomic_add(t.iterator + off, v)


@cute.jit
def wsum(v):
    for o in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> o)
    return v


@cute.jit
def fabs_(x):
    return cute.arch.fmax(x, -x)


@cute.jit
def soft_tanh(y):
    e = cute.math.exp(Float32(-2.0) * y)
    ep = Float32(1.0) + e
    return (Float32(1.0) - e) / ep, Float32(4.0) * e / (ep * ep)


@cute.jit
def cap_fn(x):
    ax = fabs_(x)
    big = ax > Float32(8.0)
    th, sech2 = soft_tanh(cute.arch.fmax((ax - Float32(8.0)) * Float32(0.5), Float32(0.0)))
    y = Float32(8.0) + Float32(2.0) * th
    ys = y if x >= Float32(0.0) else -y
    c = ys if big else x
    g = sech2 if big else Float32(1.0)
    return c, g


@cute.jit
def gate_fn_c(s):
    ax = fabs_(s)
    c = s
    g = Float32(1.0)
    if ax > Float32(9.0):
        th, sech2 = soft_tanh(ax - Float32(9.0))
        y = Float32(9.0) + th
        c = y if s >= Float32(0.0) else -y
        g = sech2
    return c, g


@cute.jit
def taper_fn(d, c, dl):
    u = cute.arch.fmin(cute.arch.fmax((d - c) / dl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * u * (Float32(1.0) - u) / dl
    return t, tp


@cute.jit
def env_fn(d, c, a, b):
    x = d / c
    inside = x < Float32(1.0)
    xm = cute.arch.fmax(x, Float32(1e-30))
    xs = xm if inside else Float32(0.5)
    lx = cute.math.log(xs)
    xa = cute.math.exp(a * lx)
    inner = Float32(1.0) - xa
    ipos = inner > Float32(0.0)
    li = cute.math.log(inner if ipos else Float32(1.0))
    ipm1 = cute.math.exp((b - Float32(1.0)) * li) if ipos else Float32(0.0)
    env0 = cute.math.exp(b * li) if ipos else Float32(0.0)
    g = b * ipm1 * a * xa
    xg = x > Float32(1e-30)
    dsafe = d if d > Float32(0.0) else Float32(1.0)
    z = Float32(0.0)
    env = env0 if inside else z
    edd = (-g / dsafe) if (inside and xg) else z
    edc = (g / c) if (inside and xg) else z
    eda = (-b * ipm1 * xa * lx) if inside else z
    edb = (env0 * li) if inside else z
    return env, edd, edc, eda, edb


@cute.jit
def taper_fn_r(d, c, rdl):
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * u * (Float32(1.0) - u) * rdl
    return t, tp


@cute.jit
def env_fn_r(d, rd, c, rc, a, b):
    x = d / c
    inside = x < Float32(1.0)
    xm = cute.arch.fmax(x, Float32(1e-30))
    xs = xm if inside else Float32(0.5)
    lx = cute.math.log(xs)
    xa = cute.math.exp(a * lx)
    inner = Float32(1.0) - xa
    ipos = inner > Float32(0.0)
    li = cute.math.log(inner if ipos else Float32(1.0))
    ipm1 = cute.math.exp((b - Float32(1.0)) * li) if ipos else Float32(0.0)
    env0 = cute.math.exp(b * li) if ipos else Float32(0.0)
    g = b * ipm1 * a * xa
    xg = x > Float32(1e-30)
    z = Float32(0.0)
    env = env0 if inside else z
    edd = (-g * rd) if (inside and xg) else z
    edc = (g * rc) if (inside and xg) else z
    eda = (-b * ipm1 * xa * lx) if inside else z
    edb = (env0 * li) if inside else z
    return env, edd, edc, eda, edb


@cute.jit
def soft_tanh_f(y):
    e = cute.math.exp(Float32(-2.0) * y, fastmath=True)
    ep = Float32(1.0) + e
    rp = cute.arch.rcp_approx(ep)
    return (Float32(1.0) - e) * rp, Float32(4.0) * e * rp * rp


@cute.jit
def cap_fn_f(x):
    ax = fabs_(x)
    big = ax > Float32(8.0)
    th, sech2 = soft_tanh_f(cute.arch.fmax((ax - Float32(8.0)) * Float32(0.5), Float32(0.0)))
    y = Float32(8.0) + Float32(2.0) * th
    ys = y if x >= Float32(0.0) else -y
    c = ys if big else x
    g = sech2 if big else Float32(1.0)
    return c, g


@cute.jit
def env_fn_rf(d, rd, c, rc, a, b):
    x = d * rc
    inside = x < Float32(1.0)
    xm = cute.arch.fmax(x, Float32(1e-30))
    xs = xm if inside else Float32(0.5)
    lx = cute.math.log(xs, fastmath=True)
    xa = cute.math.exp(a * lx, fastmath=True)
    inner = Float32(1.0) - xa
    ipos = inner > Float32(0.0)
    li = cute.math.log(inner if ipos else Float32(1.0), fastmath=True)
    ipm1 = cute.math.exp((b - Float32(1.0)) * li, fastmath=True) if ipos else Float32(0.0)
    env0 = cute.math.exp(b * li, fastmath=True) if ipos else Float32(0.0)
    g = b * ipm1 * a * xa
    xg = x > Float32(1e-30)
    z = Float32(0.0)
    env = env0 if inside else z
    edd = (-g * rd) if (inside and xg) else z
    edc = (g * rc) if (inside and xg) else z
    eda = (-b * ipm1 * xa * lx) if inside else z
    edb = (env0 * li) if inside else z
    return env, edd, edc, eda, edb


@cute.jit
def abs64(x):
    return x if x >= Float64(0.0) else -x


@cute.jit
def tanh_sech2_64(y):
    th = cute.math.tanh(y)
    return th, Float64(1.0) - th * th


@cute.jit
def cap_fn64(x):
    ax = abs64(x)
    c = x
    g = Float64(1.0)
    if ax > Float64(8.0):
        th, sech2 = tanh_sech2_64((ax - Float64(8.0)) * Float64(0.5))
        y = Float64(8.0) + Float64(2.0) * th
        c = y if x >= Float64(0.0) else -y
        g = sech2
    return c, g


@cute.jit
def exp64s(z):
    return cute.math.exp(Float32(z), fastmath=True)


@cute.jit
def taper_fn64r(d, c, rdl):
    u0 = (d - c) * rdl + Float64(1.0)
    u1 = u0 if u0 > Float64(0.0) else Float64(0.0)
    u = u1 if u1 < Float64(1.0) else Float64(1.0)
    t = Float64(1.0) - u * u * (Float64(3.0) - Float64(2.0) * u)
    tp = Float64(-6.0) * u * (Float64(1.0) - u) * rdl
    return t, tp


@cute.jit
def env_fn64(d, c, a, b):
    x = d / c
    inside = x < Float64(1.0)
    xm = x if x > Float64(1e-30) else Float64(1e-30)
    xs = xm if inside else Float64(0.5)
    lx = cute.math.log(xs)
    xa = cute.math.exp(a * lx)
    inner = Float64(1.0) - xa
    ipos = inner > Float64(0.0)
    li = cute.math.log(inner if ipos else Float64(1.0))
    ipm1 = cute.math.exp((b - Float64(1.0)) * li) if ipos else Float64(0.0)
    env0 = cute.math.exp(b * li) if ipos else Float64(0.0)
    g = b * ipm1 * a * xa
    xg = x > Float64(1e-30)
    dsafe = d if d > Float64(0.0) else Float64(1.0)
    z = Float64(0.0)
    env = env0 if inside else z
    edd = (-g / dsafe) if (inside and xg) else z
    edc = (g / c) if (inside and xg) else z
    eda = (-b * ipm1 * xa * lx) if inside else z
    edb = (env0 * li) if inside else z
    return env, edd, edc, eda, edb


@cute.jit
def mono_dot_s(s: cute.Tensor, base, x, y, z, cubic):
    acc = s[base + 0] * x + s[base + 1] * y + s[base + 2] * z
    acc = acc + s[base + 3] * (x * x) + s[base + 4] * (y * y) + s[base + 5] * (z * z)
    acc = acc + s[base + 6] * (x * y) + s[base + 7] * (x * z) + s[base + 8] * (y * z)
    c3 = s[base + 9] * (x * x * x) + s[base + 10] * (y * y * y) + s[base + 11] * (z * z * z)
    c3 = (
        c3
        + s[base + 12] * (x * x * y)
        + s[base + 13] * (x * x * z)
        + s[base + 14] * (y * y * x)
        + s[base + 15] * (y * y * z)
    )
    c3 = c3 + s[base + 16] * (z * z * x) + s[base + 17] * (z * z * y) + s[base + 18] * (x * y * z)
    return acc + c3 * cubic


@cute.jit
def real_sh(x, y, z):
    x2 = x * x
    y2 = y * y
    z2 = z * z
    return (
        Float32(1.0),
        x,
        y,
        z,
        x * y,
        y * z,
        Float32(2.0) * z2 - x2 - y2,
        x * z,
        x2 - y2,
        y * (Float32(3.0) * x2 - y2),
        x * y * z,
        y * (Float32(4.0) * z2 - x2 - y2),
        z * (Float32(2.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2),
        x * (Float32(4.0) * z2 - x2 - y2),
        z * (x2 - y2),
        x * (x2 - Float32(3.0) * y2),
    )


def dsh(a, x, y, z):
    F = Float32
    if a == 0:
        return F(0.0), F(0.0), F(0.0)
    if a == 1:
        return F(1.0), F(0.0), F(0.0)
    if a == 2:
        return F(0.0), F(1.0), F(0.0)
    if a == 3:
        return F(0.0), F(0.0), F(1.0)
    if a == 4:
        return y, x, F(0.0)
    if a == 5:
        return F(0.0), z, y
    if a == 6:
        return F(-2.0) * x, F(-2.0) * y, F(4.0) * z
    if a == 7:
        return z, F(0.0), x
    if a == 8:
        return F(2.0) * x, F(-2.0) * y, F(0.0)
    if a == 9:
        return F(6.0) * x * y, F(3.0) * x * x - F(3.0) * y * y, F(0.0)
    if a == 10:
        return y * z, x * z, x * y
    if a == 11:
        return F(-2.0) * x * y, F(4.0) * z * z - x * x - F(3.0) * y * y, F(8.0) * y * z
    if a == 12:
        return F(-6.0) * x * z, F(-6.0) * y * z, F(6.0) * z * z - F(3.0) * x * x - F(3.0) * y * y
    if a == 13:
        return F(4.0) * z * z - F(3.0) * x * x - y * y, F(-2.0) * x * y, F(8.0) * x * z
    if a == 14:
        return F(2.0) * x * z, F(-2.0) * y * z, x * x - y * y
    return F(3.0) * x * x - F(3.0) * y * y, F(-6.0) * x * y, F(0.0)


@cute.jit
def slot_inw(mDisp: cute.Tensor, mDist: cute.Tensor, slot, far, c0):
    dist = mDist[slot]
    live = dist < far
    nonself = dist > Float32(0.0)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    if live:
        rx = mDisp[slot * 3 + 0]
        ry = mDisp[slot * 3 + 1]
        rz = mDisp[slot * 3 + 2]
    d2 = Float64(rx) * Float64(rx) + Float64(ry) * Float64(ry) + Float64(rz) * Float64(rz)
    if not nonself:
        d2 = Float64(0.0)
    inw = live and (d2 < Float64(c0) * Float64(c0))
    return inw, nonself, rx, ry, rz, d2


@cute.jit
def slot_inw_live(mDisp: cute.Tensor, mDist: cute.Tensor, slot, far, c0):
    dist = mDist[slot]
    live = dist < far
    nonself = dist > Float32(0.0)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    if live:
        rx = mDisp[slot * 3 + 0]
        ry = mDisp[slot * 3 + 1]
        rz = mDisp[slot * 3 + 2]
    d2 = Float64(rx) * Float64(rx) + Float64(ry) * Float64(ry) + Float64(rz) * Float64(rz)
    if not nonself:
        d2 = Float64(0.0)
    inw = live and (d2 < Float64(c0) * Float64(c0))
    return inw, live


IBB = 4
NBLD = 8


@cute.jit
def inv_build(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mCnt: cute.Tensor,
    mOff: cute.Tensor,
    mCur: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    mDpar: cute.Tensor,
    s_w: cute.Tensor,
    p: Int32,
    bb: Int32,
    N: Int32,
    NR: Int32,
    C: Int32,
    far: Float32,
    c0: Float32,
    NT: cutlass.Constexpr[int],
    WP: cutlass.Constexpr[bool],
):
    NW = NT // 32
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    if bb == Int32(0) and tid < 6:
        mDpar[p * 6 + tid] = Float32(0.0)
    RB = (NR + NBLD - 1) // NBLD
    r_lo = bb * RB
    r_hi = r_lo + RB
    if r_hi > NR:
        r_hi = NR
    if r_lo > NR:
        r_lo = NR
    cb_ = (Int64(p) * Int64(NBLD) + Int64(bb)) * Int64(N)
    for j in cutlass.range(tid, N, NT):
        mCnt[cb_ + j] = Int32(0)
    cute.arch.barrier()
    sb0 = (Int64(p) * Int64(NR) + Int64(r_lo)) * Int64(C)
    for rr in cutlass.range(r_lo + warp, r_hi, NW):
        rb_ = (Int64(p) * Int64(NR) + Int64(rr)) * Int64(C)
        wgo = Int32(1)
        for l0 in cutlass.range(0, C, 32):
            if wgo != Int32(0):
                lv_ = l0 + lane
                lv = lv_ < C
                ls = lv_ if lv else Int32(0)
                inw, live = slot_inw_live(mDisp, mDist, rb_ + ls, far, c0)
                if lv and inw:
                    cv = mCol[rb_ + ls]
                    cute.arch.atomic_add(mCnt.iterator + (cb_ + cv), Int32(1))
                if cute.arch.vote_ballot_sync(not (lv and live)) != Int32(0):
                    wgo = Int32(0)
    cute.arch.barrier()
    carry = Int32(0)
    for base in cutlass.range(0, N, NT):
        j = base + tid
        v = Int32(0)
        if j < N:
            v = mCnt[cb_ + j]
        incl = v
        for o in cutlass.range_constexpr(5):
            t = cute.arch.shuffle_sync_up(incl, offset=1 << o)
            incl = incl + (t if lane >= (1 << o) else Int32(0))
        if lane == 31:
            s_w[warp] = incl
        cute.arch.barrier()
        if warp == 0:
            wv = Int32(0)
            if lane < NW:
                wv = s_w[lane]
            wi = wv
            for o in cutlass.range_constexpr(5):
                t = cute.arch.shuffle_sync_up(wi, offset=1 << o)
                wi = wi + (t if lane >= (1 << o) else Int32(0))
            s_w[32 + lane] = wi - wv
        cute.arch.barrier()
        ex = carry + s_w[32 + warp] + incl - v
        if j < N:
            mOff[cb_ + j] = ex
            mCur[cb_ + j] = ex
        tsum = s_w[32 + NW - 1] + s_w[NW - 1]
        cute.arch.barrier()
        carry = carry + tsum
    for rr in cutlass.range(r_lo + warp, r_hi, NW):
        rb_ = (Int64(p) * Int64(NR) + Int64(rr)) * Int64(C)
        wgo = Int32(1)
        for l0 in cutlass.range(0, C, 32):
            if wgo != Int32(0):
                lv_ = l0 + lane
                lv = lv_ < C
                ls = lv_ if lv else Int32(0)
                inw, live = slot_inw_live(mDisp, mDist, rb_ + ls, far, c0)
                if lv and inw:
                    cv = mCol[rb_ + ls]
                    pos = cute.arch.atomic_add(mCur.iterator + (cb_ + cv), Int32(1))
                    mInvR[sb0 + pos] = rr
                    mInvL[sb0 + pos] = lv_
                if cute.arch.vote_ballot_sync(not (lv and live)) != Int32(0):
                    wgo = Int32(0)


@cute.kernel
def k_list_row(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mDD: cute.Tensor,
    mHm: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mDnA: cute.Tensor,
    mDq: cute.Tensor,
    mDgq: cute.Tensor,
    mDpar: cute.Tensor,
    mDn: cute.Tensor,
    wG: cute.Tensor,
    wY: cute.Tensor,
    wW: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    wDell: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    pX: cute.Tensor,
    pXD: cute.Tensor,
    pP: cute.Tensor,
    pDS: cute.Tensor,
    pDX: cute.Tensor,
    pDEN: cute.Tensor,
    pDDG: cute.Tensor,
    wDf: cute.Tensor,
    pCo: cute.Tensor,
    pX64: cute.Tensor,
    wDphi: cute.Tensor,
    mCnt: cute.Tensor,
    wCl: cute.Tensor,
    wNs: cute.Tensor,
    mOff: cute.Tensor,
    mCur: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    mDposw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    RS: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    wDelD: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    scale: Float64,
    lc: Float32,
    cubic: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    WIDE: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    HLH = HL // HS
    NT = row_threads_half(HL, WIDE) if HS == 2 else row_threads(HL, WIDE)
    NW = NT // 32
    NWH = NW // HLH
    PCM = HL <= 12
    CHSL = 128 if HL >= 16 else CHS
    GP = 68
    tid, _, _ = cute.arch.thread_idx()
    lb_, _, _ = cute.arch.block_idx()
    nbt = Int32(NBLD) * (cute.arch.grid_dim()[0] // (Int32(HS) * NR + Int32(NBLD)))
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    _lane16 = lane % 16
    _rlo = lane // 16
    smem = cutlass.utils.SmemAllocator()
    s_gq = smem.allocate_tensor(Float32, cute.make_layout(HLH * GP), byte_alignment=16)
    s_dD = smem.allocate_tensor(Float32, cute.make_layout(HLH * 20), byte_alignment=16)
    s_hm = smem.allocate_tensor(Float32, cute.make_layout(HLH), byte_alignment=16)
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(HLH), byte_alignment=16)
    s_rz = smem.allocate_tensor(Float64, cute.make_layout(HLH), byte_alignment=16)
    s_del = smem.allocate_tensor(Float64, cute.make_layout(HLH), byte_alignment=16)
    s_np = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_ph = smem.allocate_tensor(Float32, cute.make_layout(CHSL * 21), byte_alignment=16)
    s_dr = smem.allocate_tensor(Float32, cute.make_layout(CHSL * HLH), byte_alignment=16)
    s_cl = smem.allocate_tensor(Int32, cute.make_layout(CHSL), byte_alignment=16)
    s_dqp = smem.allocate_tensor(
        Float32, cute.make_layout(NT // 32 * DH_ if NWH > 1 else 4), byte_alignment=16
    )
    s_w = smem.allocate_tensor(Int32, cute.make_layout(64), byte_alignment=16)
    s_nl = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)

    p = Int32(0)
    if lb_ < nbt:
        p = lb_ // Int32(NBLD)
        inv_build(
            mDisp,
            mDist,
            mCol,
            mCnt,
            mOff,
            mCur,
            mInvR,
            mInvL,
            mDpar,
            s_w,
            p,
            lb_ % Int32(NBLD),
            N,
            NR,
            C,
            Float32(2.0) * lc,
            mPar[0],
            NT,
            WP,
        )
    else:
        p = (lb_ - nbt) // (Int32(HS) * NR)
        r2 = (lb_ - nbt) % (Int32(HS) * NR)
        r = r2 // HS
        hf = r2 % HS
        hb0 = hf * HLH
        rowidx = Int64(p) * Int64(NR) + Int64(r)
        sb = rowidx * Int64(C)
        sp = (rowidx * Int64(HS) + Int64(hf)) * Int64(C)
        sp1 = (rowidx * Int64(HS) + Int64(hf)) * Int64(C + 1)
        c0 = mPar[0]
        a0 = mPar[1]
        b0 = mPar[2]
        m0 = mPar[3]
        dl = mPar[8]
        far = Float32(2.0) * lc
        _wsh = lc * Float32(0.25)
        _half = lc * Float32(0.125)
        em = exp64s(Float64(m0))

        for idx in cutlass.range(tid, HLH * 64, NT):
            mDgq[rowidx * (HL * NB_) + hb0 * 64 + idx] = Float32(0.0)
        NGQ = (HLH * 64 + NT - 1) // NT
        gqv = cute.make_rmem_tensor(cute.make_layout(NGQ), Float32)
        for k_ in cutlass.range_constexpr(NGQ):
            idx = tid + k_ * NT
            vq = Float32(0.0)
            if idx < HLH * 64:
                vq = ld(
                    mGq,
                    Int64(p) * Int64(sgq_p)
                    + Int64(r) * Int64(sgq_n)
                    + Int64(hb0 + idx // 64) * Int64(sgq_h)
                    + Int64(idx % 64),
                )
            gqv[k_] = vq
        NDDL = (HLH * NCH + NT - 1) // NT
        ddv = cute.make_rmem_tensor(cute.make_layout(NDDL), Float32)
        for k_ in cutlass.range_constexpr(NDDL):
            idx = tid + k_ * NT
            vd = Float32(0.0)
            if idx < HLH * NCH:
                vd = mDD[(rowidx * HL + hb0 + idx // NCH) * CD_ + idx % NCH]
            ddv[k_] = vd
        hmv0 = Float32(0.0)
        lsv0 = Float32(0.0)
        if tid < HLH:
            hmv0 = mHm[rowidx * H + hb0 + tid]
            lsv0 = mLse[(p * H + hb0 + tid) * NR + r]
        hdm = Float32(0.0)
        g4d = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        o4d = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for c in cutlass.range_constexpr(4):
            g4d[c] = Float32(0.0)
            o4d[c] = Float32(0.0)
        if warp < HLH:
            hdh0 = HL + hb0 + warp
            hdm = mHm[rowidx * H + hdh0]
            if hdm != Float32(0.0):
                gobd = (
                    Int64(p) * Int64(sgo_p)
                    + Int64(r) * Int64(sgo_n)
                    + Int64(hdh0) * Int64(sgo_h)
                    + Int64(lane * 4)
                )
                cute.autovec_copy(
                    cute.make_tensor(gptr(mGo, gobd, Float32, 16), cute.make_layout(4)), g4d
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mO32,
                            ((rowidx * Int64(H) + Int64(hdh0)) * Int64(DH_) + Int64(lane * 4)),
                            Float32,
                            16,
                        ),
                        cute.make_layout(4),
                    ),
                    o4d,
                )

        rdl64 = Float64(1.0) / Float64(dl)
        half64 = Float64(lc) * Float64(0.125)
        rhalf64 = Float64(1.0) / half64
        lmax = Int32(0)
        nraw = C
        if cutlass.const_expr(WG):
            if warp == 0:
                nr0 = C
                wgo = Int32(1)
                for base in cutlass.range(0, C, 128):
                    if wgo != Int32(0):
                        dv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for k4 in cutlass.range_constexpr(4):
                            l0 = base + k4 * 32 + lane
                            ls0 = l0 if l0 < C else Int32(0)
                            dv4[k4] = mDist[sb + ls0]
                        for k4 in cutlass.range_constexpr(4):
                            if wgo != Int32(0):
                                l0 = base + k4 * 32 + lane
                                live0 = (l0 < C) and (dv4[k4] < far)
                                dm0 = cute.arch.vote_ballot_sync(not live0)
                                if dm0 != Int32(0):
                                    low0 = dm0 & -dm0
                                    nr0 = base + k4 * 32 + Int32(31) - Int32(cute.arch.clz(low0))
                                    wgo = Int32(0)
                if lane == 0:
                    s_np[2] = nr0
            cute.arch.barrier()
            nraw = s_np[2]
        if cutlass.const_expr(PCM):
            if warp == NW - 1:
                npr = Int32(0)
                lastcol = Int32(-1)
                lastinw = Int32(-1)
                for base in cutlass.range(0, nraw, 32):
                    lv = base + lane
                    lvc = lv < nraw
                    lsafe = lv if lvc else Int32(0)
                    col = Int32(-1)
                    inwl = False
                    if cutlass.const_expr(WG):
                        dsc = mDist[sb + lsafe]
                        rxc = mDisp[(sb + lsafe) * 3 + 0]
                        ryc = mDisp[(sb + lsafe) * 3 + 1]
                        rzc = mDisp[(sb + lsafe) * 3 + 2]
                        clc = mCol[sb + lsafe]
                        d2c = (
                            Float64(rxc) * Float64(rxc)
                            + Float64(ryc) * Float64(ryc)
                            + Float64(rzc) * Float64(rzc)
                        )
                        if not (dsc > Float32(0.0)):
                            d2c = Float64(0.0)
                        inwl = lvc and ((dsc < far) and (d2c < Float64(c0) * Float64(c0)))
                        col = clc if inwl else Int32(-1)
                    else:
                        inwc, nsc, rxc, ryc, rzc, d2c = slot_inw(mDisp, mDist, sb + lsafe, far, c0)
                        inwl = lvc and inwc
                        if inwl:
                            col = mCol[sb + lsafe]
                    bal = cute.arch.vote_ballot_sync(inwl)
                    lowm = bal & ((Int32(1) << lane) - Int32(1))
                    pl = Int32(31) - Int32(cute.arch.clz(lowm)) if lowm != Int32(0) else lane
                    pc = cute.arch.shuffle_sync(col, pl)
                    prevcol = pc if lowm != Int32(0) else lastcol
                    start = inwl and (col != prevcol)
                    smask = cute.arch.vote_ballot_sync(start)
                    incl = Int32(cute.arch.popc(smask & ((Int32(2) << lane) - Int32(1))))
                    pidx = npr + incl - Int32(1)
                    if lvc:
                        wSP[sp + lv] = (pidx if start else -pidx - Int32(1)) if inwl else Int32(0)
                    if start:
                        pSt[sp1 + pidx] = lv
                        pCo[sp + pidx] = col
                    npr = npr + Int32(cute.arch.popc(smask))
                    hl = Int32(31) - Int32(cute.arch.clz(bal)) if bal != Int32(0) else Int32(0)
                    lc_ = cute.arch.shuffle_sync(col, hl)
                    if bal != Int32(0):
                        lastcol = lc_
                        lastinw = base + hl
                if lane == 0:
                    s_np[0] = npr
                    s_np[1] = lastinw + 1
                    pSt[sp1 + npr] = lastinw + 1
                    if hf == Int32(0):
                        wNs[rowidx] = lastinw + 1
        for lv in cutlass.range(tid, nraw, NT):
            slot = sb + lv
            ws = sp + lv
            dist = mDist[slot]
            live = dist < far
            nonself = dist > Float32(0.0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            colv = Int32(0)
            if cutlass.const_expr(WG):
                rx = mDisp[slot * 3 + 0]
                ry = mDisp[slot * 3 + 1]
                rz = mDisp[slot * 3 + 2]
                colv = mCol[slot]
            else:
                if live:
                    rx = mDisp[slot * 3 + 0]
                    ry = mDisp[slot * 3 + 1]
                    rz = mDisp[slot * 3 + 2]
                    colv = mCol[slot]
            d2 = Float64(rx) * Float64(rx) + Float64(ry) * Float64(ry) + Float64(rz) * Float64(rz)
            if not nonself:
                d2 = Float64(0.0)
            inw = live and (d2 < Float64(c0) * Float64(c0))
            if inw:
                lmax = lv + 1
                d = cute.math.sqrt(d2) if nonself else Float64(0.0)
                env, edd, edc_, eda_, edb_ = env_fn64(d, Float64(c0), Float64(a0), Float64(b0))
                t, tp = taper_fn64r(d, Float64(c0), rdl64)
                wG[ws * 8 + 0] = Float32(d)
                wG[ws * 8 + 1] = Float32(t)
                wG[ws * 8 + 2] = Float32(tp)
                wG[ws * 8 + 3] = Float32(env)
                wG[ws * 8 + 4] = Float32(2.0) if Float32(d) > Float32(0.0) else Float32(1.0)
                wG[ws * 8 + 5] = rx
                wG[ws * 8 + 6] = ry
                wG[ws * 8 + 7] = rz
                dm = d if d > Float64(1e-6) else Float64(1e-6)
                rdm = Float64(1.0) / dm
                ux = Float32(-Float64(rx) * rdm)
                uy = Float32(-Float64(ry) * rdm)
                uz = Float32(-Float64(rz) * rdm)
                yy = real_sh(ux, uy, uz)
                for a in cutlass.range_constexpr(16):
                    wY[ws * 20 + 4 + a] = yy[a]
                for rr in cutlass.range_constexpr(4):
                    zz = (d - half64 * Float64(1 + 2 * rr)) * rhalf64
                    wY[ws * 20 + rr] = cute.math.exp(
                        Float32(Float64(-0.5) * zz * zz), fastmath=True
                    )
            else:
                wG[ws * 8 + 4] = Float32(0.0)
                if live:
                    for c in cutlass.range_constexpr(8):
                        if cutlass.const_expr(c != 4):
                            wG[ws * 8 + c] = Float32(0.0)
                    for c in cutlass.range_constexpr(20):
                        wY[ws * 20 + c] = Float32(0.0)
            wCl[ws] = colv if inw else Int32(-1)
            if cutlass.const_expr(not WG):
                if hf == Int32(0):
                    mDn[slot * 3 + 0] = mDnA[slot * 3 + 0]
                    mDn[slot * 3 + 1] = mDnA[slot * 3 + 1]
                    mDn[slot * 3 + 2] = mDnA[slot * 3 + 2]
        for o in cutlass.range_constexpr(5):
            olm = cute.arch.shuffle_sync_bfly(lmax, offset=16 >> o)
            lmax = olm if olm > lmax else lmax
        if lane == 0:
            s_nl[warp] = lmax

        for k_ in cutlass.range_constexpr(NGQ):
            idx = tid + k_ * NT
            if idx < HLH * 64:
                s_gq[(idx // 64) * GP + idx % 64] = gqv[k_]
        for k_ in cutlass.range_constexpr(NDDL):
            idx = tid + k_ * NT
            if idx < HLH * NCH:
                s_dD[(idx // NCH) * 20 + idx % NCH] = ddv[k_]
        if tid < HLH:
            s_hm[tid] = hmv0
            s_lse[tid] = lsv0
        if warp < HLH:
            prt = Float32(0.0)
            if hdm != Float32(0.0):
                for c in cutlass.range_constexpr(4):
                    prt = prt + g4d[c] * o4d[c]
                prt = wsum(prt)
            if lane == 0:
                wDelD[(p * (H - HL) + hb0 + warp) * NR + r] = prt

        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for c in cutlass.range_constexpr(4):
            z4[c] = Float32(0.0)
        for idx in cutlass.range(tid, HLH * 32, NT):
            hz = hb0 + idx // 32
            d4 = idx % 32
            offz = (
                Int64(p) * Int64(sdq_p)
                + Int64(HL + hz) * Int64(sdq_h)
                + Int64(r) * Int64(sdq_n)
                + Int64(d4 * 4)
            )
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDq, offz, Float32, 16), cute.make_layout(4))
            )
        for jz in cutlass.range(r, N, NR):
            if tid < 3 and hf == Int32(0):
                mDposw[(p * N + jz) * 3 + tid] = Float32(0.0)
            if RS > Int32(1):
                for idx in cutlass.range(tid, HLH * 32, NT):
                    hz = hb0 + idx // 32
                    d4 = idx % 32
                    ok = (
                        Int64(p) * Int64(sdk_p)
                        + Int64(HL + hz) * Int64(sdk_h)
                        + Int64(jz) * Int64(sdk_n)
                        + Int64(d4 * 4)
                    )
                    ov = (
                        Int64(p) * Int64(sdv_p)
                        + Int64(HL + hz) * Int64(sdv_h)
                        + Int64(jz) * Int64(sdv_n)
                        + Int64(d4 * 4)
                    )
                    cute.autovec_copy(
                        z4, cute.make_tensor(gptr(mDk, ok, Float32, 16), cute.make_layout(4))
                    )
                    cute.autovec_copy(
                        z4, cute.make_tensor(gptr(mDv, ov, Float32, 16), cute.make_layout(4))
                    )
        cute.arch.barrier()
        nlive = Int32(0)
        for w_ in cutlass.range_constexpr(NW):
            nlw = s_nl[w_]
            nlive = nlw if nlw > nlive else nlive

        if cutlass.const_expr(not PCM):
            if warp == 0:
                npr = Int32(0)
                lastcol = Int32(-1)
                lastinw = Int32(-1)
                for base in cutlass.range(0, nlive, 32):
                    lv = base + lane
                    lsafe = lv if lv < nlive else Int32(0)
                    clc = wCl[sp + lsafe]
                    inwl = (lv < nlive) and (clc >= Int32(0))
                    col = clc if inwl else Int32(-1)
                    bal = cute.arch.vote_ballot_sync(inwl)
                    lowm = bal & ((Int32(1) << lane) - Int32(1))
                    pl = Int32(31) - Int32(cute.arch.clz(lowm)) if lowm != Int32(0) else lane
                    pc = cute.arch.shuffle_sync(col, pl)
                    prevcol = pc if lowm != Int32(0) else lastcol
                    start = inwl and (col != prevcol)
                    smask = cute.arch.vote_ballot_sync(start)
                    incl = Int32(cute.arch.popc(smask & ((Int32(2) << lane) - Int32(1))))
                    pidx = npr + incl - Int32(1)
                    if lv < nlive:
                        wSP[sp + lv] = (pidx if start else -pidx - Int32(1)) if inwl else Int32(0)
                    if start:
                        pSt[sp1 + pidx] = lv
                        pCo[sp + pidx] = col
                    npr = npr + Int32(cute.arch.popc(smask))
                    hl = Int32(31) - Int32(cute.arch.clz(bal)) if bal != Int32(0) else Int32(0)
                    lc_ = cute.arch.shuffle_sync(col, hl)
                    if bal != Int32(0):
                        lastcol = lc_
                        lastinw = base + hl
                if lane == 0:
                    s_np[0] = npr
                    s_np[1] = lastinw + 1
                    pSt[sp1 + npr] = lastinw + 1
                    if hf == Int32(0):
                        wNs[rowidx] = lastinw + 1
            else:
                if cutlass.const_expr(HL <= 4):
                    for it in cutlass.range(tid - 32, nlive * HLH, NT - 32):
                        lv = it // HLH
                        h = it % HLH
                        hg = hb0 + h
                        slot = sb + lv
                        ws = sp + lv
                        j = wCl[ws]
                        if j >= Int32(0):
                            env = wG[ws * 8 + 3]
                            t = wG[ws * 8 + 1]
                            shv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            yv = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                            for e in cutlass.range_constexpr(4):
                                shv[e] = wY[ws * 20 + e]
                            for e in cutlass.range_constexpr(16):
                                yv[e] = wY[ws * 20 + 4 + e]
                            gkb = (
                                Int64(p) * Int64(sgk_p)
                                + Int64(j) * Int64(sgk_n)
                                + Int64(hg) * Int64(sgk_h)
                            )
                            racc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for e in cutlass.range_constexpr(4):
                                racc[e] = Float32(0.0)
                            for b4 in cutlass.range_constexpr(16):
                                g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(mGk, gkb + Int64(b4 * 4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    g4,
                                )
                                for e in cutlass.range_constexpr(4):
                                    b = b4 * 4 + e
                                    racc[e] = racc[e] + (s_gq[h * GP + b] * g4[e]) * (
                                        shv[b // 16] * yv[b % 16]
                                    )
                            raw = (racc[0] + racc[1]) + (racc[2] + racc[3])
                            sat, satd = gate_fn_c(raw)
                            ell = m0 * (Float32(1.0) - env) + t * sat
                            wW[slot * HL + hg] = cute.math.exp2(
                                ell * Float32(1.4426950408889634), approx=True, ftz=True
                            )
                            wS[slot * HL + hg] = sat
                            wSD[slot * HL + hg] = satd
                            wDf[slot * HL + hg] = mono_dot_s(
                                s_dD,
                                h * 20,
                                -wG[ws * 8 + 5],
                                -wG[ws * 8 + 6],
                                -wG[ws * 8 + 7],
                                cubic,
                            )
                else:
                    NHP = HLH // 2
                    LNV = _log2ceil(NHP)
                    NV = 1 << LNV
                    hw = lane // 16
                    l16 = lane % 16
                    gb0 = l16 * 4
                    l1 = warp - 1
                    jn = wCl[sp + (l1 if l1 < nlive else 0)]
                    for lv in cutlass.range(warp - 1, nlive, NW - 1):
                        slot = sb + lv
                        ws = sp + lv
                        j = jn
                        ln = lv + NW - 1
                        jn = wCl[sp + (ln if ln < nlive else lv)]
                        if j >= Int32(0):
                            env = wG[ws * 8 + 3]
                            t = wG[ws * 8 + 1]
                            mrx = -wG[ws * 8 + 5]
                            mry = -wG[ws * 8 + 6]
                            mrz = -wG[ws * 8 + 7]
                            shv = wY[ws * 20 + l16 // 4]
                            yv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for e in cutlass.range_constexpr(4):
                                yv[e] = wY[ws * 20 + 4 + (l16 % 4) * 4 + e]
                            gkb = Int64(p) * Int64(sgk_p) + Int64(j) * Int64(sgk_n) + Int64(gb0)
                            g4 = cute.make_rmem_tensor(cute.make_layout((4, NHP)), Float32)
                            for k_ in cutlass.range_constexpr(NHP):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(
                                            mGk,
                                            gkb + Int64(hb0 + 2 * k_ + hw) * Int64(sgk_h),
                                            Float32,
                                            16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    g4[None, k_],
                                )
                            part = cute.make_rmem_tensor(cute.make_layout(NHP), Float32)
                            for k_ in cutlass.range_constexpr(NHP):
                                hk = 2 * k_ + hw
                                acc_ = Float32(0.0)
                                for e in cutlass.range_constexpr(4):
                                    acc_ = acc_ + (s_gq[hk * GP + gb0 + e] * g4[e, k_]) * (
                                        shv * yv[e]
                                    )
                                part[k_] = acc_
                            if cutlass.const_expr(HLH <= 12):
                                for k_ in cutlass.range_constexpr(NHP):
                                    v_ = part[k_]
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=8)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=4)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=2)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=1)
                                    part[k_] = v_
                                vix = l16
                                okv = l16 < NHP
                                raw32 = part[0]
                                for k_ in cutlass.range_constexpr(1, NHP):
                                    raw32 = part[k_] if l16 == k_ else raw32
                            else:
                                vt = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
                                for k_ in cutlass.range_constexpr(NV):
                                    if cutlass.const_expr(k_ < NHP):
                                        vt[k_] = part[k_]
                                    else:
                                        vt[k_] = Float32(0.0)
                                for lev in cutlass.range_constexpr(4):
                                    off_ = 8 >> lev
                                    cnt = NV >> lev
                                    if cutlass.const_expr(cnt > 1):
                                        hv = cnt // 2
                                        hbit = (l16 >> (3 - lev)) & 1
                                        for i_ in cutlass.range_constexpr(hv):
                                            snd = vt[i_] if hbit != 0 else vt[i_ + hv]
                                            kep = vt[i_ + hv] if hbit != 0 else vt[i_]
                                            vt[i_] = kep + cute.arch.shuffle_sync_bfly(
                                                snd, offset=off_
                                            )
                                    else:
                                        vt[0] = vt[0] + cute.arch.shuffle_sync_bfly(
                                            vt[0], offset=off_
                                        )
                                vix = l16 >> (4 - LNV)
                                okv = ((l16 & ((1 << (4 - LNV)) - 1)) == 0) and (vix < NHP)
                                raw32 = vt[0]
                            if okv:
                                h = 2 * vix + hw
                                hg = hb0 + h
                                sat, satd = gate_fn_c(raw32)
                                ell = m0 * (Float32(1.0) - env) + t * sat
                                wW[slot * HL + hg] = cute.math.exp2(
                                    ell * Float32(1.4426950408889634), approx=True, ftz=True
                                )
                                wS[slot * HL + hg] = sat
                                wSD[slot * HL + hg] = satd
                                wDf[slot * HL + hg] = mono_dot_s(s_dD, h * 20, mrx, mry, mrz, cubic)
        else:
            if cutlass.const_expr(HL <= 4):
                for it in cutlass.range(tid, nlive * HLH, NT):
                    lv = it // HLH
                    h = it % HLH
                    hg = hb0 + h
                    slot = sb + lv
                    ws = sp + lv
                    j = wCl[ws]
                    if j >= Int32(0):
                        env = wG[ws * 8 + 3]
                        t = wG[ws * 8 + 1]
                        shv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        yv = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        for e in cutlass.range_constexpr(4):
                            shv[e] = wY[ws * 20 + e]
                        for e in cutlass.range_constexpr(16):
                            yv[e] = wY[ws * 20 + 4 + e]
                        gkb = (
                            Int64(p) * Int64(sgk_p)
                            + Int64(j) * Int64(sgk_n)
                            + Int64(hg) * Int64(sgk_h)
                        )
                        racc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e in cutlass.range_constexpr(4):
                            racc[e] = Float32(0.0)
                        for b4 in cutlass.range_constexpr(16):
                            g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mGk, gkb + Int64(b4 * 4), Float32, 16), cute.make_layout(4)
                                ),
                                g4,
                            )
                            for e in cutlass.range_constexpr(4):
                                b = b4 * 4 + e
                                racc[e] = racc[e] + (s_gq[h * GP + b] * g4[e]) * (
                                    shv[b // 16] * yv[b % 16]
                                )
                        raw = (racc[0] + racc[1]) + (racc[2] + racc[3])
                        sat, satd = gate_fn_c(raw)
                        ell = m0 * (Float32(1.0) - env) + t * sat
                        wW[slot * HL + hg] = cute.math.exp2(
                            ell * Float32(1.4426950408889634), approx=True, ftz=True
                        )
                        wS[slot * HL + hg] = sat
                        wSD[slot * HL + hg] = satd
                        wDf[slot * HL + hg] = mono_dot_s(
                            s_dD, h * 20, -wG[ws * 8 + 5], -wG[ws * 8 + 6], -wG[ws * 8 + 7], cubic
                        )
            else:
                NHP = HLH // 2
                LNV = _log2ceil(NHP)
                NV = 1 << LNV
                hw = lane // 16
                l16 = lane % 16
                gb0 = l16 * 4
                l1 = warp
                jnb = wCl[sp + (l1 if l1 < nlive else 0)]
                for lv in cutlass.range(warp, nlive, NW):
                    slot = sb + lv
                    ws = sp + lv
                    j = jnb
                    ln = lv + NW
                    jnb = wCl[sp + (ln if ln < nlive else lv)]
                    if j >= Int32(0):
                        env = wG[ws * 8 + 3]
                        t = wG[ws * 8 + 1]
                        mrx = -wG[ws * 8 + 5]
                        mry = -wG[ws * 8 + 6]
                        mrz = -wG[ws * 8 + 7]
                        shv = wY[ws * 20 + l16 // 4]
                        yv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e in cutlass.range_constexpr(4):
                            yv[e] = wY[ws * 20 + 4 + (l16 % 4) * 4 + e]
                        gkb = Int64(p) * Int64(sgk_p) + Int64(j) * Int64(sgk_n) + Int64(gb0)
                        g4 = cute.make_rmem_tensor(cute.make_layout((4, NHP)), Float32)
                        for k_ in cutlass.range_constexpr(NHP):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(
                                        mGk,
                                        gkb + Int64(hb0 + 2 * k_ + hw) * Int64(sgk_h),
                                        Float32,
                                        16,
                                    ),
                                    cute.make_layout(4),
                                ),
                                g4[None, k_],
                            )
                        part = cute.make_rmem_tensor(cute.make_layout(NHP), Float32)
                        for k_ in cutlass.range_constexpr(NHP):
                            hk = 2 * k_ + hw
                            acc_ = Float32(0.0)
                            for e in cutlass.range_constexpr(4):
                                acc_ = acc_ + (s_gq[hk * GP + gb0 + e] * g4[e, k_]) * (shv * yv[e])
                            part[k_] = acc_
                        if cutlass.const_expr(HLH <= 12):
                            for k_ in cutlass.range_constexpr(NHP):
                                v_ = part[k_]
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=8)
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=4)
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=2)
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=1)
                                part[k_] = v_
                            vix = l16
                            okv = l16 < NHP
                            raw32 = part[0]
                            for k_ in cutlass.range_constexpr(1, NHP):
                                raw32 = part[k_] if l16 == k_ else raw32
                        else:
                            vt = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
                            for k_ in cutlass.range_constexpr(NV):
                                if cutlass.const_expr(k_ < NHP):
                                    vt[k_] = part[k_]
                                else:
                                    vt[k_] = Float32(0.0)
                            for lev in cutlass.range_constexpr(4):
                                off_ = 8 >> lev
                                cnt = NV >> lev
                                if cutlass.const_expr(cnt > 1):
                                    hv = cnt // 2
                                    hbit = (l16 >> (3 - lev)) & 1
                                    for i_ in cutlass.range_constexpr(hv):
                                        snd = vt[i_] if hbit != 0 else vt[i_ + hv]
                                        kep = vt[i_ + hv] if hbit != 0 else vt[i_]
                                        vt[i_] = kep + cute.arch.shuffle_sync_bfly(snd, offset=off_)
                                else:
                                    vt[0] = vt[0] + cute.arch.shuffle_sync_bfly(vt[0], offset=off_)
                            vix = l16 >> (4 - LNV)
                            okv = ((l16 & ((1 << (4 - LNV)) - 1)) == 0) and (vix < NHP)
                            raw32 = vt[0]
                        if okv:
                            h = 2 * vix + hw
                            hg = hb0 + h
                            sat, satd = gate_fn_c(raw32)
                            ell = m0 * (Float32(1.0) - env) + t * sat
                            wW[slot * HL + hg] = cute.math.exp2(
                                ell * Float32(1.4426950408889634), approx=True, ftz=True
                            )
                            wS[slot * HL + hg] = sat
                            wSD[slot * HL + hg] = satd
                            wDf[slot * HL + hg] = mono_dot_s(s_dD, h * 20, mrx, mry, mrz, cubic)
        cute.arch.barrier()
        npair = s_np[0]
        nslot = s_np[1]

        for it in cutlass.range(tid, npair * HLH, NT):
            pi = it // HLH
            h = it % HLH
            hg = hb0 + h
            s0 = pSt[sp1 + pi]
            s1 = pSt[sp1 + pi + 1]
            slot0 = sb + s0
            t0 = wG[(sp + s0) * 8 + 1]
            w0 = wW[slot0 * HL + hg]
            df0 = wDf[slot0 * HL + hg]
            den = w0
            num = w0 * df0
            T = t0
            nc = Float32(1.0)
            for kk in cutlass.range(s0 + 1, s1):
                slot = sb + kk
                fl2 = wG[(sp + kk) * 8 + 4]
                if fl2 > Float32(0.5):
                    t = wG[(sp + kk) * 8 + 1]
                    w = wW[slot * HL + hg]
                    df2 = wDf[slot * HL + hg]
                    ncn = nc + Float32(1.0) if t == T else (Float32(1.0) if t > T else nc)
                    nc = ncn
                    T = cute.arch.fmax(T, t)
                    den = den + w
                    num = num + w * df2
            pidx = (sb + pi) * HL + hg
            pDEN[pidx] = den
            pDDG[pidx] = num / den
            if h == 0:
                pT[sp + pi] = T
                pNc[sp + pi] = nc

        h = warp % HLH
        hsub = warp // HLH
        hgw = hb0 + h
        gwarp = warp < NWH * HLH
        hmh = s_hm[h] if gwarp else Float32(0.0)
        qb = (
            Int64(p) * Int64(sq_p)
            + Int64(hgw) * Int64(sq_h)
            + Int64(r) * Int64(sq_n)
            + Int64(lane * 4)
        )
        gob2 = (
            Int64(p) * Int64(sgo_p)
            + Int64(r) * Int64(sgo_n)
            + Int64(hgw) * Int64(sgo_h)
            + Int64(lane * 4)
        )
        dqb = (
            Int64(p) * Int64(sdq_p)
            + Int64(hgw) * Int64(sdq_h)
            + Int64(r) * Int64(sdq_n)
            + Int64(lane * 4)
        )
        kbh = Int64(p) * Int64(sk_p) + Int64(hgw) * Int64(sk_h) + Int64(lane * 4)
        vbh = Int64(p) * Int64(sv_p) + Int64(hgw) * Int64(sv_h) + Int64(lane * 4)
        P3B = 2 if cutlass.const_expr(HL >= 12) else 4
        pCoR = pCo.iterator + sp
        recb = sb * Int64(HL) + Int64(hgw)
        pX64R = pX64.iterator + recb
        pDSR = pDS.iterator + recb
        pDXR = pDX.iterator + recb
        kR = mK.iterator + kbh
        vR = mV.iterator + vbh
        jn = cute.make_rmem_tensor(cute.make_layout(P3B), Int32)
        if hmh != Float32(0.0):
            qr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            cute.autovec_copy(cute.make_tensor(gptr(mQ, qb, Float32, 16), cute.make_layout(4)), qr)
            cute.autovec_copy(
                cute.make_tensor(gptr(mGo, gob2, Float32, 16), cute.make_layout(4)), gr
            )
            if cutlass.const_expr(NWH == 1):
                for gb in cutlass.range(0, npair, 32):
                    plb = gb + lane
                    colb = (pCoR + (plb if plb < npair else gb)).load()
                    nb = npair - gb
                    if nb > Int32(32):
                        nb = Int32(32)
                    for g2 in cutlass.range(0, nb, 2):
                        kr = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
                        vr = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
                        for u in cutlass.range_constexpr(2):
                            ju = cute.arch.shuffle_sync(colb, g2 + u)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        Float32,
                                        kR.toint() + Int64(ju) * Int64(sk_n * 4),
                                        mK.memspace,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(4),
                                ),
                                kr[None, u],
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        Float32,
                                        vR.toint() + Int64(ju) * Int64(sv_n * 4),
                                        mV.memspace,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(4),
                                ),
                                vr[None, u],
                            )
                        vv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for u in cutlass.range_constexpr(2):
                            xp = Float32(0.0)
                            dp_ = Float32(0.0)
                            for c in cutlass.range_constexpr(4):
                                xp = xp + qr[c] * kr[c, u]
                                dp_ = dp_ + gr[c] * vr[c, u]
                            vv[u] = xp
                            vv[2 + u] = dp_
                        hb4 = (lane >> 4) & 1
                        for i in cutlass.range_constexpr(2):
                            snd = vv[i] if hb4 != 0 else vv[i + 2]
                            kep = vv[i + 2] if hb4 != 0 else vv[i]
                            vv[i] = kep + cute.arch.shuffle_sync_bfly(snd, offset=16)
                        hb3 = (lane >> 3) & 1
                        snd = vv[0] if hb3 != 0 else vv[1]
                        kep = vv[1] if hb3 != 0 else vv[0]
                        tot = kep + cute.arch.shuffle_sync_bfly(snd, offset=8)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=4)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
                        vidx = hb4 * 2 + hb3
                        pu = gb + g2 + (vidx & 1)
                        if (lane & 7) == 0 and pu < npair:
                            if vidx < 2:
                                (pX64R + pu * HL).store(tot)
                            else:
                                (pDSR + pu * HL).store(tot)
            else:
                jn = cute.make_rmem_tensor(cute.make_layout(P3B), Int32)
                for u in cutlass.range_constexpr(P3B):
                    p0 = hsub * P3B + u
                    jn[u] = pCo[sp + (p0 if p0 < npair else 0)]
                for g in cutlass.range(hsub * P3B, npair, P3B * NWH):
                    kr = cute.make_rmem_tensor(cute.make_layout((4, P3B)), Float32)
                    vr = cute.make_rmem_tensor(cute.make_layout((4, P3B)), Float32)
                    jc = cute.make_rmem_tensor(cute.make_layout(P3B), Int32)
                    for u in cutlass.range_constexpr(P3B):
                        jc[u] = jn[u]
                        pn = g + P3B * NWH + u
                        jn[u] = pCo[sp + (pn if pn < npair else g)]
                    for u in cutlass.range_constexpr(P3B):
                        ju = jc[u]
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mK, kbh + Int64(ju) * Int64(sk_n), Float32, 16),
                                cute.make_layout(4),
                            ),
                            kr[None, u],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mV, vbh + Int64(ju) * Int64(sv_n), Float32, 16),
                                cute.make_layout(4),
                            ),
                            vr[None, u],
                        )
                    vv = cute.make_rmem_tensor(cute.make_layout(2 * P3B), Float32)
                    for u in cutlass.range_constexpr(P3B):
                        xp = Float32(0.0)
                        dp_ = Float32(0.0)
                        for c in cutlass.range_constexpr(4):
                            xp = xp + qr[c] * kr[c, u]
                            dp_ = dp_ + gr[c] * vr[c, u]
                        vv[u] = xp
                        vv[P3B + u] = dp_
                    if cutlass.const_expr(P3B == 2):
                        hb4 = (lane >> 4) & 1
                        for i in cutlass.range_constexpr(2):
                            snd = vv[i] if hb4 != 0 else vv[i + 2]
                            kep = vv[i + 2] if hb4 != 0 else vv[i]
                            vv[i] = kep + cute.arch.shuffle_sync_bfly(snd, offset=16)
                        hb3 = (lane >> 3) & 1
                        snd = vv[0] if hb3 != 0 else vv[1]
                        kep = vv[1] if hb3 != 0 else vv[0]
                        tot = kep + cute.arch.shuffle_sync_bfly(snd, offset=8)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=4)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
                        vidx = hb4 * 2 + hb3
                        pu = g + (vidx & 1)
                        if (lane & 7) == 0 and pu < npair:
                            pidx = (sb + pu) * HL + hgw
                            if vidx < 2:
                                pX64[pidx] = tot
                            else:
                                pDS[pidx] = tot
                    else:
                        hb4 = (lane >> 4) & 1
                        for i in cutlass.range_constexpr(4):
                            snd = vv[i] if hb4 != 0 else vv[i + 4]
                            kep = vv[i + 4] if hb4 != 0 else vv[i]
                            vv[i] = kep + cute.arch.shuffle_sync_bfly(snd, offset=16)
                        hb3 = (lane >> 3) & 1
                        for i in cutlass.range_constexpr(2):
                            snd = vv[i] if hb3 != 0 else vv[i + 2]
                            kep = vv[i + 2] if hb3 != 0 else vv[i]
                            vv[i] = kep + cute.arch.shuffle_sync_bfly(snd, offset=8)
                        hb2 = (lane >> 2) & 1
                        snd = vv[0] if hb2 != 0 else vv[1]
                        kep = vv[1] if hb2 != 0 else vv[0]
                        tot = kep + cute.arch.shuffle_sync_bfly(snd, offset=4)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
                        vidx = hb4 * 4 + hb3 * 2 + hb2
                        pu = g + (vidx & 3)
                        if (lane & 3) == 0 and pu < npair:
                            pidx = (sb + pu) * HL + hgw
                            if vidx < 4:
                                pX64[pidx] = tot
                            else:
                                pDS[pidx] = tot

        cute.arch.barrier()

        for it in cutlass.range(tid, npair * HLH, NT):
            pi = it // HLH
            hb = it % HLH
            pidx = (sb + pi) * HL + hb0 + hb
            if s_hm[hb] != Float32(0.0):
                den3 = pDEN[pidx]
                cx, cxd = cap_fn64(Float64(pX64[pidx]) * scale)
                z = (
                    Float64(pT[sp + pi]) * cx
                    + Float64(cute.math.log(cute.arch.fmax(den3, em), fastmath=True))
                    - Float64(s_lse[hb])
                )
                pP[pidx] = cute.math.exp(Float32(z), fastmath=True)
                pDS[pidx] = pDS[pidx] + pDDG[pidx]
                pX[pidx] = Float32(cx)
                pXD[pidx] = Float32(cxd)
                if cutlass.const_expr(HL <= 12):
                    invden3 = cute.arch.rcp_approx(den3)
                    pDEN[pidx] = -invden3 if den3 > em else invden3
        cute.arch.barrier()

        if warp < HLH:
            zacc = Float64(0.0)
            dacc = Float64(0.0)
            if hmh != Float32(0.0):
                for pb in cutlass.range(0, npair, 32):
                    pu = pb + lane
                    if pu < npair:
                        pidx = (sb + pu) * HL + hgw
                        Pv = Float64(pP[pidx])
                        zacc = zacc + Pv
                        dacc = dacc + Pv * Float64(pDS[pidx])
            zacc = wsum(zacc)
            dacc = wsum(dacc)
            if lane == 0:
                rzn = Float64(0.0)
                if zacc > Float64(0.0):
                    rzn = Float64(1.0) / zacc
                s_rz[h] = rzn
                s_del[h] = dacc * rzn
        cute.arch.barrier()

        for it in cutlass.range(tid, npair * HLH, NT):
            pi = it // HLH
            h5 = it % HLH
            pidx = (sb + pi) * HL + hb0 + h5
            if s_hm[h5] != Float32(0.0):
                pv64 = Float64(pP[pidx]) * s_rz[h5]
                dS64 = pv64 * (Float64(pDS[pidx]) - s_del[h5])
                pP[pidx] = Float32(pv64)
                pDS[pidx] = Float32(dS64)
                pDX[pidx] = Float32(dS64 * Float64(pT[sp + pi]) * Float64(pXD[pidx]))
            else:
                pP[pidx] = Float32(0.0)
                pDS[pidx] = Float32(0.0)
                pDX[pidx] = Float32(0.0)
                pX[pidx] = Float32(0.0)
        cute.arch.barrier()

        dqa = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for c in cutlass.range_constexpr(4):
            dqa[c] = Float32(0.0)
        jn = cute.make_rmem_tensor(cute.make_layout(P3B), Int32)
        if gwarp:
            if hmh != Float32(0.0):
                if cutlass.const_expr(NWH == 1):
                    for gb in cutlass.range(0, npair, 32):
                        plb = gb + lane
                        pls = plb if plb < npair else gb
                        colb = (pCoR + pls).load()
                        dxb = (pDXR + pls * HL).load()
                        if plb >= npair:
                            dxb = Float32(0.0)
                        nb = npair - gb
                        if nb > Int32(32):
                            nb = Int32(32)
                        for g2 in cutlass.range(0, nb, 4):
                            kr = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                            dxs = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for u in cutlass.range_constexpr(4):
                                ju = cute.arch.shuffle_sync(colb, g2 + u)
                                dxs[u] = cute.arch.shuffle_sync(dxb, g2 + u)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            Float32,
                                            kR.toint() + Int64(ju) * Int64(sk_n * 4),
                                            mK.memspace,
                                            assumed_align=16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    kr[None, u],
                                )
                            for u in cutlass.range_constexpr(4):
                                for c in cutlass.range_constexpr(4):
                                    dqa[c] = dqa[c] + dxs[u] * kr[c, u]
                else:
                    jn = cute.make_rmem_tensor(cute.make_layout(P3B), Int32)
                    for u in cutlass.range_constexpr(P3B):
                        p0 = hsub * P3B + u
                        jn[u] = pCo[sp + (p0 if p0 < npair else 0)]
                    for g in cutlass.range(hsub * P3B, npair, P3B * NWH):
                        kr = cute.make_rmem_tensor(cute.make_layout((4, P3B)), Float32)
                        jc = cute.make_rmem_tensor(cute.make_layout(P3B), Int32)
                        for u in cutlass.range_constexpr(P3B):
                            jc[u] = jn[u]
                            pn = g + P3B * NWH + u
                            jn[u] = pCo[sp + (pn if pn < npair else g)]
                        for u in cutlass.range_constexpr(P3B):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mK, kbh + Int64(jc[u]) * Int64(sk_n), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                kr[None, u],
                            )
                        for u in cutlass.range_constexpr(P3B):
                            pu = g + u
                            pus = pu if pu < npair else g
                            dxv = pDX[(sb + pus) * HL + hgw] if pu < npair else Float32(0.0)
                            for c in cutlass.range_constexpr(4):
                                dqa[c] = dqa[c] + dxv * kr[c, u]

        if cutlass.const_expr(NWH == 1):
            if gwarp:
                for c in cutlass.range_constexpr(4):
                    st(mDq, dqb + c, Float32(scale) * dqa[c])
        else:
            if gwarp:
                for c in cutlass.range_constexpr(4):
                    s_dqp[(hsub * HLH + h) * DH_ + lane * 4 + c] = dqa[c]
            cute.arch.barrier()
            for it in cutlass.range(tid, HLH * DH_, NT):
                hq = it // DH_
                dq_ = it % DH_
                sacc = Float32(0.0)
                for sw in cutlass.range_constexpr(NWH):
                    sacc = sacc + s_dqp[(sw * HLH + hq) * DH_ + dq_]
                st(
                    mDq,
                    Int64(p) * Int64(sdq_p)
                    + Int64(hb0 + hq) * Int64(sdq_h)
                    + Int64(r) * Int64(sdq_n)
                    + Int64(dq_),
                    Float32(scale) * sacc,
                )

        NI6 = nslot * HLH
        for it0 in cutlass.range(tid, NI6, 2 * NT):
            f6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            t6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            q6v = cute.make_rmem_tensor(cute.make_layout(2), Int32)
            for uu in cutlass.range_constexpr(2):
                it = it0 + uu * NT
                its = it if it < NI6 else it0
                lv = its // HLH
                f6v[uu] = wG[(sp + lv) * 8 + 4]
                t6v[uu] = wG[(sp + lv) * 8 + 1]
                q6v[uu] = wSP[sp + lv]
            w6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            df6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            sd6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            pd6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            ps6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            pp6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            pg6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            for uu in cutlass.range_constexpr(2):
                it = it0 + uu * NT
                its = it if it < NI6 else it0
                lv = its // HLH
                h6 = hb0 + its % HLH
                slot = sb + lv
                pi_ = q6v[uu]
                pi = pi_ if pi_ >= Int32(0) else -pi_ - Int32(1)
                pidx = (sb + pi) * HL + h6
                w6v[uu] = Float32(0.0)
                df6v[uu] = Float32(0.0)
                sd6v[uu] = Float32(0.0)
                pd6v[uu] = Float32(1.0)
                ps6v[uu] = Float32(0.0)
                pp6v[uu] = Float32(0.0)
                pg6v[uu] = Float32(0.0)
                if f6v[uu] > Float32(0.5):
                    w6v[uu] = wW[slot * HL + h6]
                    df6v[uu] = wDf[slot * HL + h6]
                    sd6v[uu] = wSD[slot * HL + h6]
                    pd6v[uu] = pDEN[pidx]
                    ps6v[uu] = pDS[pidx]
                    pp6v[uu] = pP[pidx]
                    pg6v[uu] = pDDG[pidx]
            for uu in cutlass.range_constexpr(2):
                it = it0 + uu * NT
                if it < NI6:
                    lv = it // HLH
                    h6 = hb0 + it % HLH
                    slot = sb + lv
                    if f6v[uu] > Float32(0.5):
                        t6 = t6v[uu]
                        w6 = w6v[uu]
                        df6 = df6v[uu]
                        sd6 = sd6v[uu]
                        pden6 = pd6v[uu]
                        pds6 = ps6v[uu]
                        pp6 = pp6v[uu]
                        pddg6 = pg6v[uu]
                        if cutlass.const_expr(HL <= 12):
                            ind = Float32(1.0) if pden6 < Float32(0.0) else Float32(0.0)
                            invden6 = -pden6 if pden6 < Float32(0.0) else pden6
                            share = w6 * invden6
                        else:
                            ind = Float32(1.0) if pden6 > em else Float32(0.0)
                            share = w6 * cute.arch.rcp_approx(pden6)
                        dell = share * (pds6 * ind + pp6 * (df6 - pddg6))
                        draw = dell * t6 * sd6
                        wSD[slot * HL + h6] = share * pp6
                        wDell[slot * HL + h6] = dell
                        wDraw[slot * HL + h6] = draw
                    else:
                        wDraw[slot * HL + h6] = Float32(0.0)

        NG7 = NT // 64
        b7 = tid % 64
        lg7 = tid // 64
        acc7 = cute.make_rmem_tensor(cute.make_layout(HLH), Float32)
        for hh in cutlass.range_constexpr(HLH):
            acc7[hh] = Float32(0.0)
        g7 = Int64(p) * Int64(sgk_p) + Int64(b7)
        NPH = (CHSL * 21 + NT - 1) // NT
        NDR = (CHSL * HLH + NT - 1) // NT
        cute.arch.barrier()
        for cb in cutlass.range(0, nslot, CHSL):
            phv = cute.make_rmem_tensor(cute.make_layout(NPH), Float32)
            drv = cute.make_rmem_tensor(cute.make_layout(NDR), Float32)
            for k_ in cutlass.range_constexpr(NPH):
                e = tid + k_ * NT
                ls = e // 21
                f = e % 21
                lv = cb + ls
                v = Float32(0.0)
                if e < CHSL * 21 and lv < nslot:
                    if f < 20:
                        v = wY[(sp + lv) * 20 + f]
                    else:
                        v = wG[(sp + lv) * 8 + 4]
                phv[k_] = v
            for k_ in cutlass.range_constexpr(NDR):
                e = tid + k_ * NT
                lv = cb + e // HLH
                v = Float32(0.0)
                if e < CHSL * HLH and lv < nslot:
                    v = wDraw[(sb + lv) * HL + hb0 + e % HLH]
                drv[k_] = v
            jv = Int32(0)
            if tid < CHSL and cb + tid < nslot:
                jv = wCl[sp + cb + tid]
            cute.arch.barrier()
            for k_ in cutlass.range_constexpr(NPH):
                e = tid + k_ * NT
                if e < CHSL * 21:
                    s_ph[e] = phv[k_]
            for k_ in cutlass.range_constexpr(NDR):
                e = tid + k_ * NT
                if e < CHSL * HLH:
                    s_dr[e] = drv[k_]
            if tid < CHSL:
                s_cl[tid] = jv
            cute.arch.barrier()
            ncs = nslot - cb
            if ncs > CHSL:
                ncs = Int32(CHSL)
            S7 = (ncs + NG7 - 1) // NG7
            lo7 = lg7 * S7
            hi7 = lo7 + S7
            if hi7 > ncs:
                hi7 = ncs
            jp7 = Int32(-1)
            gkv = cute.make_rmem_tensor(cute.make_layout(HLH), Float32)
            for hh in cutlass.range_constexpr(HLH):
                gkv[hh] = Float32(0.0)
            for ls in cutlass.range(lo7, hi7):
                fl = s_ph[ls * 21 + 20]
                if fl > Float32(0.5):
                    jc7 = s_cl[ls]
                    ph = s_ph[ls * 21 + b7 // 16] * s_ph[ls * 21 + 4 + b7 % 16]
                    if jc7 != jp7:
                        jo = g7 + Int64(jc7) * Int64(sgk_n)
                        for hh in cutlass.range_constexpr(HLH):
                            gkv[hh] = ld(mGk, jo + Int64(hb0 + hh) * Int64(sgk_h))
                        jp7 = jc7
                    dph = Float32(0.0)
                    for hh in cutlass.range_constexpr(HLH):
                        tv = s_dr[ls * HLH + hh] * gkv[hh]
                        acc7[hh] = acc7[hh] + tv * ph
                        dph = dph + tv * s_gq[hh * GP + b7]
                    if cutlass.const_expr(WG):
                        if fl > Float32(1.5):
                            va = dph * s_ph[ls * 21 + b7 // 16]
                            va = va + cute.arch.shuffle_sync_bfly(va, offset=16)
                            vc = dph * s_ph[ls * 21 + 4 + b7 % 16]
                            for o in cutlass.range_constexpr(4):
                                vc = vc + cute.arch.shuffle_sync_bfly(vc, offset=8 >> o)
                            dpo = (sp + Int64(cb + ls)) * Int64(64)
                            if b7 % 32 < 16:
                                st(wDphi, dpo + Int64((b7 // 32) * 16 + b7 % 16), va)
                            if b7 % 16 == 0:
                                st(wDphi, dpo + Int64(32 + b7 // 16), vc)
        for hh in cutlass.range_constexpr(HLH):
            if acc7[hh] != Float32(0.0):
                atadd(mDgq, rowidx * (HL * NB_) + (hb0 + hh) * 64 + b7, acc7[hh])


NTG = 128
NRG = NTD // NTG


@cute.kernel
def k_pre16(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mDD: cute.Tensor,
    mHm: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mDnA: cute.Tensor,
    mDq: cute.Tensor,
    mDgq: cute.Tensor,
    mDpar: cute.Tensor,
    mDn: cute.Tensor,
    wG: cute.Tensor,
    wY: cute.Tensor,
    wW: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    wDell: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    pX: cute.Tensor,
    pXD: cute.Tensor,
    pP: cute.Tensor,
    pDS: cute.Tensor,
    pDX: cute.Tensor,
    pDEN: cute.Tensor,
    pDDG: cute.Tensor,
    wDf: cute.Tensor,
    pCo: cute.Tensor,
    pX64: cute.Tensor,
    wDphi: cute.Tensor,
    mCnt: cute.Tensor,
    wCl: cute.Tensor,
    wNs: cute.Tensor,
    mOff: cute.Tensor,
    mCur: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    mDposw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    wNp: cute.Tensor,
    RS: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    wDelD: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    scale: Float64,
    lc: Float32,
    cubic: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    WIDE: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    HLH = HL // HS
    NT = row_threads_half(HL, WIDE) if HS == 2 else row_threads(HL, WIDE)
    NW = NT // 32
    _NWH = NW // HLH
    PCM = HL <= 12
    _CHSL = 128 if HL >= 16 else CHS
    GP = 68
    tid, _, _ = cute.arch.thread_idx()
    lb_, _, _ = cute.arch.block_idx()
    nbt = Int32(NBLD) * (cute.arch.grid_dim()[0] // (Int32(HS) * NR + Int32(NBLD)))
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    _lane16 = lane % 16
    _rlo = lane // 16
    smem = cutlass.utils.SmemAllocator()
    s_gq = smem.allocate_tensor(Float32, cute.make_layout(HLH * GP), byte_alignment=16)
    s_dD = smem.allocate_tensor(Float32, cute.make_layout(HLH * 20), byte_alignment=16)
    s_np = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_w = smem.allocate_tensor(Int32, cute.make_layout(64), byte_alignment=16)
    s_nl = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)

    p = Int32(0)
    if lb_ < nbt:
        p = lb_ // Int32(NBLD)
        inv_build(
            mDisp,
            mDist,
            mCol,
            mCnt,
            mOff,
            mCur,
            mInvR,
            mInvL,
            mDpar,
            s_w,
            p,
            lb_ % Int32(NBLD),
            N,
            NR,
            C,
            Float32(2.0) * lc,
            mPar[0],
            NT,
            WP,
        )
    else:
        p = (lb_ - nbt) // (Int32(HS) * NR)
        r2 = (lb_ - nbt) % (Int32(HS) * NR)
        r = r2 // HS
        hf = r2 % HS
        hb0 = hf * HLH
        rowidx = Int64(p) * Int64(NR) + Int64(r)
        sb = rowidx * Int64(C)
        sp = (rowidx * Int64(HS) + Int64(hf)) * Int64(C)
        sp1 = (rowidx * Int64(HS) + Int64(hf)) * Int64(C + 1)
        c0 = mPar[0]
        a0 = mPar[1]
        b0 = mPar[2]
        m0 = mPar[3]
        dl = mPar[8]
        far = Float32(2.0) * lc
        _wsh = lc * Float32(0.25)
        _half = lc * Float32(0.125)
        em = Float32(0.0)
        if lane == 0:
            em = exp64s(Float64(m0))
        em = cute.arch.shuffle_sync(em, 0)

        for idx in cutlass.range(tid, HLH * 64, NT):
            mDgq[rowidx * (HL * NB_) + hb0 * 64 + idx] = Float32(0.0)
        NGQ = (HLH * 64 + NT - 1) // NT
        gqv = cute.make_rmem_tensor(cute.make_layout(NGQ), Float32)
        for k_ in cutlass.range_constexpr(NGQ):
            idx = tid + k_ * NT
            vq = Float32(0.0)
            if idx < HLH * 64:
                vq = ld(
                    mGq,
                    Int64(p) * Int64(sgq_p)
                    + Int64(r) * Int64(sgq_n)
                    + Int64(hb0 + idx // 64) * Int64(sgq_h)
                    + Int64(idx % 64),
                )
            gqv[k_] = vq
        NDDL = (HLH * NCH + NT - 1) // NT
        ddv = cute.make_rmem_tensor(cute.make_layout(NDDL), Float32)
        for k_ in cutlass.range_constexpr(NDDL):
            idx = tid + k_ * NT
            vd = Float32(0.0)
            if idx < HLH * NCH:
                vd = mDD[(rowidx * HL + hb0 + idx // NCH) * CD_ + idx % NCH]
            ddv[k_] = vd
        hdm = Float32(0.0)
        g4d = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        o4d = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for c in cutlass.range_constexpr(4):
            g4d[c] = Float32(0.0)
            o4d[c] = Float32(0.0)
        if warp < HLH:
            hdh0 = HL + hb0 + warp
            hdm = mHm[rowidx * H + hdh0]
            if hdm != Float32(0.0):
                gobd = (
                    Int64(p) * Int64(sgo_p)
                    + Int64(r) * Int64(sgo_n)
                    + Int64(hdh0) * Int64(sgo_h)
                    + Int64(lane * 4)
                )
                cute.autovec_copy(
                    cute.make_tensor(gptr(mGo, gobd, Float32, 16), cute.make_layout(4)), g4d
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mO32,
                            ((rowidx * Int64(H) + Int64(hdh0)) * Int64(DH_) + Int64(lane * 4)),
                            Float32,
                            16,
                        ),
                        cute.make_layout(4),
                    ),
                    o4d,
                )

        rdl64 = Float64(1.0) / Float64(dl)
        half64 = Float64(lc) * Float64(0.125)
        rhalf64 = Float64(1.0) / half64
        lmax = Int32(0)
        nraw = C
        if cutlass.const_expr(WG):
            if warp == 0:
                nr0 = C
                wgo = Int32(1)
                for base in cutlass.range(0, C, 128):
                    if wgo != Int32(0):
                        dv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for k4 in cutlass.range_constexpr(4):
                            l0 = base + k4 * 32 + lane
                            ls0 = l0 if l0 < C else Int32(0)
                            dv4[k4] = mDist[sb + ls0]
                        for k4 in cutlass.range_constexpr(4):
                            if wgo != Int32(0):
                                l0 = base + k4 * 32 + lane
                                live0 = (l0 < C) and (dv4[k4] < far)
                                dm0 = cute.arch.vote_ballot_sync(not live0)
                                if dm0 != Int32(0):
                                    low0 = dm0 & -dm0
                                    nr0 = base + k4 * 32 + Int32(31) - Int32(cute.arch.clz(low0))
                                    wgo = Int32(0)
                if lane == 0:
                    s_np[2] = nr0
            cute.arch.barrier()
            nraw = s_np[2]
        if cutlass.const_expr(PCM):
            if warp == NW - 1:
                npr = Int32(0)
                lastcol = Int32(-1)
                lastinw = Int32(-1)
                for base in cutlass.range(0, nraw, 32):
                    lv = base + lane
                    lvc = lv < nraw
                    lsafe = lv if lvc else Int32(0)
                    inwc, nsc, rxc, ryc, rzc, d2c = slot_inw(mDisp, mDist, sb + lsafe, far, c0)
                    inwl = lvc and inwc
                    col = Int32(-1)
                    if inwl:
                        col = mCol[sb + lsafe]
                    bal = cute.arch.vote_ballot_sync(inwl)
                    lowm = bal & ((Int32(1) << lane) - Int32(1))
                    pl = Int32(31) - Int32(cute.arch.clz(lowm)) if lowm != Int32(0) else lane
                    pc = cute.arch.shuffle_sync(col, pl)
                    prevcol = pc if lowm != Int32(0) else lastcol
                    start = inwl and (col != prevcol)
                    smask = cute.arch.vote_ballot_sync(start)
                    incl = Int32(cute.arch.popc(smask & ((Int32(2) << lane) - Int32(1))))
                    pidx = npr + incl - Int32(1)
                    if lvc:
                        wSP[sp + lv] = (pidx if start else -pidx - Int32(1)) if inwl else Int32(0)
                    if start:
                        pSt[sp1 + pidx] = lv
                        pCo[sp + pidx] = col
                    npr = npr + Int32(cute.arch.popc(smask))
                    hl = Int32(31) - Int32(cute.arch.clz(bal)) if bal != Int32(0) else Int32(0)
                    lc_ = cute.arch.shuffle_sync(col, hl)
                    if bal != Int32(0):
                        lastcol = lc_
                        lastinw = base + hl
                if lane == 0:
                    s_np[0] = npr
                    if hf == Int32(0):
                        wNp[rowidx] = npr
                    s_np[1] = lastinw + 1
                    pSt[sp1 + npr] = lastinw + 1
                    if hf == Int32(0):
                        wNs[rowidx] = lastinw + 1
        for lv in cutlass.range(tid, nraw, NT):
            slot = sb + lv
            ws = sp + lv
            dist = mDist[slot]
            live = dist < far
            nonself = dist > Float32(0.0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            colv = Int32(0)
            if live:
                rx = mDisp[slot * 3 + 0]
                ry = mDisp[slot * 3 + 1]
                rz = mDisp[slot * 3 + 2]
                colv = mCol[slot]
            d2 = Float64(rx) * Float64(rx) + Float64(ry) * Float64(ry) + Float64(rz) * Float64(rz)
            if not nonself:
                d2 = Float64(0.0)
            inw = live and (d2 < Float64(c0) * Float64(c0))
            if inw:
                lmax = lv + 1
                d = cute.math.sqrt(d2) if nonself else Float64(0.0)
                env, edd, edc_, eda_, edb_ = env_fn64(d, Float64(c0), Float64(a0), Float64(b0))
                t, tp = taper_fn64r(d, Float64(c0), rdl64)
                wG[ws * 8 + 0] = Float32(d)
                wG[ws * 8 + 1] = Float32(t)
                wG[ws * 8 + 2] = Float32(tp)
                wG[ws * 8 + 3] = Float32(env)
                wG[ws * 8 + 4] = Float32(2.0) if Float32(d) > Float32(0.0) else Float32(1.0)
                wG[ws * 8 + 5] = rx
                wG[ws * 8 + 6] = ry
                wG[ws * 8 + 7] = rz
                dm = d if d > Float64(1e-6) else Float64(1e-6)
                rdm = Float64(1.0) / dm
                ux = Float32(-Float64(rx) * rdm)
                uy = Float32(-Float64(ry) * rdm)
                uz = Float32(-Float64(rz) * rdm)
                yy = real_sh(ux, uy, uz)
                for a in cutlass.range_constexpr(16):
                    wY[ws * 20 + 4 + a] = yy[a]
                for rr in cutlass.range_constexpr(4):
                    zz = (d - half64 * Float64(1 + 2 * rr)) * rhalf64
                    wY[ws * 20 + rr] = cute.math.exp(
                        Float32(Float64(-0.5) * zz * zz), fastmath=True
                    )
            else:
                wG[ws * 8 + 4] = Float32(0.0)
                if live:
                    for c in cutlass.range_constexpr(8):
                        if cutlass.const_expr(c != 4):
                            wG[ws * 8 + c] = Float32(0.0)
                    for c in cutlass.range_constexpr(20):
                        wY[ws * 20 + c] = Float32(0.0)
            wCl[ws] = colv if inw else Int32(-1)
            if cutlass.const_expr(not WG):
                if hf == Int32(0):
                    mDn[slot * 3 + 0] = mDnA[slot * 3 + 0]
                    mDn[slot * 3 + 1] = mDnA[slot * 3 + 1]
                    mDn[slot * 3 + 2] = mDnA[slot * 3 + 2]
        for o in cutlass.range_constexpr(5):
            olm = cute.arch.shuffle_sync_bfly(lmax, offset=16 >> o)
            lmax = olm if olm > lmax else lmax
        if lane == 0:
            s_nl[warp] = lmax

        for k_ in cutlass.range_constexpr(NGQ):
            idx = tid + k_ * NT
            if idx < HLH * 64:
                s_gq[(idx // 64) * GP + idx % 64] = gqv[k_]
        for k_ in cutlass.range_constexpr(NDDL):
            idx = tid + k_ * NT
            if idx < HLH * NCH:
                s_dD[(idx // NCH) * 20 + idx % NCH] = ddv[k_]
        if warp < HLH:
            prt = Float32(0.0)
            if hdm != Float32(0.0):
                for c in cutlass.range_constexpr(4):
                    prt = prt + g4d[c] * o4d[c]
                prt = wsum(prt)
            if lane == 0:
                wDelD[(p * (H - HL) + hb0 + warp) * NR + r] = prt

        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for c in cutlass.range_constexpr(4):
            z4[c] = Float32(0.0)
        for idx in cutlass.range(tid, HLH * 32, NT):
            hz = hb0 + idx // 32
            d4 = idx % 32
            offz = (
                Int64(p) * Int64(sdq_p)
                + Int64(HL + hz) * Int64(sdq_h)
                + Int64(r) * Int64(sdq_n)
                + Int64(d4 * 4)
            )
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDq, offz, Float32, 16), cute.make_layout(4))
            )
        for jz in cutlass.range(r, N, NR):
            if tid < 3 and hf == Int32(0):
                mDposw[(p * N + jz) * 3 + tid] = Float32(0.0)
            if RS > Int32(1):
                for idx in cutlass.range(tid, HLH * 32, NT):
                    hz = hb0 + idx // 32
                    d4 = idx % 32
                    ok = (
                        Int64(p) * Int64(sdk_p)
                        + Int64(HL + hz) * Int64(sdk_h)
                        + Int64(jz) * Int64(sdk_n)
                        + Int64(d4 * 4)
                    )
                    ov = (
                        Int64(p) * Int64(sdv_p)
                        + Int64(HL + hz) * Int64(sdv_h)
                        + Int64(jz) * Int64(sdv_n)
                        + Int64(d4 * 4)
                    )
                    cute.autovec_copy(
                        z4, cute.make_tensor(gptr(mDk, ok, Float32, 16), cute.make_layout(4))
                    )
                    cute.autovec_copy(
                        z4, cute.make_tensor(gptr(mDv, ov, Float32, 16), cute.make_layout(4))
                    )
        cute.arch.barrier()
        nlive = Int32(0)
        for w_ in cutlass.range_constexpr(NW):
            nlw = s_nl[w_]
            nlive = nlw if nlw > nlive else nlive

        if cutlass.const_expr(not PCM):
            if warp == 0:
                npr = Int32(0)
                lastcol = Int32(-1)
                lastinw = Int32(-1)
                for base in cutlass.range(0, nlive, 32):
                    lv = base + lane
                    lsafe = lv if lv < nlive else Int32(0)
                    clc = wCl[sp + lsafe]
                    inwl = (lv < nlive) and (clc >= Int32(0))
                    col = clc if inwl else Int32(-1)
                    bal = cute.arch.vote_ballot_sync(inwl)
                    lowm = bal & ((Int32(1) << lane) - Int32(1))
                    pl = Int32(31) - Int32(cute.arch.clz(lowm)) if lowm != Int32(0) else lane
                    pc = cute.arch.shuffle_sync(col, pl)
                    prevcol = pc if lowm != Int32(0) else lastcol
                    start = inwl and (col != prevcol)
                    smask = cute.arch.vote_ballot_sync(start)
                    incl = Int32(cute.arch.popc(smask & ((Int32(2) << lane) - Int32(1))))
                    pidx = npr + incl - Int32(1)
                    if lv < nlive:
                        wSP[sp + lv] = (pidx if start else -pidx - Int32(1)) if inwl else Int32(0)
                    if start:
                        pSt[sp1 + pidx] = lv
                        pCo[sp + pidx] = col
                    npr = npr + Int32(cute.arch.popc(smask))
                    hl = Int32(31) - Int32(cute.arch.clz(bal)) if bal != Int32(0) else Int32(0)
                    lc_ = cute.arch.shuffle_sync(col, hl)
                    if bal != Int32(0):
                        lastcol = lc_
                        lastinw = base + hl
                if lane == 0:
                    s_np[0] = npr
                    if hf == Int32(0):
                        wNp[rowidx] = npr
                    s_np[1] = lastinw + 1
                    pSt[sp1 + npr] = lastinw + 1
                    if hf == Int32(0):
                        wNs[rowidx] = lastinw + 1
            else:
                if cutlass.const_expr(HL <= 4):
                    for it in cutlass.range(tid - 32, nlive * HLH, NT - 32):
                        lv = it // HLH
                        h = it % HLH
                        hg = hb0 + h
                        slot = sb + lv
                        ws = sp + lv
                        j = wCl[ws]
                        if j >= Int32(0):
                            env = wG[ws * 8 + 3]
                            t = wG[ws * 8 + 1]
                            shv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            yv = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                            for e in cutlass.range_constexpr(4):
                                shv[e] = wY[ws * 20 + e]
                            for e in cutlass.range_constexpr(16):
                                yv[e] = wY[ws * 20 + 4 + e]
                            gkb = (
                                Int64(p) * Int64(sgk_p)
                                + Int64(j) * Int64(sgk_n)
                                + Int64(hg) * Int64(sgk_h)
                            )
                            racc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for e in cutlass.range_constexpr(4):
                                racc[e] = Float32(0.0)
                            for b4 in cutlass.range_constexpr(16):
                                g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(mGk, gkb + Int64(b4 * 4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    g4,
                                )
                                for e in cutlass.range_constexpr(4):
                                    b = b4 * 4 + e
                                    racc[e] = racc[e] + (s_gq[h * GP + b] * g4[e]) * (
                                        shv[b // 16] * yv[b % 16]
                                    )
                            raw = (racc[0] + racc[1]) + (racc[2] + racc[3])
                            sat, satd = gate_fn_c(raw)
                            ell = m0 * (Float32(1.0) - env) + t * sat
                            wW[slot * HL + hg] = cute.math.exp2(
                                ell * Float32(1.4426950408889634), approx=True, ftz=True
                            )
                            wS[slot * HL + hg] = sat
                            wSD[slot * HL + hg] = satd
                            wDf[slot * HL + hg] = mono_dot_s(
                                s_dD,
                                h * 20,
                                -wG[ws * 8 + 5],
                                -wG[ws * 8 + 6],
                                -wG[ws * 8 + 7],
                                cubic,
                            )
                else:
                    NHP = HLH // 2
                    LNV = _log2ceil(NHP)
                    NV = 1 << LNV
                    hw = lane // 16
                    l16 = lane % 16
                    gb0 = l16 * 4
                    l1 = warp - 1
                    jn = wCl[sp + (l1 if l1 < nlive else 0)]
                    for lv in cutlass.range(warp - 1, nlive, NW - 1):
                        slot = sb + lv
                        ws = sp + lv
                        j = jn
                        ln = lv + NW - 1
                        jn = wCl[sp + (ln if ln < nlive else lv)]
                        if j >= Int32(0):
                            env = wG[ws * 8 + 3]
                            t = wG[ws * 8 + 1]
                            mrx = -wG[ws * 8 + 5]
                            mry = -wG[ws * 8 + 6]
                            mrz = -wG[ws * 8 + 7]
                            shv = wY[ws * 20 + l16 // 4]
                            yv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for e in cutlass.range_constexpr(4):
                                yv[e] = wY[ws * 20 + 4 + (l16 % 4) * 4 + e]
                            gkb = Int64(p) * Int64(sgk_p) + Int64(j) * Int64(sgk_n) + Int64(gb0)
                            g4 = cute.make_rmem_tensor(cute.make_layout((4, NHP)), Float32)
                            for k_ in cutlass.range_constexpr(NHP):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(
                                            mGk,
                                            gkb + Int64(hb0 + 2 * k_ + hw) * Int64(sgk_h),
                                            Float32,
                                            16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    g4[None, k_],
                                )
                            part = cute.make_rmem_tensor(cute.make_layout(NHP), Float32)
                            for k_ in cutlass.range_constexpr(NHP):
                                hk = 2 * k_ + hw
                                acc_ = Float32(0.0)
                                for e in cutlass.range_constexpr(4):
                                    acc_ = acc_ + (s_gq[hk * GP + gb0 + e] * g4[e, k_]) * (
                                        shv * yv[e]
                                    )
                                part[k_] = acc_
                            if cutlass.const_expr(HLH <= 12):
                                for k_ in cutlass.range_constexpr(NHP):
                                    v_ = part[k_]
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=8)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=4)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=2)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=1)
                                    part[k_] = v_
                                vix = l16
                                okv = l16 < NHP
                                raw32 = part[0]
                                for k_ in cutlass.range_constexpr(1, NHP):
                                    raw32 = part[k_] if l16 == k_ else raw32
                            else:
                                vt = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
                                for k_ in cutlass.range_constexpr(NV):
                                    if cutlass.const_expr(k_ < NHP):
                                        vt[k_] = part[k_]
                                    else:
                                        vt[k_] = Float32(0.0)
                                for lev in cutlass.range_constexpr(4):
                                    off_ = 8 >> lev
                                    cnt = NV >> lev
                                    if cutlass.const_expr(cnt > 1):
                                        hv = cnt // 2
                                        hbit = (l16 >> (3 - lev)) & 1
                                        for i_ in cutlass.range_constexpr(hv):
                                            snd = vt[i_] if hbit != 0 else vt[i_ + hv]
                                            kep = vt[i_ + hv] if hbit != 0 else vt[i_]
                                            vt[i_] = kep + cute.arch.shuffle_sync_bfly(
                                                snd, offset=off_
                                            )
                                    else:
                                        vt[0] = vt[0] + cute.arch.shuffle_sync_bfly(
                                            vt[0], offset=off_
                                        )
                                vix = l16 >> (4 - LNV)
                                okv = ((l16 & ((1 << (4 - LNV)) - 1)) == 0) and (vix < NHP)
                                raw32 = vt[0]
                            if okv:
                                h = 2 * vix + hw
                                hg = hb0 + h
                                sat, satd = gate_fn_c(raw32)
                                ell = m0 * (Float32(1.0) - env) + t * sat
                                wW[slot * HL + hg] = cute.math.exp2(
                                    ell * Float32(1.4426950408889634), approx=True, ftz=True
                                )
                                wS[slot * HL + hg] = sat
                                wSD[slot * HL + hg] = satd
                                wDf[slot * HL + hg] = mono_dot_s(s_dD, h * 20, mrx, mry, mrz, cubic)
        else:
            if cutlass.const_expr(HL <= 4):
                for it in cutlass.range(tid, nlive * HLH, NT):
                    lv = it // HLH
                    h = it % HLH
                    hg = hb0 + h
                    slot = sb + lv
                    ws = sp + lv
                    j = wCl[ws]
                    if j >= Int32(0):
                        env = wG[ws * 8 + 3]
                        t = wG[ws * 8 + 1]
                        shv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        yv = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        for e in cutlass.range_constexpr(4):
                            shv[e] = wY[ws * 20 + e]
                        for e in cutlass.range_constexpr(16):
                            yv[e] = wY[ws * 20 + 4 + e]
                        gkb = (
                            Int64(p) * Int64(sgk_p)
                            + Int64(j) * Int64(sgk_n)
                            + Int64(hg) * Int64(sgk_h)
                        )
                        racc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e in cutlass.range_constexpr(4):
                            racc[e] = Float32(0.0)
                        for b4 in cutlass.range_constexpr(16):
                            g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mGk, gkb + Int64(b4 * 4), Float32, 16), cute.make_layout(4)
                                ),
                                g4,
                            )
                            for e in cutlass.range_constexpr(4):
                                b = b4 * 4 + e
                                racc[e] = racc[e] + (s_gq[h * GP + b] * g4[e]) * (
                                    shv[b // 16] * yv[b % 16]
                                )
                        raw = (racc[0] + racc[1]) + (racc[2] + racc[3])
                        sat, satd = gate_fn_c(raw)
                        ell = m0 * (Float32(1.0) - env) + t * sat
                        wW[slot * HL + hg] = cute.math.exp2(
                            ell * Float32(1.4426950408889634), approx=True, ftz=True
                        )
                        wS[slot * HL + hg] = sat
                        wSD[slot * HL + hg] = satd
                        wDf[slot * HL + hg] = mono_dot_s(
                            s_dD, h * 20, -wG[ws * 8 + 5], -wG[ws * 8 + 6], -wG[ws * 8 + 7], cubic
                        )
            else:
                NHP = HLH // 2
                LNV = _log2ceil(NHP)
                NV = 1 << LNV
                hw = lane // 16
                l16 = lane % 16
                gb0 = l16 * 4
                l1 = warp
                jnb = wCl[sp + (l1 if l1 < nlive else 0)]
                for lv in cutlass.range(warp, nlive, NW):
                    slot = sb + lv
                    ws = sp + lv
                    j = jnb
                    ln = lv + NW
                    jnb = wCl[sp + (ln if ln < nlive else lv)]
                    if j >= Int32(0):
                        env = wG[ws * 8 + 3]
                        t = wG[ws * 8 + 1]
                        mrx = -wG[ws * 8 + 5]
                        mry = -wG[ws * 8 + 6]
                        mrz = -wG[ws * 8 + 7]
                        shv = wY[ws * 20 + l16 // 4]
                        yv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e in cutlass.range_constexpr(4):
                            yv[e] = wY[ws * 20 + 4 + (l16 % 4) * 4 + e]
                        gkb = Int64(p) * Int64(sgk_p) + Int64(j) * Int64(sgk_n) + Int64(gb0)
                        g4 = cute.make_rmem_tensor(cute.make_layout((4, NHP)), Float32)
                        for k_ in cutlass.range_constexpr(NHP):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(
                                        mGk,
                                        gkb + Int64(hb0 + 2 * k_ + hw) * Int64(sgk_h),
                                        Float32,
                                        16,
                                    ),
                                    cute.make_layout(4),
                                ),
                                g4[None, k_],
                            )
                        part = cute.make_rmem_tensor(cute.make_layout(NHP), Float32)
                        for k_ in cutlass.range_constexpr(NHP):
                            hk = 2 * k_ + hw
                            acc_ = Float32(0.0)
                            for e in cutlass.range_constexpr(4):
                                acc_ = acc_ + (s_gq[hk * GP + gb0 + e] * g4[e, k_]) * (shv * yv[e])
                            part[k_] = acc_
                        if cutlass.const_expr(HLH <= 12):
                            for k_ in cutlass.range_constexpr(NHP):
                                v_ = part[k_]
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=8)
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=4)
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=2)
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=1)
                                part[k_] = v_
                            vix = l16
                            okv = l16 < NHP
                            raw32 = part[0]
                            for k_ in cutlass.range_constexpr(1, NHP):
                                raw32 = part[k_] if l16 == k_ else raw32
                        else:
                            vt = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
                            for k_ in cutlass.range_constexpr(NV):
                                if cutlass.const_expr(k_ < NHP):
                                    vt[k_] = part[k_]
                                else:
                                    vt[k_] = Float32(0.0)
                            for lev in cutlass.range_constexpr(4):
                                off_ = 8 >> lev
                                cnt = NV >> lev
                                if cutlass.const_expr(cnt > 1):
                                    hv = cnt // 2
                                    hbit = (l16 >> (3 - lev)) & 1
                                    for i_ in cutlass.range_constexpr(hv):
                                        snd = vt[i_] if hbit != 0 else vt[i_ + hv]
                                        kep = vt[i_ + hv] if hbit != 0 else vt[i_]
                                        vt[i_] = kep + cute.arch.shuffle_sync_bfly(snd, offset=off_)
                                else:
                                    vt[0] = vt[0] + cute.arch.shuffle_sync_bfly(vt[0], offset=off_)
                            vix = l16 >> (4 - LNV)
                            okv = ((l16 & ((1 << (4 - LNV)) - 1)) == 0) and (vix < NHP)
                            raw32 = vt[0]
                        if okv:
                            h = 2 * vix + hw
                            hg = hb0 + h
                            sat, satd = gate_fn_c(raw32)
                            ell = m0 * (Float32(1.0) - env) + t * sat
                            wW[slot * HL + hg] = cute.math.exp2(
                                ell * Float32(1.4426950408889634), approx=True, ftz=True
                            )
                            wS[slot * HL + hg] = sat
                            wSD[slot * HL + hg] = satd
                            wDf[slot * HL + hg] = mono_dot_s(s_dD, h * 20, mrx, mry, mrz, cubic)
        cute.arch.barrier()
        npair = s_np[0]
        _nslot = s_np[1]

        for it in cutlass.range(tid, npair * HLH, NT):
            pi = it // HLH
            h = it % HLH
            hg = hb0 + h
            s0 = pSt[sp1 + pi]
            s1 = pSt[sp1 + pi + 1]
            slot0 = sb + s0
            t0 = wG[(sp + s0) * 8 + 1]
            w0 = wW[slot0 * HL + hg]
            df0 = wDf[slot0 * HL + hg]
            den = w0
            num = w0 * df0
            T = t0
            nc = Float32(1.0)
            for kk in cutlass.range(s0 + 1, s1):
                slot = sb + kk
                fl2 = wG[(sp + kk) * 8 + 4]
                if fl2 > Float32(0.5):
                    t = wG[(sp + kk) * 8 + 1]
                    w = wW[slot * HL + hg]
                    df2 = wDf[slot * HL + hg]
                    ncn = nc + Float32(1.0) if t == T else (Float32(1.0) if t > T else nc)
                    nc = ncn
                    T = cute.arch.fmax(T, t)
                    den = den + w
                    num = num + w * df2
            pidx = sb * HL + Int64(hg) * Int64(C) + Int64(pi)
            pDEN[pidx] = den
            pDDG[pidx] = num / den
            if h == 0:
                pT[sp + pi] = T
                pNc[sp + pi] = nc


RBA = 21
NTA = RBA * 32
P3BA = 4


@cute.jit
def mid_st1_16(
    pi,
    npr,
    act,
    sb,
    h,
    C,
    em,
    lse,
    scale,
    pDEN: cute.Tensor,
    pX64: cute.Tensor,
    pT: cute.Tensor,
    pDS: cute.Tensor,
    pDDG: cute.Tensor,
    pP: cute.Tensor,
    pX: cute.Tensor,
    pXD: cute.Tensor,
    HL: cutlass.Constexpr[int],
):
    za = Float64(0.0)
    da = Float64(0.0)
    if pi < npr and act:
        pidx = sb * Int64(HL) + Int64(h) * Int64(C) + Int64(pi)
        den3 = pDEN[pidx]
        cx, cxd = cap_fn64(Float64(pX64[pidx]) * scale)
        z = (
            Float64(pT[sb + Int64(pi)]) * cx
            + Float64(cute.math.log(cute.arch.fmax(den3, em), fastmath=True))
            - Float64(lse)
        )
        Pv = cute.math.exp(Float32(z), fastmath=True)
        dsv = pDS[pidx] + pDDG[pidx]
        pP[pidx] = Pv
        pDS[pidx] = dsv
        pX[pidx] = Float32(cx)
        pXD[pidx] = Float32(cxd)
        invden3 = cute.arch.rcp_approx(den3)
        pDEN[pidx] = -invden3 if den3 > em else invden3
        za = Float64(Pv)
        da = Float64(Pv) * Float64(dsv)
    return za, da


@cute.jit
def mid_st2_16(
    pi,
    npr,
    act,
    sb,
    h,
    C,
    rzn,
    dlt,
    pP: cute.Tensor,
    pDS: cute.Tensor,
    pDX: cute.Tensor,
    pX: cute.Tensor,
    pXD: cute.Tensor,
    pT: cute.Tensor,
    HL: cutlass.Constexpr[int],
):
    if pi < npr:
        pidx = sb * Int64(HL) + Int64(h) * Int64(C) + Int64(pi)
        if act:
            pv64 = Float64(pP[pidx]) * rzn
            dS64 = pv64 * (Float64(pDS[pidx]) - dlt)
            pP[pidx] = Float32(pv64)
            pDS[pidx] = Float32(dS64)
            pDX[pidx] = Float32(dS64 * Float64(pT[sb + Int64(pi)]) * Float64(pXD[pidx]))
        else:
            pP[pidx] = Float32(0.0)
            pDS[pidx] = Float32(0.0)
            pDX[pidx] = Float32(0.0)
            pX[pidx] = Float32(0.0)


@cute.kernel
def k_att16(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mPar: cute.Tensor,
    pCo: cute.Tensor,
    wNp: cute.Tensor,
    pDEN: cute.Tensor,
    pDDG: cute.Tensor,
    pT: cute.Tensor,
    pX64: cute.Tensor,
    pDS: cute.Tensor,
    pP: cute.Tensor,
    pDX: cute.Tensor,
    pX: cute.Tensor,
    pXD: cute.Tensor,
    mDq: cute.Tensor,
    NR: Int32,
    C: Int32,
    NRB: Int32,
    scale: Float64,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
):
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    h, rb, p = cute.arch.block_idx()
    m0 = mPar[3]
    em = Float32(0.0)
    if lane == 0:
        em = exp64s(Float64(m0))
    em = cute.arch.shuffle_sync(em, 0)
    r = rb * RBA + warp
    rok = r < NR
    rs = r if rok else Int32(0)
    rowidx = Int64(p) * Int64(NR) + Int64(rs)
    sb = rowidx * Int64(C)
    pb0 = sb * Int64(HL) + Int64(h) * Int64(C)
    npr = Int32(0)
    hmx = Float32(0.0)
    if rok:
        npr = wNp[rowidx]
        hmx = mHm[rowidx * Int64(H) + Int64(h)]
    lse = mLse[(Int64(p) * Int64(H) + Int64(h)) * Int64(NR) + Int64(rs)]
    act = rok and hmx != Float32(0.0)
    npa = npr if act else Int32(0)
    kbh = Int64(p) * Int64(sk_p) + Int64(h) * Int64(sk_h) + Int64(lane * 4)
    vbh = Int64(p) * Int64(sv_p) + Int64(h) * Int64(sv_h) + Int64(lane * 4)
    pCoR = pCo.iterator + sb
    pX64R = pX64.iterator + pb0
    pDSR = pDS.iterator + pb0
    pDXR = pDX.iterator + pb0
    kR = mK.iterator + kbh
    vR = mV.iterator + vbh
    qr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    gr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for c in cutlass.range_constexpr(4):
        qr[c] = Float32(0.0)
        gr[c] = Float32(0.0)
    if act:
        cute.autovec_copy(
            cute.make_tensor(
                gptr(
                    mQ,
                    Int64(p) * Int64(sq_p)
                    + Int64(h) * Int64(sq_h)
                    + Int64(rs) * Int64(sq_n)
                    + Int64(lane * 4),
                    Float32,
                    16,
                ),
                cute.make_layout(4),
            ),
            qr,
        )
        cute.autovec_copy(
            cute.make_tensor(
                gptr(
                    mGo,
                    Int64(p) * Int64(sgo_p)
                    + Int64(rs) * Int64(sgo_n)
                    + Int64(h) * Int64(sgo_h)
                    + Int64(lane * 4),
                    Float32,
                    16,
                ),
                cute.make_layout(4),
            ),
            gr,
        )
    for gb in cutlass.range(0, npa, 32):
        plb = gb + lane
        colb = (pCoR + (plb if plb < npa else gb)).load()
        nb = npa - gb
        if nb > Int32(32):
            nb = Int32(32)
        for g2 in cutlass.range(0, nb, P3BA):
            kr = cute.make_rmem_tensor(cute.make_layout((4, P3BA)), Float32)
            vr = cute.make_rmem_tensor(cute.make_layout((4, P3BA)), Float32)
            for u in cutlass.range_constexpr(P3BA):
                ju = cute.arch.shuffle_sync(colb, g2 + u)
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            kR.toint() + Int64(ju) * Int64(sk_n * 4),
                            mK.memspace,
                            assumed_align=16,
                        ),
                        cute.make_layout(4),
                    ),
                    kr[None, u],
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            vR.toint() + Int64(ju) * Int64(sv_n * 4),
                            mV.memspace,
                            assumed_align=16,
                        ),
                        cute.make_layout(4),
                    ),
                    vr[None, u],
                )
            vv = cute.make_rmem_tensor(cute.make_layout(2 * P3BA), Float32)
            for u in cutlass.range_constexpr(P3BA):
                xp = Float32(0.0)
                dp_ = Float32(0.0)
                for c in cutlass.range_constexpr(4):
                    xp = xp + qr[c] * kr[c, u]
                    dp_ = dp_ + gr[c] * vr[c, u]
                vv[u] = xp
                vv[P3BA + u] = dp_
            hb4 = (lane >> 4) & 1
            for i in cutlass.range_constexpr(4):
                snd = vv[i] if hb4 != 0 else vv[i + 4]
                kep = vv[i + 4] if hb4 != 0 else vv[i]
                vv[i] = kep + cute.arch.shuffle_sync_bfly(snd, offset=16)
            hb3 = (lane >> 3) & 1
            for i in cutlass.range_constexpr(2):
                snd = vv[i] if hb3 != 0 else vv[i + 2]
                kep = vv[i + 2] if hb3 != 0 else vv[i]
                vv[i] = kep + cute.arch.shuffle_sync_bfly(snd, offset=8)
            hb2 = (lane >> 2) & 1
            snd = vv[0] if hb2 != 0 else vv[1]
            kep = vv[1] if hb2 != 0 else vv[0]
            tot = kep + cute.arch.shuffle_sync_bfly(snd, offset=4)
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
            vidx = hb4 * 4 + hb3 * 2 + hb2
            pu = gb + g2 + (vidx & 3)
            if (lane & 3) == 0 and pu < npa:
                if vidx < 4:
                    (pX64R + pu).store(tot)
                else:
                    (pDSR + pu).store(tot)
    cute.arch.sync_warp()
    zacc = Float64(0.0)
    dacc = Float64(0.0)
    for pb in cutlass.range(0, npr, 32):
        za, da = mid_st1_16(
            pb + lane,
            npr,
            act,
            sb,
            h,
            C,
            em,
            lse,
            scale,
            pDEN,
            pX64,
            pT,
            pDS,
            pDDG,
            pP,
            pX,
            pXD,
            HL,
        )
        zacc = zacc + za
        dacc = dacc + da
    zacc = wsum(zacc)
    dacc = wsum(dacc)
    rzn = Float64(0.0)
    if lane == 0 and zacc > Float64(0.0):
        rzn = Float64(1.0) / zacc
    rzn = cute.arch.shuffle_sync(rzn, 0)
    dlt = dacc * rzn
    for pb in cutlass.range(0, npr, 32):
        mid_st2_16(pb + lane, npr, act, sb, h, C, rzn, dlt, pP, pDS, pDX, pX, pXD, pT, HL)
    cute.arch.sync_warp()
    dqa = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for c in cutlass.range_constexpr(4):
        dqa[c] = Float32(0.0)
    for gb in cutlass.range(0, npa, 32):
        plb = gb + lane
        pls = plb if plb < npa else gb
        colb = (pCoR + pls).load()
        dxb = (pDXR + pls).load()
        if plb >= npa:
            dxb = Float32(0.0)
        nb = npa - gb
        if nb > Int32(32):
            nb = Int32(32)
        for g2 in cutlass.range(0, nb, P3BA):
            kr = cute.make_rmem_tensor(cute.make_layout((4, P3BA)), Float32)
            dxs = cute.make_rmem_tensor(cute.make_layout(P3BA), Float32)
            for u in cutlass.range_constexpr(P3BA):
                ju = cute.arch.shuffle_sync(colb, g2 + u)
                dxs[u] = cute.arch.shuffle_sync(dxb, g2 + u)
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            kR.toint() + Int64(ju) * Int64(sk_n * 4),
                            mK.memspace,
                            assumed_align=16,
                        ),
                        cute.make_layout(4),
                    ),
                    kr[None, u],
                )
            for u in cutlass.range_constexpr(P3BA):
                for c in cutlass.range_constexpr(4):
                    dqa[c] = dqa[c] + dxs[u] * kr[c, u]
    if rok:
        dqb = (
            Int64(p) * Int64(sdq_p)
            + Int64(h) * Int64(sdq_h)
            + Int64(r) * Int64(sdq_n)
            + Int64(lane * 4)
        )
        for c in cutlass.range_constexpr(4):
            st(mDq, dqb + Int64(c), Float32(scale) * dqa[c])


@cute.kernel
def k_post16(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDgq: cute.Tensor,
    wG: cute.Tensor,
    wY: cute.Tensor,
    wDraw: cute.Tensor,
    wCl: cute.Tensor,
    wNs: cute.Tensor,
    wDphi: cute.Tensor,
    wSP: cute.Tensor,
    wW: cute.Tensor,
    wDf: cute.Tensor,
    wSD: cute.Tensor,
    wDell: cute.Tensor,
    pDEN: cute.Tensor,
    pDS: cute.Tensor,
    pP: cute.Tensor,
    pDDG: cute.Tensor,
    NR: Int32,
    C: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WIDE: cutlass.Constexpr[bool],
):
    HLH = HL
    hb0 = 0
    NT = row_threads(HL, WIDE)
    CHSL = 128 if HL >= 16 else CHS
    GP = 68
    tid, _, _ = cute.arch.thread_idx()
    r, p, _ = cute.arch.block_idx()
    rowidx = Int64(p) * Int64(NR) + Int64(r)
    sb = rowidx * Int64(C)
    sp = sb
    smem = cutlass.utils.SmemAllocator()
    s_gq = smem.allocate_tensor(Float32, cute.make_layout(HLH * GP), byte_alignment=16)
    s_ph = smem.allocate_tensor(Float32, cute.make_layout(CHSL * 21), byte_alignment=16)
    s_dr = smem.allocate_tensor(Float32, cute.make_layout(CHSL * HLH), byte_alignment=16)
    s_cl = smem.allocate_tensor(Int32, cute.make_layout(CHSL), byte_alignment=16)
    for idx in cutlass.range(tid, HLH * 64, NT):
        s_gq[(idx // 64) * GP + idx % 64] = ld(
            mGq,
            Int64(p) * Int64(sgq_p)
            + Int64(r) * Int64(sgq_n)
            + Int64(hb0 + idx // 64) * Int64(sgq_h)
            + Int64(idx % 64),
        )
    nslot = wNs[rowidx]
    NI6 = nslot * HL
    for it0 in cutlass.range(tid, NI6, 2 * NT):
        f6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        t6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        q6v = cute.make_rmem_tensor(cute.make_layout(2), Int32)
        for uu in cutlass.range_constexpr(2):
            it = it0 + uu * NT
            its = it if it < NI6 else it0
            lv = its // HL
            f6v[uu] = wG[(sp + lv) * 8 + 4]
            t6v[uu] = wG[(sp + lv) * 8 + 1]
            q6v[uu] = wSP[sp + lv]
        w6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        df6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        sd6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        pd6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        ps6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        pp6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        pg6v = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        for uu in cutlass.range_constexpr(2):
            it = it0 + uu * NT
            its = it if it < NI6 else it0
            lv = its // HL
            h6 = its % HL
            slot = sb + lv
            pi_ = q6v[uu]
            pi = pi_ if pi_ >= Int32(0) else -pi_ - Int32(1)
            pidx = sb * Int64(HL) + Int64(h6) * Int64(C) + Int64(pi)
            w6v[uu] = Float32(0.0)
            df6v[uu] = Float32(0.0)
            sd6v[uu] = Float32(0.0)
            pd6v[uu] = Float32(1.0)
            ps6v[uu] = Float32(0.0)
            pp6v[uu] = Float32(0.0)
            pg6v[uu] = Float32(0.0)
            if f6v[uu] > Float32(0.5):
                w6v[uu] = wW[slot * HL + h6]
                df6v[uu] = wDf[slot * HL + h6]
                sd6v[uu] = wSD[slot * HL + h6]
                pd6v[uu] = pDEN[pidx]
                ps6v[uu] = pDS[pidx]
                pp6v[uu] = pP[pidx]
                pg6v[uu] = pDDG[pidx]
        for uu in cutlass.range_constexpr(2):
            it = it0 + uu * NT
            if it < NI6:
                lv = it // HL
                h6 = it % HL
                slot = sb + lv
                if f6v[uu] > Float32(0.5):
                    pden6 = pd6v[uu]
                    ind = Float32(1.0) if pden6 < Float32(0.0) else Float32(0.0)
                    invden6 = -pden6 if pden6 < Float32(0.0) else pden6
                    share = w6v[uu] * invden6
                    dell = share * (ps6v[uu] * ind + pp6v[uu] * (df6v[uu] - pg6v[uu]))
                    wSD[slot * HL + h6] = share * pp6v[uu]
                    wDell[slot * HL + h6] = dell
                    wDraw[slot * HL + h6] = dell * t6v[uu] * sd6v[uu]
                else:
                    wDraw[slot * HL + h6] = Float32(0.0)
    NG7 = NT // 64
    b7 = tid % 64
    lg7 = tid // 64
    acc7 = cute.make_rmem_tensor(cute.make_layout(HLH), Float32)
    for hh in cutlass.range_constexpr(HLH):
        acc7[hh] = Float32(0.0)
    g7 = Int64(p) * Int64(sgk_p) + Int64(b7)
    NPH = (CHSL * 21 + NT - 1) // NT
    NDR = (CHSL * HLH + NT - 1) // NT
    cute.arch.barrier()
    for cb in cutlass.range(0, nslot, CHSL):
        phv = cute.make_rmem_tensor(cute.make_layout(NPH), Float32)
        drv = cute.make_rmem_tensor(cute.make_layout(NDR), Float32)
        for k_ in cutlass.range_constexpr(NPH):
            e = tid + k_ * NT
            ls = e // 21
            f = e % 21
            lv = cb + ls
            v = Float32(0.0)
            if e < CHSL * 21 and lv < nslot:
                if f < 20:
                    v = wY[(sp + lv) * 20 + f]
                else:
                    v = wG[(sp + lv) * 8 + 4]
            phv[k_] = v
        for k_ in cutlass.range_constexpr(NDR):
            e = tid + k_ * NT
            lv = cb + e // HLH
            v = Float32(0.0)
            if e < CHSL * HLH and lv < nslot:
                v = wDraw[(sb + lv) * HL + hb0 + e % HLH]
            drv[k_] = v
        jv = Int32(0)
        if tid < CHSL and cb + tid < nslot:
            jv = wCl[sp + cb + tid]
        if cb != Int32(0):
            cute.arch.barrier()
        for k_ in cutlass.range_constexpr(NPH):
            e = tid + k_ * NT
            if e < CHSL * 21:
                s_ph[e] = phv[k_]
        for k_ in cutlass.range_constexpr(NDR):
            e = tid + k_ * NT
            if e < CHSL * HLH:
                s_dr[e] = drv[k_]
        if tid < CHSL:
            s_cl[tid] = jv
        cute.arch.barrier()
        ncs = nslot - cb
        if ncs > CHSL:
            ncs = Int32(CHSL)
        S7 = (ncs + NG7 - 1) // NG7
        lo7 = lg7 * S7
        hi7 = lo7 + S7
        if hi7 > ncs:
            hi7 = ncs
        jp7 = Int32(-1)
        gkv = cute.make_rmem_tensor(cute.make_layout(HLH), Float32)
        for hh in cutlass.range_constexpr(HLH):
            gkv[hh] = Float32(0.0)
        for ls in cutlass.range(lo7, hi7):
            fl = s_ph[ls * 21 + 20]
            if fl > Float32(0.5):
                jc7 = s_cl[ls]
                ph = s_ph[ls * 21 + b7 // 16] * s_ph[ls * 21 + 4 + b7 % 16]
                if jc7 != jp7:
                    jo = g7 + Int64(jc7) * Int64(sgk_n)
                    for hh in cutlass.range_constexpr(HLH):
                        gkv[hh] = ld(mGk, jo + Int64(hb0 + hh) * Int64(sgk_h))
                    jp7 = jc7
                dph = Float32(0.0)
                for hh in cutlass.range_constexpr(HLH):
                    tv = s_dr[ls * HLH + hh] * gkv[hh]
                    acc7[hh] = acc7[hh] + tv * ph
                    dph = dph + tv * s_gq[hh * GP + b7]
                if cutlass.const_expr(WG):
                    if fl > Float32(1.5):
                        st(wDphi, (sp + Int64(cb + ls)) * Int64(64) + Int64(b7), dph)
    for hh in cutlass.range_constexpr(HLH):
        if acc7[hh] != Float32(0.0):
            atadd(mDgq, rowidx * (HL * NB_) + (hb0 + hh) * 64 + b7, acc7[hh])


@cute.jit
def geom_body(
    mDD: cute.Tensor,
    mPar: cute.Tensor,
    mDnA: cute.Tensor,
    mDn: cute.Tensor,
    mDpar: cute.Tensor,
    wG: cute.Tensor,
    wY: cute.Tensor,
    wSP: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    wDell: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    pDS: cute.Tensor,
    pX: cute.Tensor,
    wDphi: cute.Tensor,
    wNs: cute.Tensor,
    NR: Int32,
    C: Int32,
    lc: Float32,
    cubic: Float32,
    gblk: Int32,
    NRT: Int32,
    s_dD0: cute.Tensor,
    s_red: cute.Tensor,
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    tidf, _, _ = cute.arch.thread_idx()
    hr = tidf // NTG
    tid = tidf % NTG
    lane = cute.arch.lane_idx()
    warp = tid // 32
    rr_ = gblk * NRG + hr
    okr = rr_ < NRT
    rsafe = rr_ if okr else Int32(0)
    s_dD = cute.make_tensor(s_dD0.iterator + hr * (HL * NCH), cute.make_layout(HL * NCH))
    rowidx = Int64(rsafe)
    p = rsafe // NR
    c0 = mPar[0]
    a0 = mPar[1]
    b0 = mPar[2]
    m0 = mPar[3]
    wsh = lc * Float32(0.25)
    half = lc * Float32(0.125)
    sb = rowidx * Int64(C)
    sp0 = (rowidx * Int64(HS)) * Int64(C)
    sp1 = sp0 + Int64(C) if cutlass.const_expr(HS == 2) else sp0
    for idx in cutlass.range(tid, HL * NCH, NTG):
        s_dD[idx] = mDD[(rowidx * Int64(HL) + Int64(idx // NCH)) * Int64(CD_) + Int64(idx % NCH)]
    nslot = wNs[rowidx] if okr else Int32(0)
    cend = C if okr else Int32(0)
    cute.arch.barrier()
    dpc = Float32(0.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    rhalf = Float32(1.0) / half
    rc0 = Float32(1.0) / c0
    if cutlass.const_expr(WG):
        nq = cend * 3 // 4
        zb = sb * Int64(3)
        for q0 in cutlass.range(tid, nq, NTG * 4):
            cv = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            for u in cutlass.range_constexpr(4):
                q = q0 + u * NTG
                if q < nq:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mDnA, zb + Int64(q * 4), Float32, 16), cute.make_layout(4)
                        ),
                        cv[None, u],
                    )
            for u in cutlass.range_constexpr(4):
                q = q0 + u * NTG
                if q < nq:
                    cute.autovec_copy(
                        cv[None, u],
                        cute.make_tensor(
                            gptr(mDn, zb + Int64(q * 4), Float32, 16), cute.make_layout(4)
                        ),
                    )
        cute.arch.barrier()
    for lv in cutlass.range(tid, nslot, NTG):
        slot = sb + Int64(lv)
        sl0 = sp0 + Int64(lv)
        sl1 = sp1 + Int64(lv)
        fgg = wG[sl0 * Int64(8) + Int64(4)]
        d = wG[sl0 * Int64(8)]
        pi_ = wSP[sl0]
        t = wG[sl0 * Int64(8) + Int64(1)]
        tp = wG[sl0 * Int64(8) + Int64(2)]
        rx = wG[sl0 * Int64(8) + Int64(5)]
        ry = wG[sl0 * Int64(8) + Int64(6)]
        rz = wG[sl0 * Int64(8) + Int64(7)]
        live = fgg > Float32(1.5)
        if live:
            red = cute.make_rmem_tensor(cute.make_layout(26), Float32)
            for c in cutlass.range_constexpr(26):
                red[c] = Float32(0.0)
            pi = pi_ if pi_ >= Int32(0) else -pi_ - Int32(1)
            T = pT[sp0 + Int64(pi)]
            tied = t == T
            for hh in cutlass.range_constexpr(HL):
                sh_ = slot * Int64(HL) + Int64(hh)
                ph_ = (sb + Int64(pi)) * Int64(HL) + Int64(hh)
                dlv = wDell[sh_]
                red[0] = red[0] + dlv * wS[sh_]
                red[1] = red[1] + dlv
                if tied:
                    red[2] = red[2] + pDS[ph_] * pX[ph_]
                uh = wSD[sh_]
                for c in cutlass.range_constexpr(NCH):
                    red[3 + c] = red[3 + c] + uh * s_dD[hh * NCH + c]
            if cutlass.const_expr(WG):
                rd0 = Float32(1.0) / d
                ux0 = -rx * rd0
                uy0 = -ry * rd0
                uz0 = -rz * rd0
                av = cute.make_rmem_tensor(cute.make_layout((4, 9)), Float32)
                for v4 in cutlass.range_constexpr(9):
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(wDphi, sl0 * Int64(64) + Int64(v4 * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                        av[None, v4],
                    )
                if cutlass.const_expr(HS == 2):
                    av1 = cute.make_rmem_tensor(cute.make_layout((4, 9)), Float32)
                    for v4 in cutlass.range_constexpr(9):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(wDphi, sl1 * Int64(64) + Int64(v4 * 4), Float32, 16),
                                cute.make_layout(4),
                            ),
                            av1[None, v4],
                        )
                    for v4 in cutlass.range_constexpr(9):
                        for e4 in cutlass.range_constexpr(4):
                            av[e4, v4] = av[e4, v4] + av1[e4, v4]
                sh4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cute.autovec_copy(
                    cute.make_tensor(gptr(wY, sl0 * Int64(20), Float32, 16), cute.make_layout(4)),
                    sh4,
                )
                for rr in cutlass.range_constexpr(4):
                    zr = (d - (half + wsh * Float32(rr))) * rhalf
                    red[22] = red[22] + (-zr * rhalf * sh4[rr]) * av[rr, 8]
                for a in cutlass.range_constexpr(1, 16):
                    Aa = av[a % 4, a // 4] + av[a % 4, 4 + a // 4]
                    jx, jy, jz = dsh(a, ux0, uy0, uz0)
                    red[23] = red[23] + Aa * jx
                    red[24] = red[24] + Aa * jy
                    red[25] = red[25] + Aa * jz
            a1 = red[0]
            a2 = red[1]
            a3 = red[2]
            dLdt = a1
            if tied:
                dLdt = dLdt + a3 / pNc[sp0 + Int64(pi)]
            dLdenv = -m0 * a2
            rd = Float32(1.0) / d
            env, edd, edc, eda, edb = env_fn_r(d, rd, c0, rc0, a0, b0)
            if cutlass.const_expr(WG):
                vx = -rx
                vy = -ry
                vz = -rz
                gx = red[3 + 0]
                gy = red[3 + 1]
                gz = red[3 + 2]
                gx = gx + Float32(2.0) * red[3 + 3] * vx + red[3 + 6] * vy + red[3 + 7] * vz
                gy = gy + Float32(2.0) * red[3 + 4] * vy + red[3 + 6] * vx + red[3 + 8] * vz
                gz = gz + Float32(2.0) * red[3 + 5] * vz + red[3 + 7] * vx + red[3 + 8] * vy
                gx = gx + cubic * (
                    Float32(3.0) * red[3 + 9] * vx * vx
                    + Float32(2.0) * red[3 + 12] * vx * vy
                    + Float32(2.0) * red[3 + 13] * vx * vz
                    + red[3 + 14] * vy * vy
                    + red[3 + 16] * vz * vz
                    + red[3 + 18] * vy * vz
                )
                gy = gy + cubic * (
                    Float32(3.0) * red[3 + 10] * vy * vy
                    + red[3 + 12] * vx * vx
                    + Float32(2.0) * red[3 + 14] * vx * vy
                    + Float32(2.0) * red[3 + 15] * vy * vz
                    + red[3 + 17] * vz * vz
                    + red[3 + 18] * vx * vz
                )
                gz = gz + cubic * (
                    Float32(3.0) * red[3 + 11] * vz * vz
                    + red[3 + 13] * vx * vx
                    + red[3 + 15] * vy * vy
                    + Float32(2.0) * red[3 + 16] * vx * vz
                    + Float32(2.0) * red[3 + 17] * vy * vz
                    + red[3 + 18] * vx * vy
                )
                gx = -gx
                gy = -gy
                gz = -gz
                ux = -rx * rd
                uy = -ry * rd
                uz = -rz * rd
                dLdd = dLdenv * edd + dLdt * tp + red[22]
                dux = red[23]
                duy = red[24]
                duz = red[25]
                udl = ux * dux + uy * duy + uz * duz
                mDn[slot * Int64(3) + Int64(0)] = mDnA[slot * Int64(3) + Int64(0)] + (
                    dLdd * rx * rd - (dux - ux * udl) * rd + gx
                )
                mDn[slot * Int64(3) + Int64(1)] = mDnA[slot * Int64(3) + Int64(1)] + (
                    dLdd * ry * rd - (duy - uy * udl) * rd + gy
                )
                mDn[slot * Int64(3) + Int64(2)] = mDnA[slot * Int64(3) + Int64(2)] + (
                    dLdd * rz * rd - (duz - uz * udl) * rd + gz
                )
            if cutlass.const_expr(WP):
                dpc = dpc + (dLdenv * edc - dLdt * tp)
                dpa = dpa + dLdenv * eda
                dpb = dpb + dLdenv * edb
    if cutlass.const_expr(WP):
        dpc = wsum(dpc)
        dpa = wsum(dpa)
        dpb = wsum(dpb)
        if lane == 0:
            s_red[(hr * (NTG // 32) + warp) * 3 + 0] = dpc
            s_red[(hr * (NTG // 32) + warp) * 3 + 1] = dpa
            s_red[(hr * (NTG // 32) + warp) * 3 + 2] = dpb
        cute.arch.barrier()
        if tid < 3 and okr:
            acc = Float32(0.0)
            for w_ in cutlass.range_constexpr(NTG // 32):
                acc = acc + s_red[(hr * (NTG // 32) + w_) * 3 + tid]
            if acc != Float32(0.0):
                atadd(mDpar, p * 6 + tid, acc)


GCB = 4


@cute.jit
def listcol_body(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mGq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgk: cute.Tensor,
    mCnt: cute.Tensor,
    mOff: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    wY: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pP: cute.Tensor,
    pDX: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    scale: Float64,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    bid: Int32,
    s_i: cute.Tensor,
    s_sc: cute.Tensor,
    s_y: cute.Tensor,
    s_red: cute.Tensor,
    s_ctl: cute.Tensor,
    mRp: cute.Tensor,
    TR: Int32,
    HL: cutlass.Constexpr[int],
    PAIR: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    NGR = HL // 4
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    lane16 = lane % 16
    rlo = lane // 16
    hg = bid % NGR
    jp = bid // NGR
    cg = warp // 4
    if cutlass.const_expr(PAIR):
        NJP = (N + 1) // 2
        j2 = jp % NJP
        p = jp // NJP
        j = j2 * 2 + cg
        jok = j < N
    else:
        j = jp % N
        p = jp // N
        jok = True
    hl = warp % 4
    h = hg * 4 + hl
    dir_end = cute.make_rmem_tensor(cute.make_layout(1), Int32)
    dir_base = cute.make_rmem_tensor(cute.make_layout(1), Int64)
    RB = (NR + NBLD - 1) // NBLD
    db = lane % NBLD
    cnb = mCnt[(Int64(p) * Int64(NBLD) + Int64(db)) * Int64(N) + Int64(j)] if jok else Int32(0)
    dend = cnb
    for ds in cutlass.range_constexpr(3):
        shift_ = 1 << ds
        prior_ = cute.arch.shuffle_sync_up(dend, offset=shift_)
        if db >= shift_:
            dend = dend + prior_
    rlo_ = db * RB
    if rlo_ > NR:
        rlo_ = NR
    off_ = mOff[(Int64(p) * Int64(NBLD) + Int64(db)) * Int64(N) + Int64(j)] if jok else Int32(0)
    dbase = (Int64(p) * Int64(NR) + Int64(rlo_)) * Int64(C) + Int64(off_ - (dend - cnb))
    dir_end[0] = dend
    dir_base[0] = dbase
    ne = cute.arch.shuffle_sync(dir_end[0], offset=NBLD - 1)
    if cutlass.const_expr(PAIR):
        if (warp % 4) == 0 and lane == 0:
            s_ctl[cg] = ne
        cute.arch.barrier()
        nemax = s_ctl[0] if s_ctl[0] > s_ctl[1] else s_ctl[1]
    else:
        nemax = ne
    elo = Int32(0)
    ehi = ne
    if cutlass.const_expr(not PAIR):
        nh = (ne + 1) // 2
        if cg == 0:
            ehi = nh
        else:
            elo = nh
    dkr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    dvr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    dgr = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    for c in cutlass.range_constexpr(4):
        dkr[c] = Float32(0.0)
        dvr[c] = Float32(0.0)
    for c in cutlass.range_constexpr(2):
        dgr[c] = Float32(0.0)
    qhb = Int64(p) * Int64(sq_p) + Int64(h) * Int64(sq_h) + Int64(lane * 4)
    ghb = Int64(p) * Int64(sgo_p) + Int64(h) * Int64(sgo_h) + Int64(lane * 4)
    gqhb = Int64(p) * Int64(sgq_p) + Int64(h) * Int64(sgq_h) + Int64(lane)
    ltid = (warp % 4) * 32 + lane if cutlass.const_expr(PAIR) else tid
    soff = cg * CHE2G if cutlass.const_expr(PAIR) else Int32(0)
    _lstep = 128 if cutlass.const_expr(PAIR) else 256
    for cb in cutlass.range(0, nemax, CHE2G):
        if cb != Int32(0):
            cute.arch.barrier()
        for _ in cutlass.range_constexpr(1):
            t = ltid
            e = cb + t
            dbsel = Int32(0)
            for ds in cutlass.range_constexpr(3):
                jump_ = NBLD >> (ds + 1)
                split_ = dbsel + Int32(jump_ - 1)
                split_end = cute.arch.shuffle_sync(dir_end[0], offset=split_)
                if e >= split_end:
                    dbsel = dbsel + Int32(jump_)
            ix = cute.arch.shuffle_sync(dir_base[0], offset=dbsel) + Int64(e)
            if (t < CHE2G) and (e < ne):
                i = mInvR[ix]
                lv = mInvL[ix]
                rowidx = Int64(p) * Int64(NR) + Int64(i)
                sbx = rowidx * Int64(C)
                spx = (rowidx * Int64(HS)) * Int64(C)
                pi_ = wSP[spx + Int64(lv)]
                lead = pi_ >= Int32(0)
                s_i[soff + t] = i if lead else -i - Int32(1)
                slot = sbx + Int64(lv)
                sy = spx + Int64(lv)
                ppx = sbx + Int64(pi_ if lead else Int32(0))
                ey = (soff + t) * 20
                for v4 in cutlass.range_constexpr(5):
                    y4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(wY, sy * Int64(20) + Int64(v4 * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                        y4,
                    )
                    for c in cutlass.range_constexpr(4):
                        s_y[ey + v4 * 4 + c] = y4[c]
                dx4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                pv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                dr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for c in cutlass.range_constexpr(4):
                    dx4[c] = Float32(0.0)
                    pv4[c] = Float32(0.0)
                if lead:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(pDX, ppx * Int64(HL) + Int64(hg * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                        dx4,
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(pP, ppx * Int64(HL) + Int64(hg * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                        pv4,
                    )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(wDraw, slot * Int64(HL) + Int64(hg * 4), Float32, 16),
                        cute.make_layout(4),
                    ),
                    dr4,
                )
                es = (soff + t) * 12
                for c in cutlass.range_constexpr(4):
                    s_sc[es + c] = dx4[c]
                    s_sc[es + 4 + c] = pv4[c]
                    s_sc[es + 8 + c] = dr4[c]
        cute.arch.barrier()
        nce = ne - cb
        if nce > CHE2G:
            nce = Int32(CHE2G)
        lo = elo - cb
        if lo < Int32(0):
            lo = Int32(0)
        hi = ehi - cb
        if hi > nce:
            hi = nce
        for t0 in cutlass.range(lo, hi, GCB):
            qv = cute.make_rmem_tensor(cute.make_layout((4, GCB)), Float32)
            gv = cute.make_rmem_tensor(cute.make_layout((4, GCB)), Float32)
            gqv = cute.make_rmem_tensor(cute.make_layout((2, GCB)), Float32)
            sc = cute.make_rmem_tensor(cute.make_layout((5, GCB)), Float32)
            for u in cutlass.range_constexpr(GCB):
                t = t0 + u
                ok = t < hi
                ts = t if ok else lo
                e_ = soff + ts
                iv = s_i[e_]
                isp = ok and (iv >= Int32(0))
                i = iv if iv >= Int32(0) else -iv - Int32(1)
                for c in cutlass.range_constexpr(4):
                    qv[c, u] = Float32(0.0)
                    gv[c, u] = Float32(0.0)
                if isp:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mQ, qhb + Int64(i) * Int64(sq_n), Float32, 16), cute.make_layout(4)
                        ),
                        qv[None, u],
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mGo, ghb + Int64(i) * Int64(sgo_n), Float32, 16),
                            cute.make_layout(4),
                        ),
                        gv[None, u],
                    )
                gqb = gqhb + Int64(i) * Int64(sgq_n)
                gqv[0, u] = ld(mGq, gqb)
                gqv[1, u] = ld(mGq, gqb + Int64(32))
            for u in cutlass.range_constexpr(GCB):
                t = t0 + u
                ok = t < hi
                ts = t if ok else lo
                e_ = soff + ts
                isp = ok and (s_i[e_] >= Int32(0))
                dxv = s_sc[e_ * 12 + hl]
                pvv = s_sc[e_ * 12 + 4 + hl]
                drv = s_sc[e_ * 12 + 8 + hl]
                sc[0, u] = dxv if isp else Float32(0.0)
                sc[1, u] = pvv if isp else Float32(0.0)
                sc[2, u] = drv if ok else Float32(0.0)
                ya = s_y[e_ * 20 + 4 + lane16]
                sc[3, u] = s_y[e_ * 20 + rlo] * ya
                sc[4, u] = s_y[e_ * 20 + rlo + 2] * ya
            for u in cutlass.range_constexpr(GCB):
                for c in cutlass.range_constexpr(4):
                    dkr[c] = dkr[c] + sc[0, u] * qv[c, u]
                    dvr[c] = dvr[c] + sc[1, u] * gv[c, u]
                dgr[0] = dgr[0] + sc[2, u] * (gqv[0, u] * sc[3, u])
                dgr[1] = dgr[1] + sc[2, u] * (gqv[1, u] * sc[4, u])
    if cutlass.const_expr(not PAIR):
        if cg == 1:
            for c in cutlass.range_constexpr(4):
                s_red[(warp % 4) * 320 + lane * 4 + c] = dkr[c]
                s_red[(warp % 4) * 320 + 128 + lane * 4 + c] = dvr[c]
            s_red[(warp % 4) * 320 + 256 + lane] = dgr[0]
            s_red[(warp % 4) * 320 + 288 + lane] = dgr[1]
        cute.arch.barrier()
        if cg == 0:
            for c in cutlass.range_constexpr(4):
                dkr[c] = dkr[c] + s_red[warp * 320 + lane * 4 + c]
                dvr[c] = dvr[c] + s_red[warp * 320 + 128 + lane * 4 + c]
            dgr[0] = dgr[0] + s_red[warp * 320 + 256 + lane]
            dgr[1] = dgr[1] + s_red[warp * 320 + 288 + lane]
    dostore = jok
    if cutlass.const_expr(not PAIR):
        dostore = dostore and (cg == 0)
    if dostore:
        dkb = (
            Int64(p) * Int64(sdk_p)
            + Int64(h) * Int64(sdk_h)
            + Int64(j) * Int64(sdk_n)
            + Int64(lane * 4)
        )
        dvb = (
            Int64(p) * Int64(sdv_p)
            + Int64(h) * Int64(sdv_h)
            + Int64(j) * Int64(sdv_n)
            + Int64(lane * 4)
        )
        for c in cutlass.range_constexpr(4):
            dkr[c] = Float32(scale) * dkr[c]
        cute.autovec_copy(dkr, cute.make_tensor(gptr(mDk, dkb, Float32, 16), cute.make_layout(4)))
        cute.autovec_copy(dvr, cute.make_tensor(gptr(mDv, dvb, Float32, 16), cute.make_layout(4)))
        if mRp[p * (TR + 1)] == mRp[p * (TR + 1) + TR]:
            z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for c in cutlass.range_constexpr(4):
                z4[c] = Float32(0.0)
            dkz = (
                Int64(p) * Int64(sdk_p)
                + Int64(HL + h) * Int64(sdk_h)
                + Int64(j) * Int64(sdk_n)
                + Int64(lane * 4)
            )
            dvz = (
                Int64(p) * Int64(sdv_p)
                + Int64(HL + h) * Int64(sdv_h)
                + Int64(j) * Int64(sdv_n)
                + Int64(lane * 4)
            )
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDk, dkz, Float32, 16), cute.make_layout(4))
            )
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDv, dvz, Float32, 16), cute.make_layout(4))
            )
        gko = ((Int64(p) * Int64(N) + Int64(j)) * Int64(HL) + Int64(h)) * Int64(NB_)
        mDgk[gko + Int64(lane)] = dgr[0]
        mDgk[gko + Int64(lane + 32)] = dgr[1]


@cute.kernel
def k_lcol(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mGq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgk: cute.Tensor,
    mCnt: cute.Tensor,
    mOff: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    wY: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pP: cute.Tensor,
    pDX: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    scale: Float64,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    mDD: cute.Tensor,
    mPar: cute.Tensor,
    mDnA: cute.Tensor,
    mDn: cute.Tensor,
    mDpar: cute.Tensor,
    wG: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    wDell: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    pDS: cute.Tensor,
    pX: cute.Tensor,
    wDphi: cute.Tensor,
    wNs: cute.Tensor,
    lc: Float32,
    cubic: Float32,
    NG: Int32,
    ILV: Int32,
    NRT: Int32,
    mRp: cute.Tensor,
    TR: Int32,
    mDposA: cute.Tensor,
    mDposw: cute.Tensor,
    mDpos: cute.Tensor,
    NP3: Int32,
    HL: cutlass.Constexpr[int],
    PAIR: cutlass.Constexpr[bool],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    bid0, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    s_gdD = smem.allocate_tensor(Float32, cute.make_layout(NRG * HL * NCH), byte_alignment=16)
    s_gred = smem.allocate_tensor(
        Float32, cute.make_layout(NRG * (NTG // 32) * 3), byte_alignment=16
    )
    per = ILV + 1
    isg = Int32(0)
    gb = Int32(0)
    bid = bid0
    if bid0 < per * NG:
        if bid0 % per == 0:
            isg = Int32(1)
            gb = bid0 // per
        else:
            bid = bid0 - bid0 // per - 1
    else:
        bid = bid0 - NG
    s_red = smem.allocate_tensor(
        Float32, cute.make_layout(4 * 4 if PAIR else 4 * 320), byte_alignment=16
    )
    s_i = smem.allocate_tensor(Int32, cute.make_layout(2 * CHE2G), byte_alignment=16)
    s_sc = smem.allocate_tensor(Float32, cute.make_layout(2 * CHE2G * 12), byte_alignment=16)
    s_y = smem.allocate_tensor(Float32, cute.make_layout(2 * CHE2G * 20), byte_alignment=16)
    sFl = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    if isg != Int32(0):
        if cutlass.const_expr(WG or WP):
            tidf, _, _ = cute.arch.thread_idx()
            for idx in cutlass.range(gb * NTD + tidf, NP3, NG * NTD):
                if cutlass.const_expr(WG):
                    mDpos[idx] = mDposA[idx] + mDposw[idx]
                else:
                    mDpos[idx] = mDposA[idx]
            geom_body(
                mDD,
                mPar,
                mDnA,
                mDn,
                mDpar,
                wG,
                wY,
                wSP,
                pT,
                pNc,
                wDell,
                wS,
                wSD,
                pDS,
                pX,
                wDphi,
                wNs,
                NR,
                C,
                lc,
                cubic,
                gb,
                NRT,
                s_gdD,
                s_gred,
                HL,
                WG,
                WP,
                HS,
            )
    else:
        listcol_body(
            mQ,
            mGo,
            mGq,
            mDk,
            mDv,
            mDgk,
            mCnt,
            mOff,
            mInvR,
            mInvL,
            wY,
            wDraw,
            wSP,
            pSt,
            pP,
            pDX,
            N,
            NR,
            C,
            scale,
            sq_p,
            sq_h,
            sq_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            bid,
            s_i,
            s_sc,
            s_y,
            s_red,
            sFl,
            mRp,
            TR,
            HL,
            PAIR,
            HS,
        )


@cute.jit
def geom_body16(
    mDD: cute.Tensor,
    mPar: cute.Tensor,
    mDnA: cute.Tensor,
    mDn: cute.Tensor,
    mDpar: cute.Tensor,
    wG: cute.Tensor,
    wY: cute.Tensor,
    wSP: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    wDell: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    pDS: cute.Tensor,
    pX: cute.Tensor,
    wDphi: cute.Tensor,
    wNs: cute.Tensor,
    NR: Int32,
    C: Int32,
    lc: Float32,
    cubic: Float32,
    gblk: Int32,
    NRT: Int32,
    s_dD0: cute.Tensor,
    s_red: cute.Tensor,
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    tidf, _, _ = cute.arch.thread_idx()
    hr = tidf // NTG
    tid = tidf % NTG
    lane = cute.arch.lane_idx()
    warp = tid // 32
    rr_ = gblk * 2 + hr
    okr = rr_ < NRT
    rsafe = rr_ if okr else Int32(0)
    s_dD = cute.make_tensor(s_dD0.iterator + hr * (HL * NCH), cute.make_layout(HL * NCH))
    rowidx = Int64(rsafe)
    p = rsafe // NR
    c0 = mPar[0]
    a0 = mPar[1]
    b0 = mPar[2]
    m0 = mPar[3]
    wsh = lc * Float32(0.25)
    half = lc * Float32(0.125)
    sb = rowidx * Int64(C)
    sp0 = (rowidx * Int64(HS)) * Int64(C)
    sp1 = sp0 + Int64(C) if cutlass.const_expr(HS == 2) else sp0
    for idx in cutlass.range(tid, HL * NCH, NTG):
        s_dD[idx] = mDD[(rowidx * Int64(HL) + Int64(idx // NCH)) * Int64(CD_) + Int64(idx % NCH)]
    nslot = wNs[rowidx] if okr else Int32(0)
    cend = C if okr else Int32(0)
    cute.arch.barrier()
    dpc = Float32(0.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    rhalf = Float32(1.0) / half
    rc0 = Float32(1.0) / c0
    if cutlass.const_expr(WG):
        nq = cend * 3 // 4
        zb = sb * Int64(3)
        for q0 in cutlass.range(tid, nq, NTG * 4):
            cv = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            for u in cutlass.range_constexpr(4):
                q = q0 + u * NTG
                if q < nq:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mDnA, zb + Int64(q * 4), Float32, 16), cute.make_layout(4)
                        ),
                        cv[None, u],
                    )
            for u in cutlass.range_constexpr(4):
                q = q0 + u * NTG
                if q < nq:
                    cute.autovec_copy(
                        cv[None, u],
                        cute.make_tensor(
                            gptr(mDn, zb + Int64(q * 4), Float32, 16), cute.make_layout(4)
                        ),
                    )
        cute.arch.barrier()
    for lv in cutlass.range(tid, nslot, NTG):
        slot = sb + Int64(lv)
        sl0 = sp0 + Int64(lv)
        sl1 = sp1 + Int64(lv)
        fgg = wG[sl0 * Int64(8) + Int64(4)]
        d = wG[sl0 * Int64(8)]
        pi_ = wSP[sl0]
        t = wG[sl0 * Int64(8) + Int64(1)]
        tp = wG[sl0 * Int64(8) + Int64(2)]
        rx = wG[sl0 * Int64(8) + Int64(5)]
        ry = wG[sl0 * Int64(8) + Int64(6)]
        rz = wG[sl0 * Int64(8) + Int64(7)]
        live = fgg > Float32(1.5)
        if live:
            red = cute.make_rmem_tensor(cute.make_layout(26), Float32)
            for c in cutlass.range_constexpr(26):
                red[c] = Float32(0.0)
            pi = pi_ if pi_ >= Int32(0) else -pi_ - Int32(1)
            T = pT[sp0 + Int64(pi)]
            tied = t == T
            for hh in cutlass.range_constexpr(HL):
                sh_ = slot * Int64(HL) + Int64(hh)
                ph_ = sb * Int64(HL) + Int64(hh) * Int64(C) + Int64(pi)
                dlv = wDell[sh_]
                red[0] = red[0] + dlv * wS[sh_]
                red[1] = red[1] + dlv
                if tied:
                    red[2] = red[2] + pDS[ph_] * pX[ph_]
                uh = wSD[sh_]
                for c in cutlass.range_constexpr(NCH):
                    red[3 + c] = red[3 + c] + uh * s_dD[hh * NCH + c]
            if cutlass.const_expr(WG):
                rd0 = Float32(1.0) / d
                ux0 = -rx * rd0
                uy0 = -ry * rd0
                uz0 = -rz * rd0
                yy0 = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                for y4 in cutlass.range_constexpr(4):
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(wY, sl0 * Int64(20) + Int64(4 + y4 * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                        yy0[None, y4],
                    )
                for rr in cutlass.range_constexpr(4):
                    sv_ = wY[sl0 * Int64(20) + Int64(rr)]
                    zr = (d - (half + wsh * Float32(rr))) * rhalf
                    shp_ = -zr * rhalf * sv_
                    for a in cutlass.range_constexpr(16):
                        dph = ld(wDphi, sl0 * Int64(64) + Int64(rr * 16 + a))
                        if cutlass.const_expr(HS == 2):
                            dph = dph + ld(wDphi, sl1 * Int64(64) + Int64(rr * 16 + a))
                        Aa = dph * sv_
                        red[22] = red[22] + (dph * shp_) * yy0[a % 4, a // 4]
                        if cutlass.const_expr(a > 0):
                            jx, jy, jz = dsh(a, ux0, uy0, uz0)
                            red[23] = red[23] + Aa * jx
                            red[24] = red[24] + Aa * jy
                            red[25] = red[25] + Aa * jz
            a1 = red[0]
            a2 = red[1]
            a3 = red[2]
            dLdt = a1
            if tied:
                dLdt = dLdt + a3 / pNc[sp0 + Int64(pi)]
            dLdenv = -m0 * a2
            rd = Float32(1.0) / d
            env, edd, edc, eda, edb = env_fn_r(d, rd, c0, rc0, a0, b0)
            if cutlass.const_expr(WG):
                vx = -rx
                vy = -ry
                vz = -rz
                gx = red[3 + 0]
                gy = red[3 + 1]
                gz = red[3 + 2]
                gx = gx + Float32(2.0) * red[3 + 3] * vx + red[3 + 6] * vy + red[3 + 7] * vz
                gy = gy + Float32(2.0) * red[3 + 4] * vy + red[3 + 6] * vx + red[3 + 8] * vz
                gz = gz + Float32(2.0) * red[3 + 5] * vz + red[3 + 7] * vx + red[3 + 8] * vy
                gx = gx + cubic * (
                    Float32(3.0) * red[3 + 9] * vx * vx
                    + Float32(2.0) * red[3 + 12] * vx * vy
                    + Float32(2.0) * red[3 + 13] * vx * vz
                    + red[3 + 14] * vy * vy
                    + red[3 + 16] * vz * vz
                    + red[3 + 18] * vy * vz
                )
                gy = gy + cubic * (
                    Float32(3.0) * red[3 + 10] * vy * vy
                    + red[3 + 12] * vx * vx
                    + Float32(2.0) * red[3 + 14] * vx * vy
                    + Float32(2.0) * red[3 + 15] * vy * vz
                    + red[3 + 17] * vz * vz
                    + red[3 + 18] * vx * vz
                )
                gz = gz + cubic * (
                    Float32(3.0) * red[3 + 11] * vz * vz
                    + red[3 + 13] * vx * vx
                    + red[3 + 15] * vy * vy
                    + Float32(2.0) * red[3 + 16] * vx * vz
                    + Float32(2.0) * red[3 + 17] * vy * vz
                    + red[3 + 18] * vx * vy
                )
                gx = -gx
                gy = -gy
                gz = -gz
                ux = -rx * rd
                uy = -ry * rd
                uz = -rz * rd
                dLdd = dLdenv * edd + dLdt * tp + red[22]
                dux = red[23]
                duy = red[24]
                duz = red[25]
                udl = ux * dux + uy * duy + uz * duz
                mDn[slot * Int64(3) + Int64(0)] = mDnA[slot * Int64(3) + Int64(0)] + (
                    dLdd * rx * rd - (dux - ux * udl) * rd + gx
                )
                mDn[slot * Int64(3) + Int64(1)] = mDnA[slot * Int64(3) + Int64(1)] + (
                    dLdd * ry * rd - (duy - uy * udl) * rd + gy
                )
                mDn[slot * Int64(3) + Int64(2)] = mDnA[slot * Int64(3) + Int64(2)] + (
                    dLdd * rz * rd - (duz - uz * udl) * rd + gz
                )
            if cutlass.const_expr(WP):
                dpc = dpc + (dLdenv * edc - dLdt * tp)
                dpa = dpa + dLdenv * eda
                dpb = dpb + dLdenv * edb
    if cutlass.const_expr(WP):
        dpc = wsum(dpc)
        dpa = wsum(dpa)
        dpb = wsum(dpb)
        if lane == 0:
            s_red[(hr * (NTG // 32) + warp) * 3 + 0] = dpc
            s_red[(hr * (NTG // 32) + warp) * 3 + 1] = dpa
            s_red[(hr * (NTG // 32) + warp) * 3 + 2] = dpb
        cute.arch.barrier()
        if tid < 3 and okr:
            acc = Float32(0.0)
            for w_ in cutlass.range_constexpr(NTG // 32):
                acc = acc + s_red[(hr * (NTG // 32) + w_) * 3 + tid]
            if acc != Float32(0.0):
                atadd(mDpar, p * 6 + tid, acc)


@cute.jit
def listcol_body16(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mGq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgk: cute.Tensor,
    mCnt: cute.Tensor,
    mOff: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    wY: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pP: cute.Tensor,
    pDX: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    scale: Float64,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    bid: Int32,
    s_i: cute.Tensor,
    s_sc: cute.Tensor,
    s_y: cute.Tensor,
    s_red: cute.Tensor,
    s_ctl: cute.Tensor,
    mRp: cute.Tensor,
    TR: Int32,
    HL: cutlass.Constexpr[int],
    PAIR: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    NGR = HL // 4
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    lane16 = lane % 16
    rlo = lane // 16
    hg = bid % NGR
    jp = bid // NGR
    cg = warp // 4
    if cutlass.const_expr(PAIR):
        NJP = (N + 1) // 2
        j2 = jp % NJP
        p = jp // NJP
        j = j2 * 2 + cg
        jok = j < N
    else:
        j = jp % N
        p = jp // N
        jok = True
    hl = warp % 4
    h = hg * 4 + hl
    dir_end = cute.make_rmem_tensor(cute.make_layout(1), Int32)
    dir_base = cute.make_rmem_tensor(cute.make_layout(1), Int64)
    RB = (NR + NBLD - 1) // NBLD
    db = lane % NBLD
    cnb = mCnt[(Int64(p) * Int64(NBLD) + Int64(db)) * Int64(N) + Int64(j)] if jok else Int32(0)
    dend = cnb
    for ds in cutlass.range_constexpr(3):
        shift_ = 1 << ds
        prior_ = cute.arch.shuffle_sync_up(dend, offset=shift_)
        if db >= shift_:
            dend = dend + prior_
    rlo_ = db * RB
    if rlo_ > NR:
        rlo_ = NR
    off_ = mOff[(Int64(p) * Int64(NBLD) + Int64(db)) * Int64(N) + Int64(j)] if jok else Int32(0)
    dbase = (Int64(p) * Int64(NR) + Int64(rlo_)) * Int64(C) + Int64(off_ - (dend - cnb))
    dir_end[0] = dend
    dir_base[0] = dbase
    ne = cute.arch.shuffle_sync(dir_end[0], offset=NBLD - 1)
    if cutlass.const_expr(PAIR):
        if (warp % 4) == 0 and lane == 0:
            s_ctl[cg] = ne
        cute.arch.barrier()
        nemax = s_ctl[0] if s_ctl[0] > s_ctl[1] else s_ctl[1]
    else:
        nemax = ne
    elo = Int32(0)
    ehi = ne
    if cutlass.const_expr(not PAIR):
        nh = (ne + 1) // 2
        if cg == 0:
            ehi = nh
        else:
            elo = nh
    dkr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    dvr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    dgr = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    for c in cutlass.range_constexpr(4):
        dkr[c] = Float32(0.0)
        dvr[c] = Float32(0.0)
    for c in cutlass.range_constexpr(2):
        dgr[c] = Float32(0.0)
    qhb = Int64(p) * Int64(sq_p) + Int64(h) * Int64(sq_h) + Int64(lane * 4)
    ghb = Int64(p) * Int64(sgo_p) + Int64(h) * Int64(sgo_h) + Int64(lane * 4)
    gqhb = Int64(p) * Int64(sgq_p) + Int64(h) * Int64(sgq_h) + Int64(lane)
    if cutlass.const_expr(PAIR and HL == 16):
        ltid = (warp % 2) * 32 + lane
        lstep = 64
        stage_role = (warp % 4) // 2
    else:
        ltid = (warp % 4) * 32 + lane if cutlass.const_expr(PAIR) else tid
        lstep = 128 if cutlass.const_expr(PAIR) else 256
    soff = cg * CHE2 if cutlass.const_expr(PAIR) else Int32(0)
    for cb in cutlass.range(0, nemax, CHE2):
        if cb != Int32(0):
            cute.arch.barrier()
        for t in cutlass.range(ltid, CHE2, lstep):
            e = cb + t
            dbsel = Int32(0)
            for ds in cutlass.range_constexpr(3):
                jump_ = NBLD >> (ds + 1)
                split_ = dbsel + Int32(jump_ - 1)
                split_end = cute.arch.shuffle_sync(dir_end[0], offset=split_)
                if e >= split_end:
                    dbsel = dbsel + Int32(jump_)
            ix = cute.arch.shuffle_sync(dir_base[0], offset=dbsel) + Int64(e)
            if e < ne:
                i = mInvR[ix]
                lv = mInvL[ix]
                rowidx = Int64(p) * Int64(NR) + Int64(i)
                sbx = rowidx * Int64(C)
                spx = (rowidx * Int64(HS)) * Int64(C)
                if cutlass.const_expr(PAIR and HL == 16):
                    if stage_role == 0:
                        sy = spx + Int64(lv)
                        ey = (soff + t) * 20
                        for v4 in cutlass.range_constexpr(5):
                            y4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(wY, sy * Int64(20) + Int64(v4 * 4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                y4,
                            )
                            for c in cutlass.range_constexpr(4):
                                s_y[ey + v4 * 4 + c] = y4[c]
                    else:
                        pi_ = wSP[spx + Int64(lv)]
                        lead = pi_ >= Int32(0)
                        s_i[soff + t] = i if lead else -i - Int32(1)
                        slot = sbx + Int64(lv)
                        dx4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        pv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        dr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for c in cutlass.range_constexpr(4):
                            dx4[c] = Float32(0.0)
                            pv4[c] = Float32(0.0)
                        if lead:
                            for c in cutlass.range_constexpr(4):
                                pq = sbx * Int64(HL) + Int64(hg * 4 + c) * Int64(C) + Int64(pi_)
                                dx4[c] = pDX[pq]
                                pv4[c] = pP[pq]
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(wDraw, slot * Int64(HL) + Int64(hg * 4), Float32, 16),
                                cute.make_layout(4),
                            ),
                            dr4,
                        )
                        es = (soff + t) * 12
                        for c in cutlass.range_constexpr(4):
                            s_sc[es + c] = dx4[c]
                            s_sc[es + 4 + c] = pv4[c]
                            s_sc[es + 8 + c] = dr4[c]
                else:
                    pi_ = wSP[spx + Int64(lv)]
                    lead = pi_ >= Int32(0)
                    s_i[soff + t] = i if lead else -i - Int32(1)
                    slot = sbx + Int64(lv)
                    sy = spx + Int64(lv)
                    ey = (soff + t) * 20
                    for v4 in cutlass.range_constexpr(5):
                        y4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(wY, sy * Int64(20) + Int64(v4 * 4), Float32, 16),
                                cute.make_layout(4),
                            ),
                            y4,
                        )
                        for c in cutlass.range_constexpr(4):
                            s_y[ey + v4 * 4 + c] = y4[c]
                    dx4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    pv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    dr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    for c in cutlass.range_constexpr(4):
                        dx4[c] = Float32(0.0)
                        pv4[c] = Float32(0.0)
                    if lead:
                        for c in cutlass.range_constexpr(4):
                            pq = sbx * Int64(HL) + Int64(hg * 4 + c) * Int64(C) + Int64(pi_)
                            dx4[c] = pDX[pq]
                            pv4[c] = pP[pq]
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(wDraw, slot * Int64(HL) + Int64(hg * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                        dr4,
                    )
                    es = (soff + t) * 12
                    for c in cutlass.range_constexpr(4):
                        s_sc[es + c] = dx4[c]
                        s_sc[es + 4 + c] = pv4[c]
                        s_sc[es + 8 + c] = dr4[c]
        cute.arch.barrier()
        nce = ne - cb
        if nce > CHE2:
            nce = Int32(CHE2)
        lo = elo - cb
        if lo < Int32(0):
            lo = Int32(0)
        hi = ehi - cb
        if hi > nce:
            hi = nce
        for t0 in cutlass.range(lo, hi, GCB):
            qv = cute.make_rmem_tensor(cute.make_layout((4, GCB)), Float32)
            gv = cute.make_rmem_tensor(cute.make_layout((4, GCB)), Float32)
            gqv = cute.make_rmem_tensor(cute.make_layout((2, GCB)), Float32)
            sc = cute.make_rmem_tensor(cute.make_layout((5, GCB)), Float32)
            for u in cutlass.range_constexpr(GCB):
                t = t0 + u
                ok = t < hi
                ts = t if ok else lo
                e_ = soff + ts
                iv = s_i[e_]
                isp = ok and (iv >= Int32(0))
                i = iv if iv >= Int32(0) else -iv - Int32(1)
                for c in cutlass.range_constexpr(4):
                    qv[c, u] = Float32(0.0)
                    gv[c, u] = Float32(0.0)
                if isp:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mQ, qhb + Int64(i) * Int64(sq_n), Float32, 16), cute.make_layout(4)
                        ),
                        qv[None, u],
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mGo, ghb + Int64(i) * Int64(sgo_n), Float32, 16),
                            cute.make_layout(4),
                        ),
                        gv[None, u],
                    )
                gqb = gqhb + Int64(i) * Int64(sgq_n)
                gqv[0, u] = ld(mGq, gqb)
                gqv[1, u] = ld(mGq, gqb + Int64(32))
            for u in cutlass.range_constexpr(GCB):
                t = t0 + u
                ok = t < hi
                ts = t if ok else lo
                e_ = soff + ts
                isp = ok and (s_i[e_] >= Int32(0))
                dxv = s_sc[e_ * 12 + hl]
                pvv = s_sc[e_ * 12 + 4 + hl]
                drv = s_sc[e_ * 12 + 8 + hl]
                sc[0, u] = dxv if isp else Float32(0.0)
                sc[1, u] = pvv if isp else Float32(0.0)
                sc[2, u] = drv if ok else Float32(0.0)
                ya = s_y[e_ * 20 + 4 + lane16]
                sc[3, u] = s_y[e_ * 20 + rlo] * ya
                sc[4, u] = s_y[e_ * 20 + rlo + 2] * ya
            for u in cutlass.range_constexpr(GCB):
                for c in cutlass.range_constexpr(4):
                    dkr[c] = dkr[c] + sc[0, u] * qv[c, u]
                    dvr[c] = dvr[c] + sc[1, u] * gv[c, u]
                dgr[0] = dgr[0] + sc[2, u] * (gqv[0, u] * sc[3, u])
                dgr[1] = dgr[1] + sc[2, u] * (gqv[1, u] * sc[4, u])
    if cutlass.const_expr(not PAIR):
        if cg == 1:
            for c in cutlass.range_constexpr(4):
                s_red[(warp % 4) * 320 + lane * 4 + c] = dkr[c]
                s_red[(warp % 4) * 320 + 128 + lane * 4 + c] = dvr[c]
            s_red[(warp % 4) * 320 + 256 + lane] = dgr[0]
            s_red[(warp % 4) * 320 + 288 + lane] = dgr[1]
        cute.arch.barrier()
        if cg == 0:
            for c in cutlass.range_constexpr(4):
                dkr[c] = dkr[c] + s_red[warp * 320 + lane * 4 + c]
                dvr[c] = dvr[c] + s_red[warp * 320 + 128 + lane * 4 + c]
            dgr[0] = dgr[0] + s_red[warp * 320 + 256 + lane]
            dgr[1] = dgr[1] + s_red[warp * 320 + 288 + lane]
    dostore = jok
    if cutlass.const_expr(not PAIR):
        dostore = dostore and (cg == 0)
    if dostore:
        dkb = (
            Int64(p) * Int64(sdk_p)
            + Int64(h) * Int64(sdk_h)
            + Int64(j) * Int64(sdk_n)
            + Int64(lane * 4)
        )
        dvb = (
            Int64(p) * Int64(sdv_p)
            + Int64(h) * Int64(sdv_h)
            + Int64(j) * Int64(sdv_n)
            + Int64(lane * 4)
        )
        for c in cutlass.range_constexpr(4):
            dkr[c] = Float32(scale) * dkr[c]
        cute.autovec_copy(dkr, cute.make_tensor(gptr(mDk, dkb, Float32, 16), cute.make_layout(4)))
        cute.autovec_copy(dvr, cute.make_tensor(gptr(mDv, dvb, Float32, 16), cute.make_layout(4)))
        if mRp[p * (TR + 1)] == mRp[p * (TR + 1) + TR]:
            z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for c in cutlass.range_constexpr(4):
                z4[c] = Float32(0.0)
            dkz = (
                Int64(p) * Int64(sdk_p)
                + Int64(HL + h) * Int64(sdk_h)
                + Int64(j) * Int64(sdk_n)
                + Int64(lane * 4)
            )
            dvz = (
                Int64(p) * Int64(sdv_p)
                + Int64(HL + h) * Int64(sdv_h)
                + Int64(j) * Int64(sdv_n)
                + Int64(lane * 4)
            )
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDk, dkz, Float32, 16), cute.make_layout(4))
            )
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDv, dvz, Float32, 16), cute.make_layout(4))
            )
        gko = ((Int64(p) * Int64(N) + Int64(j)) * Int64(HL) + Int64(h)) * Int64(NB_)
        mDgk[gko + Int64(lane)] = dgr[0]
        mDgk[gko + Int64(lane + 32)] = dgr[1]


@cute.kernel
def k_lcol16(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mGq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgk: cute.Tensor,
    mCnt: cute.Tensor,
    mOff: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    wY: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pP: cute.Tensor,
    pDX: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    scale: Float64,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    mDD: cute.Tensor,
    mPar: cute.Tensor,
    mDnA: cute.Tensor,
    mDn: cute.Tensor,
    mDpar: cute.Tensor,
    wG: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    wDell: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    pDS: cute.Tensor,
    pX: cute.Tensor,
    wDphi: cute.Tensor,
    wNs: cute.Tensor,
    lc: Float32,
    cubic: Float32,
    NG: Int32,
    ILV: Int32,
    NRT: Int32,
    mRp: cute.Tensor,
    TR: Int32,
    mDposA: cute.Tensor,
    mDposw: cute.Tensor,
    mDpos: cute.Tensor,
    NP3: Int32,
    HL: cutlass.Constexpr[int],
    PAIR: cutlass.Constexpr[bool],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
):
    bid0, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    s_gdD = smem.allocate_tensor(Float32, cute.make_layout(2 * HL * NCH), byte_alignment=16)
    s_gred = smem.allocate_tensor(Float32, cute.make_layout(2 * (NTG // 32) * 3), byte_alignment=16)
    per = ILV + 1
    isg = Int32(0)
    gb = Int32(0)
    bid = bid0
    if bid0 < per * NG:
        if bid0 % per == 0:
            isg = Int32(1)
            gb = bid0 // per
        else:
            bid = bid0 - bid0 // per - 1
    else:
        bid = bid0 - NG
    s_red = smem.allocate_tensor(
        Float32, cute.make_layout(4 * 4 if PAIR else 4 * 320), byte_alignment=16
    )
    s_i = smem.allocate_tensor(Int32, cute.make_layout(2 * CHE2), byte_alignment=16)
    s_sc = smem.allocate_tensor(Float32, cute.make_layout(2 * CHE2 * 12), byte_alignment=16)
    s_y = smem.allocate_tensor(Float32, cute.make_layout(2 * CHE2 * 20), byte_alignment=16)
    sFl = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    if isg != Int32(0):
        if cutlass.const_expr(WG or WP):
            tidf, _, _ = cute.arch.thread_idx()
            for idx in cutlass.range(gb * NTD + tidf, NP3, NG * NTD):
                if cutlass.const_expr(WG):
                    mDpos[idx] = mDposA[idx] + mDposw[idx]
                else:
                    mDpos[idx] = mDposA[idx]
            geom_body16(
                mDD,
                mPar,
                mDnA,
                mDn,
                mDpar,
                wG,
                wY,
                wSP,
                pT,
                pNc,
                wDell,
                wS,
                wSD,
                pDS,
                pX,
                wDphi,
                wNs,
                NR,
                C,
                lc,
                cubic,
                gb,
                NRT,
                s_gdD,
                s_gred,
                HL,
                WG,
                WP,
                HS,
            )
    else:
        listcol_body16(
            mQ,
            mGo,
            mGq,
            mDk,
            mDv,
            mDgk,
            mCnt,
            mOff,
            mInvR,
            mInvL,
            wY,
            wDraw,
            wSP,
            pSt,
            pP,
            pDX,
            N,
            NR,
            C,
            scale,
            sq_p,
            sq_h,
            sq_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            bid,
            s_i,
            s_sc,
            s_y,
            s_red,
            sFl,
            mRp,
            TR,
            HL,
            PAIR,
            HS,
        )


@cute.kernel
def k_dense(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDposw: cute.Tensor,
    wDelD: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    scale: Float64,
    RS: Int32,
    NKB: Int32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    KB: cutlass.Constexpr[int],
):
    bid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(Float32, cute.make_layout(DBQ * PQ), byte_alignment=16)
    sGo = smem.allocate_tensor(Float32, cute.make_layout(DBQ * PQ), byte_alignment=16)
    sK = smem.allocate_tensor(Float32, cute.make_layout(KB * PQ), byte_alignment=16)
    sV = smem.allocate_tensor(Float32, cute.make_layout(KB * PQ), byte_alignment=16)
    sP = smem.allocate_tensor(Float32, cute.make_layout(DBQ * PP), byte_alignment=16)
    sX = smem.allocate_tensor(Float32, cute.make_layout(DBQ * PP), byte_alignment=16)
    sRF = smem.allocate_tensor(Float32, cute.make_layout(DBQ * 8), byte_alignment=16)
    sRI = smem.allocate_tensor(Int32, cute.make_layout(DBQ * 2), byte_alignment=16)
    sCF = smem.allocate_tensor(Float32, cute.make_layout(KB * 4), byte_alignment=16)
    sCI = smem.allocate_tensor(Int32, cute.make_layout(KB * 2), byte_alignment=16)
    sDpc = smem.allocate_tensor(Float32, cute.make_layout(KB * 4), byte_alignment=16)
    sFl = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    sRed = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
    sDpPair = smem.allocate_tensor(Float32, cute.make_layout(4 * KB * 3), byte_alignment=16)
    lb = bid
    hd = (lb // NKB) % HL
    pz = lb // (NKB * HL)
    p_ = pz // RS
    rpa_ = mRp[p_ * (TR + 1)]
    rpb_ = mRp[p_ * (TR + 1) + TR]
    if rpa_ != rpb_:
        dense_body(
            mQ,
            mK,
            mV,
            mGo,
            mO32,
            mLse,
            mHm,
            mPos,
            mAm,
            mSid,
            mPar,
            mRp,
            mCols,
            mDq,
            mDk,
            mDv,
            mDpar,
            mDposw,
            N,
            NR,
            row0,
            TR,
            W,
            scale,
            RS,
            sq_p,
            sq_h,
            sq_n,
            sk_p,
            sk_h,
            sk_n,
            sv_p,
            sv_h,
            sv_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sdq_p,
            sdq_h,
            sdq_n,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            lb % NKB,
            hd,
            pz,
            wDelD,
            sQ,
            sGo,
            sK,
            sV,
            sP,
            sX,
            sRF,
            sRI,
            sCF,
            sCI,
            sDpc,
            sDpPair,
            sFl,
            sRed,
            H,
            HL,
            WG,
            WP,
            KB,
        )


@cute.jit
def dense_body(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDposw: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    scale: Float64,
    RS: Int32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    kb: Int32,
    hd: Int32,
    pz: Int32,
    wDelD: cute.Tensor,
    sQ: cute.Tensor,
    sGo: cute.Tensor,
    sK: cute.Tensor,
    sV: cute.Tensor,
    sP: cute.Tensor,
    sX: cute.Tensor,
    sRF: cute.Tensor,
    sRI: cute.Tensor,
    sCF: cute.Tensor,
    sCI: cute.Tensor,
    sDpc: cute.Tensor,
    sDpPair: cute.Tensor,
    sFl: cute.Tensor,
    sRed: cute.Tensor,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    KB: cutlass.Constexpr[int],
):
    KPT = KB // 8
    tid, _, _ = cute.arch.thread_idx()
    p = pz // RS
    split = pz % RS
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    h = HL + hd
    key0 = kb * KB
    c1 = mPar[4]
    a1 = mPar[5]
    b1 = mPar[6]
    m1 = mPar[7]
    dl = mPar[8]
    rdl = Float32(1.0) / dl
    rc1 = Float32(1.0) / c1
    scl = Float32(scale)

    rpa = mRp[p * (TR + 1)]
    rpb = mRp[p * (TR + 1) + TR]
    if tid < KB and rpb > rpa:
        jj = key0 + tid
        amv = Int32(0)
        sdv = Int32(-1)
        px = Float32(0.0)
        py = Float32(0.0)
        pz_ = Float32(0.0)
        if jj < N:
            amv = mAm[p * N + jj]
            sdv = mSid[p * N + jj]
            px = mPos[(p * N + jj) * 3 + 0]
            py = mPos[(p * N + jj) * 3 + 1]
            pz_ = mPos[(p * N + jj) * 3 + 2]
        sCI[tid * 2 + 0] = amv
        sCI[tid * 2 + 1] = sdv
        sCF[tid * 4 + 0] = px
        sCF[tid * 4 + 1] = py
        sCF[tid * 4 + 2] = pz_
    if tid < KB:
        for c in cutlass.range_constexpr(4):
            sDpc[tid * 4 + c] = Float32(0.0)

    dKa = cute.make_rmem_tensor(cute.make_layout(4 * KPT), Float32)
    dVa = cute.make_rmem_tensor(cute.make_layout(4 * KPT), Float32)
    for e in cutlass.range_constexpr(4 * KPT):
        dKa[e] = Float32(0.0)
        dVa[e] = Float32(0.0)
    Sa = cute.make_rmem_tensor(cute.make_layout(KPT), Float32)
    Da = cute.make_rmem_tensor(cute.make_layout(KPT), Float32)
    dQa = cute.make_rmem_tensor(cute.make_layout(16), Float32)
    rowacc = cute.make_rmem_tensor(cute.make_layout(3), Float32)
    colacc = cute.make_rmem_tensor(cute.make_layout(3 * KPT), Float32)
    dpc = Float32(0.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    tx = tid % 8
    ty = tid // 8
    _kq = tid // 16
    _dq4 = (tid % 16) * 4
    tb = key0 // 128
    nblk = Int32(0)
    kvl = Int32(0)
    cute.arch.barrier()

    for a in cutlass.range(TR):
        rs = mRp[p * (TR + 1) + a]
        re = mRp[p * (TR + 1) + a + 1]
        listed = Int32(0)
        for e in cutlass.range(rs, re):
            if mCols[p * W + e] == tb:
                listed = Int32(1)
        if listed != Int32(0):
            for rbk in cutlass.range_constexpr(128 // DBQ):
                rb0 = a * 128 + rbk * DBQ
                mine = (nblk % RS) == split
                nblk = nblk + Int32(1)
                if rb0 < NR and mine:
                    if tid == 0:
                        sFl[0] = Int32(0)
                    if tid < DBQ:
                        rr = rb0 + tid
                        hmv = Float32(0.0)
                        lsev = Float32(0.0)
                        amv = Int32(0)
                        sdv = Int32(-1)
                        px = Float32(0.0)
                        py = Float32(0.0)
                        pz_ = Float32(0.0)
                        delv = Float32(0.0)
                        if rr < NR:
                            hmv = mHm[(p * NR + rr) * H + h]
                            lsev = mLse[(p * H + h) * NR + rr]
                            delv = wDelD[(p * (H - HL) + hd) * NR + rr]
                            gi = row0 + rr
                            amv = mAm[p * N + gi]
                            sdv = mSid[p * N + gi]
                            px = mPos[(p * N + gi) * 3 + 0]
                            py = mPos[(p * N + gi) * 3 + 1]
                            pz_ = mPos[(p * N + gi) * 3 + 2]
                        sRF[tid * 8 + 0] = lsev
                        sRF[tid * 8 + 1] = delv
                        sRF[tid * 8 + 2] = hmv
                        sRF[tid * 8 + 3] = px
                        sRF[tid * 8 + 4] = py
                        sRF[tid * 8 + 5] = pz_
                        sRI[tid * 2 + 0] = amv
                        sRI[tid * 2 + 1] = sdv
                    cute.arch.barrier()
                    row_live = Int32(0)
                    for k4_ in cutlass.range_constexpr(DBQ // 8):
                        rsk = warp * (DBQ // 8) + k4_
                        sdr = sRI[rsk * 2 + 1]
                        okr = (
                            (sRF[rsk * 8 + 2] != Float32(0.0))
                            and (sRI[rsk * 2 + 0] != Int32(0))
                            and (sdr >= Int32(0))
                        )
                        lk = lane % KB
                        okk = (
                            (lane < KB)
                            and (sCI[lk * 2 + 0] != Int32(0))
                            and (sCI[lk * 2 + 1] == sdr)
                        )
                        bal = cute.arch.vote_ballot_sync(okr and okk)
                        if bal != Int32(0):
                            row_live = Int32(1)
                        if lane == 0 and bal != Int32(0):
                            cute.arch.atomic_or(sFl.iterator, Int32(1))
                    cute.arch.barrier()
                    sdr_k = sRI[lane * 2 + 1]
                    row_ok_k = (
                        (sRF[lane * 8 + 2] != Float32(0.0))
                        and (sRI[lane * 2 + 0] != Int32(0))
                        and (sdr_k >= Int32(0))
                    )
                    key_k = warp * KPT
                    key_match = (sCI[key_k * 2 + 0] != Int32(0)) and (sCI[key_k * 2 + 1] == sdr_k)
                    for i4 in cutlass.range_constexpr(1, KPT):
                        key_k = warp * KPT + i4
                        key_match = key_match or (
                            (sCI[key_k * 2 + 0] != Int32(0)) and (sCI[key_k * 2 + 1] == sdr_k)
                        )
                    key_live = cute.arch.vote_any_sync(row_ok_k and key_match)
                    if sFl[0] != Int32(0):
                        if kvl == Int32(0):
                            kvl = Int32(1)
                            NKV = KB * 32 // NTD
                            k4s = cute.make_rmem_tensor(cute.make_layout((4, NKV)), Float32)
                            v4s = cute.make_rmem_tensor(cute.make_layout((4, NKV)), Float32)
                            for u in cutlass.range_constexpr(NKV):
                                idx = tid + u * NTD
                                jj = key0 + idx // 32
                                d4 = idx % 32
                                for c in cutlass.range_constexpr(4):
                                    k4s[c, u] = Float32(0.0)
                                    v4s[c, u] = Float32(0.0)
                                if jj < N:
                                    kbo = (
                                        Int64(p) * Int64(sk_p)
                                        + Int64(h) * Int64(sk_h)
                                        + Int64(jj) * Int64(sk_n)
                                        + Int64(d4 * 4)
                                    )
                                    vbo = (
                                        Int64(p) * Int64(sv_p)
                                        + Int64(h) * Int64(sv_h)
                                        + Int64(jj) * Int64(sv_n)
                                        + Int64(d4 * 4)
                                    )
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(mK, kbo, Float32, 16), cute.make_layout(4)
                                        ),
                                        k4s[None, u],
                                    )
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(mV, vbo, Float32, 16), cute.make_layout(4)
                                        ),
                                        v4s[None, u],
                                    )
                            for u in cutlass.range_constexpr(NKV):
                                idx = tid + u * NTD
                                kr = idx // 32
                                d4 = idx % 32
                                cute.autovec_copy(
                                    k4s[None, u],
                                    cute.make_tensor(
                                        gptr(sK, kr * PQ + d4 * 4, Float32, 16), cute.make_layout(4)
                                    ),
                                )
                                cute.autovec_copy(
                                    v4s[None, u],
                                    cute.make_tensor(
                                        gptr(sV, kr * PQ + d4 * 4, Float32, 16), cute.make_layout(4)
                                    ),
                                )
                        NQG = DBQ * 32 // NTD
                        q4s = cute.make_rmem_tensor(cute.make_layout((4, NQG)), Float32)
                        g4s = cute.make_rmem_tensor(cute.make_layout((4, NQG)), Float32)
                        for u in cutlass.range_constexpr(NQG):
                            idx = tid + u * NTD
                            gr_ = rb0 + idx // 32
                            d4 = idx % 32
                            for c in cutlass.range_constexpr(4):
                                q4s[c, u] = Float32(0.0)
                                g4s[c, u] = Float32(0.0)
                            if gr_ < NR:
                                qbo = (
                                    Int64(p) * Int64(sq_p)
                                    + Int64(h) * Int64(sq_h)
                                    + Int64(gr_) * Int64(sq_n)
                                    + Int64(d4 * 4)
                                )
                                gbo = (
                                    Int64(p) * Int64(sgo_p)
                                    + Int64(gr_) * Int64(sgo_n)
                                    + Int64(h) * Int64(sgo_h)
                                    + Int64(d4 * 4)
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(mQ, qbo, Float32, 16), cute.make_layout(4)
                                    ),
                                    q4s[None, u],
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(mGo, gbo, Float32, 16), cute.make_layout(4)
                                    ),
                                    g4s[None, u],
                                )
                        for u in cutlass.range_constexpr(NQG):
                            idx = tid + u * NTD
                            rr = idx // 32
                            d4 = idx % 32
                            cute.autovec_copy(
                                q4s[None, u],
                                cute.make_tensor(
                                    gptr(sQ, rr * PQ + d4 * 4, Float32, 16), cute.make_layout(4)
                                ),
                            )
                            cute.autovec_copy(
                                g4s[None, u],
                                cute.make_tensor(
                                    gptr(sGo, rr * PQ + d4 * 4, Float32, 16), cute.make_layout(4)
                                ),
                            )
                        cute.arch.barrier()
                        for e in cutlass.range_constexpr(3):
                            rowacc[e] = Float32(0.0)
                        for e in cutlass.range_constexpr(3 * KPT):
                            colacc[e] = Float32(0.0)
                        if row_live != Int32(0):
                            dh0 = (ty % 2) * (DH_ // 2)
                            rw0 = ty - ty % 2
                            S2 = cute.make_rmem_tensor(cute.make_layout((2, KPT)), Float32)
                            D2_ = cute.make_rmem_tensor(cute.make_layout((2, KPT)), Float32)
                            for e in cutlass.range_constexpr(KPT):
                                for r2 in cutlass.range_constexpr(2):
                                    S2[r2, e] = Float32(0.0)
                                    D2_[r2, e] = Float32(0.0)
                            for dd in cutlass.range(0, DH_ // 2, 4, unroll=4):
                                q0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
                                g0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
                                for r2 in cutlass.range_constexpr(2):
                                    lds4(sQ, (rw0 + r2) * PQ + dh0 + dd, q0[None, r2])
                                    lds4(sGo, (rw0 + r2) * PQ + dh0 + dd, g0[None, r2])
                                for c in cutlass.range_constexpr(KPT):
                                    k4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    lds4(sK, (tx + 8 * c) * PQ + dh0 + dd, k4)
                                    lds4(sV, (tx + 8 * c) * PQ + dh0 + dd, v4)
                                    for r2 in cutlass.range_constexpr(2):
                                        for e4 in cutlass.range_constexpr(4):
                                            S2[r2, c] = S2[r2, c] + q0[e4, r2] * k4[e4]
                                            D2_[r2, c] = D2_[r2, c] + g0[e4, r2] * v4[e4]
                            mr = ty % 2
                            for c in cutlass.range_constexpr(KPT):
                                sk_ = S2[1, c] if mr == 0 else S2[0, c]
                                dk_ = D2_[1, c] if mr == 0 else D2_[0, c]
                                sm_ = S2[0, c] if mr == 0 else S2[1, c]
                                dm_ = D2_[0, c] if mr == 0 else D2_[1, c]
                                Sa[c] = sm_ + cute.arch.shuffle_sync_bfly(sk_, offset=8)
                                Da[c] = dm_ + cute.arch.shuffle_sync_bfly(dk_, offset=8)
                            row = ty
                            lse_r = sRF[row * 8 + 0]
                            del_r = sRF[row * 8 + 1]
                            hm_r = sRF[row * 8 + 2]
                            pxr = sRF[row * 8 + 3]
                            pyr = sRF[row * 8 + 4]
                            pzr = sRF[row * 8 + 5]
                            am_r = sRI[row * 2 + 0]
                            sd_r = sRI[row * 2 + 1]
                            for c in cutlass.range_constexpr(KPT):
                                key = tx + 8 * c
                                am_c = sCI[key * 2 + 0]
                                sd_c = sCI[key * 2 + 1]
                                ddx = pxr - sCF[key * 4 + 0]
                                ddy = pyr - sCF[key * 4 + 1]
                                ddz = pzr - sCF[key * 4 + 2]
                                d2 = ddx * ddx + ddy * ddy + ddz * ddz
                                dpos_ = d2 > Float32(1e-12)
                                dist = (
                                    cute.math.sqrt(cute.arch.fmax(d2, Float32(1e-12)))
                                    if dpos_
                                    else Float32(0.0)
                                )
                                rdist = cute.arch.rcp_approx(dist if dpos_ else Float32(1.0))
                                valid = (
                                    (am_r != Int32(0))
                                    and (am_c != Int32(0))
                                    and (sd_r == sd_c)
                                    and (sd_r >= Int32(0))
                                )
                                act = (hm_r != Float32(0.0)) and valid
                                env1, edd1, edc1, eda1, edb1 = env_fn_rf(
                                    dist, rdist, c1, rc1, a1, b1
                                )
                                inwin = env1 > Float32(0.0)
                                tt, ttp = taper_fn_r(dist, c1, rdl)
                                x = Sa[c] * scl
                                cx, cxd = cap_fn_f(x)
                                sc = (
                                    (tt * cx + m1 * (Float32(1.0) - env1))
                                    if inwin
                                    else Float32(HARD)
                                )
                                pe = cute.math.exp(sc - lse_r, fastmath=True)
                                pv = pe if act else Float32(0.0)
                                dsv = pv * (Da[c] - del_r)
                                ain = act and inwin
                                dxv = (dsv * tt * cxd) if ain else Float32(0.0)
                                if cutlass.const_expr(WG):
                                    agd = ain and dpos_
                                    ddv = dsv * (cx * ttp - m1 * edd1) * rdist
                                    tdx = (ddv * ddx) if agd else Float32(0.0)
                                    tdy = (ddv * ddy) if agd else Float32(0.0)
                                    tdz = (ddv * ddz) if agd else Float32(0.0)
                                    rowacc[0] = rowacc[0] + tdx
                                    rowacc[1] = rowacc[1] + tdy
                                    rowacc[2] = rowacc[2] + tdz
                                    colacc[c * 3 + 0] = colacc[c * 3 + 0] - tdx
                                    colacc[c * 3 + 1] = colacc[c * 3 + 1] - tdy
                                    colacc[c * 3 + 2] = colacc[c * 3 + 2] - tdz
                                if cutlass.const_expr(WP):
                                    dpc = dpc + (
                                        (dsv * (-cx * ttp - m1 * edc1)) if ain else Float32(0.0)
                                    )
                                    dpa = dpa + ((dsv * (-m1 * eda1)) if ain else Float32(0.0))
                                    dpb = dpb + ((dsv * (-m1 * edb1)) if ain else Float32(0.0))
                                sP[row * PP + key] = pv
                                sX[row * PP + key] = dxv
                            if cutlass.const_expr(WG):
                                for e in cutlass.range_constexpr(3):
                                    v_ = rowacc[e]
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=1)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=2)
                                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=4)
                                    rowacc[e] = v_
                                if tx == 0:
                                    gr_ = rb0 + ty
                                    if gr_ < NR:
                                        for k3 in cutlass.range_constexpr(3):
                                            if rowacc[k3] != Float32(0.0):
                                                atadd(
                                                    mDposw,
                                                    (p * N + row0 + gr_) * 3 + k3,
                                                    rowacc[k3],
                                                )
                                for c in cutlass.range_constexpr(KPT):
                                    for k3 in cutlass.range_constexpr(3):
                                        v_ = colacc[c * 3 + k3]
                                        v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=8)
                                        v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=16)
                                        colacc[c * 3 + k3] = v_
                                        if lane < 8 and (warp & 1) == 0:
                                            sDpPair[((warp // 2) * KB + tx + 8 * c) * 3 + k3] = v_
                        else:
                            row = ty
                            for c in cutlass.range_constexpr(KPT):
                                key = tx + 8 * c
                                sP[row * PP + key] = Float32(0.0)
                                sX[row * PP + key] = Float32(0.0)
                            if cutlass.const_expr(WG):
                                if lane < 8 and (warp & 1) == 0:
                                    for c in cutlass.range_constexpr(KPT):
                                        for k3 in cutlass.range_constexpr(3):
                                            sDpPair[((warp // 2) * KB + tx + 8 * c) * 3 + k3] = (
                                                Float32(0.0)
                                            )
                        cute.arch.barrier()
                        if cutlass.const_expr(WG):
                            if lane < 8 and (warp & 1) != 0:
                                for c in cutlass.range_constexpr(KPT):
                                    for k3 in cutlass.range_constexpr(3):
                                        v_ = (
                                            colacc[c * 3 + k3]
                                            + sDpPair[((warp // 2) * KB + tx + 8 * c) * 3 + k3]
                                        )
                                        if v_ != Float32(0.0):
                                            cute.arch.atomic_add(
                                                sDpc.iterator + ((tx + 8 * c) * 4 + k3), v_
                                            )
                        if key_live:
                            for rr in cutlass.range(DBQ, unroll=4):
                                pk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                xk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                if cutlass.const_expr(KPT == 4):
                                    lds4(sP, rr * PP + warp * 4, pk)
                                    lds4(sX, rr * PP + warp * 4, xk)
                                else:
                                    for i4 in cutlass.range_constexpr(KPT):
                                        pk[i4] = sP[rr * PP + warp * KPT + i4]
                                        xk[i4] = sX[rr * PP + warp * KPT + i4]
                                for m in cutlass.range_constexpr(4):
                                    gv = sGo[rr * PQ + m * 32 + lane]
                                    qv = sQ[rr * PQ + m * 32 + lane]
                                    for i4 in cutlass.range_constexpr(KPT):
                                        dVa[i4 * 4 + m] = dVa[i4 * 4 + m] + pk[i4] * gv
                                        dKa[i4 * 4 + m] = dKa[i4 * 4 + m] + xk[i4] * qv
                        if row_live != Int32(0):
                            for e in cutlass.range_constexpr(16):
                                dQa[e] = Float32(0.0)
                            for kk in cutlass.range(KB, unroll=4):
                                xs = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for i4 in cutlass.range_constexpr(4):
                                    xs[i4] = sX[(warp * 4 + i4) * PP + kk]
                                for m in cutlass.range_constexpr(4):
                                    kv = sK[kk * PQ + m * 32 + lane]
                                    for i4 in cutlass.range_constexpr(4):
                                        dQa[i4 * 4 + m] = dQa[i4 * 4 + m] + xs[i4] * kv
                            for i4 in cutlass.range_constexpr(4):
                                gr_ = rb0 + warp * 4 + i4
                                if gr_ < NR:
                                    dqb = (
                                        Int64(p) * Int64(sdq_p)
                                        + Int64(h) * Int64(sdq_h)
                                        + Int64(gr_) * Int64(sdq_n)
                                        + Int64(lane)
                                    )
                                    for m in cutlass.range_constexpr(4):
                                        cute.arch.atomic_add(
                                            mDq.iterator + (dqb + Int64(m * 32)),
                                            Float32(scale) * dQa[i4 * 4 + m],
                                        )
                    cute.arch.barrier()
    for i4 in cutlass.range_constexpr(KPT):
        jj = key0 + warp * KPT + i4
        if jj < N:
            dkb = (
                Int64(p) * Int64(sdk_p)
                + Int64(h) * Int64(sdk_h)
                + Int64(jj) * Int64(sdk_n)
                + Int64(lane)
            )
            dvb = (
                Int64(p) * Int64(sdv_p)
                + Int64(h) * Int64(sdv_h)
                + Int64(jj) * Int64(sdv_n)
                + Int64(lane)
            )
            for m in cutlass.range_constexpr(4):
                o_ = Int64(m * 32)
                kvv = Float32(scale) * dKa[i4 * 4 + m]
                vvv = dVa[i4 * 4 + m]
                if RS == Int32(1):
                    st(mDk, dkb + o_, kvv)
                    st(mDv, dvb + o_, vvv)
                else:
                    if kvv != Float32(0.0):
                        cute.arch.atomic_add(mDk.iterator + (dkb + o_), kvv)
                    if vvv != Float32(0.0):
                        cute.arch.atomic_add(mDv.iterator + (dvb + o_), vvv)
    if cutlass.const_expr(WG):
        if tid < KB * 3:
            kc_ = tid // 3
            k3 = tid % 3
            jc_ = key0 + kc_
            if jc_ < N:
                vsum = sDpc[kc_ * 4 + k3]
                if vsum != Float32(0.0):
                    atadd(mDposw, (p * N + jc_) * 3 + k3, vsum)
    if cutlass.const_expr(WP):
        dpc = wsum(dpc)
        dpa = wsum(dpa)
        dpb = wsum(dpb)
        if lane == 0:
            sRed[warp * 3 + 0] = dpc
            sRed[warp * 3 + 1] = dpa
            sRed[warp * 3 + 2] = dpb
        cute.arch.barrier()
        if tid < 3:
            acc = Float32(0.0)
            for ww in cutlass.range_constexpr(NTD // 32):
                acc = acc + sRed[ww * 3 + tid]
            atadd(mDpar, p * 6 + 3 + tid, acc)


@cute.kernel
def k_final(
    mDposA: cute.Tensor,
    mDposw: cute.Tensor,
    mDpos: cute.Tensor,
    tot: Int64,
    WG: cutlass.Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    idx = Int64(bid) * Int64(256) + Int64(tid)
    if idx < tot:
        if cutlass.const_expr(WG):
            mDpos[idx] = mDposA[idx] + mDposw[idx]
        else:
            mDpos[idx] = mDposA[idx]


@cute.jit
def host(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mDD: cute.Tensor,
    mDnA: cute.Tensor,
    mDposA: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDn: cute.Tensor,
    mDpos: cute.Tensor,
    wG: cute.Tensor,
    wY: cute.Tensor,
    wW: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    wDell: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    pX: cute.Tensor,
    pXD: cute.Tensor,
    pP: cute.Tensor,
    pDS: cute.Tensor,
    pDX: cute.Tensor,
    pDEN: cute.Tensor,
    pDDG: cute.Tensor,
    mCnt: cute.Tensor,
    mOff: cute.Tensor,
    mCur: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    mDposw: cute.Tensor,
    wDf: cute.Tensor,
    pCo: cute.Tensor,
    pX64: cute.Tensor,
    wDphi: cute.Tensor,
    wDelD: cute.Tensor,
    wCl: cute.Tensor,
    wNs: cute.Tensor,
    wPerm: cute.Tensor,
    wMask: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    C: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    RS: Int32,
    scale: Float64,
    lc: Float32,
    cubic: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    stream: cuda.CUstream,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    KB: cutlass.Constexpr[int],
    WIDE: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
    PAIR: cutlass.Constexpr[bool],
    KBC: cutlass.Constexpr[int],
    MSK: cutlass.Constexpr[bool],
):
    k_list_row(
        mQ,
        mK,
        mV,
        mGo,
        mO32,
        mLse,
        mDD,
        mHm,
        mGq,
        mGk,
        mDisp,
        mDist,
        mCol,
        mPar,
        mDnA,
        mDq,
        mDgq,
        mDpar,
        mDn,
        wG,
        wY,
        wW,
        wS,
        wSD,
        wDell,
        wDraw,
        wSP,
        pSt,
        pT,
        pNc,
        pX,
        pXD,
        pP,
        pDS,
        pDX,
        pDEN,
        pDDG,
        wDf,
        pCo,
        pX64,
        wDphi,
        mCnt,
        wCl,
        wNs,
        mOff,
        mCur,
        mInvR,
        mInvL,
        mDposw,
        mDk,
        mDv,
        RS,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        wDelD,
        N,
        NR,
        C,
        scale,
        lc,
        cubic,
        sq_p,
        sq_h,
        sq_n,
        sk_p,
        sk_h,
        sk_n,
        sv_p,
        sv_h,
        sv_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sgq_p,
        sgq_n,
        sgq_h,
        sgk_p,
        sgk_n,
        sgk_h,
        sdq_p,
        sdq_h,
        sdq_n,
        H,
        HL,
        WG,
        WP,
        WIDE,
        HS,
    ).launch(
        grid=((HS * NR + NBLD) * P, 1, 1),
        block=(row_threads_half(HL, WIDE) if HS == 2 else row_threads(HL, WIDE), 1, 1),
        stream=stream,
        min_blocks_per_mp=(2 if WIDE else 4)
        if HS == 2
        else (1 if WIDE else (2 if HL >= 16 else 3)),
    )
    nkb = (N + KB - 1) // KB
    nlc = (((N + 1) // 2) if cutlass.const_expr(PAIR) else N) * P * (HL // 4)
    _ndc = nkb * HL * P * RS
    nkbm = (N + KBC - 1) // KBC
    if cutlass.const_expr(MSK):
        nt128 = (N + Int32(127)) // Int32(128)
        k_sort128(mPos, mAm, mRp, wPerm, N, TR, nt128).launch(
            grid=(P * nt128, 1, 1), block=(128, 1, 1), stream=stream
        )
        esp = (Int32(512) + P * TR - Int32(1)) // (P * TR)
        esp = esp if esp < Int32(16) else Int32(16)
        k_dcls(
            mHm,
            mLse,
            mPos,
            mAm,
            mSid,
            mPar,
            mRp,
            mCols,
            wPerm,
            wMask,
            N,
            NR,
            row0,
            TR,
            W,
            esp,
            H,
            HL,
            KBC,
        ).launch(grid=(P * TR * esp, 1, 1), block=(256, 1, 1), stream=stream)
    k_dmma(
        mQ,
        mK,
        mV,
        mGo,
        mLse,
        mHm,
        mPos,
        mAm,
        mSid,
        mPar,
        mRp,
        mCols,
        mDq,
        mDk,
        mDv,
        mDpar,
        mDposw,
        wDelD,
        wPerm,
        wMask,
        N,
        NR,
        row0,
        TR,
        W,
        scale,
        RS,
        nkbm,
        sq_p,
        sq_h,
        sq_n,
        sk_p,
        sk_h,
        sk_n,
        sv_p,
        sv_h,
        sv_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sdq_p,
        sdq_h,
        sdq_n,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        H,
        HL,
        WG,
        WP,
        KBC,
        MSK,
    ).launch(grid=(nkbm * HL * P * RS, 1, 1), block=(DNT, 1, 1), stream=stream)
    ng = (P * NR + 1) // 2 if cutlass.const_expr(WG or WP) else Int32(0)
    ilv = nlc // ng if cutlass.const_expr(WG or WP) else Int32(0)
    k_lcol(
        mQ,
        mGo,
        mGq,
        mDk,
        mDv,
        mDgk,
        mCnt,
        mOff,
        mInvR,
        mInvL,
        wY,
        wDraw,
        wSP,
        pSt,
        pP,
        pDX,
        N,
        NR,
        C,
        scale,
        sq_p,
        sq_h,
        sq_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sgq_p,
        sgq_n,
        sgq_h,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        mDD,
        mPar,
        mDnA,
        mDn,
        mDpar,
        wG,
        pT,
        pNc,
        wDell,
        wS,
        wSD,
        pDS,
        pX,
        wDphi,
        wNs,
        lc,
        cubic,
        ng,
        ilv,
        P * NR,
        mRp,
        TR,
        mDposA,
        mDposw,
        mDpos,
        P * N * 3,
        HL,
        PAIR,
        WG,
        WP,
        HS,
    ).launch(grid=(nlc + ng, 1, 1), block=(NTD, 1, 1), stream=stream, min_blocks_per_mp=4)
    if cutlass.const_expr(not (WG or WP)):
        k_final(mDposA, mDposw, mDpos, Int64(P) * Int64(N) * Int64(3), WG).launch(
            grid=((P * N * 3 + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
        )


@cute.jit
def host16(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mDD: cute.Tensor,
    mDnA: cute.Tensor,
    mDposA: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDn: cute.Tensor,
    mDpos: cute.Tensor,
    wG: cute.Tensor,
    wY: cute.Tensor,
    wW: cute.Tensor,
    wS: cute.Tensor,
    wSD: cute.Tensor,
    wDell: cute.Tensor,
    wDraw: cute.Tensor,
    wSP: cute.Tensor,
    pSt: cute.Tensor,
    pT: cute.Tensor,
    pNc: cute.Tensor,
    pX: cute.Tensor,
    pXD: cute.Tensor,
    pP: cute.Tensor,
    pDS: cute.Tensor,
    pDX: cute.Tensor,
    pDEN: cute.Tensor,
    pDDG: cute.Tensor,
    mCnt: cute.Tensor,
    mOff: cute.Tensor,
    mCur: cute.Tensor,
    mInvR: cute.Tensor,
    mInvL: cute.Tensor,
    mDposw: cute.Tensor,
    wDf: cute.Tensor,
    pCo: cute.Tensor,
    pX64: cute.Tensor,
    wDphi: cute.Tensor,
    wDelD: cute.Tensor,
    wCl: cute.Tensor,
    wNs: cute.Tensor,
    wNp: cute.Tensor,
    wPerm: cute.Tensor,
    wMask: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    C: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    RS: Int32,
    scale: Float64,
    lc: Float32,
    cubic: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    stream: cuda.CUstream,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    KB: cutlass.Constexpr[int],
    WIDE: cutlass.Constexpr[bool],
    HS: cutlass.Constexpr[int],
    PAIR: cutlass.Constexpr[bool],
    KBC: cutlass.Constexpr[int],
    MSK: cutlass.Constexpr[bool],
):
    k_pre16(
        mQ,
        mK,
        mV,
        mGo,
        mO32,
        mLse,
        mDD,
        mHm,
        mGq,
        mGk,
        mDisp,
        mDist,
        mCol,
        mPar,
        mDnA,
        mDq,
        mDgq,
        mDpar,
        mDn,
        wG,
        wY,
        wW,
        wS,
        wSD,
        wDell,
        wDraw,
        wSP,
        pSt,
        pT,
        pNc,
        pX,
        pXD,
        pP,
        pDS,
        pDX,
        pDEN,
        pDDG,
        wDf,
        pCo,
        pX64,
        wDphi,
        mCnt,
        wCl,
        wNs,
        mOff,
        mCur,
        mInvR,
        mInvL,
        mDposw,
        mDk,
        mDv,
        wNp,
        RS,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        wDelD,
        N,
        NR,
        C,
        scale,
        lc,
        cubic,
        sq_p,
        sq_h,
        sq_n,
        sk_p,
        sk_h,
        sk_n,
        sv_p,
        sv_h,
        sv_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sgq_p,
        sgq_n,
        sgq_h,
        sgk_p,
        sgk_n,
        sgk_h,
        sdq_p,
        sdq_h,
        sdq_n,
        H,
        HL,
        WG,
        WP,
        WIDE,
        HS,
    ).launch(
        grid=((HS * NR + NBLD) * P, 1, 1),
        block=(row_threads_half(HL, WIDE) if HS == 2 else row_threads(HL, WIDE), 1, 1),
        stream=stream,
        min_blocks_per_mp=(2 if WIDE else 4)
        if HS == 2
        else (1 if WIDE else (2 if HL >= 16 else 3)),
    )
    nkb = (N + KB - 1) // KB
    nlc = (((N + 1) // 2) if cutlass.const_expr(PAIR) else N) * P * (HL // 4)
    _ndc = nkb * HL * P * RS
    nkbm = (N + KBC - 1) // KBC
    if cutlass.const_expr(MSK):
        nt128 = (N + Int32(127)) // Int32(128)
        k_sort128(mPos, mAm, mRp, wPerm, N, TR, nt128).launch(
            grid=(P * nt128, 1, 1), block=(128, 1, 1), stream=stream
        )
        esp = (Int32(512) + P * TR - Int32(1)) // (P * TR)
        esp = esp if esp < Int32(16) else Int32(16)
        k_dcls(
            mHm,
            mLse,
            mPos,
            mAm,
            mSid,
            mPar,
            mRp,
            mCols,
            wPerm,
            wMask,
            N,
            NR,
            row0,
            TR,
            W,
            esp,
            H,
            HL,
            KBC,
        ).launch(grid=(P * TR * esp, 1, 1), block=(256, 1, 1), stream=stream)
    k_dmma(
        mQ,
        mK,
        mV,
        mGo,
        mLse,
        mHm,
        mPos,
        mAm,
        mSid,
        mPar,
        mRp,
        mCols,
        mDq,
        mDk,
        mDv,
        mDpar,
        mDposw,
        wDelD,
        wPerm,
        wMask,
        N,
        NR,
        row0,
        TR,
        W,
        scale,
        RS,
        nkbm,
        sq_p,
        sq_h,
        sq_n,
        sk_p,
        sk_h,
        sk_n,
        sv_p,
        sv_h,
        sv_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sdq_p,
        sdq_h,
        sdq_n,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        H,
        HL,
        WG,
        WP,
        KBC,
        MSK,
    ).launch(grid=(nkbm * HL * P * RS, 1, 1), block=(DNT, 1, 1), stream=stream)
    nrb = (NR + RBA - 1) // RBA
    k_att16(
        mQ,
        mK,
        mV,
        mGo,
        mLse,
        mHm,
        mPar,
        pCo,
        wNp,
        pDEN,
        pDDG,
        pT,
        pX64,
        pDS,
        pP,
        pDX,
        pX,
        pXD,
        mDq,
        NR,
        C,
        nrb,
        scale,
        sq_p,
        sq_h,
        sq_n,
        sk_p,
        sk_h,
        sk_n,
        sv_p,
        sv_h,
        sv_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sdq_p,
        sdq_h,
        sdq_n,
        H,
        HL,
    ).launch(grid=(HL, nrb, P), block=(NTA, 1, 1), stream=stream, min_blocks_per_mp=2)
    k_post16(
        mGq,
        mGk,
        mDgq,
        wG,
        wY,
        wDraw,
        wCl,
        wNs,
        wDphi,
        wSP,
        wW,
        wDf,
        wSD,
        wDell,
        pDEN,
        pDS,
        pP,
        pDDG,
        NR,
        C,
        sgq_p,
        sgq_n,
        sgq_h,
        sgk_p,
        sgk_n,
        sgk_h,
        HL,
        WG,
        WIDE,
    ).launch(
        grid=(NR, P, 1),
        block=(row_threads(HL, WIDE), 1, 1),
        stream=stream,
        min_blocks_per_mp=(1 if WIDE else (2 if HL >= 16 else 3)),
    )
    ng = (P * NR + 1) // 2 if cutlass.const_expr(WG or WP) else Int32(0)
    ilv = nlc // ng if cutlass.const_expr(WG or WP) else Int32(0)
    k_lcol16(
        mQ,
        mGo,
        mGq,
        mDk,
        mDv,
        mDgk,
        mCnt,
        mOff,
        mInvR,
        mInvL,
        wY,
        wDraw,
        wSP,
        pSt,
        pP,
        pDX,
        N,
        NR,
        C,
        scale,
        sq_p,
        sq_h,
        sq_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sgq_p,
        sgq_n,
        sgq_h,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        mDD,
        mPar,
        mDnA,
        mDn,
        mDpar,
        wG,
        pT,
        pNc,
        wDell,
        wS,
        wSD,
        pDS,
        pX,
        wDphi,
        wNs,
        lc,
        cubic,
        ng,
        ilv,
        P * NR,
        mRp,
        TR,
        mDposA,
        mDposw,
        mDpos,
        P * N * 3,
        HL,
        PAIR,
        WG,
        WP,
        HS,
    ).launch(grid=(nlc + ng, 1, 1), block=(NTD, 1, 1), stream=stream, min_blocks_per_mp=4)
    if cutlass.const_expr(not (WG or WP)):
        k_final(mDposA, mDposw, mDpos, Int64(P) * Int64(N) * Int64(3), WG).launch(
            grid=((P * N * 3 + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
        )


_COMPILED = {}
_COMPILED16 = {}
_MAXF = (1 << 31) - 1
_FFI = "--enable-tvm-ffi"
_TARGS = (
    [(Float32, 16)] * 3
    + [(Float32, 4), (Float32, 4), (Int32, 4)]
    + [(Float32, 16)] * 2
    + [(Float32, 4), (Int32, 4), (Int32, 4), (Float32, 4), (Float32, 4), (Int32, 4), (Int32, 4)]
    + [(Float32, 16), (Float32, 4), (Float32, 16), (Float32, 4), (Float32, 4), (Float32, 4)]
    + [(Float32, 16)] * 3
    + [(Float32, 4)] * 4
    + [(Float32, 4)]
    + [(Float32, 4)] * 7
    + [(Int32, 4), (Int32, 4), (Float32, 4), (Float32, 4)]
    + [(Float32, 4)] * 7
    + [(Int32, 4)] * 5
    + [(Float32, 4)]
    + [(Float32, 16), (Int32, 4), (Float32, 16), (Float32, 16), (Float32, 4)]
    + [(Int32, 4), (Int32, 4)]
)
_TARGS16 = _TARGS + [(Int32, 4), (Int32, 4), (Int32, 4)]
_TARGS = _TARGS + [(Int32, 4), (Int32, 4)]
_NSTR = 27


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _fake_stream():
    try:
        from cutlass.cute.runtime import make_fake_stream
    except ImportError:
        from cutlass.runtime import make_fake_stream
    return make_fake_stream()


def _get_compiled(H, HL, wg, wp, kb, wide, hs, pair, kbc, msk):
    key = (
        int(H),
        int(HL),
        bool(wg),
        bool(wp),
        int(kb),
        bool(wide),
        int(hs),
        bool(pair),
        int(kbc),
        bool(msk),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        fakes = [_fake(d, a) for d, a in _TARGS]
        args = (
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(32),
            Int32(0),
            Int32(1),
            Int32(4),
            Int32(1),
            Float64(1.0),
            Float32(6.0),
            Float32(1.0 / 36),
            *[Int32(8)] * _NSTR,
            _fake_stream(),
            int(H),
            int(HL),
            bool(wg),
            bool(wp),
            int(kb),
            bool(wide),
            int(hs),
            bool(pair),
            int(kbc),
            bool(msk),
        )
        fn = cute.compile(host, *args, options=_FFI)
        _COMPILED[key] = fn
    return fn


def _get_compiled16(H, HL, wg, wp, kb, wide, hs, pair, kbc, msk):
    key = (
        int(H),
        int(HL),
        bool(wg),
        bool(wp),
        int(kb),
        bool(wide),
        int(hs),
        bool(pair),
        int(kbc),
        bool(msk),
    )
    fn = _COMPILED16.get(key)
    if fn is None:
        fakes = [_fake(d, a) for d, a in _TARGS16]
        args = (
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(32),
            Int32(0),
            Int32(1),
            Int32(4),
            Int32(1),
            Float64(1.0),
            Float32(6.0),
            Float32(1.0 / 36),
            *[Int32(8)] * _NSTR,
            _fake_stream(),
            int(H),
            int(HL),
            bool(wg),
            bool(wp),
            int(kb),
            bool(wide),
            int(hs),
            bool(pair),
            int(kbc),
            bool(msk),
        )
        fn = cute.compile(host16, *args, options=_FFI)
        _COMPILED16[key] = fn
    return fn


_NSM = {}


def _num_sms(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _NSM.get(key)
    if n is None:
        n = int(torch.cuda.get_device_properties(key).multi_processor_count)
        _NSM[key] = n
    return n


def _cl(t):
    return t if t.numel() <= _MAXF else t.narrow(0, 0, _MAXF)


def _flat(t):
    return _cl(t.reshape(-1)) if t.is_contiguous() else _strided(t)[0]


def _strided(t):
    if t.dtype != torch.float32:
        raise ValueError("strided operands must be float32")
    st_ = t.stride()
    if st_[-1] != 1:
        raise ValueError("the last dim must be unit-stride")
    span = 1 + sum((sz - 1) * s_ for sz, s_ in zip(t.shape, st_)) if t.numel() else 1
    return t.as_strided((min(span, _MAXF),), (1,)), [int(s_) for s_ in st_[:-1]]


def run(
    q,
    k,
    v,
    nbr_disp,
    nbr_dist,
    nbr_col,
    gq,
    gk,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    list_cutoff,
    dv_cubic_scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    row0,
    o32,
    lse,
    go,
    dD,
    d_nbr_disp_acc,
    dpos_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
):
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = int(gq.shape[2])
    C = int(nbr_dist.shape[-1])
    W = int(tile_cols.shape[-1])
    TR = int(tile_rowptr.shape[1]) - 1
    if Dh != DH_ or H != 2 * HL or HL % 4 != 0 or not (4 <= HL <= 24) or int(gq.shape[3]) != NB_:
        raise ValueError(f"geometry outside the envelope: H={H} HL={HL} DH={Dh}")
    if params.numel() != 16:
        raise ValueError("params: expected the 16-float tailed buffer")
    dev = q.device
    fq, (sq_p, sq_h, sq_n) = _strided(q)
    fk, (sk_p, sk_h, sk_n) = _strided(k)
    fv, (sv_p, sv_h, sv_n) = _strided(v)
    fgo, (sgo_p, sgo_n, sgo_h) = _strided(go)
    fgq, (sgq_p, sgq_n, sgq_h) = _strided(gq)
    fgk, (sgk_p, sgk_n, sgk_h) = _strided(gk)
    fdq, (sdq_p, sdq_h, sdq_n) = _strided(dq)
    fdk, (sdk_p, sdk_h, sdk_n) = _strided(dk)
    fdv, (sdv_p, sdv_h, sdv_n) = _strided(dv)
    nsm = _num_sms(dev)
    nrb = (min(NR, 128 * TR) + DBQ - 1) // DBQ
    KB = 32
    KBC = 64
    if ((N + 63) // 64) * HL * P * min(4, nrb) * 2 < nsm:
        KBC = 32
    ndc = ((N + KBC - 1) // KBC) * HL * P
    RS = 1
    best = -1.0
    for rs_ in range(1, min(4, nrb) + 1):
        ctas = ndc * rs_
        waves = (ctas + nsm - 1) // nsm
        eff = ctas / (waves * nsm) - 0.02 * (rs_ - 1)
        if eff > best + 1e-9:
            best = eff
            RS = rs_
        if ctas >= 16 * nsm:
            break
    if ndc >= 4 * nsm:
        RS = 1
    if NR * P >= 2048 and TR >= 16:
        RS = max(RS, min(3, -(-8 * nsm // ndc), TR // 4))
    WIDE = NR * P <= 2 * nsm
    HS = 2 if (HL < 16 and (NR + NBLD) * P <= nsm) else 1
    pair_grid = ((N + 1) // 2) * P * (HL // 4)
    PAIR = pair_grid >= 4 * nsm or HL >= 12
    RC = P * NR * C
    f32 = torch.float32
    i32 = torch.int32
    split16 = HL >= 16
    wsf = torch.empty(HS * RC * 30 + RC * HL * 12 + P * N * 3 + 1024, dtype=f32, device=dev)
    o = 0

    def take(n):
        nonlocal o
        t = wsf.narrow(0, o, n)
        o += (n + 15) // 16 * 16
        return t

    wG = take(HS * RC * 8)
    wY = take(HS * RC * 20)
    wW = take(RC * HL)
    wS = take(RC * HL)
    wSD = take(RC * HL)
    wDell = take(RC * HL)
    wDraw = take(RC * HL)
    pT = take(HS * RC)
    pNc = take(HS * RC)
    pX = take(RC * HL)
    pP = take(RC * HL)
    pDS = take(RC * HL)
    pDX = take(RC * HL)
    pDEN = take(RC * HL)
    pDDG = take(RC * HL)
    dposw = take(P * N * 3)
    wDf = take(RC * HL)
    wsi = torch.empty(
        HS * (RC * 4 + P * NR)
        + RC * 2
        + 3 * P * NR
        + P * N * 3 * NBLD
        + (P * NR if split16 else 0)
        + 2048,
        dtype=i32,
        device=dev,
    )
    oi = 0

    def takei(n):
        nonlocal oi
        t = wsi.narrow(0, oi, n)
        oi += (n + 15) // 16 * 16
        return t

    wSP = takei(HS * RC)
    pSt = takei(HS * P * NR * (C + 1))
    invR = takei(RC)
    invL = takei(RC)
    cnt = takei(P * N * NBLD)
    off = takei(P * N * NBLD)
    cur = takei(P * N * NBLD)
    pCo = takei(HS * RC)
    wCl = takei(HS * RC)
    wNs = takei(P * NR)
    wNp = takei(P * NR) if split16 else None
    pX64 = wDell
    pXD = wDraw
    wDphi = torch.empty(HS * RC * 64 + 16, dtype=f32, device=dev)
    wDelD = torch.empty(P * (H - HL) * NR + 16, dtype=f32, device=dev)
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    get_compiled = _get_compiled16 if split16 else _get_compiled
    MSK = N * P >= 4096 and TR >= 16
    wPerm = torch.empty(P * N + 16 if MSK else 16, dtype=i32, device=dev)
    wMask = torch.empty(P * W * (128 // KBC) * 4 + 16 if MSK else 16, dtype=i32, device=dev)
    fn = get_compiled(
        H, HL, int(want_geom) != 0, int(want_params) != 0, KB, WIDE, HS, PAIR, KBC, MSK
    )
    if split16:
        fn(
            fq,
            fk,
            fv,
            _flat(nbr_disp),
            _flat(nbr_dist),
            _flat(nbr_col),
            fgq,
            fgk,
            _flat(pos),
            _flat(amask),
            _flat(sid),
            _flat(params),
            _flat(head_mask),
            _flat(tile_rowptr),
            _flat(tile_cols),
            _flat(o32),
            _flat(lse),
            fgo,
            _flat(dD),
            _flat(d_nbr_disp_acc),
            _flat(dpos_acc),
            fdq,
            fdk,
            fdv,
            _flat(dgq),
            _flat(dgk),
            _flat(dparams),
            _flat(d_nbr_disp),
            _flat(dpos),
            *[
                _cl(t)
                for t in (
                    wG,
                    wY,
                    wW,
                    wS,
                    wSD,
                    wDell,
                    wDraw,
                    wSP,
                    pSt,
                    pT,
                    pNc,
                    pX,
                    pXD,
                    pP,
                    pDS,
                    pDX,
                    pDEN,
                    pDDG,
                    cnt,
                    off,
                    cur,
                    invR,
                    invL,
                    dposw,
                    wDf,
                    pCo,
                    pX64,
                    wDphi,
                    wDelD,
                    wCl,
                    wNs,
                    wNp,
                    wPerm,
                    wMask,
                )
            ],
            P,
            N,
            NR,
            C,
            int(row0),
            TR,
            W,
            RS,
            float(scale),
            float(list_cutoff),
            float(dv_cubic_scale),
            sq_p,
            sq_h,
            sq_n,
            sk_p,
            sk_h,
            sk_n,
            sv_p,
            sv_h,
            sv_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            sdq_p,
            sdq_h,
            sdq_n,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            stream,
        )
    else:
        fn(
            fq,
            fk,
            fv,
            _flat(nbr_disp),
            _flat(nbr_dist),
            _flat(nbr_col),
            fgq,
            fgk,
            _flat(pos),
            _flat(amask),
            _flat(sid),
            _flat(params),
            _flat(head_mask),
            _flat(tile_rowptr),
            _flat(tile_cols),
            _flat(o32),
            _flat(lse),
            fgo,
            _flat(dD),
            _flat(d_nbr_disp_acc),
            _flat(dpos_acc),
            fdq,
            fdk,
            fdv,
            _flat(dgq),
            _flat(dgk),
            _flat(dparams),
            _flat(d_nbr_disp),
            _flat(dpos),
            *[
                _cl(t)
                for t in (
                    wG,
                    wY,
                    wW,
                    wS,
                    wSD,
                    wDell,
                    wDraw,
                    wSP,
                    pSt,
                    pT,
                    pNc,
                    pX,
                    pXD,
                    pP,
                    pDS,
                    pDX,
                    pDEN,
                    pDDG,
                    cnt,
                    off,
                    cur,
                    invR,
                    invL,
                    dposw,
                    wDf,
                    pCo,
                    pX64,
                    wDphi,
                    wDelD,
                    wCl,
                    wNs,
                    wPerm,
                    wMask,
                )
            ],
            P,
            N,
            NR,
            C,
            int(row0),
            TR,
            W,
            RS,
            float(scale),
            float(list_cutoff),
            float(dv_cubic_scale),
            sq_p,
            sq_h,
            sq_n,
            sk_p,
            sk_h,
            sk_n,
            sv_p,
            sv_h,
            sv_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            sdq_p,
            sdq_h,
            sdq_n,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            stream,
        )
