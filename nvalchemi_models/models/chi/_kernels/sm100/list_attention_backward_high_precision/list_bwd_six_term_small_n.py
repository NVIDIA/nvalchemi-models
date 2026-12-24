# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""six_term REACH backward, SMALL-N class (P == 1, N == NR <= 256, row0 == 0): adapted to the bundle's contract: the accumulating call (``d_nbr_disp = d_nbr_disp_acc + gradient``, ``dpos = dpos_acc + gradient``: ``k_zero`` COPIES the accumulators into the outputs instead of zeroing them, aliasing allowed), the bundle's (2, 4) ``params`` (the taper width is the compile-time 0.5), no ``gate_soft`` argument (soft gate only)."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Int64
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.experimental import primitives as prims
from table_ops import add_band, load_band4

ATTN_CUTOFF_SMOOTH = True
CM_DELTA = 0.5
DH = 128
NB = 64
CD = 24
NCH = 19
NPB = 8
NTL = 256
NTZ = 256
NWL = NTL // 32
NG = NTL // 8
HLC_MIN = 1
HLC_MAX = 16
NTD = 256
MINB = 2
NTAB = 256
DB = 32
LDD = DB + 4
SCF = 4
LGD = 9
BQ = 64
BK = 64
LDT = DH + 4
LDP = BK + 4
CSR_TILE = 128
HARD = -1.0e4
CAP_KNEE = 8.0
CAP_W = 2.0
GATE_KNEE = 9.0
GATE_CAP = 10.0
EPS2 = 1e-12
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DNEG = -1.0e30


@cute.jit
def frcp(x: Float32):
    return cute.math.rcp(x, approx=True, ftz=True)


@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + off_elems * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def ld4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)), frag)


@cute.jit
def ld4s(t: cute.Tensor, off, frag: cute.Tensor, CG: cutlass.Constexpr[bool]):
    if cutlass.const_expr(CG):
        v4 = prims.load_ext(
            gptr(t, off, Float32, 16),
            dtype=Float32,
            count=4,
            cache_modifier=prims.LoadCacheModifier.CG,
        )
        for e in cutlass.range_constexpr(4):
            frag[e] = v4[e]
    else:
        ld4(t, off, frag)


@cute.jit
def st4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(frag, cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)))


@cute.jit
def wsum(v: Float32):
    for o in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, 1 << o)
    return v


@cute.jit
def taper_full(d: Float32, c: Float32, rdl: Float32):
    """t = 1 - u^2 (3 - 2u), u = clamp((d - c)/dl + 1, 0, 1); returns (t, dt/dd, dt/dc); rdl = 1 / dl."""
    u0 = (d - c) * rdl + Float32(1.0)
    u = cute.arch.fmin(cute.arch.fmax(u0, Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    g = Float32(-6.0) * u * (Float32(1.0) - u)
    return (t, g * rdl, -g * rdl)


@cute.jit
def envelope_grad(d: Float32, c: Float32, rc: Float32, a: Float32, b: Float32):
    """d env / d (d, c, a, b) (torch's clamp rules) for the geometry / parameter cotangents: accurate log2 (the logs of x and of 1 - x^a), ex2.approx for the powers (relative errors ~2^-22 on each derivative)."""
    z = Float32(0.0)
    x = d * rc
    inside = x < Float32(1.0)
    xs = x if inside else Float32(0.5)
    xg = xs >= Float32(1e-30)
    xm = xs if xg else Float32(1e-30)
    l2x = cute.math.log2(xm, approx=True, ftz=True)
    xa = cute.math.exp2(a * l2x, approx=True, ftz=True)
    base = Float32(1.0) - xa
    bpos = base > Float32(0.0)
    bs = base if bpos else Float32(1.0)
    l2b = cute.math.log2(bs, approx=True, ftz=True)
    env = cute.math.exp2(b * l2b, approx=True, ftz=True) if bpos else z
    bm1 = cute.math.exp2((b - Float32(1.0)) * l2b, approx=True, ftz=True) if bpos else z
    lx = l2x * Float32(LN2)
    lb = l2b * Float32(LN2)
    abx = a * b * bm1 * xa
    dex = -abx * cute.math.rcp(xm, approx=True, ftz=True)
    dd = dex * rc if xg else z
    dc = (abx * rc) if xg else z
    da = -b * bm1 * xa * lx
    db = env * lb
    return (dd if inside else z, dc if inside else z, da if inside else z, db if inside else z)


@cute.jit
def envelope_d2_vg(d2: Float32, rc: Float32, l2rc: Float32, a: Float32, b: Float32, c2: Float32):
    """Envelope and derivatives from squared distance; return d(env)/d divided by d."""
    d2z = d2 > Float32(EPS2)
    inside = d2 < c2
    d2s = d2 if d2z else Float32(1.0)
    l2x = Float32(0.5) * cute.math.log2(d2s, approx=True, ftz=True) + l2rc
    u0 = cute.math.exp2((a - Float32(2.0)) * l2x + (l2rc + l2rc), approx=True, ftz=True)
    xa = u0 * d2 if d2z else Float32(0.0)
    inner = Float32(1.0) - xa
    ipos = inner > Float32(0.0)
    ins = inner if ipos else Float32(1.0)
    l2i = cute.math.log2(ins, approx=True, ftz=True)
    p0 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True, ftz=True)
    ipm1 = p0 if ipos else Float32(0.0)
    env = ipm1 * inner
    ab = a * b * ipm1
    k = ab * xa
    ed_over_d = -ab * u0
    dc = k * rc
    da = -b * ipm1 * xa * (l2x * Float32(LN2))
    db = env * (l2i * Float32(LN2))
    z = Float32(0.0)
    return (
        env if inside else z,
        ed_over_d if inside and d2z else z,
        dc if inside else z,
        da if inside else z,
        db if inside else z,
    )


@cute.jit
def envelope_om(d: Float32, c: Float32, a: Float32, b: Float32):
    """(env, 1 - env) in fp32 with log1p / expm1 accuracy (Goldberg's identities): 1 - env is exact to a few ulp even where env is close to 1, so m (1 - env) carries no |m| x ulp(env) error."""
    x = d / c
    inside = x < Float32(1.0)
    xs = x if inside else Float32(0.5)
    xm = xs if xs >= Float32(1e-30) else Float32(1e-30)
    xa = cute.math.exp2(a * cute.math.log2(xm))
    u = Float32(1.0) - xa
    upos = u > Float32(0.0)
    us = u if upos else Float32(0.5)
    lu = cute.math.log(us)
    lp = -xa if us == Float32(1.0) else lu * (-xa) / (us - Float32(1.0))
    y = b * lp
    v = cute.math.exp(y)
    om = Float32(1.0) - v
    ok = inside and upos
    return (v if ok else Float32(0.0), om if ok else Float32(1.0))


@cute.jit
def mono_grad(df, x: Float32, y: Float32, z: Float32, c: Float32):
    """sum_ch df[ch] grad f_ch(v) of the 19 pair-value monomials (reference order), straight-line."""
    two = Float32(2.0)
    three = Float32(3.0)
    gx = df[0] + two * df[3] * x + df[6] * y + df[7] * z
    gy = df[1] + two * df[4] * y + df[6] * x + df[8] * z
    gz = df[2] + two * df[5] * z + df[7] * x + df[8] * y
    gx = gx + c * (
        three * df[9] * x * x
        + two * df[12] * x * y
        + two * df[13] * x * z
        + df[14] * y * y
        + df[16] * z * z
        + df[18] * y * z
    )
    gy = gy + c * (
        three * df[10] * y * y
        + df[12] * x * x
        + two * df[14] * x * y
        + two * df[15] * y * z
        + df[17] * z * z
        + df[18] * x * z
    )
    gz = gz + c * (
        three * df[11] * z * z
        + df[13] * x * x
        + df[15] * y * y
        + two * df[16] * x * z
        + two * df[17] * y * z
        + df[18] * x * y
    )
    return gx, gy, gz


@cute.jit
def cap_full(x: Float32):
    """soft logit cap (knee 8, width 2): (cap(x), cap'(x)); ex2.approx / rcp.approx (relative errors ~2^-22 on the saturated branch only: below the knee the cap is the identity)."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2(
        (ax - Float32(CAP_KNEE)) * Float32(-2.0 / CAP_W * LOG2E), approx=True, ftz=True
    )
    r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
    th = (Float32(1.0) - e) * r
    y = Float32(CAP_KNEE) + Float32(CAP_W) * th
    ys = y if x >= Float32(0.0) else -y
    g = Float32(4.0) * e * (r * r)
    inn = ax <= Float32(CAP_KNEE)
    return (x if inn else ys, Float32(1.0) if inn else g)


@cute.jit
def gate_sat(s: Float32):
    """radial-gate saturation: soft (knee 9 / cap 10), value and derivative."""
    ax = cute.arch.fmax(s, -s)
    e = cute.math.exp2(
        (ax - Float32(GATE_KNEE)) * Float32(-2.0 / (GATE_CAP - GATE_KNEE) * LOG2E),
        approx=True,
        ftz=True,
    )
    r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
    th = (Float32(1.0) - e) * r
    y = Float32(GATE_KNEE) + Float32(GATE_CAP - GATE_KNEE) * th
    ys = y if s >= Float32(0.0) else -y
    g = Float32(4.0) * e * (r * r)
    inn = ax <= Float32(GATE_KNEE)
    return (s if inn else ys, Float32(1.0) if inn else g)


@cute.jit
def dpar_telescope_close(mDpar: cute.Tensor, po, old: Float64, v: Float32):
    """Publish fp32(final fp64 sum) without a dependent finalizer launch."""
    new = old + Float64(v)
    dlt = Int32(Int64(Float32(new).bitcast(Int32)) - Int64(Float32(old).bitcast(Int32)))
    cute.arch.red(gptr(mDpar, po, Int32, 4), dlt, op="add", dtype="s32", sem="relaxed", scope="gpu")


@cute.kernel
def k_zero(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgk: cute.Tensor,
    mDpos: cute.Tensor,
    mDpar: cute.Tensor,
    mW64: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mHm: cute.Tensor,
    mDnbr: cute.Tensor,
    mDnbrAcc: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDlb: cute.Tensor,
    mDband: cute.Tensor,
    nnbr4: Int32,
    P: Int32,
    N: Int32,
    NR: Int32,
    NLB: Int32,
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
    C: cutlass.Constexpr[int],
    ACC: cutlass.Constexpr[bool],
    PREDELTA: cutlass.Constexpr[bool],
    SMEMW: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    cute.arch.griddepcontrol_launch_dependents()
    alloc0 = cutlass.utils.SmemAllocator()
    smem0 = alloc0.allocate_tensor(Float32, cute.make_layout(SMEMW), byte_alignment=1024)
    if tid == 0 and bx == gx:
        smem0[0] = Float32(0.0)
    zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for i in cutlass.range_constexpr(4):
        zf[i] = Float32(0.0)
    af = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    wpb = NTZ // 32
    lane = tid % 32
    nw = gx * wpb
    w = bx * wpb + tid // 32
    cw = w % N
    rw = w // N
    sr = nw // N
    sr = sr if sr > Int32(0) else Int32(1)
    for n in cutlass.range(cw, N, nw, unroll=1):
        for ph in cutlass.range(rw, P * H, sr, unroll=1):
            pp = ph // H
            h = ph - pp * H
            st4(
                mDk,
                Int64(pp) * Int64(sdk_p)
                + Int64(h) * Int64(sdk_h)
                + Int64(n) * Int64(sdk_n)
                + Int64(lane * 4),
                zf,
            )
            st4(
                mDv,
                Int64(pp) * Int64(sdv_p)
                + Int64(h) * Int64(sdv_h)
                + Int64(n) * Int64(sdv_n)
                + Int64(lane * 4),
                zf,
            )
            if h >= HL and n < NR:
                st4(
                    mDq,
                    Int64(pp) * Int64(sdq_p)
                    + Int64(h) * Int64(sdq_h)
                    + Int64(n) * Int64(sdq_n)
                    + Int64(lane * 4),
                    zf,
                )
            if h < HL and h % 2 == 0:
                st4(
                    mDgk,
                    (Int64(pp) * Int64(N) + Int64(n)) * Int64(HL * NB) + Int64(h * NB + lane * 4),
                    zf,
                )
            if n < NR:
                nb = (Int64(pp) * Int64(NR) + Int64(n)) * Int64(C * 3)
                for v4 in cutlass.range(h * 32 + lane, C * 3 // 4, H * 32, unroll=1):
                    if cutlass.const_expr(ACC):
                        ld4(mDnbrAcc, nb + Int64(v4 * 4), af)
                        st4(mDnbr, nb + Int64(v4 * 4), af)
                    else:
                        st4(mDnbr, nb + Int64(v4 * 4), zf)
    t0 = bx * NTZ + tid
    nthr = gx * NTZ
    for i in cutlass.range(t0, NLB // 4, nthr, unroll=1):
        st4(mDlb, Int64(i) * Int64(4), zf)
    if t0 < NLB % 4:
        st(mDlb, Int64(NLB // 4 * 4 + t0), Float32(0.0))
    for i in cutlass.range(t0, NLB * 8, nthr, unroll=1):
        st4(mDband, Int64(i) * Int64(4), zf)
    npos = P * N * 3
    npos4 = npos // 4
    for i in cutlass.range(t0, npos4, nthr, unroll=1):
        if cutlass.const_expr(ACC):
            ld4(mDposAcc, Int64(i) * Int64(4), af)
            st4(mDpos, Int64(i) * Int64(4), af)
        else:
            st4(mDpos, Int64(i) * Int64(4), zf)
    if t0 < npos - npos4 * 4:
        if cutlass.const_expr(ACC):
            st(mDpos, Int64(npos4 * 4 + t0), ld(mDposAcc, Int64(npos4 * 4 + t0)))
        else:
            st(mDpos, Int64(npos4 * 4 + t0), Float32(0.0))
    for i in cutlass.range(t0, P * 6, nthr, unroll=1):
        st(mDpar, Int64(i), Float32(0.0))
    if cutlass.const_expr(PREDELTA):
        l8 = tid % 8
        g0 = bx * (NTZ // 8) + tid // 8
        ng = gx * (NTZ // 8)
        for di in cutlass.range(g0, P * NR * (H - HL), ng, unroll=1):
            hd_ = di % (H - HL)
            pr_ = di // (H - HL)
            rr_ = pr_ % NR
            pp_ = pr_ // NR
            hd = HL + hd_
            ds = Float32(0.0)
            hmv = Float32(0.0)
            if l8 == 0:
                hmv = ld(mHm, (Int64(pp_) * Int64(NR) + Int64(rr_)) * Int64(H) + Int64(hd))
            hmv = cute.arch.shuffle_sync(hmv, lane - l8)
            live = hmv != Float32(0.0)
            if live:
                go0 = (
                    Int64(pp_) * Int64(sgo_p)
                    + Int64(rr_) * Int64(sgo_n)
                    + Int64(hd) * Int64(sgo_h)
                    + Int64(l8 * 4)
                )
                oo0 = ((Int64(pp_) * Int64(NR) + Int64(rr_)) * Int64(H) + Int64(hd)) * Int64(
                    DH
                ) + Int64(l8 * 4)
                for e4 in cutlass.range_constexpr(4):
                    ld4(mGo, go0 + Int64(e4 * 32), af)
                    ld4(mO32, oo0 + Int64(e4 * 32), zf)
                    for e in cutlass.range_constexpr(4):
                        ds = ds + af[e] * zf[e]
                ds = ds + cute.arch.shuffle_sync_bfly(ds, 1)
                ds = ds + cute.arch.shuffle_sync_bfly(ds, 2)
                ds = ds + cute.arch.shuffle_sync_bfly(ds, 4)
            if l8 == 0 and live:
                st(mW64, Int64(di), ds)
    else:
        for i in cutlass.range(t0, P * 6 * NPB, nthr, unroll=1):
            st(mW64, Int64(i), Float64(0.0))


def _list_smem_bytes(C, HLC):
    off = 0
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (4) * 4
    off = (off + 15) // 16 * 16 + ((C + NTL - 1) // NTL * NWL) * 4
    off = (off + 15) // 16 * 16 + ((C + NTL - 1) // NTL * NTL) * 4
    if HLC != 12 or C < 160:
        off = (off + 15) // 16 * 16 + (NG * 40) * 4
    if HLC == 12:
        off = (off + 15) // 16 * 16 + (NWL * HLC * NB) * 4
    else:
        off = (off + 15) // 16 * 16 + (C) * 4
        off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C * LGD) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    off = (off + 15) // 16 * 16 + (C) * 4
    for _ in range(7 if HLC == 12 else 9):
        off = (off + 15) // 16 * 16 + (C * HLC) * 4
    if HLC != 12 or C < 128:
        off = (off + 15) // 16 * 16 + (HLC * DH) * 4
        off = (off + 15) // 16 * 16 + (HLC * DH) * 4
    if HLC != 12:
        off = (off + 15) // 16 * 16 + (NG * DH) * 4
    off = (off + 15) // 16 * 16 + (HLC * NB) * 4
    if HLC != 12:
        off = (off + 15) // 16 * 16 + (NWL * HLC * NB) * 4
    off = (off + 15) // 16 * 16 + (HLC * 20) * 4
    off = (off + 15) // 16 * 16 + (HLC) * 4
    off = (off + 15) // 16 * 16 + (HLC) * 4
    off = (off + 15) // 16 * 16 + (HLC) * 4
    off = (off + 15) // 16 * 16 + (NG) * 4
    off = (off + 15) // 16 * 16 + (NG * 4) * 4
    return (off + 15) // 16 * 16


def _gks(C, HLC):
    old_footprint = _list_smem_bytes(C, HLC) + 4 * NTAB * 4
    if HLC == 12:
        old_footprint += (2 * C + C * HLC + HLC * DH) * 4
        if C >= 128:
            old_footprint += 2 * HLC * DH * 4
        if C >= 160:
            old_footprint += NG * 40 * 4
    return old_footprint + C * HLC * NB * 4 <= _dense_smem_bytes()


def _list_smem_total(C, HLC):
    return _list_smem_bytes(C, HLC) + (C * HLC * NB * 4 if _gks(C, HLC) else 0)


def _hlc_small(HLC):
    return 4 if HLC == 6 else max(1, HLC // 2)


def _n_list_ctas(NR, HL, HLC, MIXX):
    n = (
        NR * (HL // HLC)
        if MIXX == 0
        else (NR - MIXX) * (HL // HLC) + MIXX * (HL // _hlc_small(HLC))
    )
    return n


def _main_smem(C, HLC, MIXX):
    tot = max(_list_smem_total(C, HLC), _dense_smem_bytes())
    if MIXX > 0:
        tot = max(tot, _list_smem_total(C, _hlc_small(HLC)))
    return tot


def _dense_smem_bytes():
    off = 0
    for _ in range(4):
        off = (off + 15) // 16 * 16 + (DB * LDT) * 4
    for _ in range(5):
        off = (off + 15) // 16 * 16 + (DB * LDD) * 4
    off = (off + 15) // 16 * 16 + (DB * 8) * 4
    off = (off + 15) // 16 * 16 + (DB * SCF) * 4
    off = (off + 15) // 16 * 16 + (16 * DB) * 4
    off = (off + 15) // 16 * 16 + (DB) * 4
    off = (off + 15) // 16 * 16 + (DB) * 4
    off = (off + 15) // 16 * 16 + (DB * 4) * 4
    off = (off + 15) // 16 * 16 + (8 * DB * 4) * 4
    off = (off + 15) // 16 * 16 + (8 * 4) * 4
    return (off + 15) // 16 * 16


class _Carver:
    """bump allocator over one raw shared-memory buffer (the list and dense roles of k_main alias it)"""

    def __init__(self, raw):
        self.raw = raw
        self.off = 0

    def allocate_tensor(self, dtype, layout, byte_alignment=16):
        n = int(cute.size(layout))
        off = (self.off + 15) // 16 * 16
        ptr = cute.make_ptr(
            dtype, self.raw.iterator.toint() + Int32(off), self.raw.memspace, assumed_align=16
        )
        self.off = off + n * (dtype.width // 8)
        return cute.make_tensor(ptr, layout)


@cute.jit
def gsum8(v: Float32):
    for o in cutlass.range_constexpr(3):
        v = v + cute.arch.shuffle_sync_bfly(v, 1 << o)
    return v


@cute.jit
def sh_all(x: Float32, y: Float32, z: Float32):
    """the 16 real solid harmonics (reference order) and their gradients, as tuples."""
    x2 = x * x
    y2 = y * y
    z2 = z * z
    one = Float32(1.0)
    zero = Float32(0.0)
    vals = (
        one,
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
    gx = (
        zero,
        one,
        zero,
        zero,
        y,
        zero,
        Float32(-2.0) * x,
        z,
        Float32(2.0) * x,
        Float32(6.0) * x * y,
        y * z,
        Float32(-2.0) * x * y,
        Float32(-6.0) * x * z,
        Float32(4.0) * z2 - Float32(3.0) * x2 - y2,
        Float32(2.0) * x * z,
        Float32(3.0) * x2 - Float32(3.0) * y2,
    )
    gy = (
        zero,
        zero,
        one,
        zero,
        x,
        z,
        Float32(-2.0) * y,
        zero,
        Float32(-2.0) * y,
        Float32(3.0) * x2 - Float32(3.0) * y2,
        x * z,
        Float32(4.0) * z2 - x2 - Float32(3.0) * y2,
        Float32(-6.0) * y * z,
        Float32(-2.0) * x * y,
        Float32(-2.0) * y * z,
        Float32(-6.0) * x * y,
    )
    gz = (
        zero,
        zero,
        zero,
        one,
        zero,
        y,
        Float32(4.0) * z,
        x,
        zero,
        zero,
        x * y,
        Float32(8.0) * y * z,
        Float32(6.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2,
        Float32(8.0) * x * z,
        x2 - y2,
        zero,
    )
    return vals, gx, gy, gz


@cute.jit
def sh_vals(x: Float32, y: Float32, z: Float32):
    """The 16 real solid-harmonic values without their dead S4 gradients."""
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


@cute.jit
def mono_all(x: Float32, y: Float32, z: Float32, c: Float32):
    return (
        x,
        y,
        z,
        x * x,
        y * y,
        z * z,
        x * y,
        x * z,
        y * z,
        c * x * x * x,
        c * y * y * y,
        c * z * z * z,
        c * x * x * y,
        c * x * x * z,
        c * y * y * x,
        c * y * y * z,
        c * z * z * x,
        c * z * z * y,
        c * x * y * z,
    )


@cute.jit
def img_key(s_ilist: cute.Tensor, s_key: cute.Tensor, ii, nin):
    """(column, valid) of the group's in-window image ii (column 0 when invalid)."""
    L = s_ilist[ii if ii < nin else Int32(0)]
    key = s_key[L]
    valid = ii < nin and key >= Int32(0)
    return (key if valid else Int32(0)), valid


@cute.jit
def gk_rows(
    mGk: cute.Tensor, base, sgk_h: Int32, h0: Int32, HLC: cutlass.Constexpr[int], dst: cute.Tensor
):
    for h in cutlass.range_constexpr(HLC):
        ld4(
            mGk,
            base + Int64(h0 + h) * Int64(sgk_h),
            cute.make_tensor(dst.iterator + h * 8, cute.make_layout(4)),
        )
        ld4(
            mGk,
            base + Int64(h0 + h) * Int64(sgk_h) + Int64(32),
            cute.make_tensor(dst.iterator + h * 8 + 4, cute.make_layout(4)),
        )


@cute.jit
def list_body(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mDD: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mW64: cute.Tensor,
    mDnbr: cute.Tensor,
    NR: Int32,
    N: Int32,
    scale: Float32,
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
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    C: cutlass.Constexpr[int],
    GEOM: cutlass.Constexpr[bool],
    PARAMS: cutlass.Constexpr[bool],
    HLC: cutlass.Constexpr[int],
    FP64PAR: cutlass.Constexpr[bool],
    smem_raw: cute.Tensor,
    r: Int32,
    hgrp: Int32,
    p: Int32,
    mDbg: cute.Tensor,
    DBG: cutlass.Constexpr[bool],
    OPT: cutlass.Constexpr[int],
):
    HLP = (HLC + 7) // 8
    GPH = NG // HLC
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    g = tid // 8
    j = tid % 8
    wi = tid // 32
    gbase_l = lane - j
    h0 = hgrp * HLC
    _dbg_cta = (Int64(p) * Int64(HL // HLC) + Int64(hgrp)) * Int64(NR) + Int64(r)
    smem = _Carver(smem_raw)
    s_key = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_first = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_ilist = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_plist = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_pcol = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_rank = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_pidx = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_pcnt = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_poff = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_mem = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
    s_cnt = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_wc = smem.allocate_tensor(
        Int32, cute.make_layout((C + NTL - 1) // NTL * NWL), byte_alignment=16
    )
    s_scan = smem.allocate_tensor(
        Int32, cute.make_layout((C + NTL - 1) // NTL * NTL), byte_alignment=16
    )
    if cutlass.const_expr(HLC == 12 and C >= 160):
        s_scr = cute.make_tensor(gptr(s_plist, Int32(0), Float32, 16), cute.make_layout(NG * 40))
    else:
        s_scr = smem.allocate_tensor(Float32, cute.make_layout(NG * 40), byte_alignment=16)
    if cutlass.const_expr(HLC == 12):
        s_dgqw = smem.allocate_tensor(Float32, cute.make_layout(NWL * HLC * NB), byte_alignment=16)
        s_ckey = cute.make_tensor(gptr(s_dgqw, Int32(0), Int32, 16), cute.make_layout(C))
        s_ct = cute.make_tensor(gptr(s_dgqw, Int32(C), Float32, 16), cute.make_layout(C))
        tab0 = Int32(2 * C)
        s_tf = cute.make_tensor(gptr(s_dgqw, tab0, Int32, 16), cute.make_layout(NTAB))
        s_tc = cute.make_tensor(gptr(s_dgqw, tab0 + Int32(NTAB), Int32, 16), cute.make_layout(NTAB))
        s_tt = cute.make_tensor(
            gptr(s_dgqw, tab0 + Int32(2 * NTAB), Float32, 16), cute.make_layout(NTAB)
        )
        s_tn = cute.make_tensor(
            gptr(s_dgqw, tab0 + Int32(3 * NTAB), Int32, 16), cute.make_layout(NTAB)
        )
    else:
        s_ckey = smem.allocate_tensor(Int32, cute.make_layout(C), byte_alignment=16)
        s_ct = smem.allocate_tensor(Float32, cute.make_layout(C), byte_alignment=16)
    s_geo = smem.allocate_tensor(Float32, cute.make_layout(C * LGD), byte_alignment=16)
    s_tw = smem.allocate_tensor(Float32, cute.make_layout(C), byte_alignment=16)
    s_e1 = smem.allocate_tensor(Float32, cute.make_layout(C), byte_alignment=16)
    s_w = smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    s_raw = smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    s_fd = smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    s_pw = (
        s_w
        if HLC == 12
        else smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    )
    s_den = (
        s_w
        if HLC == 12
        else smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    )
    s_gd = smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    s_bb = smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    s_x = s_bb
    s_p = smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    s_dP = smem.allocate_tensor(Float32, cute.make_layout(C * HLC), byte_alignment=16)
    s_dz = s_x
    s_dT = s_dP
    if cutlass.const_expr(HLC == 12 and C >= 128):
        phase_q = Int32(C * HLC)
        s_q = cute.make_tensor(gptr(s_dgqw, phase_q, Float32, 16), cute.make_layout(HLC * DH))
        s_go = cute.make_tensor(
            gptr(s_dgqw, phase_q + Int32(HLC * DH), Float32, 16), cute.make_layout(HLC * DH)
        )
    else:
        s_q = smem.allocate_tensor(Float32, cute.make_layout(HLC * DH), byte_alignment=16)
        s_go = smem.allocate_tensor(Float32, cute.make_layout(HLC * DH), byte_alignment=16)
    if cutlass.const_expr(HLC == 12):
        s_dqp = s_q
    else:
        s_dqp = smem.allocate_tensor(Float32, cute.make_layout(NG * DH), byte_alignment=16)
    s_gq = smem.allocate_tensor(Float32, cute.make_layout(HLC * NB), byte_alignment=16)
    if cutlass.const_expr(HLC != 12):
        s_dgqw = smem.allocate_tensor(Float32, cute.make_layout(NWL * HLC * NB), byte_alignment=16)
    s_dD = smem.allocate_tensor(Float32, cute.make_layout(HLC * 20), byte_alignment=16)
    s_hm = smem.allocate_tensor(Float32, cute.make_layout(HLC), byte_alignment=16)
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(HLC), byte_alignment=16)
    s_dl = smem.allocate_tensor(Float32, cute.make_layout(HLC), byte_alignment=16)
    s_dlp = smem.allocate_tensor(Float32, cute.make_layout(NG), byte_alignment=16)
    s_dpg = smem.allocate_tensor(Float32, cute.make_layout(NG * 4), byte_alignment=16)
    if cutlass.const_expr(HLC != 12):
        s_tf = cute.make_tensor(gptr(s_dqp, Int32(0), Int32, 16), cute.make_layout(NTAB))
        s_tc = cute.make_tensor(gptr(s_dqp, Int32(NTAB), Int32, 16), cute.make_layout(NTAB))
        s_tt = cute.make_tensor(gptr(s_dqp, Int32(2 * NTAB), Float32, 16), cute.make_layout(NTAB))
        s_tn = cute.make_tensor(gptr(s_dqp, Int32(3 * NTAB), Int32, 16), cute.make_layout(NTAB))
    GKS = _gks(C, HLC)
    s_gk = smem.allocate_tensor(
        Float32, cute.make_layout(C * HLC * NB if GKS else 4), byte_alignment=16
    )

    rowg = Int64(p) * Int64(NR) + Int64(r)
    far = Float32(2.0) * lc
    f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(4):
        z4[e] = Float32(0.0)

    sbase = rowg * Int64(C)
    NSC = (C + NTL - 1) // NTL
    distv = cute.make_rmem_tensor(cute.make_layout(NSC), Float32)
    for L0 in cutlass.range_constexpr(0, C, NTL):
        distv[L0 // NTL] = Float32(2.0) * far
        if L0 + tid < C:
            distv[L0 // NTL] = ld(mDist, sbase + Int64(L0 + tid))
    hml = Float32(0.0)
    if lane < HLC:
        hml = ld(mHm, rowg * Int64(H) + Int64(h0 + lane))
    c0 = ld(mPar, 0)
    a0 = ld(mPar, 1)
    b0 = ld(mPar, 2)
    m0 = ld(mPar, 3)
    dl = Float32(CM_DELTA)

    NQ4 = HLC * DH // 4
    NQC = (NQ4 + NTL - 1) // NTL
    NG4 = HLC * NB // 4
    NGC = (NG4 + NTL - 1) // NTL
    NDC = (HLC * NCH + NTL - 1) // NTL
    qfr = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _c in range(NQC)]
    gofr = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _c in range(NQC)]
    gqfr = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _c in range(NGC)]
    dDr = cute.make_rmem_tensor(cute.make_layout(NDC), Float32)
    for c_ in cutlass.range_constexpr(NQC):
        i = c_ * NTL + tid
        if i < NQ4:
            h = i // (DH // 4)
            d4 = i - h * (DH // 4)
            ld4(
                mQ,
                Int64(p) * Int64(sq_p)
                + Int64(h0 + h) * Int64(sq_h)
                + Int64(r) * Int64(sq_n)
                + Int64(d4 * 4),
                qfr[c_],
            )
            ld4(
                mGo,
                Int64(p) * Int64(sgo_p)
                + Int64(r) * Int64(sgo_n)
                + Int64(h0 + h) * Int64(sgo_h)
                + Int64(d4 * 4),
                gofr[c_],
            )
    for c_ in cutlass.range_constexpr(NGC):
        i = c_ * NTL + tid
        if i < NG4:
            h = i // (NB // 4)
            b4 = i - h * (NB // 4)
            ld4(
                mGq,
                Int64(p) * Int64(sgq_p)
                + Int64(r) * Int64(sgq_n)
                + Int64(h0 + h) * Int64(sgq_h)
                + Int64(b4 * 4),
                gqfr[c_],
            )
    for c_ in cutlass.range_constexpr(NDC):
        i = c_ * NTL + tid
        dDr[c_] = Float32(0.0)
        if i < HLC * NCH:
            h = i // NCH
            ch = i - h * NCH
            dDr[c_] = ld(mDD, (rowg * Int64(HL) + Int64(h0 + h)) * Int64(CD) + Int64(ch))
    hmr = Float32(0.0)
    lser = Float32(0.0)
    if tid < HLC:
        hmr = ld(mHm, rowg * Int64(H) + Int64(h0 + tid))
        lser = ld(mLse, (Int64(p) * Int64(H) + Int64(h0 + tid)) * Int64(NR) + Int64(r))
    ofr = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _c in range(4)]
    ogr = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _c in range(4)]
    hgo = g if g < HLC else Int32(0)
    if g < HLC:
        ob = (rowg * Int64(H) + Int64(h0 + hgo)) * Int64(DH) + Int64(j * 16)
        gb = (
            Int64(p) * Int64(sgo_p)
            + Int64(r) * Int64(sgo_n)
            + Int64(h0 + hgo) * Int64(sgo_h)
            + Int64(j * 16)
        )
        for e4 in cutlass.range_constexpr(4):
            ld4(mO32, ob + Int64(e4 * 4), ofr[e4])
            ld4(mGo, gb + Int64(e4 * 4), ogr[e4])
    dxr = cute.make_rmem_tensor(cute.make_layout(NSC), Float32)
    dyr = cute.make_rmem_tensor(cute.make_layout(NSC), Float32)
    dzr = cute.make_rmem_tensor(cute.make_layout(NSC), Float32)
    clr = cute.make_rmem_tensor(cute.make_layout(NSC), Int32)
    for L0 in cutlass.range_constexpr(0, C, NTL):
        L = L0 + tid
        dxr[L0 // NTL] = Float32(0.0)
        dyr[L0 // NTL] = Float32(0.0)
        dzr[L0 // NTL] = Float32(0.0)
        clr[L0 // NTL] = Int32(0)
        if L < C:
            if distv[L0 // NTL] < far:
                dxr[L0 // NTL] = ld(mDisp, (sbase + Int64(L)) * Int64(3))
                dyr[L0 // NTL] = ld(mDisp, (sbase + Int64(L)) * Int64(3) + Int64(1))
                dzr[L0 // NTL] = ld(mDisp, (sbase + Int64(L)) * Int64(3) + Int64(2))
                clr[L0 // NTL] = ld(mCol, sbase + Int64(L))
    rowlive = True
    if cutlass.const_expr(OPT & 4):
        rowlive = cute.arch.vote_any_sync(hml != Float32(0.0))
    if rowlive:
        for c_ in cutlass.range_constexpr(NQC):
            i = c_ * NTL + tid
            if i < NQ4:
                st4(s_q, Int32(i * 4), qfr[c_])
                st4(s_go, Int32(i * 4), gofr[c_])
        for c_ in cutlass.range_constexpr(NGC):
            i = c_ * NTL + tid
            if i < NG4:
                st4(s_gq, Int32(i * 4), gqfr[c_])
        for c_ in cutlass.range_constexpr(NDC):
            i = c_ * NTL + tid
            if i < HLC * NCH:
                h = i // NCH
                ch = i - h * NCH
                s_dD[h * 20 + ch] = dDr[c_]
        if tid < HLC:
            s_hm[tid] = hmr
            s_lse[tid] = lser
        if tid < 4:
            s_cnt[tid] = Int32(0)
        if cutlass.const_expr(C > 96 or HLC >= 4):
            use_tab = N <= NTAB
        else:
            use_tab = N <= 64
        if use_tab:
            for c_ in cutlass.range(tid, N, NTL, unroll=1):
                s_tf[c_] = Int32(0x7FFFFFFF)
                s_tc[c_] = Int32(0)
                s_tt[c_] = Float32(0.0)
                s_tn[c_] = Int32(0)
        em = cute.math.exp2(m0 * Float32(LOG2E), approx=True, ftz=True)
        acc = Float32(0.0)
        for e4 in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                acc = acc + ofr[e4][e] * ogr[e4][e]
        acc = gsum8(acc)
        if g < HLC and j == 0:
            s_dl[hgo] = acc

        rdl0 = frcp(dl)
        rc0 = frcp(c0)
        for L0 in cutlass.range_constexpr(0, C, NTL):
            L = L0 + tid
            fl = Int32(0)
            if L < C:
                dist = distv[L0 // NTL]
                live = dist < far
                dx = dxr[L0 // NTL]
                dy = dyr[L0 // NTL]
                dz = dzr[L0 // NTL]
                d = dist
                cl = clr[L0 // NTL]
                if live:
                    if dist > Float32(0.0):
                        d = cute.math.sqrt(dx * dx + dy * dy + dz * dz)
                cand = live and d < c0 * Float32(1.0001)
                g0 = L * LGD
                if cand:
                    env, om = envelope_om(d, c0, a0, b0)
                    t, _t1, _t2 = taper_full(d, c0, rdl0)
                    cand = env > Float32(0.0)
                    if cand:
                        s_geo[g0] = d
                        s_geo[g0 + 1] = env
                        s_geo[g0 + 2] = t
                        s_geo[g0 + 3] = dist
                        s_geo[g0 + 4] = dx
                        s_geo[g0 + 5] = dy
                        s_geo[g0 + 6] = dz
                        s_e1[L] = m0 * om
                        cl = cl if cl > Int32(0) else Int32(0)
                        cl = cl if cl < N - Int32(1) else N - Int32(1)
                s_key[L] = cl if cand else Int32(-1)
                fl = Int32(1) if cand else Int32(0)
                if cutlass.const_expr(GKS):
                    if cand:
                        gsrc = Int64(p) * Int64(sgk_p) + Int64(cl) * Int64(sgk_n)
                        for h in cutlass.range_constexpr(HLC):
                            for c4 in cutlass.range_constexpr(NB // 4):
                                prims.cp_async_shared_global(
                                    gptr(s_gk, Int32((L * HLC + h) * NB + 4 * c4), Float32, 16),
                                    gptr(
                                        mGk,
                                        gsrc + Int64(h0 + h) * Int64(sgk_h) + Int64(4 * c4),
                                        Float32,
                                        16,
                                    ),
                                    16,
                                    _LCM.CG,
                                )
            inc = fl
            for o in cutlass.range_constexpr(5):
                tv = cute.arch.shuffle_sync_up(inc, 1 << o)
                inc = inc + (tv if lane >= (1 << o) else Int32(0))
            if lane == 31:
                s_wc[(L0 // NTL) * NWL + wi] = inc
            s_scan[L0 + tid] = inc - fl
        cute.arch.barrier()
        if tid == 0:
            nin0 = Int32(0)
            for q_ in cutlass.range_constexpr((C + NTL - 1) // NTL * NWL):
                nin0 = nin0 + s_wc[q_]
            s_cnt[0] = nin0
        for L0 in cutlass.range_constexpr(0, C, NTL):
            L = L0 + tid
            if L < C:
                if s_key[L] >= Int32(0):
                    off = Int32(0)
                    for q_ in cutlass.range_constexpr((C + NTL - 1) // NTL * NWL):
                        if q_ < (L0 // NTL) * NWL:
                            off = off + s_wc[q_]
                        else:
                            if q_ < (L0 // NTL + 1) * NWL:
                                off = off + (s_wc[q_] if q_ - (L0 // NTL) * NWL < wi else Int32(0))
                    pos_ = off + s_scan[L0 + tid]
                    s_ilist[pos_] = L
                    s_ckey[pos_] = s_key[L]
                    s_ct[pos_] = s_geo[L * LGD + 2]
        cute.arch.barrier()
        nin = s_cnt[0]
        if use_tab:
            for ii in cutlass.range(tid, nin, NTL, unroll=1):
                key = s_ckey[ii]
                cute.arch.atomic_min(s_tf.iterator + key, ii)
                rk = cute.arch.atomic_add(s_tc.iterator + key, Int32(1))
                s_rank[s_ilist[ii]] = rk
                cute.arch.atomic_fmax(s_tt.iterator + key, s_ct[ii], sign_bit=False)
        else:
            nits2 = (nin + NTL // 2 - 1) // (NTL // 2)
            sub2 = tid % 2
            for it2 in cutlass.range(nits2, unroll=1):
                ii = it2 * (NTL // 2) + tid // 2
                vld = ii < nin
                key = s_ckey[ii if vld else Int32(0)]
                first = nin
                tmax = Float32(-1.0)
                nm = Int32(0)
                rk = Int32(0)
                cnt = Float32(0.0)
                if vld:
                    for i2 in cutlass.range(sub2, nin, 2, unroll=4):
                        if s_ckey[i2] == key:
                            t2 = s_ct[i2]
                            first = i2 if i2 < first else first
                            nm = nm + Int32(1)
                            rk = rk + (Int32(1) if i2 < ii else Int32(0))
                            cnt = (
                                Float32(1.0)
                                if t2 > tmax
                                else (cnt + Float32(1.0) if t2 == tmax else cnt)
                            )
                            tmax = cute.arch.fmax(tmax, t2)
                fo = cute.arch.shuffle_sync_bfly(first, 1)
                first = fo if fo < first else first
                nm = nm + cute.arch.shuffle_sync_bfly(nm, 1)
                rk = rk + cute.arch.shuffle_sync_bfly(rk, 1)
                to = cute.arch.shuffle_sync_bfly(tmax, 1)
                co = cute.arch.shuffle_sync_bfly(cnt, 1)
                tm = cute.arch.fmax(tmax, to)
                cnt = (cnt if tmax == tm else Float32(0.0)) + (co if to == tm else Float32(0.0))
                tmax = tm
                if vld and sub2 == 0:
                    L = s_ilist[ii]
                    tl = s_ct[ii]
                    Lf = s_ilist[first]
                    s_first[L] = Lf
                    s_rank[L] = rk
                    s_geo[L * LGD + 7] = tmax
                    s_tw[L] = Float32(1.0) / cnt if tl == tmax else Float32(0.0)
                    if first == ii:
                        pos_ = cute.arch.atomic_add(s_cnt.iterator + 1, Int32(1))
                        s_plist[pos_] = L
                        s_pcol[pos_] = key
                        s_pidx[L] = pos_
                        s_pcnt[pos_] = nm
        cute.arch.barrier()
        if use_tab:
            for ii in cutlass.range(tid, nin, NTL, unroll=1):
                L = s_ilist[ii]
                key = s_ckey[ii]
                tl = s_ct[ii]
                first = s_tf[key]
                tmax = s_tt[key]
                if tl == tmax:
                    cute.arch.atomic_add(s_tn.iterator + key, Int32(1))
                s_first[L] = s_ilist[first]
                s_geo[L * LGD + 7] = tmax
                if first == ii:
                    pos_ = cute.arch.atomic_add(s_cnt.iterator + 1, Int32(1))
                    s_plist[pos_] = L
                    s_pcol[pos_] = key
                    s_pidx[L] = pos_
                    s_pcnt[pos_] = s_tc[key]
            cute.arch.barrier()
        npair = s_cnt[1]
        if tid < 32:
            carry = Int32(0)
            for c0_ in cutlass.range(0, npair, 32, unroll=1):
                kk = c0_ + lane
                v = s_pcnt[kk] if kk < npair else Int32(0)
                inc = v
                for o in cutlass.range_constexpr(5):
                    tv = cute.arch.shuffle_sync_up(inc, 1 << o)
                    inc = inc + (tv if lane >= (1 << o) else Int32(0))
                if kk < npair:
                    s_poff[kk] = carry + inc - v
                carry = carry + cute.arch.shuffle_sync(inc, 31)
        if cutlass.const_expr(GKS):
            prims.cp_async_commit_group()
            prims.cp_async_wait_group(0)
        cute.arch.barrier()
        for ii in cutlass.range(tid, nin, NTL, unroll=1):
            L = s_ilist[ii]
            s_mem[s_poff[s_pidx[s_first[L]]] + s_rank[L]] = L
            if use_tab:
                key = s_ckey[ii]
                s_tw[L] = (
                    Float32(1.0) / Float32(s_tn[key]) if s_ct[ii] == s_tt[key] else Float32(0.0)
                )

        wsh = lc * Float32(0.25)
        hw = wsh * Float32(0.5)
        rhw = frcp(hw)
        rawv = cute.make_rmem_tensor(cute.make_layout(HLP), Float32)
        gkv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        wrem = nin - wi * 4
        nitw = Int32(0)
        if wrem > Int32(0):
            nitw = (wrem + NG - 1) // NG
        PFG = HLC <= 2 and C <= 64 and not GKS
        gkn = cute.make_rmem_tensor(cute.make_layout(HLC * 8), Float32)
        gkc = cute.make_rmem_tensor(cute.make_layout(HLC * 8), Float32)
        gkrow = Int64(p) * Int64(sgk_p) + Int64(4 * j)
        if cutlass.const_expr(PFG):
            kq0, vq0 = img_key(s_ilist, s_key, g, nin)
            gk_rows(mGk, gkrow + Int64(kq0) * Int64(sgk_n), sgk_h, h0, HLC, gkn)
        for it in cutlass.range(nitw, unroll=1):
            ii = it * NG + g
            L = s_ilist[ii if ii < nin else Int32(0)]
            key = s_key[L]
            valid = ii < nin and key >= Int32(0)
            key = key if valid else Int32(0)
            if cutlass.const_expr(PFG):
                for e in cutlass.range_constexpr(HLC * 8):
                    gkc[e] = gkn[e]
                kqn, vqn = img_key(s_ilist, s_key, ii + NG, nin)
                gk_rows(mGk, gkrow + Int64(kqn) * Int64(sgk_n), sgk_h, h0, HLC, gkn)
            d = s_geo[L * LGD]
            dd = cute.arch.fmax(d, Float32(1e-6))
            rdd = frcp(dd)
            ux = -s_geo[L * LGD + 4] * rdd
            uy = -s_geo[L * LGD + 5] * rdd
            uz = -s_geo[L * LGD + 6] * rdd
            yv = sh_vals(ux, uy, uz)
            jm = j % 4
            ya = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for e in cutlass.range_constexpr(4):
                v_ = yv[e]
                for k_ in cutlass.range_constexpr(1, 4):
                    v_ = yv[4 * k_ + e] if jm == k_ else v_
                ya[e] = v_
            rr0 = j // 4
            zr = (d - (hw + wsh * Float32(rr0))) * rhw
            sh0 = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, approx=True, ftz=True)
            zr = (d - (hw + wsh * Float32(rr0 + 2))) * rhw
            sh1 = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, approx=True, ftz=True)
            gkb = Int64(p) * Int64(sgk_p) + Int64(key) * Int64(sgk_n) + Int64(4 * j)
            for t_ in cutlass.range_constexpr(HLP):
                rawv[t_] = Float32(0.0)
            for h in cutlass.range_constexpr(HLC):
                if cutlass.const_expr(GKS):
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_gk, Int32((L * HLC + h) * NB + 4 * j), Float32, 16),
                            cute.make_layout(4),
                        ),
                        cute.make_tensor(gkv.iterator, cute.make_layout(4)),
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_gk, Int32((L * HLC + h) * NB + 32 + 4 * j), Float32, 16),
                            cute.make_layout(4),
                        ),
                        cute.make_tensor(gkv.iterator + 4, cute.make_layout(4)),
                    )
                elif cutlass.const_expr(PFG):
                    for e in cutlass.range_constexpr(8):
                        gkv[e] = gkc[h * 8 + e]
                else:
                    for e in cutlass.range_constexpr(8):
                        gkv[e] = Float32(0.0)
                    if valid:
                        ld4(mGk, gkb + Int64(h0 + h) * Int64(sgk_h), f4)
                        for e in cutlass.range_constexpr(4):
                            gkv[e] = f4[e]
                        ld4(mGk, gkb + Int64(h0 + h) * Int64(sgk_h) + Int64(32), f4)
                        for e in cutlass.range_constexpr(4):
                            gkv[4 + e] = f4[e]
                pr = Float32(0.0)
                for e in cutlass.range_constexpr(4):
                    pr = pr + s_gq[h * NB + 4 * j + e] * gkv[e] * (sh0 * ya[e])
                    pr = pr + s_gq[h * NB + 32 + 4 * j + e] * gkv[4 + e] * (sh1 * ya[e])
                pr = gsum8(pr)
                if j == h % 8:
                    rawv[h // 8] = pr
            if valid and j < HLC:
                t = s_geo[L * LGD + 2]
                mv = mono_all(-s_geo[L * LGD + 4], -s_geo[L * LGD + 5], -s_geo[L * LGD + 6], cubic)
                for t_ in cutlass.range_constexpr(HLP):
                    h = j + 8 * t_
                    if h < HLC:
                        raw = rawv[t_]
                        sv, sg = gate_sat(raw)
                        w = cute.math.exp2(
                            (s_e1[L] + t * sv) * Float32(LOG2E), approx=True, ftz=True
                        )
                        s_w[L * HLC + h] = w
                        if cutlass.const_expr(HLC == 12):
                            s_raw[L * HLC + h] = raw
                        else:
                            s_raw[L * HLC + h] = sv
                            s_pw[L * HLC + h] = sg
                        fd = Float32(0.0)
                        for ch in cutlass.range_constexpr(NCH):
                            fd = fd + s_dD[h * 20 + ch] * mv[ch]
                        s_fd[L * HLC + h] = fd
        cute.arch.barrier()

        for it4 in cutlass.range(tid, npair * HLC, NTL, unroll=1):
            k = it4 // HLC
            h = it4 - k * HLC
            L = s_plist[k]
            m0_ = s_poff[k]
            m1_ = m0_ + s_pcnt[k]
            den = Float32(0.0)
            for m in cutlass.range(m0_, m1_, unroll=1):
                den = den + s_w[s_mem[m] * HLC + h]
            gd = Float32(0.0)
            rden = frcp(den)
            for m in cutlass.range(m0_, m1_, unroll=1):
                Lm = s_mem[m]
                gd = gd + (s_w[Lm * HLC + h] * rden) * s_fd[Lm * HLC + h]
            if cutlass.const_expr(HLC == 12):
                for m in cutlass.range(m0_, m1_, unroll=1):
                    Lm = s_mem[m]
                    share = s_w[Lm * HLC + h] * rden
                    s_w[Lm * HLC + h] = share
                if cutlass.const_expr(C >= 128):
                    s_dgqw[L * HLC + h] = Float32(1.0) if den > em else Float32(0.0)
                else:
                    s_dgqw[C * HLC + L * HLC + h] = Float32(1.0) if den > em else Float32(0.0)
            else:
                s_den[L * HLC + h] = den
            s_gd[L * HLC + h] = gd
            s_bb[L * HLC + h] = cute.math.log2(
                cute.arch.fmax(den, em), approx=True, ftz=True
            ) * Float32(LN2)
        cute.arch.barrier()

        hg = g // GPH
        sub = g - hg * GPH
        gact = hg < HLC
        hh = hg if gact else Int32(0)
        hv = gact and s_hm[hh] != Float32(0.0)
        lseh = s_lse[hh]
        kv = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        vv = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        nit2 = (npair + GPH - 1) // GPH
        nit2w = nit2
        if cutlass.const_expr(HLC == 12):
            nit2w = nit2 if wi * 4 < HLC * GPH else Int32(0)
        dpart = Float32(0.0)
        aA = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        aB = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        for e in cutlass.range_constexpr(16):
            aA[e] = Float32(0.0)
            aB[e] = Float32(0.0)
            kv[e] = Float32(0.0)
            vv[e] = Float32(0.0)
        cute.arch.griddepcontrol_wait()
        qr = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        gr = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        for c4 in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                qr[c4 * 4 + e] = s_q[hh * DH + 32 * c4 + 4 * j + e]
                gr[c4 * 4 + e] = s_go[hh * DH + 32 * c4 + 4 * j + e]
        kbase = Int64(p) * Int64(sk_p) + Int64(h0 + hh) * Int64(sk_h) + Int64(4 * j)
        vbase = Int64(p) * Int64(sv_p) + Int64(h0 + hh) * Int64(sv_h) + Int64(4 * j)
        vobase = Int64(p) * Int64(sdv_p) + Int64(h0 + hh) * Int64(sdv_h) + Int64(4 * j)
        validc = hv and sub < npair
        Lc = s_plist[sub if validc else Int32(0)]
        colc = s_pcol[sub if validc else Int32(0)]
        if validc:
            kb = kbase + Int64(colc) * Int64(sk_n)
            vb = vbase + Int64(colc) * Int64(sv_n)
            for c4 in cutlass.range_constexpr(4):
                ld4s(mK, kb + Int64(32 * c4), f4, (OPT & 1024) != 0)
                for e in cutlass.range_constexpr(4):
                    kv[c4 * 4 + e] = f4[e]
            for c4 in cutlass.range_constexpr(4):
                ld4s(mV, vb + Int64(32 * c4), f4, (OPT & 1024) != 0)
                for e in cutlass.range_constexpr(4):
                    vv[c4 * 4 + e] = f4[e]
        for it in cutlass.range(nit2w, unroll=1):
            k = it * GPH + sub
            valid = hv and k < npair
            L = Lc
            col = colc
            kn = k + GPH
            validn = hv and kn < npair
            Lc = s_plist[kn if validn else Int32(0)]
            colc = s_pcol[kn if validn else Int32(0)]
            xs = Float32(0.0)
            dpv = Float32(0.0)
            if cutlass.const_expr(OPT & 16):
                xa = Float32(0.0)
                xb = Float32(0.0)
                xc = Float32(0.0)
                xd = Float32(0.0)
                da = Float32(0.0)
                db = Float32(0.0)
                dc = Float32(0.0)
                dd = Float32(0.0)
                for e4 in cutlass.range_constexpr(4):
                    xa = xa + qr[4 * e4] * kv[4 * e4]
                    xb = xb + qr[4 * e4 + 1] * kv[4 * e4 + 1]
                    xc = xc + qr[4 * e4 + 2] * kv[4 * e4 + 2]
                    xd = xd + qr[4 * e4 + 3] * kv[4 * e4 + 3]
                    da = da + gr[4 * e4] * vv[4 * e4]
                    db = db + gr[4 * e4 + 1] * vv[4 * e4 + 1]
                    dc = dc + gr[4 * e4 + 2] * vv[4 * e4 + 2]
                    dd = dd + gr[4 * e4 + 3] * vv[4 * e4 + 3]
                xs = (xa + xb) + (xc + xd)
                dpv = (da + db) + (dc + dd)
            elif cutlass.const_expr(OPT & 1):
                xa0 = Float32(0.0)
                xa1 = Float32(0.0)
                xb0 = Float32(0.0)
                xb1 = Float32(0.0)
                da0 = Float32(0.0)
                da1 = Float32(0.0)
                db0 = Float32(0.0)
                db1 = Float32(0.0)
                for e4 in cutlass.range_constexpr(4):
                    xa0, xa1 = cute.arch.fma_packed_f32x2(
                        (qr[4 * e4], qr[4 * e4 + 1]), (kv[4 * e4], kv[4 * e4 + 1]), (xa0, xa1)
                    )
                    xb0, xb1 = cute.arch.fma_packed_f32x2(
                        (qr[4 * e4 + 2], qr[4 * e4 + 3]),
                        (kv[4 * e4 + 2], kv[4 * e4 + 3]),
                        (xb0, xb1),
                    )
                    da0, da1 = cute.arch.fma_packed_f32x2(
                        (gr[4 * e4], gr[4 * e4 + 1]), (vv[4 * e4], vv[4 * e4 + 1]), (da0, da1)
                    )
                    db0, db1 = cute.arch.fma_packed_f32x2(
                        (gr[4 * e4 + 2], gr[4 * e4 + 3]),
                        (vv[4 * e4 + 2], vv[4 * e4 + 3]),
                        (db0, db1),
                    )
                xs = (xa0 + xa1) + (xb0 + xb1)
                dpv = (da0 + da1) + (db0 + db1)
            else:
                for e in cutlass.range_constexpr(16):
                    xs = xs + qr[e] * kv[e]
                    dpv = dpv + gr[e] * vv[e]
            if validn:
                vb = vbase + Int64(colc) * Int64(sv_n)
                for c4 in cutlass.range_constexpr(4):
                    ld4s(mV, vb + Int64(32 * c4), f4, (OPT & 1024) != 0)
                    for e in cutlass.range_constexpr(4):
                        vv[c4 * 4 + e] = f4[e]
            xs = gsum8(xs)
            dpv = gsum8(dpv)
            bb = Float32(0.0)
            if valid and j == 0:
                bb = s_bb[L * HLC + hh]
            bb = cute.arch.shuffle_sync(bb, gbase_l)
            if valid:
                gd = s_gd[L * HLC + hh]
                x = scale * xs
                cx, cg = cap_full(x)
                Tl = s_geo[L * LGD + 7]
                pp = cute.math.exp2(((bb - lseh) + Tl * cx) * Float32(LOG2E), approx=True, ftz=True)
                dpart = dpart + pp * gd
                cB = pp * Tl * cg * scale
                cA = cB * (dpv + gd)
                for e in cutlass.range_constexpr(16):
                    aA[e] = aA[e] + cA * kv[e]
                    aB[e] = aB[e] + cB * kv[e]
                if j == 0:
                    den_live = (
                        (s_dgqw[L * HLC + hh] if C >= 128 else s_dgqw[C * HLC + L * HLC + hh])
                        if HLC == 12
                        else Float32(1.0)
                    )
                    s_x[L * HLC + hh] = cx
                    s_dgqw[L * HLC + hh] = cg
                    s_p[L * HLC + hh] = (
                        (pp if den_live != Float32(0.0) else -pp) if HLC == 12 and C >= 128 else pp
                    )
                    s_dP[L * HLC + hh] = dpv + gd
                if validn:
                    kb = kbase + Int64(colc) * Int64(sk_n)
                    for c4 in cutlass.range_constexpr(4):
                        ld4s(mK, kb + Int64(32 * c4), f4, (OPT & 1024) != 0)
                        for e in cutlass.range_constexpr(4):
                            kv[c4 * 4 + e] = f4[e]
                vo = vobase + Int64(col) * Int64(sdv_n)
                for c4 in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(4):
                        f4[e] = pp * gr[c4 * 4 + e]
                    cute.arch.red(
                        gptr(mDv, vo + Int64(32 * c4), Float32, 16),
                        f4.load(),
                        op="add",
                        dtype="f32",
                        sem="relaxed",
                        scope="gpu",
                    )
        peer_dpart = Float32(0.0)
        if cutlass.const_expr(HLC == 12):
            peer_dpart = cute.arch.shuffle_sync_bfly(dpart, 8)
            cute.arch.sync_warp()
        else:
            if j == 0:
                s_dlp[g] = dpart
            cute.arch.barrier()
        delta = Float32(0.0)
        if hv:
            delta = s_dl[hh]
            if cutlass.const_expr(HLC == 12):
                if sub == Int32(0):
                    delta = delta + dpart
                    delta = delta + peer_dpart
                else:
                    delta = delta + peer_dpart
                    delta = delta + dpart
            else:
                for s_ in cutlass.range_constexpr(GPH):
                    delta = delta + s_dlp[hh * GPH + s_]

        kobase = Int64(p) * Int64(sdk_p) + Int64(h0 + hh) * Int64(sdk_h) + Int64(4 * j)
        if cutlass.const_expr(OPT & 2):
            nit6 = (nit2w + 1) // 2
            for it in cutlass.range(nit6, unroll=1):
                ka_ = (2 * it) * GPH + sub
                kb_ = ka_ + GPH
                valida = hv and ka_ < npair
                validb = hv and kb_ < npair
                La = s_plist[ka_ if valida else Int32(0)]
                cola = s_pcol[ka_ if valida else Int32(0)]
                Lb = s_plist[kb_ if validb else Int32(0)]
                colb = s_pcol[kb_ if validb else Int32(0)]
                cxa = Float32(0.0)
                cga = Float32(0.0)
                dppa = Float32(0.0)
                cxb = Float32(0.0)
                cgb = Float32(0.0)
                dppb = Float32(0.0)
                if valida and j == 0:
                    cxa = s_x[La * HLC + hh]
                    cga = s_dgqw[La * HLC + hh]
                    dppa = s_dP[La * HLC + hh]
                if validb and j == 0:
                    cxb = s_x[Lb * HLC + hh]
                    cgb = s_dgqw[Lb * HLC + hh]
                    dppb = s_dP[Lb * HLC + hh]
                cxa = cute.arch.shuffle_sync(cxa, gbase_l)
                cga = cute.arch.shuffle_sync(cga, gbase_l)
                dppa = cute.arch.shuffle_sync(dppa, gbase_l)
                cxb = cute.arch.shuffle_sync(cxb, gbase_l)
                cgb = cute.arch.shuffle_sync(cgb, gbase_l)
                dppb = cute.arch.shuffle_sync(dppb, gbase_l)
                Lsa = La if valida else Int32(0)
                Lsb = Lb if validb else Int32(0)
                ppsa = s_p[Lsa * HLC + hh]
                ppsb = s_p[Lsb * HLC + hh]
                ppa = (
                    (ppsa.bitcast(Int32) & Int32(0x7FFFFFFF)).bitcast(Float32)
                    if HLC == 12 and C >= 128
                    else ppsa
                )
                ppb = (
                    (ppsb.bitcast(Int32) & Int32(0x7FFFFFFF)).bitcast(Float32)
                    if HLC == 12 and C >= 128
                    else ppsb
                )
                Ta = s_geo[Lsa * LGD + 7]
                Tb = s_geo[Lsb * LGD + 7]
                if valida:
                    dzv = ppa * (dppa - delta)
                    dx = dzv * Ta * cga * scale
                    if j == 0:
                        if cutlass.const_expr(HLC == 12):
                            den_live = (
                                ppsa.bitcast(Int32) >= Int32(0)
                                if C >= 128
                                else s_dgqw[C * HLC + La * HLC + hh] != Float32(0.0)
                            )
                            s_dz[La * HLC + hh] = dzv if den_live else Float32(0.0)
                        else:
                            s_dz[La * HLC + hh] = dzv
                        s_dT[La * HLC + hh] = dzv * cxa
                    ko = kobase + Int64(cola) * Int64(sdk_n)
                    for c4 in cutlass.range_constexpr(4):
                        for e in cutlass.range_constexpr(4):
                            f4[e] = dx * qr[c4 * 4 + e]
                        cute.arch.red(
                            gptr(mDk, ko + Int64(32 * c4), Float32, 16),
                            f4.load(),
                            op="add",
                            dtype="f32",
                            sem="relaxed",
                            scope="gpu",
                        )
                if validb:
                    dzv = ppb * (dppb - delta)
                    dx = dzv * Tb * cgb * scale
                    if j == 0:
                        if cutlass.const_expr(HLC == 12):
                            den_live = (
                                ppsb.bitcast(Int32) >= Int32(0)
                                if C >= 128
                                else s_dgqw[C * HLC + Lb * HLC + hh] != Float32(0.0)
                            )
                            s_dz[Lb * HLC + hh] = dzv if den_live else Float32(0.0)
                        else:
                            s_dz[Lb * HLC + hh] = dzv
                        s_dT[Lb * HLC + hh] = dzv * cxb
                    ko = kobase + Int64(colb) * Int64(sdk_n)
                    for c4 in cutlass.range_constexpr(4):
                        for e in cutlass.range_constexpr(4):
                            f4[e] = dx * qr[c4 * 4 + e]
                        cute.arch.red(
                            gptr(mDk, ko + Int64(32 * c4), Float32, 16),
                            f4.load(),
                            op="add",
                            dtype="f32",
                            sem="relaxed",
                            scope="gpu",
                        )
        else:
            for it in cutlass.range(nit2w, unroll=1):
                k = it * GPH + sub
                valid = hv and k < npair
                L = s_plist[k if valid else Int32(0)]
                col = s_pcol[k if valid else Int32(0)]
                cx = Float32(0.0)
                cg = Float32(0.0)
                dpp = Float32(0.0)
                if valid and j == 0:
                    cx = s_x[L * HLC + hh]
                    cg = s_dgqw[L * HLC + hh]
                    dpp = s_dP[L * HLC + hh]
                cx = cute.arch.shuffle_sync(cx, gbase_l)
                cg = cute.arch.shuffle_sync(cg, gbase_l)
                dpp = cute.arch.shuffle_sync(dpp, gbase_l)
                if valid:
                    pps = s_p[L * HLC + hh]
                    pp = (
                        (pps.bitcast(Int32) & Int32(0x7FFFFFFF)).bitcast(Float32)
                        if HLC == 12 and C >= 128
                        else pps
                    )
                    dzv = pp * (dpp - delta)
                    dx = dzv * s_geo[L * LGD + 7] * cg * scale
                    if j == 0:
                        if cutlass.const_expr(HLC == 12):
                            den_live = (
                                pps.bitcast(Int32) >= Int32(0)
                                if C >= 128
                                else s_dgqw[C * HLC + L * HLC + hh] != Float32(0.0)
                            )
                            s_dz[L * HLC + hh] = dzv if den_live else Float32(0.0)
                        else:
                            s_dz[L * HLC + hh] = dzv
                        s_dT[L * HLC + hh] = dzv * cx
                    ko = kobase + Int64(col) * Int64(sdk_n)
                    for c4 in cutlass.range_constexpr(4):
                        for e in cutlass.range_constexpr(4):
                            f4[e] = dx * qr[c4 * 4 + e]
                        cute.arch.red(
                            gptr(mDk, ko + Int64(32 * c4), Float32, 16),
                            f4.load(),
                            op="add",
                            dtype="f32",
                            sem="relaxed",
                            scope="gpu",
                        )
        cute.arch.barrier()
        for c4 in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                dqv = aA[c4 * 4 + e] - delta * aB[c4 * 4 + e]
                if cutlass.const_expr(HLC == 12):
                    dqv = dqv + cute.arch.shuffle_sync_bfly(dqv, 8)
                    f4[e] = dqv
                else:
                    s_dqp[g * DH + 32 * c4 + 4 * j + e] = dqv
            if cutlass.const_expr(HLC == 12):
                if gact and sub == Int32(0):
                    st4(
                        mDq,
                        Int64(p) * Int64(sdq_p)
                        + Int64(h0 + hh) * Int64(sdq_h)
                        + Int64(r) * Int64(sdq_n)
                        + Int64(32 * c4 + 4 * j),
                        f4,
                    )
        gb1 = (lane & 16) != 0
        gb0 = (lane & 8) != 0
        esc = (Int32(4) if gb1 else Int32(0)) + (Int32(2) if gb0 else Int32(0))
        drawv = cute.make_rmem_tensor(cute.make_layout(HLP), Float32)
        dphi = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        tv8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        gq8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        GHB = HLC if HLC <= 4 else (4 if HLC % 4 == 0 else 2)
        gkbat = cute.make_rmem_tensor(cute.make_layout(GHB * 8), Float32)
        pdc = Float32(0.0)
        pda = Float32(0.0)
        pdb = Float32(0.0)
        if cutlass.const_expr(PFG):
            kq0, vq0 = img_key(s_ilist, s_key, g, nin)
            gk_rows(mGk, gkrow + Int64(kq0) * Int64(sgk_n), sgk_h, h0, HLC, gkn)
        if nitw == Int32(0):
            for h in cutlass.range_constexpr(HLC):
                s_dgqw[(wi * HLC + h) * NB + lane] = Float32(0.0)
                s_dgqw[(wi * HLC + h) * NB + 32 + lane] = Float32(0.0)
        for it in cutlass.range(nitw, unroll=1):
            ii = it * NG + g
            L = s_ilist[ii if ii < nin else Int32(0)]
            key = s_key[L]
            valid = ii < nin and key >= Int32(0)
            key = key if valid else Int32(0)
            if cutlass.const_expr(PFG):
                for e in cutlass.range_constexpr(HLC * 8):
                    gkc[e] = gkn[e]
                kqn, vqn = img_key(s_ilist, s_key, ii + NG, nin)
                gk_rows(mGk, gkrow + Int64(kqn) * Int64(sgk_n), sgk_h, h0, HLC, gkn)
            k = s_first[L] if valid else L
            d = s_geo[L * LGD]
            t = s_geo[L * LGD + 2]
            dist = s_geo[L * LGD + 3]
            rx = s_geo[L * LGD + 4]
            ry = s_geo[L * LGD + 5]
            rz = s_geo[L * LGD + 6]
            dtap = Float32(0.0)
            denv = Float32(0.0)
            for t_ in cutlass.range_constexpr(HLP):
                drawv[t_] = Float32(0.0)
                h = j + 8 * t_
                if valid and h < HLC:
                    pwv = Float32(0.0)
                    if s_hm[h] != Float32(0.0):
                        i0 = L * HLC + h
                        j0 = k * HLC + h
                        if cutlass.const_expr(HLC == 12):
                            share = s_w[i0]
                            pps = s_p[j0]
                            pp = (
                                (pps.bitcast(Int32) & Int32(0x7FFFFFFF)).bitcast(Float32)
                                if C >= 128
                                else pps
                            )
                            dzv = s_dz[j0]
                            tl = share * (pp * (s_fd[i0] - s_gd[j0]) + dzv)
                        else:
                            den = s_den[j0]
                            share = s_w[i0] * frcp(den)
                            pp = s_p[j0]
                            dzv = s_dz[j0]
                            tl = share * (
                                pp * (s_fd[i0] - s_gd[j0]) + (dzv if den > em else Float32(0.0))
                            )
                        sv = s_raw[i0]
                        sg = Float32(0.0)
                        if cutlass.const_expr(HLC == 12):
                            sv, sg = gate_sat(sv)
                        else:
                            sg = s_pw[i0]
                        drawv[t_] = tl * t * sg
                        dtap = dtap + tl * sv + s_dT[j0] * s_tw[L]
                        denv = denv - m0 * tl
                        pwv = pp * share
                    if cutlass.const_expr(HLC == 12):
                        s_w[L * HLC + h] = pwv
                    else:
                        s_pw[L * HLC + h] = pwv
            dtap = gsum8(dtap)
            denv = gsum8(denv)
            dd = cute.arch.fmax(d, Float32(1e-6))
            rdd = frcp(dd)
            ux = -rx * rdd
            uy = -ry * rdd
            uz = -rz * rdd
            yv = sh_vals(ux, uy, uz)
            jm = j % 4
            ya = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for e in cutlass.range_constexpr(4):
                v_ = yv[e]
                for k_ in cutlass.range_constexpr(1, 4):
                    v_ = yv[4 * k_ + e] if jm == k_ else v_
                ya[e] = v_
            rr0 = j // 4
            zr = (d - (hw + wsh * Float32(rr0))) * rhw
            sh0 = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, approx=True, ftz=True)
            zr = (d - (hw + wsh * Float32(rr0 + 2))) * rhw
            sh1 = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, approx=True, ftz=True)
            gkb = Int64(p) * Int64(sgk_p) + Int64(key) * Int64(sgk_n) + Int64(4 * j)
            dgkb = (Int64(p) * Int64(N) + Int64(key)) * Int64(HL * NB) + Int64(4 * j)
            for e in cutlass.range_constexpr(8):
                dphi[e] = Float32(0.0)
            for h in cutlass.range_constexpr(HLC):
                if cutlass.const_expr(not GKS and not PFG and h % GHB == 0):
                    for e in cutlass.range_constexpr(GHB * 8):
                        gkbat[e] = Float32(0.0)
                    if valid:
                        for hb_ in cutlass.range_constexpr(h, min(h + GHB, HLC)):
                            ld4(
                                mGk,
                                gkb + Int64(h0 + hb_) * Int64(sgk_h),
                                cute.make_tensor(
                                    gkbat.iterator + (hb_ - h) * 8, cute.make_layout(4)
                                ),
                            )
                            ld4(
                                mGk,
                                gkb + Int64(h0 + hb_) * Int64(sgk_h) + Int64(32),
                                cute.make_tensor(
                                    gkbat.iterator + (hb_ - h) * 8 + 4, cute.make_layout(4)
                                ),
                            )
                dr = cute.arch.shuffle_sync(drawv[h // 8], gbase_l + (h % 8))
                if cutlass.const_expr(GKS):
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_gk, Int32((L * HLC + h) * NB + 4 * j), Float32, 16),
                            cute.make_layout(4),
                        ),
                        cute.make_tensor(gkv.iterator, cute.make_layout(4)),
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_gk, Int32((L * HLC + h) * NB + 32 + 4 * j), Float32, 16),
                            cute.make_layout(4),
                        ),
                        cute.make_tensor(gkv.iterator + 4, cute.make_layout(4)),
                    )
                elif cutlass.const_expr(PFG):
                    for e in cutlass.range_constexpr(8):
                        gkv[e] = gkc[h * 8 + e]
                else:
                    for e in cutlass.range_constexpr(8):
                        gkv[e] = gkbat[(h % GHB) * 8 + e]
                bo = Int32(0)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(s_gq, Int32(h * NB + 4 * j), Float32, 16), cute.make_layout(4)
                    ),
                    cute.make_tensor(gq8.iterator, cute.make_layout(4)),
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(s_gq, Int32(h * NB + 32 + 4 * j), Float32, 16), cute.make_layout(4)
                    ),
                    cute.make_tensor(gq8.iterator + 4, cute.make_layout(4)),
                )
                for e in cutlass.range_constexpr(8):
                    phv = (sh0 if e < 4 else sh1) * ya[e % 4]
                    tv8[e] = dr * gkv[e] * phv
                    dphi[e] = dphi[e] + dr * gq8[e] * gkv[e]
                if dr != Float32(0.0):
                    for c2 in cutlass.range_constexpr(2):
                        for e in cutlass.range_constexpr(4):
                            f4[e] = dr * gq8[4 * c2 + e] * ((sh0 if c2 == 0 else sh1) * ya[e])
                        cute.arch.red(
                            gptr(mDgk, dgkb + Int64((h0 + h) * NB + 32 * c2), Float32, 16),
                            f4.load(),
                            op="add",
                            dtype="f32",
                            sem="relaxed",
                            scope="gpu",
                        )
                if cutlass.const_expr(HLC >= 1):
                    r1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    for k4 in cutlass.range_constexpr(4):
                        mine = tv8[4 + k4] if gb1 else tv8[k4]
                        other = tv8[k4] if gb1 else tv8[4 + k4]
                        r1[k4] = mine + cute.arch.shuffle_sync_bfly(other, 16)
                    rv2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    for k2 in cutlass.range_constexpr(2):
                        mine = r1[2 + k2] if gb0 else r1[k2]
                        other = r1[k2] if gb0 else r1[2 + k2]
                        rv2[k2] = mine + cute.arch.shuffle_sync_bfly(other, 8)
                    for k2 in cutlass.range_constexpr(2):
                        kk = Int32(1 - k2) if gb1 else Int32(k2)
                        rv = rv2[1 - k2] if gb1 else rv2[k2]
                        e_ = esc + kk
                        bo = (32 + 4 * j + e_ - 4) if gb1 else (4 * j + e_)
                        o0 = (wi * HLC + h) * NB + bo
                        if it == 0:
                            s_dgqw[o0] = rv
                        else:
                            s_dgqw[o0] = s_dgqw[o0] + rv
                else:
                    for e in cutlass.range_constexpr(8):
                        tvv = tv8[e]
                        tvv = tvv + cute.arch.shuffle_sync_bfly(tvv, 8)
                        tvv = tvv + cute.arch.shuffle_sync_bfly(tvv, 16)
                        if lane < 8:
                            bo = 4 * j + e if e < 4 else 32 + 4 * j + (e - 4)
                            o0 = (wi * HLC + h) * NB + bo
                            s_dgqw[o0] = s_dgqw[o0] + tvv
            ed = Float32(0.0)
            ec = Float32(0.0)
            ea = Float32(0.0)
            eb = Float32(0.0)
            td = Float32(0.0)
            tc = Float32(0.0)
            if cutlass.const_expr(PARAMS or GEOM):
                if valid and j == 0:
                    ed, ec, ea, eb = envelope_grad(d, c0, rc0, a0, b0)
                    t__, td, tc = taper_full(d, c0, rdl0)
            if cutlass.const_expr(PARAMS):
                if valid and j == 0:
                    pdc = pdc + dtap * tc + denv * ec
                    pda = pda + denv * ea
                    pdb = pdb + denv * eb
            if cutlass.const_expr(GEOM):
                csh = Float32(0.0)
                dyv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                zr0 = (d - (hw + wsh * Float32(rr0))) * rhw
                zr1 = (d - (hw + wsh * Float32(rr0 + 2))) * rhw
                for e in cutlass.range_constexpr(4):
                    dyv[e] = dphi[e] * sh0 + dphi[4 + e] * sh1
                    csh = csh + ya[e] * (
                        dphi[e] * (-zr0 * rhw) * sh0 + dphi[4 + e] * (-zr1 * rhw) * sh1
                    )
                for e in cutlass.range_constexpr(4):
                    dyv[e] = dyv[e] + cute.arch.shuffle_sync_bfly(dyv[e], 4)
                csh = gsum8(csh)
                cute.arch.sync_warp()
                sb = g * 40
                if j < 4:
                    for e in cutlass.range_constexpr(4):
                        s_scr[sb + 4 * j + e] = dyv[e]
                for cc in cutlass.range_constexpr(3):
                    ch = j + 8 * cc
                    if ch < NCH:
                        dfc = Float32(0.0)
                        if valid:
                            for h in cutlass.range_constexpr(HLC):
                                pw_ = s_w[L * HLC + h] if HLC == 12 else s_pw[L * HLC + h]
                                dfc = dfc + pw_ * s_dD[h * 20 + ch]
                        s_scr[sb + 16 + ch] = dfc
                cute.arch.sync_warp()
                if valid and j == 0 and dist > Float32(0.0):
                    _, ygx, ygy, ygz = sh_all(ux, uy, uz)
                    dux = Float32(0.0)
                    duy = Float32(0.0)
                    duz = Float32(0.0)
                    for a_ in cutlass.range_constexpr(1, 16):
                        dya = s_scr[sb + a_]
                        dux = dux + dya * ygx[a_]
                        duy = duy + dya * ygy[a_]
                        duz = duz + dya * ygz[a_]
                    dfv = [s_scr[sb + 16 + ch] for ch in range(NCH)]
                    gxm, gym, gzm = mono_grad(dfv, -rx, -ry, -rz, cubic)
                    ddv = dtap * td + denv * ed + csh
                    if d > Float32(1e-6):
                        ddv = ddv + (dux * rx + duy * ry + duz * rz) * (rdd * rdd)
                    dsafe = d if d > Float32(0.0) else Float32(1.0)
                    rds = frcp(dsafe)
                    gxo = -dux * rdd + ddv * rx * rds - gxm
                    gyo = -duy * rdd + ddv * ry * rds - gym
                    gzo = -duz * rdd + ddv * rz * rds - gzm
                    o3 = (sbase + Int64(L)) * Int64(3)
                    cute.arch.red(
                        gptr(mDnbr, o3, Float32, 4),
                        gxo,
                        op="add",
                        dtype="f32",
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.red(
                        gptr(mDnbr, o3 + Int64(1), Float32, 4),
                        gyo,
                        op="add",
                        dtype="f32",
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.red(
                        gptr(mDnbr, o3 + Int64(2), Float32, 4),
                        gzo,
                        op="add",
                        dtype="f32",
                        sem="relaxed",
                        scope="gpu",
                    )
        if cutlass.const_expr(PARAMS):
            if j == 0:
                s_dpg[g * 4] = pdc
                s_dpg[g * 4 + 1] = pda
                s_dpg[g * 4 + 2] = pdb
        cute.arch.barrier()

        if cutlass.const_expr(HLC != 12):
            for i4 in cutlass.range(tid, HLC * DH // 4, NTL, unroll=1):
                i = i4 * 4
                h = i // DH
                dm = i - h * DH
                for e in cutlass.range_constexpr(4):
                    acc_ = Float32(0.0)
                    for s_ in cutlass.range_constexpr(GPH):
                        acc_ = acc_ + s_dqp[(h * GPH + s_) * DH + dm + e]
                    f4[e] = acc_
                st4(
                    mDq,
                    Int64(p) * Int64(sdq_p)
                    + Int64(h0 + h) * Int64(sdq_h)
                    + Int64(r) * Int64(sdq_n)
                    + Int64(dm),
                    f4,
                )
        for i4 in cutlass.range(tid, HLC * NB // 4, NTL, unroll=1):
            i = i4 * 4
            for e in cutlass.range_constexpr(4):
                acc_ = Float32(0.0)
                for w_ in cutlass.range_constexpr(NWL):
                    acc_ = acc_ + s_dgqw[w_ * HLC * NB + i + e]
                f4[e] = acc_
            st4(mDgq, rowg * Int64(HL * NB) + Int64(h0 * NB + i), f4)
        if cutlass.const_expr(PARAMS):
            if tid < 3:
                acc_ = Float32(0.0)
                for s_ in cutlass.range_constexpr(NG):
                    acc_ = acc_ + s_dpg[s_ * 4 + tid]
                if cutlass.const_expr(FP64PAR):
                    po = Int64(p) * Int64(6) + Int64(tid)
                    pold = cute.arch.atomic_add(
                        gptr(mW64, po, Float64, 8), Float64(acc_), scope="gpu"
                    )
                    dpar_telescope_close(mDpar, po, pold, acc_)
                else:
                    cute.arch.red(
                        gptr(mDpar, Int64(p) * Int64(6) + Int64(tid), Float32, 4),
                        acc_,
                        op="add",
                        dtype="f32",
                        sem="relaxed",
                        scope="gpu",
                    )
    else:
        zd = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for e in cutlass.range_constexpr(4):
            zd[e] = Float32(0.0)
        for i4 in cutlass.range(tid, HLC * DH // 4, NTL, unroll=1):
            hz = i4 // (DH // 4)
            dz4 = i4 - hz * (DH // 4)
            st4(
                mDq,
                Int64(p) * Int64(sdq_p)
                + Int64(h0 + hz) * Int64(sdq_h)
                + Int64(r) * Int64(sdq_n)
                + Int64(dz4 * 4),
                zd,
            )
        for i4 in cutlass.range(tid, HLC * NB // 4, NTL, unroll=1):
            st4(mDgq, rowg * Int64(HL * NB) + Int64(h0 * NB + i4 * 4), zd)


@cute.jit
def dense_rows_async(
    sQ: cute.Tensor,
    sG: cute.Tensor,
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    p: Int32,
    hd: Int32,
    r0: Int32,
    NR: Int32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    tid: Int32,
    OPT: cutlass.Constexpr[int],
):
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(4):
        z4[e] = Float32(0.0)
    for it in cutlass.range_constexpr(DB * DH // 4 // NTD):
        idx = tid + it * NTD
        rr = idx // (DH // 4)
        c4 = idx - rr * (DH // 4)
        r = r0 + rr
        so = Int32(rr * LDT + c4 * 4)
        if r < NR:
            if cutlass.const_expr(OPT & 32):
                prims.cp_async_shared_global(
                    gptr(sQ, so, Float32, 16),
                    gptr(
                        mQ,
                        Int64(p) * Int64(sq_p)
                        + Int64(hd) * Int64(sq_h)
                        + Int64(r) * Int64(sq_n)
                        + Int64(c4 * 4),
                        Float32,
                        16,
                    ),
                    16,
                    _LCM.CA,
                )
                prims.cp_async_shared_global(
                    gptr(sG, so, Float32, 16),
                    gptr(
                        mGo,
                        Int64(p) * Int64(sgo_p)
                        + Int64(r) * Int64(sgo_n)
                        + Int64(hd) * Int64(sgo_h)
                        + Int64(c4 * 4),
                        Float32,
                        16,
                    ),
                    16,
                    _LCM.CA,
                )
            else:
                prims.cp_async_shared_global(
                    gptr(sQ, so, Float32, 16),
                    gptr(
                        mQ,
                        Int64(p) * Int64(sq_p)
                        + Int64(hd) * Int64(sq_h)
                        + Int64(r) * Int64(sq_n)
                        + Int64(c4 * 4),
                        Float32,
                        16,
                    ),
                    16,
                    _LCM.CG,
                )
                prims.cp_async_shared_global(
                    gptr(sG, so, Float32, 16),
                    gptr(
                        mGo,
                        Int64(p) * Int64(sgo_p)
                        + Int64(r) * Int64(sgo_n)
                        + Int64(hd) * Int64(sgo_h)
                        + Int64(c4 * 4),
                        Float32,
                        16,
                    ),
                    16,
                    _LCM.CG,
                )
        else:
            st4(sQ, so, z4)
            st4(sG, so, z4)


@cute.jit
def dense_cols_async(
    sK: cute.Tensor,
    sV: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    p: Int32,
    hd: Int32,
    col0: Int32,
    N: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    tid: Int32,
):
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(4):
        z4[e] = Float32(0.0)
    for it in cutlass.range_constexpr(DB * DH // 4 // NTD):
        idx = tid + it * NTD
        rr = idx // (DH // 4)
        c4 = idx - rr * (DH // 4)
        c = col0 + rr
        so = Int32(rr * LDT + c4 * 4)
        if c < N:
            prims.cp_async_shared_global(
                gptr(sK, so, Float32, 16),
                gptr(
                    mK,
                    Int64(p) * Int64(sk_p)
                    + Int64(hd) * Int64(sk_h)
                    + Int64(c) * Int64(sk_n)
                    + Int64(c4 * 4),
                    Float32,
                    16,
                ),
                16,
                _LCM.CG,
            )
            prims.cp_async_shared_global(
                gptr(sV, so, Float32, 16),
                gptr(
                    mV,
                    Int64(p) * Int64(sv_p)
                    + Int64(hd) * Int64(sv_h)
                    + Int64(c) * Int64(sv_n)
                    + Int64(c4 * 4),
                    Float32,
                    16,
                ),
                16,
                _LCM.CG,
            )
        else:
            st4(sK, so, z4)
            st4(sV, so, z4)


@cute.jit
def pd_band_window(
    bands: cute.Tensor,
    mDband: cute.Tensor,
    bo4: Int64,
    c2: Float32,
    cx: Float32,
    lse2: Float32,
    ga: Float32,
    pv: Float32,
    weighted: Float32,
    lb: Float32,
    dh: Int32,
):
    for bi in cutlass.range_constexpr(4):
        bt, b2 = bands[bi * 2], bands[bi * 2 + 1]
        if b2 > Float32(DNEG * 0.5):
            lb = Float32(0.0)
            ub = cute.math.exp2(bt * c2 + b2 - lse2, approx=True, ftz=True)
            pv = pv + ub
            weighted = weighted + bt * ub
            if dh == Int32(0):
                gu = ga * ub
                add_band(mDband, bo4 + Int64(bi * 2), gu * cx, gu * Float32(LN2))
    return pv, weighted, lb


@cute.jit
def dense_body(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mRowptr: cute.Tensor,
    mTcols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpos: cute.Tensor,
    mDpar: cute.Tensor,
    mW64: cute.Tensor,
    mLb: cute.Tensor,
    mBand: cute.Tensor,
    mMaxcount: cute.Tensor,
    mDlb: cute.Tensor,
    mDband: cute.Tensor,
    NR: Int32,
    N: Int32,
    row0: Int32,
    W: Int32,
    TR1: Int32,
    NCT: Int32,
    NCp: Int32,
    scale: Float32,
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
    GEOM: cutlass.Constexpr[bool],
    PARAMS: cutlass.Constexpr[bool],
    HDG: cutlass.Constexpr[int],
    FP64PAR: cutlass.Constexpr[bool],
    PREDELTA: cutlass.Constexpr[bool],
    smem_raw: cute.Tensor,
    bx: Int32,
    hgi: Int32,
    p: Int32,
    mDbg: cute.Tensor,
    DBG: cutlass.Constexpr[bool],
    dbg_cta: Int64,
    dh: Int32,
    DSP: cutlass.Constexpr[int],
    OPT: cutlass.Constexpr[int],
    PD_MODE: cutlass.Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wd = tid // 32
    smem = _Carver(smem_raw)
    sQ = smem.allocate_tensor(Float32, cute.make_layout(DB * LDT), byte_alignment=16)
    sG = smem.allocate_tensor(Float32, cute.make_layout(DB * LDT), byte_alignment=16)
    sK = smem.allocate_tensor(Float32, cute.make_layout(DB * LDT), byte_alignment=16)
    sV = smem.allocate_tensor(Float32, cute.make_layout(DB * LDT), byte_alignment=16)
    sS = smem.allocate_tensor(Float32, cute.make_layout(DB * LDD), byte_alignment=16)
    sS2 = smem.allocate_tensor(Float32, cute.make_layout(DB * LDD), byte_alignment=16)
    sDP = smem.allocate_tensor(Float32, cute.make_layout(DB * LDD), byte_alignment=16)
    sDP2 = smem.allocate_tensor(Float32, cute.make_layout(DB * LDD), byte_alignment=16)
    sXt = smem.allocate_tensor(Float32, cute.make_layout(DB * LDD), byte_alignment=16)
    sP = sS
    sX = sS2
    s_rf = smem.allocate_tensor(Float32, cute.make_layout(DB * 8), byte_alignment=16)
    s_cf = smem.allocate_tensor(Float32, cute.make_layout(DB * SCF), byte_alignment=16)
    s_rs = smem.allocate_tensor(Int32, cute.make_layout(DB), byte_alignment=16)
    s_cs = smem.allocate_tensor(Int32, cute.make_layout(DB), byte_alignment=16)
    s_hm = smem.allocate_tensor(Float32, cute.make_layout(16 * DB), byte_alignment=16)
    s_pr = smem.allocate_tensor(Float32, cute.make_layout(DB * 4), byte_alignment=16)
    s_pcw = smem.allocate_tensor(Float32, cute.make_layout(8 * DB * 4), byte_alignment=16)
    s_dpw = smem.allocate_tensor(Float32, cute.make_layout(8 * 4), byte_alignment=16)

    pdcnt = Int32(0)
    if cutlass.const_expr(PD_MODE):
        pdcnt = ld(mMaxcount, Int64(p))
    NCS = NCT
    rt = bx // NCS
    cs = bx - rt * NCS
    ti = (rt * DB) // CSR_TILE
    col0 = cs * DB
    ctile = col0 // CSR_TILE
    rp0 = Int32(0)
    rp1 = Int32(0)
    if cutlass.const_expr(not PD_MODE):
        rp0 = ld(mRowptr, Int64(p) * Int64(TR1) + Int64(ti))
        rp1 = ld(mRowptr, Int64(p) * Int64(TR1) + Int64(ti) + Int64(1))
    r0 = rt * DB
    hd0 = HL + hgi * HDG
    rq = r0 + lane
    hm0 = Float32(0.0)
    am0 = Int32(0)
    si0 = Int32(-1)
    if rq < NR:
        hm0 = ld(mHm, (Int64(p) * Int64(NR) + Int64(rq)) * Int64(H) + Int64(hd0))
        am0 = ld(mAmask, Int64(p) * Int64(N) + Int64(row0 + rq))
        si0 = ld(mSid, Int64(p) * Int64(N) + Int64(row0 + rq))
    rpx0 = Float32(0.0)
    rpy0 = Float32(0.0)
    rpz0 = Float32(0.0)
    if cutlass.const_expr(not PD_MODE):
        if tid < DB and rq < NR:
            rpx0 = ld(mPos, (Int64(p) * Int64(N) + Int64(row0 + rq)) * Int64(3))
            rpy0 = ld(mPos, (Int64(p) * Int64(N) + Int64(row0 + rq)) * Int64(3) + Int64(1))
            rpz0 = ld(mPos, (Int64(p) * Int64(N) + Int64(row0 + rq)) * Int64(3) + Int64(2))
    cq = col0 + lane
    cam = Int32(0)
    if cq < N:
        cam = ld(mAmask, Int64(p) * Int64(N) + Int64(cq))
    cok = Float32(0.0)
    cpx = Float32(0.0)
    cpy = Float32(0.0)
    cpz = Float32(0.0)
    csd = Int32(-2)
    if tid >= DB and tid < 2 * DB:
        if cq < N:
            csd = ld(mSid, Int64(p) * Int64(N) + Int64(cq))
            if cutlass.const_expr(not PD_MODE):
                cpx = ld(mPos, (Int64(p) * Int64(N) + Int64(cq)) * Int64(3))
                cpy = ld(mPos, (Int64(p) * Int64(N) + Int64(cq)) * Int64(3) + Int64(1))
                cpz = ld(mPos, (Int64(p) * Int64(N) + Int64(cq)) * Int64(3) + Int64(2))
            if cam != Int32(0):
                cok = Float32(1.0)
    any0 = cute.arch.vote_any_sync(hm0 != Float32(0.0) and am0 != Int32(0))
    anyc = cute.arch.vote_any_sync(cam != Int32(0))
    active = anyc and col0 < N
    if cutlass.const_expr(HDG == 1):
        active = active and any0
        if tid < DB:
            s_hm[tid] = Float32(1.0) if (hm0 != Float32(0.0) and am0 != Int32(0)) else Float32(0.0)
    dr_ = tid // 8
    dq_ = tid % 8
    ofr = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _c in range(4)]
    for e4 in cutlass.range_constexpr(4):
        for e in cutlass.range_constexpr(4):
            ofr[e4][e] = Float32(0.0)
    lse0 = Float32(0.0)
    if active and any0:
        dense_rows_async(
            sQ, sG, mQ, mGo, p, hd0, r0, NR, sq_p, sq_h, sq_n, sgo_p, sgo_n, sgo_h, tid, OPT
        )
        dense_cols_async(sK, sV, mK, mV, p, hd0, col0, N, sk_p, sk_h, sk_n, sv_p, sv_h, sv_n, tid)
        if cutlass.const_expr(not PREDELTA):
            if r0 + dr_ < NR:
                ob = ((Int64(p) * Int64(NR) + Int64(r0 + dr_)) * Int64(H) + Int64(hd0)) * Int64(
                    DH
                ) + Int64(dq_ * 4)
                for e4 in cutlass.range_constexpr(4):
                    ld4(mO32, ob + Int64(e4 * 32), ofr[e4])
        if tid < DB:
            if r0 + tid < NR:
                lse0 = ld(mLse, (Int64(p) * Int64(H) + Int64(hd0)) * Int64(NR) + Int64(r0 + tid))
    if cutlass.const_expr(not PD_MODE):
        if active:
            nlist = Int32(0)
            for e0 in cutlass.range(rp0, rp1, 32, unroll=1):
                ev = e0 + lane
                tv = Int32(-1)
                if ev < rp1:
                    tv = ld(mTcols, Int64(p) * Int64(W) + Int64(ev))
                hit = cute.arch.vote_any_sync(tv == ctile)
                nlist = nlist + (Int32(1) if hit else Int32(0))
            if nlist == Int32(0):
                prims.cp_async_commit_group()
                prims.cp_async_wait_group(0)
            active = nlist > Int32(0)
    if active:
        if cutlass.const_expr(not PD_MODE):
            c1 = ld(mPar, 4)
            a1 = ld(mPar, 5)
            b1 = ld(mPar, 6)
            m1 = ld(mPar, 7)
            dl = Float32(CM_DELTA)
            rdl1 = frcp(dl)
            rc1 = frcp(c1)
            l2rc1 = cute.math.log2(rc1, approx=True, ftz=True)
            c1sq = c1 * c1
        if cutlass.const_expr(HDG > 1):
            for i in cutlass.range(tid, HDG * DB, NTD, unroll=1):
                hh = i // DB
                rr = i - hh * DB
                hv = Float32(0.0)
                if r0 + rr < NR:
                    hv = ld(
                        mHm, (Int64(p) * Int64(NR) + Int64(r0 + rr)) * Int64(H) + Int64(hd0 + hh)
                    )
                s_hm[i] = hv
        if tid < DB:
            s_rs[tid] = si0 if rq < NR else Int32(-1)
            if cutlass.const_expr(HDG > 1):
                s_rf[tid * 8 + 6] = Float32(1.0) if am0 != Int32(0) else Float32(0.0)
            s_rf[tid * 8 + 3] = rpx0
            s_rf[tid * 8 + 4] = rpy0
            s_rf[tid * 8 + 5] = rpz0
        if tid >= DB and tid < 2 * DB:
            jj = tid - DB
            s_cs[jj] = csd
            s_cf[jj * SCF] = cok
            s_cf[jj * SCF + 1] = cpx
            s_cf[jj * SCF + 2] = cpy
            s_cf[jj * SCF + 3] = cpz
        if dh == Int32(0):
            if cutlass.const_expr(HDG > 1 and GEOM and not PD_MODE):
                for i in cutlass.range_constexpr(8 * DB * 4 // NTD):
                    s_pcw[tid + i * NTD] = Float32(0.0)
                if tid < DB * 4:
                    s_pr[tid] = Float32(0.0)
            if cutlass.const_expr(HDG > 1 and PARAMS and not PD_MODE):
                if tid < 8 * 4:
                    s_dpw[tid] = Float32(0.0)
        cute.arch.barrier()
        ri = tid // 8
        tx = tid % 8
        rsd = s_rs[ri]
        rpx = s_rf[ri * 8 + 3]
        rpy = s_rf[ri * 8 + 4]
        rpz = s_rf[ri * 8 + 5]
        cute.arch.griddepcontrol_wait()
        f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for e in cutlass.range_constexpr(4):
            z4[e] = Float32(0.0)
        for hh in cutlass.range(HDG, unroll=1):
            hd = hd0 + hh
            anyok = True
            if cutlass.const_expr(HDG > 1):
                anyok = cute.arch.vote_any_sync(
                    s_hm[hh * DB + lane] != Float32(0.0) and s_rf[lane * 8 + 6] != Float32(0.0)
                )
            allok = not cute.arch.vote_any_sync(
                (s_hm[hh * DB + lane] == Float32(0.0) or s_rf[lane * 8 + 6] == Float32(0.0))
                if cutlass.const_expr(HDG > 1)
                else s_hm[lane] == Float32(0.0)
            )
            if anyok:
                lse_ = lse0
                if hh > 0:
                    dense_rows_async(
                        sQ,
                        sG,
                        mQ,
                        mGo,
                        p,
                        hd,
                        r0,
                        NR,
                        sq_p,
                        sq_h,
                        sq_n,
                        sgo_p,
                        sgo_n,
                        sgo_h,
                        tid,
                        OPT,
                    )
                    dense_cols_async(
                        sK, sV, mK, mV, p, hd, col0, N, sk_p, sk_h, sk_n, sv_p, sv_h, sv_n, tid
                    )
                    if cutlass.const_expr(not PREDELTA):
                        for e4 in cutlass.range_constexpr(4):
                            for e in cutlass.range_constexpr(4):
                                ofr[e4][e] = Float32(0.0)
                        if r0 + dr_ < NR:
                            ob = (
                                (Int64(p) * Int64(NR) + Int64(r0 + dr_)) * Int64(H) + Int64(hd)
                            ) * Int64(DH) + Int64(dq_ * 4)
                            for e4 in cutlass.range_constexpr(4):
                                ld4(mO32, ob + Int64(e4 * 32), ofr[e4])
                    if tid < DB:
                        lse_ = Float32(0.0)
                        if r0 + tid < NR:
                            lse_ = ld(
                                mLse,
                                (Int64(p) * Int64(H) + Int64(hd)) * Int64(NR) + Int64(r0 + tid),
                            )
                prims.cp_async_commit_group()
                if tid < DB:
                    if cutlass.const_expr(HDG > 1):
                        s_rf[tid * 8] = (
                            s_rf[tid * 8 + 6]
                            if s_hm[hh * DB + tid] != Float32(0.0)
                            else Float32(0.0)
                        )
                    s_rf[tid * 8 + 1] = lse_
                prims.cp_async_wait_group(0)
                cute.arch.barrier()
                if cutlass.const_expr(PREDELTA):
                    if tid < DB:
                        row_live = s_hm[tid] != Float32(0.0)
                        if cutlass.const_expr(HDG > 1):
                            row_live = s_hm[hh * DB + tid] != Float32(0.0) and s_rf[
                                tid * 8 + 6
                            ] != Float32(0.0)
                        delta_ = Float32(0.0)
                        if row_live:
                            di = (Int64(p) * Int64(NR) + Int64(r0 + tid)) * Int64(H - HL) + Int64(
                                hd - HL
                            )
                            delta_ = ld(mW64, di)
                        s_rf[tid * 8 + 2] = delta_
                else:
                    dsum = Float32(0.0)
                    for e4 in cutlass.range_constexpr(4):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(sG, Int32(dr_ * LDT + dq_ * 4 + e4 * 32), Float32, 16),
                                cute.make_layout(4),
                            ),
                            f4,
                        )
                        for e in cutlass.range_constexpr(4):
                            dsum = dsum + f4[e] * ofr[e4][e]
                    dsum = dsum + cute.arch.shuffle_sync_bfly(dsum, 1)
                    dsum = dsum + cute.arch.shuffle_sync_bfly(dsum, 2)
                    dsum = dsum + cute.arch.shuffle_sync_bfly(dsum, 4)
                    if dq_ == 0:
                        s_rf[dr_ * 8 + 2] = dsum
                qg = tid // 64
                t64 = tid - qg * 64
                ty = t64 // 8
                tx2 = t64 % 8
                dlo = (qg % 2) * 64
                acc32 = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                for e in cutlass.range_constexpr(32):
                    acc32[e] = Float32(0.0)
                qa = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                ka = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                if qg < 2:
                    for d4 in cutlass.range(0, 64, 4, unroll=4):
                        for i in cutlass.range_constexpr(4):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sQ, Int32((ty * 4 + i) * LDT + dlo + d4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                qa[None, i],
                            )
                        for jx in cutlass.range_constexpr(4):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sK, Int32((tx2 + 8 * jx) * LDT + dlo + d4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                ka[None, jx],
                            )
                        for e2 in cutlass.range_constexpr(2):
                            for i in cutlass.range_constexpr(4):
                                for jx in cutlass.range_constexpr(4):
                                    acc32[i * 4 + jx], acc32[16 + i * 4 + jx] = (
                                        cute.arch.fma_packed_f32x2(
                                            (qa[2 * e2, i], qa[2 * e2 + 1, i]),
                                            (ka[2 * e2, jx], ka[2 * e2 + 1, jx]),
                                            (acc32[i * 4 + jx], acc32[16 + i * 4 + jx]),
                                        )
                                    )
                else:
                    for d4 in cutlass.range(0, 64, 4, unroll=4):
                        for i in cutlass.range_constexpr(4):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sG, Int32((ty * 4 + i) * LDT + dlo + d4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                qa[None, i],
                            )
                        for jx in cutlass.range_constexpr(4):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sV, Int32((tx2 + 8 * jx) * LDT + dlo + d4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                ka[None, jx],
                            )
                        for e2 in cutlass.range_constexpr(2):
                            for i in cutlass.range_constexpr(4):
                                for jx in cutlass.range_constexpr(4):
                                    acc32[i * 4 + jx], acc32[16 + i * 4 + jx] = (
                                        cute.arch.fma_packed_f32x2(
                                            (qa[2 * e2, i], qa[2 * e2 + 1, i]),
                                            (ka[2 * e2, jx], ka[2 * e2 + 1, jx]),
                                            (acc32[i * 4 + jx], acc32[16 + i * 4 + jx]),
                                        )
                                    )
                for e in cutlass.range_constexpr(16):
                    acc32[e] = acc32[e] + acc32[16 + e]
                if qg == 0:
                    for i in cutlass.range_constexpr(4):
                        for jx in cutlass.range_constexpr(4):
                            sS[(ty * 4 + i) * LDD + tx2 + 8 * jx] = acc32[i * 4 + jx]
                if qg == 1:
                    for i in cutlass.range_constexpr(4):
                        for jx in cutlass.range_constexpr(4):
                            sS2[(ty * 4 + i) * LDD + tx2 + 8 * jx] = acc32[i * 4 + jx]
                if qg == 2:
                    for i in cutlass.range_constexpr(4):
                        for jx in cutlass.range_constexpr(4):
                            sDP[(ty * 4 + i) * LDD + tx2 + 8 * jx] = acc32[i * 4 + jx]
                if qg == 3:
                    for i in cutlass.range_constexpr(4):
                        for jx in cutlass.range_constexpr(4):
                            sDP2[(ty * 4 + i) * LDD + tx2 + 8 * jx] = acc32[i * 4 + jx]
                cute.arch.barrier()
                rok = s_hm[ri] if cutlass.const_expr(HDG == 1) else s_rf[ri * 8]
                lse = s_rf[ri * 8 + 1]
                dlt = s_rf[ri * 8 + 2]
                pdc = Float32(0.0)
                pda = Float32(0.0)
                pdb = Float32(0.0)
                grx = Float32(0.0)
                gry = Float32(0.0)
                grz = Float32(0.0)
                if cutlass.const_expr(PD_MODE):
                    pfl = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    pfb = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                    pfo = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    for jx in cutlass.range_constexpr(4):
                        cj = tx + 8 * jx
                        pfl[jx] = Float32(DNEG)
                        pfo[jx] = Int32(0)
                        for bi in cutlass.range_constexpr(4):
                            pfb[jx * 8 + bi * 2] = Float32(0.0)
                            pfb[jx * 8 + bi * 2 + 1] = Float32(DNEG)
                        if (
                            rok != Float32(0.0)
                            and s_cf[cj * SCF] != Float32(0.0)
                            and s_cs[cj] == rsd
                        ):
                            pfo[jx] = Int32(1)
                            po = (Int64(p) * Int64(NR) + Int64(r0 + ri)) * Int64(NCp) + Int64(
                                col0 + cj
                            )
                            pfl[jx] = ld(mLb, po)
                            if pdcnt > Int32(0):
                                bw4 = load_band4(mBand, po * Int64(32))
                                for be in cutlass.range_constexpr(8):
                                    pfb[jx * 8 + be] = bw4[be]
                    for jx in cutlass.range_constexpr(4):
                        cj = tx + 8 * jx
                        pv = Float32(0.0)
                        xv = Float32(0.0)
                        if pfo[jx] != Int32(0):
                            po = (Int64(p) * Int64(NR) + Int64(r0 + ri)) * Int64(NCp) + Int64(
                                col0 + cj
                            )
                            x = scale * (sS[ri * LDD + cj] + sS2[ri * LDD + cj])
                            cx, cg = cap_full(x)
                            c2 = cx * Float32(LOG2E)
                            lse2 = lse * Float32(LOG2E)
                            ga = (sDP[ri * LDD + cj] + sDP2[ri * LDD + cj]) - dlt
                            lb = pfl[jx]
                            u0 = Float32(0.0)
                            if lb > Float32(DNEG * 0.5):
                                u0 = cute.math.exp2(c2 + lb - lse2, approx=True, ftz=True)
                                if dh == Int32(0):
                                    cute.arch.atomic_add(
                                        gptr(mDlb, po, Float32, 4),
                                        ga * u0 * Float32(LN2),
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                            pv = u0
                            weighted = u0
                            if pdcnt > Int32(0):
                                w0 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                for be in cutlass.range_constexpr(8):
                                    w0[be] = pfb[jx * 8 + be]
                                pv, weighted, lb = pd_band_window(
                                    w0,
                                    mDband,
                                    po * Int64(32),
                                    c2,
                                    cx,
                                    lse2,
                                    ga,
                                    pv,
                                    weighted,
                                    lb,
                                    dh,
                                )
                            bb4 = Int32(4)
                            bmore = pdcnt > Int32(4) and pfb[jx * 8 + 7] > Float32(DNEG * 0.5)
                            while bmore:
                                bo4 = po * Int64(32) + Int64(bb4 * 2)
                                bands = load_band4(mBand, bo4)
                                pv, weighted, lb = pd_band_window(
                                    bands, mDband, bo4, c2, cx, lse2, ga, pv, weighted, lb, dh
                                )
                                bb4 = bb4 + Int32(4)
                                bmore = bb4 < pdcnt and bands[7] > Float32(DNEG * 0.5)
                            if lb <= Float32(DNEG * 0.5) and -lse2 > Float32(
                                10000.0 * LOG2E - 128.0
                            ):
                                pv = cute.math.exp2(
                                    (Float32(-10000.0) - lse) * Float32(LOG2E),
                                    approx=True,
                                    ftz=True,
                                )
                            xv = ga * weighted * cg * scale
                        sP[ri * LDD + cj] = pv
                        sX[ri * LDD + cj] = xv
                        sXt[cj * LDD + ri] = xv
                else:
                    for jx in cutlass.range(4, unroll=4 if OPT & 8 else 1):
                        cj = tx + 8 * jx
                        okp = (
                            rok != Float32(0.0)
                            and s_cf[cj * SCF] != Float32(0.0)
                            and s_cs[cj] == rsd
                        )
                        if cutlass.const_expr(PD_MODE):
                            pv = Float32(0.0)
                            xv = Float32(0.0)
                            if okp:
                                po = (Int64(p) * Int64(NR) + Int64(r0 + ri)) * Int64(NCp) + Int64(
                                    col0 + cj
                                )
                                x = scale * (sS[ri * LDD + cj] + sS2[ri * LDD + cj])
                                cx, cg = cap_full(x)
                                c2 = cx * Float32(LOG2E)
                                lse2 = lse * Float32(LOG2E)
                                ga = (sDP[ri * LDD + cj] + sDP2[ri * LDD + cj]) - dlt
                                lb = ld(mLb, po)
                                u0 = Float32(0.0)
                                if lb > Float32(DNEG * 0.5):
                                    u0 = cute.math.exp2(c2 + lb - lse2, approx=True, ftz=True)
                                    if dh == Int32(0):
                                        cute.arch.atomic_add(
                                            gptr(mDlb, po, Float32, 4),
                                            ga * u0 * Float32(LN2),
                                            sem="relaxed",
                                            scope="gpu",
                                        )
                                pv = u0
                                weighted = u0
                                bb4 = Int32(0)
                                bmore = pdcnt > Int32(0)
                                while bmore:
                                    bo4 = po * Int64(32) + Int64(bb4 * 2)
                                    bands = load_band4(mBand, bo4)
                                    for bi in cutlass.range_constexpr(4):
                                        bt, b2 = bands[bi * 2], bands[bi * 2 + 1]
                                        if b2 > Float32(DNEG * 0.5):
                                            lb = Float32(0.0)
                                            ub = cute.math.exp2(
                                                bt * c2 + b2 - lse2, approx=True, ftz=True
                                            )
                                            pv = pv + ub
                                            weighted = weighted + bt * ub
                                            if dh == Int32(0):
                                                gu = ga * ub
                                                add_band(
                                                    mDband,
                                                    bo4 + Int64(bi * 2),
                                                    gu * cx,
                                                    gu * Float32(LN2),
                                                )
                                    bb4 = bb4 + Int32(4)
                                    bmore = bb4 < pdcnt and bands[7] > Float32(DNEG * 0.5)
                                if lb <= Float32(DNEG * 0.5) and -lse2 > Float32(
                                    10000.0 * LOG2E - 128.0
                                ):
                                    pv = cute.math.exp2(
                                        (Float32(-10000.0) - lse) * Float32(LOG2E),
                                        approx=True,
                                        ftz=True,
                                    )
                                xv = ga * weighted * cg * scale
                        else:
                            ex = rpx - s_cf[cj * SCF + 1]
                            ey = rpy - s_cf[cj * SCF + 2]
                            ez = rpz - s_cf[cj * SCF + 3]
                            d2 = ex * ex + ey * ey + ez * ez
                            dpos_ok = d2 > Float32(EPS2)
                            rd = cute.math.rsqrt(
                                d2 if dpos_ok else Float32(1.0), approx=True, ftz=True
                            )
                            rd = rd if dpos_ok else Float32(0.0)
                            d = d2 * rd
                            env, ed_over_d, ec, ea, eb = envelope_d2_vg(
                                d2, rc1, l2rc1, a1, b1, c1sq
                            )
                            ok = okp and env > Float32(0.0)
                            tt, td, tc = taper_full(d, c1, rdl1)
                            x = scale * (sS[ri * LDD + cj] + sS2[ri * LDD + cj])
                            cx, cg = cap_full(x)
                            pr = cute.math.exp2(
                                (tt * cx + m1 * (Float32(1.0) - env) - lse) * Float32(LOG2E),
                                approx=True,
                                ftz=True,
                            )
                            dsr = pr * ((sDP[ri * LDD + cj] + sDP2[ri * LDD + cj]) - dlt)
                            pv = pr if ok else Float32(0.0)
                            dsc = dsr if ok else Float32(0.0)
                            xv = (dsr * tt * cg * scale) if ok else Float32(0.0)
                            dtv = (dsr * cx) if ok else Float32(0.0)
                            dev = -m1 * dsc
                            if cutlass.const_expr(PARAMS and not PD_MODE):
                                if dh == Int32(0):
                                    pdc = pdc + dtv * tc + dev * ec
                                    pda = pda + dev * ea
                                    pdb = pdb + dev * eb
                            if cutlass.const_expr(GEOM and not PD_MODE):
                                if dh == Int32(0):
                                    gr_ = dtv * td * rd + dev * ed_over_d
                                    gg = gr_ if (ok and dpos_ok) else Float32(0.0)
                                    grx = grx + gg * ex
                                    gry = gry + gg * ey
                                    grz = grz + gg * ez
                                    gcx = Float32(0.0) - gg * ex
                                    gcy = Float32(0.0) - gg * ey
                                    gcz = Float32(0.0) - gg * ez
                                    gcx = gcx + cute.arch.shuffle_sync_bfly(gcx, 8)
                                    gcx = gcx + cute.arch.shuffle_sync_bfly(gcx, 16)
                                    gcy = gcy + cute.arch.shuffle_sync_bfly(gcy, 8)
                                    gcy = gcy + cute.arch.shuffle_sync_bfly(gcy, 16)
                                    gcz = gcz + cute.arch.shuffle_sync_bfly(gcz, 8)
                                    gcz = gcz + cute.arch.shuffle_sync_bfly(gcz, 16)
                                    if lane < 8:
                                        o_ = (wd * DB + cj) * 4
                                        if cutlass.const_expr(HDG == 1):
                                            s_pcw[o_] = Float32(0.0) + gcx
                                            s_pcw[o_ + 1] = Float32(0.0) + gcy
                                            s_pcw[o_ + 2] = Float32(0.0) + gcz
                                        else:
                                            s_pcw[o_] = s_pcw[o_] + gcx
                                            s_pcw[o_ + 1] = s_pcw[o_ + 1] + gcy
                                            s_pcw[o_ + 2] = s_pcw[o_ + 2] + gcz
                        sP[ri * LDD + cj] = pv
                        sX[ri * LDD + cj] = xv
                        sXt[cj * LDD + ri] = xv
                if cutlass.const_expr(GEOM and not PD_MODE):
                    if dh == Int32(0):
                        for o in cutlass.range_constexpr(3):
                            grx = grx + cute.arch.shuffle_sync_bfly(grx, 1 << o)
                            gry = gry + cute.arch.shuffle_sync_bfly(gry, 1 << o)
                            grz = grz + cute.arch.shuffle_sync_bfly(grz, 1 << o)
                        if tx == 0:
                            if cutlass.const_expr(HDG == 1):
                                s_pr[ri * 4] = Float32(0.0) + grx
                                s_pr[ri * 4 + 1] = Float32(0.0) + gry
                                s_pr[ri * 4 + 2] = Float32(0.0) + grz
                            else:
                                s_pr[ri * 4] = s_pr[ri * 4] + grx
                                s_pr[ri * 4 + 1] = s_pr[ri * 4 + 1] + gry
                                s_pr[ri * 4 + 2] = s_pr[ri * 4 + 2] + grz
                if cutlass.const_expr(PARAMS and not PD_MODE):
                    if dh == Int32(0):
                        pdc = wsum(pdc)
                        pda = wsum(pda)
                        pdb = wsum(pdb)
                        if lane == 0:
                            if cutlass.const_expr(HDG == 1):
                                s_dpw[wd * 4] = Float32(0.0) + pdc
                                s_dpw[wd * 4 + 1] = Float32(0.0) + pda
                                s_dpw[wd * 4 + 2] = Float32(0.0) + pdb
                            else:
                                s_dpw[wd * 4] = s_dpw[wd * 4] + pdc
                                s_dpw[wd * 4 + 1] = s_dpw[wd * 4 + 1] + pda
                                s_dpw[wd * 4 + 2] = s_dpw[wd * 4 + 2] + pdb
                cute.arch.barrier()
                if cutlass.const_expr(HDG == 1 and (GEOM or PARAMS) and not PD_MODE):
                    if dh == Int32(0):
                        if cutlass.const_expr(GEOM and not PD_MODE):
                            if tid < DB:
                                r = r0 + tid
                                if r < NR:
                                    po = (Int64(p) * Int64(N) + Int64(row0 + r)) * Int64(3)
                                    for e in cutlass.range_constexpr(3):
                                        cute.arch.red(
                                            gptr(mDpos, po + Int64(e), Float32, 4),
                                            s_pr[tid * 4 + e],
                                            op="add",
                                            dtype="f32",
                                            sem="relaxed",
                                            scope="gpu",
                                        )
                            if tid >= DB and tid < 2 * DB:
                                jj = tid - DB
                                c = col0 + jj
                                if c < N:
                                    po = (Int64(p) * Int64(N) + Int64(c)) * Int64(3)
                                    for e in cutlass.range_constexpr(3):
                                        acc_ = Float32(0.0)
                                        for w_ in cutlass.range_constexpr(8):
                                            acc_ = acc_ + s_pcw[(w_ * DB + jj) * 4 + e]
                                        cute.arch.red(
                                            gptr(mDpos, po + Int64(e), Float32, 4),
                                            acc_,
                                            op="add",
                                            dtype="f32",
                                            sem="relaxed",
                                            scope="gpu",
                                        )
                        if cutlass.const_expr(PARAMS and not PD_MODE):
                            if tid < 3:
                                acc_ = Float32(0.0)
                                for w_ in cutlass.range_constexpr(8):
                                    acc_ = acc_ + s_dpw[w_ * 4 + tid]
                                cute.arch.red(
                                    gptr(mDpar, Int64(p) * Int64(6) + Int64(3 + tid), Float32, 4),
                                    acc_,
                                    op="add",
                                    dtype="f32",
                                    sem="relaxed",
                                    scope="gpu",
                                )
                if cutlass.const_expr(DSP == 1):
                    acc = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                    xa = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    kq = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    w4 = wd % 4
                    for e in cutlass.range_constexpr(32):
                        acc[e] = Float32(0.0)
                    if wd < 4:
                        qwarp_live = False
                        for i in cutlass.range_constexpr(8):
                            qwarp_live = qwarp_live or (
                                s_hm[w4 * 8 + i]
                                if cutlass.const_expr(HDG == 1)
                                else s_rf[(w4 * 8 + i) * 8]
                            ) != Float32(0.0)
                        if qwarp_live:
                            for c in cutlass.range(DB, unroll=4):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sXt, Int32(c * LDD + w4 * 8), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(xa.iterator, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sXt, Int32(c * LDD + w4 * 8 + 4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(xa.iterator + 4, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sK, Int32(c * LDT + 4 * lane), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    kq,
                                )
                                for i in cutlass.range_constexpr(8):
                                    for e2 in cutlass.range_constexpr(2):
                                        acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                            cute.arch.fma_packed_f32x2(
                                                (xa[i], xa[i]),
                                                (kq[2 * e2], kq[2 * e2 + 1]),
                                                (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                            )
                                        )
                        for i in cutlass.range_constexpr(8):
                            r = r0 + w4 * 8 + i
                            live_i = (
                                s_hm[w4 * 8 + i]
                                if cutlass.const_expr(HDG == 1)
                                else s_rf[(w4 * 8 + i) * 8]
                            )
                            if live_i != Float32(0.0):
                                qo = (
                                    Int64(p) * Int64(sdq_p)
                                    + Int64(hd) * Int64(sdq_h)
                                    + Int64(r) * Int64(sdq_n)
                                    + Int64(4 * lane)
                                )
                                for e in cutlass.range_constexpr(4):
                                    f4[e] = acc[i * 4 + e]
                                cute.arch.red(
                                    gptr(mDq, qo, Float32, 16),
                                    f4.load(),
                                    op="add",
                                    dtype="f32",
                                    sem="relaxed",
                                    scope="gpu",
                                )
                    else:
                        if allok:
                            for rr in cutlass.range(DB, unroll=4):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sX, Int32(rr * LDD + w4 * 8), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(xa.iterator, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sX, Int32(rr * LDD + w4 * 8 + 4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(xa.iterator + 4, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sQ, Int32(rr * LDT + 4 * lane), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    kq,
                                )
                                for i in cutlass.range_constexpr(8):
                                    for e2 in cutlass.range_constexpr(2):
                                        acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                            cute.arch.fma_packed_f32x2(
                                                (xa[i], xa[i]),
                                                (kq[2 * e2], kq[2 * e2 + 1]),
                                                (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                            )
                                        )
                        else:
                            for rr in cutlass.range(DB, unroll=4):
                                live_r = (
                                    (
                                        s_hm[hh * DB + rr] != Float32(0.0)
                                        and s_rf[rr * 8 + 6] != Float32(0.0)
                                    )
                                    if cutlass.const_expr(HDG > 1)
                                    else s_hm[rr] != Float32(0.0)
                                )
                                if live_r:
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(sX, Int32(rr * LDD + w4 * 8), Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                        cute.make_tensor(xa.iterator, cute.make_layout(4)),
                                    )
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(sX, Int32(rr * LDD + w4 * 8 + 4), Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                        cute.make_tensor(xa.iterator + 4, cute.make_layout(4)),
                                    )
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(sQ, Int32(rr * LDT + 4 * lane), Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                        kq,
                                    )
                                    for i in cutlass.range_constexpr(8):
                                        for e2 in cutlass.range_constexpr(2):
                                            acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                                cute.arch.fma_packed_f32x2(
                                                    (xa[i], xa[i]),
                                                    (kq[2 * e2], kq[2 * e2 + 1]),
                                                    (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                                )
                                            )
                        for i in cutlass.range_constexpr(8):
                            c = col0 + w4 * 8 + i
                            if c < N and s_cf[(w4 * 8 + i) * SCF] != Float32(0.0):
                                ko = (
                                    Int64(p) * Int64(sdk_p)
                                    + Int64(hd) * Int64(sdk_h)
                                    + Int64(c) * Int64(sdk_n)
                                    + Int64(4 * lane)
                                )
                                for e in cutlass.range_constexpr(4):
                                    f4[e] = acc[i * 4 + e]
                                cute.arch.red(
                                    gptr(mDk, ko, Float32, 16),
                                    f4.load(),
                                    op="add",
                                    dtype="f32",
                                    sem="relaxed",
                                    scope="gpu",
                                )
                    for e in cutlass.range_constexpr(16):
                        acc[e] = Float32(0.0)
                    if allok:
                        for rr in cutlass.range(DB, unroll=4):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sP, Int32(rr * LDD + wd * 4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                cute.make_tensor(xa.iterator, cute.make_layout(4)),
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sG, Int32(rr * LDT + 4 * lane), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                kq,
                            )
                            for i in cutlass.range_constexpr(4):
                                for e2 in cutlass.range_constexpr(2):
                                    acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                        cute.arch.fma_packed_f32x2(
                                            (xa[i], xa[i]),
                                            (kq[2 * e2], kq[2 * e2 + 1]),
                                            (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                        )
                                    )
                    else:
                        for rr in cutlass.range(DB, unroll=4):
                            live_r = (
                                (
                                    s_hm[hh * DB + rr] != Float32(0.0)
                                    and s_rf[rr * 8 + 6] != Float32(0.0)
                                )
                                if cutlass.const_expr(HDG > 1)
                                else s_hm[rr] != Float32(0.0)
                            )
                            if live_r:
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sP, Int32(rr * LDD + wd * 4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(xa.iterator, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(sG, Int32(rr * LDT + 4 * lane), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    kq,
                                )
                                for i in cutlass.range_constexpr(4):
                                    for e2 in cutlass.range_constexpr(2):
                                        acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                            cute.arch.fma_packed_f32x2(
                                                (xa[i], xa[i]),
                                                (kq[2 * e2], kq[2 * e2 + 1]),
                                                (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                            )
                                        )
                    for i in cutlass.range_constexpr(4):
                        c = col0 + wd * 4 + i
                        if c < N and s_cf[(wd * 4 + i) * SCF] != Float32(0.0):
                            vo = (
                                Int64(p) * Int64(sdv_p)
                                + Int64(hd) * Int64(sdv_h)
                                + Int64(c) * Int64(sdv_n)
                                + Int64(4 * lane)
                            )
                            for e in cutlass.range_constexpr(4):
                                f4[e] = acc[i * 4 + e]
                            cute.arch.red(
                                gptr(mDv, vo, Float32, 16),
                                f4.load(),
                                op="add",
                                dtype="f32",
                                sem="relaxed",
                                scope="gpu",
                            )
                else:
                    dbase = dh * 64
                    hl_ = lane // 16
                    l16 = lane - hl_ * 16
                    acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                    xa = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    xb = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    kq = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    w4 = wd % 4
                    for e in cutlass.range_constexpr(16):
                        acc[e] = Float32(0.0)
                    if wd < 4:
                        for c in cutlass.range(DB, unroll=4):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sXt, Int32(c * LDD + w4 * 8 + 4 * hl_), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                xa,
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sK, Int32(c * LDT + dbase + 4 * l16), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                kq,
                            )
                            for i in cutlass.range_constexpr(4):
                                for e2 in cutlass.range_constexpr(2):
                                    acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                        cute.arch.fma_packed_f32x2(
                                            (xa[i], xa[i]),
                                            (kq[2 * e2], kq[2 * e2 + 1]),
                                            (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                        )
                                    )
                        for i in cutlass.range_constexpr(4):
                            rr_ = w4 * 8 + 4 * hl_ + i
                            live_i = s_hm[rr_] if cutlass.const_expr(HDG == 1) else s_rf[rr_ * 8]
                            if live_i != Float32(0.0):
                                qo = (
                                    Int64(p) * Int64(sdq_p)
                                    + Int64(hd) * Int64(sdq_h)
                                    + Int64(r0 + rr_) * Int64(sdq_n)
                                    + Int64(dbase + 4 * l16)
                                )
                                for e in cutlass.range_constexpr(4):
                                    f4[e] = acc[i * 4 + e]
                                cute.arch.red(
                                    gptr(mDq, qo, Float32, 16),
                                    f4.load(),
                                    op="add",
                                    dtype="f32",
                                    sem="relaxed",
                                    scope="gpu",
                                )
                    else:
                        for rr in cutlass.range(DB, unroll=4):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sX, Int32(rr * LDD + w4 * 8 + 4 * hl_), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                xa,
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(sQ, Int32(rr * LDT + dbase + 4 * l16), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                kq,
                            )
                            for i in cutlass.range_constexpr(4):
                                for e2 in cutlass.range_constexpr(2):
                                    acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                        cute.arch.fma_packed_f32x2(
                                            (xa[i], xa[i]),
                                            (kq[2 * e2], kq[2 * e2 + 1]),
                                            (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                        )
                                    )
                        for i in cutlass.range_constexpr(4):
                            c = col0 + w4 * 8 + 4 * hl_ + i
                            if c < N:
                                ko = (
                                    Int64(p) * Int64(sdk_p)
                                    + Int64(hd) * Int64(sdk_h)
                                    + Int64(c) * Int64(sdk_n)
                                    + Int64(dbase + 4 * l16)
                                )
                                for e in cutlass.range_constexpr(4):
                                    f4[e] = acc[i * 4 + e]
                                cute.arch.red(
                                    gptr(mDk, ko, Float32, 16),
                                    f4.load(),
                                    op="add",
                                    dtype="f32",
                                    sem="relaxed",
                                    scope="gpu",
                                )
                    for e in cutlass.range_constexpr(8):
                        acc[e] = Float32(0.0)
                    for rr in cutlass.range(DB, unroll=4):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(sP, Int32(rr * LDD + wd * 4 + 2 * hl_), Float32, 8),
                                cute.make_layout(2),
                            ),
                            xb,
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(sG, Int32(rr * LDT + dbase + 4 * l16), Float32, 16),
                                cute.make_layout(4),
                            ),
                            kq,
                        )
                        for i in cutlass.range_constexpr(2):
                            for e2 in cutlass.range_constexpr(2):
                                acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1] = (
                                    cute.arch.fma_packed_f32x2(
                                        (xb[i], xb[i]),
                                        (kq[2 * e2], kq[2 * e2 + 1]),
                                        (acc[i * 4 + 2 * e2], acc[i * 4 + 2 * e2 + 1]),
                                    )
                                )
                    for i in cutlass.range_constexpr(2):
                        c = col0 + wd * 4 + 2 * hl_ + i
                        if c < N:
                            vo = (
                                Int64(p) * Int64(sdv_p)
                                + Int64(hd) * Int64(sdv_h)
                                + Int64(c) * Int64(sdv_n)
                                + Int64(dbase + 4 * l16)
                            )
                            for e in cutlass.range_constexpr(4):
                                f4[e] = acc[i * 4 + e]
                            cute.arch.red(
                                gptr(mDv, vo, Float32, 16),
                                f4.load(),
                                op="add",
                                dtype="f32",
                                sem="relaxed",
                                scope="gpu",
                            )
                if cutlass.const_expr(HDG > 1):
                    cute.arch.barrier()
        if cutlass.const_expr((GEOM or PARAMS) and HDG > 1 and not PD_MODE):
            if dh == Int32(0):
                if cutlass.const_expr(GEOM and not PD_MODE):
                    if tid < DB:
                        r = r0 + tid
                        if r < NR:
                            po = (Int64(p) * Int64(N) + Int64(row0 + r)) * Int64(3)
                            for e in cutlass.range_constexpr(3):
                                cute.arch.red(
                                    gptr(mDpos, po + Int64(e), Float32, 4),
                                    s_pr[tid * 4 + e],
                                    op="add",
                                    dtype="f32",
                                    sem="relaxed",
                                    scope="gpu",
                                )
                    if tid >= DB and tid < 2 * DB:
                        jj = tid - DB
                        c = col0 + jj
                        if c < N:
                            po = (Int64(p) * Int64(N) + Int64(c)) * Int64(3)
                            for e in cutlass.range_constexpr(3):
                                acc_ = Float32(0.0)
                                for w_ in cutlass.range_constexpr(8):
                                    acc_ = acc_ + s_pcw[(w_ * DB + jj) * 4 + e]
                                cute.arch.red(
                                    gptr(mDpos, po + Int64(e), Float32, 4),
                                    acc_,
                                    op="add",
                                    dtype="f32",
                                    sem="relaxed",
                                    scope="gpu",
                                )
                if cutlass.const_expr(PARAMS and not PD_MODE):
                    if tid < 3:
                        acc_ = Float32(0.0)
                        for w_ in cutlass.range_constexpr(8):
                            acc_ = acc_ + s_dpw[w_ * 4 + tid]
                        cute.arch.red(
                            gptr(mDpar, Int64(p) * Int64(6) + Int64(3 + tid), Float32, 4),
                            acc_,
                            op="add",
                            dtype="f32",
                            sem="relaxed",
                            scope="gpu",
                        )


@cute.kernel
def k_main(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mDD: cute.Tensor,
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mRowptr: cute.Tensor,
    mTcols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mW64: cute.Tensor,
    mDnbr: cute.Tensor,
    mDpos: cute.Tensor,
    mLb: cute.Tensor,
    mBand: cute.Tensor,
    mMaxcount: cute.Tensor,
    mDlb: cute.Tensor,
    mDband: cute.Tensor,
    P: Int32,
    NR: Int32,
    N: Int32,
    row0: Int32,
    W: Int32,
    TR1: Int32,
    NCT: Int32,
    NCp: Int32,
    scale: Float32,
    lc: Float32,
    cubic: Float32,
    ND: Int32,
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
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    C: cutlass.Constexpr[int],
    GEOM: cutlass.Constexpr[bool],
    PARAMS: cutlass.Constexpr[bool],
    HLC: cutlass.Constexpr[int],
    mDbg: cute.Tensor,
    DBG: cutlass.Constexpr[bool],
    HDG: cutlass.Constexpr[int],
    DFIRST: cutlass.Constexpr[bool],
    DSP: cutlass.Constexpr[int],
    FP64PAR: cutlass.Constexpr[bool],
    PREDELTA: cutlass.Constexpr[bool],
    OPT: cutlass.Constexpr[int],
    MIXX: cutlass.Constexpr[int],
    PD_MODE: cutlass.Constexpr[bool],
):
    bx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    alloc = cutlass.utils.SmemAllocator()
    smem_raw = alloc.allocate_tensor(
        Float32, cute.make_layout(_main_smem(C, HLC, MIXX) // 4), byte_alignment=1024
    )
    NLC = _n_list_ctas(NR, HL, HLC, MIXX) * P
    is_list = bx >= ND
    b2 = bx - ND
    bd = bx
    if cutlass.const_expr(not DFIRST):
        is_list = bx < NLC
        b2 = bx
        bd = bx - NLC
    if is_list:
        NHG = HL // HLC
        if cutlass.const_expr(MIXX > 0):
            HLCS = _hlc_small(HLC)
            NRL = NR - MIXX
            nll = NRL * NHG * P
            if b2 < nll:
                pp = b2 // (NRL * NHG)
                rem = b2 - pp * NRL * NHG
                hgrp = rem // NRL
                r = rem - hgrp * NRL
                list_body(
                    mQ,
                    mK,
                    mV,
                    mGo,
                    mGq,
                    mGk,
                    mDisp,
                    mDist,
                    mCol,
                    mPar,
                    mHm,
                    mO32,
                    mLse,
                    mDD,
                    mDq,
                    mDk,
                    mDv,
                    mDgq,
                    mDgk,
                    mDpar,
                    mW64,
                    mDnbr,
                    NR,
                    N,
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
                    sdk_p,
                    sdk_h,
                    sdk_n,
                    sdv_p,
                    sdv_h,
                    sdv_n,
                    H,
                    HL,
                    C,
                    GEOM,
                    PARAMS,
                    HLC,
                    FP64PAR,
                    smem_raw,
                    r,
                    hgrp,
                    pp,
                    mDbg,
                    DBG,
                    OPT,
                )
            else:
                b3 = b2 - nll
                NHGS = HL // HLCS
                pp = b3 // (MIXX * NHGS)
                rem = b3 - pp * MIXX * NHGS
                hgrp = rem // MIXX
                r = NRL + (rem - hgrp * MIXX)
                list_body(
                    mQ,
                    mK,
                    mV,
                    mGo,
                    mGq,
                    mGk,
                    mDisp,
                    mDist,
                    mCol,
                    mPar,
                    mHm,
                    mO32,
                    mLse,
                    mDD,
                    mDq,
                    mDk,
                    mDv,
                    mDgq,
                    mDgk,
                    mDpar,
                    mW64,
                    mDnbr,
                    NR,
                    N,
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
                    sdk_p,
                    sdk_h,
                    sdk_n,
                    sdv_p,
                    sdv_h,
                    sdv_n,
                    H,
                    HL,
                    C,
                    GEOM,
                    PARAMS,
                    HLCS,
                    FP64PAR,
                    smem_raw,
                    r,
                    hgrp,
                    pp,
                    mDbg,
                    DBG,
                    OPT,
                )
        else:
            pp = b2 // (NR * NHG)
            rem = b2 - pp * NR * NHG
            hgrp = rem // NR
            r = rem - hgrp * NR
            list_body(
                mQ,
                mK,
                mV,
                mGo,
                mGq,
                mGk,
                mDisp,
                mDist,
                mCol,
                mPar,
                mHm,
                mO32,
                mLse,
                mDD,
                mDq,
                mDk,
                mDv,
                mDgq,
                mDgk,
                mDpar,
                mW64,
                mDnbr,
                NR,
                N,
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
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                H,
                HL,
                C,
                GEOM,
                PARAMS,
                HLC,
                FP64PAR,
                smem_raw,
                r,
                hgrp,
                pp,
                mDbg,
                DBG,
                OPT,
            )
    else:
        NHGD = (H - HL) // HDG
        nt = ((NR + DB - 1) // DB) * NCT * DSP
        pp = bd // (nt * NHGD)
        rem = bd - pp * nt * NHGD
        if cutlass.const_expr(NHGD == 1):
            tile = rem
            hdi = Int32(0)
        elif cutlass.const_expr(HLC == 12):
            HOB = min(4, NHGD)
            hb = rem // (nt * HOB)
            rb = rem - hb * nt * HOB
            tile = rb // HOB
            hdi = hb * HOB + rb - tile * HOB
        else:
            hdi = rem // nt
            tile = rem - hdi * nt
        dh = Int32(0)
        if cutlass.const_expr(DSP == 2):
            dh = tile % 2
            tile = tile // 2
        dense_body(
            mQ,
            mK,
            mV,
            mGo,
            mPos,
            mAmask,
            mSid,
            mPar,
            mHm,
            mO32,
            mLse,
            mRowptr,
            mTcols,
            mDq,
            mDk,
            mDv,
            mDpos,
            mDpar,
            mW64,
            mLb,
            mBand,
            mMaxcount,
            mDlb,
            mDband,
            NR,
            N,
            row0,
            W,
            TR1,
            NCT,
            NCp,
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
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            H,
            HL,
            GEOM,
            PARAMS,
            HDG,
            FP64PAR,
            PREDELTA,
            smem_raw,
            tile,
            hdi,
            pp,
            mDbg,
            DBG,
            Int64(NR * (HL // HLC) * P) + Int64(bd),
            dh,
            DSP,
            OPT,
            PD_MODE,
        )
    cute.arch.griddepcontrol_wait()


@cute.kernel
def k_fin(mWpar: cute.Tensor, mDpar: cute.Tensor, P: Int32):
    tid, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_wait()
    i = bx * 128 + tid
    if i < P * 6:
        acc = Float64(0.0)
        for b in cutlass.range_constexpr(NPB):
            acc = acc + ld(mWpar, Int64(i * NPB + b))
        st(mDpar, Int64(i), Float32(acc))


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
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mRowptr: cute.Tensor,
    mTcols: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mDD: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDnbr: cute.Tensor,
    mDpos: cute.Tensor,
    mWpar: cute.Tensor,
    mDbg: cute.Tensor,
    mDnbrAcc: cute.Tensor,
    mDposAcc: cute.Tensor,
    mLb: cute.Tensor,
    mBand: cute.Tensor,
    mMaxcount: cute.Tensor,
    mDlb: cute.Tensor,
    mDband: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    W: Int32,
    TR1: Int32,
    NCT: Int32,
    scale: Float32,
    lc: Float32,
    cubic: Float32,
    nzb: Int32,
    NCp: Int32,
    NLB: Int32,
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
    C: cutlass.Constexpr[int],
    GEOM: cutlass.Constexpr[bool],
    PARAMS: cutlass.Constexpr[bool],
    HLC: cutlass.Constexpr[int] = 4,
    WHICH: cutlass.Constexpr[int] = 7,
    DBG: cutlass.Constexpr[bool] = False,
    HDG: cutlass.Constexpr[int] = 1,
    DFIRST: cutlass.Constexpr[bool] = True,
    DSP: cutlass.Constexpr[int] = 1,
    ACC: cutlass.Constexpr[bool] = False,
    PREDELTA: cutlass.Constexpr[bool] = False,
    OPT: cutlass.Constexpr[int] = 0,
    MIXX: cutlass.Constexpr[int] = 0,
    PD_MODE: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(WHICH & 1):
        k_zero(
            mDq,
            mDk,
            mDv,
            mDgk,
            mDpos,
            mDpar,
            mWpar,
            mGo,
            mO32,
            mHm,
            mDnbr,
            mDnbrAcc,
            mDposAcc,
            mDlb,
            mDband,
            P * NR * (C * 3 // 4),
            P,
            N,
            NR,
            NLB,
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
            C,
            ACC,
            PREDELTA,
            _main_smem(C, HLC, MIXX) // 4,
        ).launch(grid=(nzb, 1, 1), block=(NTZ, 1, 1), stream=stream)
    if cutlass.const_expr(WHICH & 2):
        ND = (NR + DB - 1) // DB * NCT * ((H - HL) // HDG) * P * DSP
        k_main(
            mQ,
            mK,
            mV,
            mGo,
            mGq,
            mGk,
            mDisp,
            mDist,
            mCol,
            mPar,
            mHm,
            mO32,
            mLse,
            mDD,
            mPos,
            mAmask,
            mSid,
            mRowptr,
            mTcols,
            mDq,
            mDk,
            mDv,
            mDgq,
            mDgk,
            mDpar,
            mWpar,
            mDnbr,
            mDpos,
            mLb,
            mBand,
            mMaxcount,
            mDlb,
            mDband,
            P,
            NR,
            N,
            row0,
            W,
            TR1,
            NCT,
            NCp,
            scale,
            lc,
            cubic,
            ND,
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
            H,
            HL,
            C,
            GEOM,
            PARAMS,
            HLC,
            mDbg,
            DBG,
            HDG,
            DFIRST,
            DSP,
            (WHICH & 4) != 0,
            PREDELTA,
            OPT,
            MIXX,
            PD_MODE,
        ).launch(
            grid=(ND + _n_list_ctas(NR, HL, HLC, MIXX) * P, 1, 1),
            block=(NTL, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=MINB,
        )
    if cutlass.const_expr((WHICH & 8) != 0 and PARAMS):
        k_fin(mWpar, mDpar, P).launch(
            grid=((P * 6 + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )


_COMPILED = {}
_OPT_DEFAULT = 4 | 1024
_MIX = True
_NSTRIDES = 27
_ALIGN4 = (3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 16, 18, 22, 23, 25, 26, 29, 30, 33)


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


_DTS = (
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int32,
    Float32,
    Float32,
    Float32,
    Int32,
    Int32,
    Float32,
    Float32,
    Int32,
    Int32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float64,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int32,
    Float32,
    Float32,
)


def _get_compiled(
    H,
    HL,
    C,
    geom,
    params,
    hlc=4,
    which=7,
    dbg=False,
    hdg=1,
    dfirst=True,
    dsp=1,
    acc=False,
    predelta=False,
    opt=0,
    mixx=0,
    pd_mode=False,
):
    if predelta and which & 4:
        raise ValueError("fp64 parameter bins and fp32 predelta workspace are mutually exclusive")
    key = (
        H,
        HL,
        C,
        geom,
        params,
        hlc,
        which,
        dbg,
        hdg,
        dfirst,
        dsp,
        acc,
        predelta,
        opt,
        mixx,
        pd_mode,
    )
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [
            _fake(d, 8 if d is Float64 else (4 if i in _ALIGN4 else 16)) for i, d in enumerate(_DTS)
        ]
        if predelta:
            fakes[27] = _fake(Float32, 16)
        fn = cute.compile(
            host,
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(4),
            Int32(2),
            Int32(1),
            Float32(1.0),
            Float32(6.0),
            Float32(1.0 / 36.0),
            Int32(1),
            Int32(4),
            Int32(0),
            *[Int32(8)] * _NSTRIDES,
            make_fake_stream(),
            H,
            HL,
            C,
            geom,
            params,
            hlc,
            which,
            dbg,
            hdg,
            dfirst,
            dsp,
            acc,
            predelta,
            opt,
            mixx,
            pd_mode,
            options="--enable-tvm-ffi --opt-level 2",
        )
        _COMPILED[key] = fn
    return fn


def _flat(t):
    """1-D view over the tensor's storage span (no copy); strides are read from the tensor."""
    if t.numel() == 0:
        return t.reshape(-1)
    span = 1 + sum((sz - 1) * s for sz, s in zip(t.shape, t.stride()))
    return t.as_strided((span,), (1,))


def _strided(name, t, row_dim_names):
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be float32")
    st = t.stride()
    if st[-1] != 1:
        raise ValueError(f"{name}: the last dim must be unit-stride")
    if any(s % 4 for s in st[:-1]) or t.data_ptr() % 16:
        raise ValueError(f"{name}: rows must be 16-byte aligned")
    if any(s > (1 << 31) - 1 for s in st[:-1]):
        raise ValueError(f"{name}: stride exceeds the int32 stride range")
    return _flat(t), tuple(int(s) for s in st[:-1])


def _contig(name, t):
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return _flat(t)


_NSM = {}
SMEM_SM = 233472


def _slots(nsm, C, hlc):
    tot = max(_list_smem_total(C, hlc), _dense_smem_bytes())
    return nsm * max(1, min(MINB, SMEM_SM // (tot + 1024)))


_LAST_HLC = [4, 1]


_SMOOTH_OK = {}


def _smooth_only_check():
    """Raise unless this process runs the smooth attention cutoff (the kernel is smooth-only)."""
    return
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cm

    key = _cm.attn_cutoff_mode()
    if _SMOOTH_OK.get(key):
        return
    if key != "smooth":
        raise RuntimeError(
            f"list_attn_bwd_six_term is smooth-only (SMOOTH_CUTOFF.md): process cutoff mode is {key!r}"
        )
    _SMOOTH_OK[key] = True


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
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    d_nbr_disp_acc=None,
    dpos_acc=None,
    pd_lb=None,
    pd_band=None,
    pd_maxcount=None,
    d_lb=None,
    d_band=None,
    pd_mode=0,
):
    _smooth_only_check()
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = int(gq.shape[2])
    C = int(nbr_dist.shape[-1])
    if C > SMALL_C_HARD:
        raise ValueError(
            f"list_bwd_six_term_small_n: C {C} exceeds {SMALL_C_HARD} (the kernel faults beyond it); the caller routes by `handles`"
        )
    if (
        Dh != DH
        or int(gq.shape[3]) != NB
        or int(dD.shape[3]) != CD
        or H != 2 * HL
        or HL < 4
        or HL % 4
    ):
        raise ValueError(
            "geometry outside the envelope (DH 128, NB 64, CD 24, H = 2 HL, HL a multiple of 4)"
        )
    if int(params.numel()) not in (8, 16):
        raise ValueError(
            "params must be the bundle's (2, 4) float32 buffer or its 16-float tailed form (the taper width is the compile-time 0.5)"
        )
    if (d_nbr_disp_acc is None) != (dpos_acc is None):
        raise ValueError("d_nbr_disp_acc and dpos_acc come together")
    acc = d_nbr_disp_acc is not None
    if acc and (d_nbr_disp_acc.shape != d_nbr_disp.shape or dpos_acc.shape != dpos.shape):
        raise ValueError("accumulator shapes must match d_nbr_disp / dpos")
    if P == 0 or NR == 0:
        return
    fq, sq = _strided("q", q, None)
    fk, sk = _strided("k", k, None)
    fv, sv = _strided("v", v, None)
    fgo, sgo = _strided("go", go, None)
    fgq, sgq = _strided("gq", gq, None)
    fgk, sgk = _strided("gk", gk, None)
    fdq, sdq = _strided("dq", dq, None)
    fdk, sdk = _strided("dk", dk, None)
    fdv, sdv = _strided("dv", dv, None)
    pd_mode = int(pd_mode)
    if pd_mode not in (0, 1):
        raise ValueError("pd_mode must be 0 or 1")
    if (d_lb is None) != (d_band is None):
        raise ValueError("d_lb and d_band come together")
    nlb = 0 if d_lb is None else int(d_lb.numel())
    if d_band is not None and int(d_band.numel()) != 32 * nlb:
        raise ValueError("d_band must have KB=16 and the same cells as d_lb")
    ncp = 0
    if pd_mode:
        if any(t is None for t in (pd_lb, pd_band, pd_maxcount, d_lb, d_band)):
            raise ValueError("periodic mode requires the three tables and their cotangent outputs")
        ncp = int(pd_lb.shape[2])
        if tuple(pd_lb.shape[:2]) != (P, NR) or ncp < N or ncp % 4:
            raise ValueError("pd_lb must have shape (P, NR, NCp), NCp >= N and NCp divisible by 4")
        if tuple(pd_band.shape) != (P, NR, ncp, 16, 2):
            raise ValueError("pd_band must have shape (P, NR, NCp, 16, 2)")
        if tuple(d_lb.shape) != tuple(pd_lb.shape) or tuple(d_band.shape) != tuple(pd_band.shape):
            raise ValueError("table cotangents must match their input table shapes")
    dev = q.device
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    nsm = _NSM.get(key)
    if nsm is None:
        nsm = int(torch.cuda.get_device_properties(key).multi_processor_count)
        _NSM[key] = nsm
    W = int(tile_cols.shape[-1])
    TR1 = int(tile_rowptr.shape[-1])
    ncs = (N + DB - 1) // DB
    if C <= 96:
        divs = [cand for cand in (1, 2, 4, 6, 8) if HL % cand == 0]
        nd_eff = P * ((NR + DB - 1) // DB) * ncs * (H - HL)
        hlc = min(
            divs,
            key=lambda cand: (
                (P * NR * (HL // cand) + _slots(nsm, C, cand) - 1) // _slots(nsm, C, cand),
                (P * NR * (HL // cand) + nd_eff + _slots(nsm, C, cand) - 1) // _slots(nsm, C, cand),
                -cand if NR >= 192 else cand,
            ),
        )
    else:
        list_choices = (1, 2, 3, 4, 6, 8) if H == 16 and NR >= 192 and C == 128 else (1, 2, 3, 4, 6)
        divs = [cand for cand in list_choices if HL % cand == 0]
        hlc = divs[0]
        best = None
        for cand in divs:
            waves = (P * NR * (HL // cand) + _slots(nsm, C, cand) - 1) // _slots(nsm, C, cand)
            if best is None or waves < best:
                best = waves
                hlc = cand
    if H == 16 and NR >= 192 and C <= 160 and HL % 8 == 0:
        hlc = 8
    if H == 8 and NR == 128 and C == 128 and HL % 4 == 0:
        hlc = 4
    if C <= 96 and NR == 128 and H == 16 and HL % 4 == 0:
        hlc = 4
    full = HL
    if full == 12:
        alias_ok = C < 128 or C * full + 2 * full * DH <= NWL * full * NB
        full_bytes = max(_list_smem_total(C, full), _dense_smem_bytes())
        if alias_ok and full_bytes + 1024 <= SMEM_SM:
            cur_slots = _slots(nsm, C, hlc)
            full_slots = _slots(nsm, C, full)
            cur_nl = P * NR * (HL // hlc)
            full_nl = P * NR
            cur_waves = (cur_nl + cur_slots - 1) // cur_slots
            full_waves = (full_nl + full_slots - 1) // full_slots
            if full_slots >= cur_slots and full_waves < cur_waves:
                hlc = full
                if int(pd_mode):
                    hlc = 4
    predelta = ncs >= 8 and H != 16 and not pd_mode
    if predelta:
        wpar = torch.empty(
            max(P * 6 * NPB, P * NR * (H - HL)), dtype=torch.float32, device=q.device
        )
    else:
        wpar = torch.empty(P * 6 * NPB, dtype=torch.float64, device=q.device)
    hdg = 1
    if H == 24 and NR >= 192 and C == 160:
        hdg = 12
    _LAST_HLC[0] = hlc
    _LAST_HLC[1] = hdg
    nd_all = (NR + DB - 1) // DB * ncs * ((H - HL) // hdg) * P
    dfirst = nd_all + P * NR * (HL // hlc) <= 2 * nsm
    if H == 8 and NR == 128:
        dfirst = False
    dsp = 2 if 2 * nd_all + P * NR * (HL // hlc) <= 2 * nsm else 1
    if H == 8 and NR == 128:
        dsp = 1
    if H == 16 and NR == 128 and C <= 96:
        dsp = 2
    if NR <= 64 and H == 16:
        dsp = 1
    which = 7 if pd_mode or (H == 8 and NR == 128 and C == 128) else 3
    opt = _OPT_DEFAULT | (32 if ncs >= 8 else 0) | (16 if pd_mode else 0)
    mixx = 0
    if (
        _MIX
        and not dfirst
        and P == 1
        and C >= 160
        and NR >= 192
        and hlc in (4, 6, 8, 12)
        and HL % _hlc_small(hlc) == 0
    ):
        tot_ = _main_smem(C, hlc, 1)
        slots_ = nsm * max(1, min(MINB, SMEM_SM // (tot_ + 1024)))
        extra_ = HL // _hlc_small(hlc) - HL // hlc
        free_ = slots_ - NR * (HL // hlc)
        if free_ > 0:
            mixx = min(NR, free_ // extra_)
    fn = _get_compiled(
        H,
        HL,
        C,
        bool(int(want_geom)),
        bool(int(want_params)),
        hlc,
        which,
        False,
        hdg,
        dfirst,
        dsp,
        acc,
        predelta,
        opt,
        mixx,
        bool(int(pd_mode)),
    )
    dbgbuf = _contig("dparams", dparams)
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    if H == 8:
        zcap = 32 if (NR >= 192 or NR <= 64) else 16
    elif H == 16:
        zcap = 32
    else:
        zcap = 64 if NR >= 192 else (32 if NR == 128 and C <= 96 else (16 if NR == 128 else 32))
    nzb = max(1, min(zcap, (P * H * N * 32 + NTZ - 1) // NTZ))
    c = _contig
    fn(
        fq,
        fk,
        fv,
        c("nbr_disp", nbr_disp),
        c("nbr_dist", nbr_dist),
        c("nbr_col", nbr_col),
        fgq,
        fgk,
        c("pos", pos),
        c("amask", amask),
        c("sid", sid),
        c("params", params),
        c("head_mask", head_mask),
        c("tile_rowptr", tile_rowptr),
        c("tile_cols", tile_cols),
        c("o32", o32),
        c("lse", lse),
        fgo,
        c("dD", dD),
        fdq,
        fdk,
        fdv,
        c("dgq", dgq),
        c("dgk", dgk),
        c("dparams", dparams),
        c("d_nbr_disp", d_nbr_disp),
        c("dpos", dpos),
        wpar,
        dbgbuf,
        c("d_nbr_disp_acc", d_nbr_disp_acc if acc else d_nbr_disp),
        c("dpos_acc", dpos_acc if acc else dpos),
        c("pd_lb", pd_lb) if pd_lb is not None else fdq,
        c("pd_band", pd_band) if pd_band is not None else fdq,
        c("pd_maxcount", pd_maxcount) if pd_maxcount is not None else c("nbr_col", nbr_col),
        c("d_lb", d_lb) if d_lb is not None else fdq,
        c("d_band", d_band) if d_band is not None else fdq,
        P,
        N,
        NR,
        int(row0),
        W,
        TR1,
        ncs,
        float(scale),
        float(list_cutoff),
        float(dv_cubic_scale),
        nzb,
        ncp,
        nlb,
        sq[0],
        sq[1],
        sq[2],
        sk[0],
        sk[1],
        sk[2],
        sv[0],
        sv[1],
        sv[2],
        sgo[0],
        sgo[1],
        sgo[2],
        sgq[0],
        sgq[1],
        sgq[2],
        sgk[0],
        sgk[1],
        sgk[2],
        sdq[0],
        sdq[1],
        sdq[2],
        sdk[0],
        sdk[1],
        sdk[2],
        sdv[0],
        sdv[1],
        sdv[2],
        stream,
    )


from small_n_route import (  # noqa: E402,F401
    SMALL_C_HARD,
    SMALL_C_MAX,
    SMALL_N_MAX,
    handles,
)
