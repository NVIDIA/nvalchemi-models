# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Float64, Int32, Int64, const_expr
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims

KSC = math.sqrt(math.log2(math.e) / 2.0)
T8 = 8.0 * KSC
WINF = 8.01
INV_KSC2 = 1.0 / (KSC * KSC)
LN2 = math.log(2.0)
GTH = 2.0 ** (-(T8 * T8))
D2_TINY = 1e-30
BIG = 1.0e30
CULL_EPS = 2.0e-5

NO_PK = False
NO_PDL = False
NO_BULK = False


@cute.jit
def _gdc_wait():
    if const_expr(not NO_PDL):
        cute.arch.griddepcontrol_wait()


@cute.jit
def _gdc_launch():
    if const_expr(not NO_PDL):
        cute.arch.griddepcontrol_launch_dependents()


def _pk_fma(a, b, c):
    if const_expr(NO_PK):
        return (
            cute.math.fma(a[0], b[0], c[0], rounding=cute.math.RoundingMode.NEAREST_EVEN),
            cute.math.fma(a[1], b[1], c[1], rounding=cute.math.RoundingMode.NEAREST_EVEN),
        )
    return cute.arch.fma_packed_f32x2(a, b, c)


NW = 4
NT = NW * 32
TILE = 128
CH = 32
MC = 128
MP = MC + 8
NBK = 256
RING = 64
CAP = 256
NBIN = 8
BRING = 64
SPAN_BIN = 48

PMX = 0
SMN = PMX + MC
RED = SMN + MC
BT = RED + 64
LUT = BT + MP * 4
TAB = LUT + NBK
TABW = MP * 4
BINS = TAB + NW * TABW
BINW = NBIN * BRING // 2
MRING = BINS + NW * BINW
MRW = BRING // 2
WROW = MRING + NW * MRW
LISTB = WROW + NW * 32
LISTI = LISTB + CAP * 8
TAB2 = MRING
G0STG = TAB2 + NW * TABW
STGW = 260
ZBW = 1440
ZBW128 = 1344
ZBW64 = 1440
ZBUF = ((G0STG + NW * STGW + 31) // 32) * 32
SM_WORDS = max(LISTI + CAP, ZBUF + ZBW)
WBOX = RED
WCNT = RED + 32
UFL = RED + 52
UDK = RED + 53
UC0 = RED + 54
UW0 = RED + 55
UCL = RED + 56
UFW = RED + 57
UNI_TOL = 2.5e-7
if not (
    (TAB * 4) % 16 == 0
    and (TAB2 * 4) % 128 == 0
    and (G0STG * 4) % 16 == 0
    and (BINS * 4) % 16 == 0
    and (LISTB * 4) % 32 == 0
    and NW * 8 <= 32
):
    raise AssertionError(
        "assertion failed: (TAB * 4) % 16 == 0 and (TAB2 * 4) % 128 == 0 and (G0STG * 4) % 16 == 0 and (BINS * 4) % 16 == 0 and (LISTB * 4) % 32 == 0 and NW * 8 <= 32"
    )
if not (BINW >= RING * 4 and NBIN <= 32 and (NBIN & (NBIN - 1)) == 0):
    raise AssertionError(
        "assertion failed: BINW >= RING * 4 and NBIN <= 32 and (NBIN & (NBIN - 1)) == 0"
    )


def _lds4(addr):
    p = cute.make_ptr(Float32, addr, cute.AddressSpace.smem, assumed_align=16)
    v = cutlass.Vector(cute.arch.load(p, cutlass.Vector[Float32, 4].mlir_type))
    return v[0], v[1], v[2], v[3]


def _lds2(addr):
    p = cute.make_ptr(Float32, addr, cute.AddressSpace.smem, assumed_align=8)
    v = cutlass.Vector(cute.arch.load(p, cutlass.Vector[Float32, 2].mlir_type))
    return v[0], v[1]


def _sts4(addr, a, b, c, d):
    p = cute.make_ptr(Float32, addr, cute.AddressSpace.smem, assumed_align=16)
    cute.arch.store(p, cutlass.Vector.from_elements((a, b, c, d), dtype=Float32))


def _ldg4(gptr):
    p = cute.make_ptr(Float32, gptr.toint(), cute.AddressSpace.gmem, assumed_align=16)
    v = cutlass.Vector(cute.arch.load(p, cutlass.Vector[Float32, 4].mlir_type))
    return v[0], v[1], v[2], v[3]


def _stg4(gptr, a, b, c, d):
    p = cute.make_ptr(Float32, gptr.toint(), cute.AddressSpace.gmem, assumed_align=16)
    cute.arch.store(p, cutlass.Vector.from_elements((a, b, c, d), dtype=Float32))


def _stg4_zero(gptr):
    z = Float32(0.0)
    _stg4(gptr, z, z, z, z)


def _ldcol(colrec, idx):
    """Packed column record idx: (x, y, z, sid if live else -1)."""
    p = cute.make_ptr(
        Float32, (colrec.iterator + idx * 4).toint(), cute.AddressSpace.gmem, assumed_align=16
    )
    v = cutlass.Vector(cute.arch.load(p, cutlass.Vector[Float32, 4].mlir_type))
    w = v.bitcast(Int32)[3]
    return v[0], v[1], v[2], w


def _lds16(addr):
    return (
        cute.make_ptr(cutlass.Int16, addr, cute.AddressSpace.smem, assumed_align=2).load().to(Int32)
    )


def _sts16(addr, v):
    cute.make_ptr(cutlass.Int16, addr, cute.AddressSpace.smem, assumed_align=2).store(
        v.to(cutlass.Int16)
    )


def _sel(c, a, b):
    return Float32(cutlass.select_(c, a, b))


def _seli(c, a, b):
    return Int32(cutlass.select_(c, a, b))


def _acc_idx(q):
    """Element offset of column q's x in the blocked-planar fp64 accumulator: blocks of 32 columns, each x[32] | y[32] | z[32] (y / z at +32 / +64), so a warp's column atomics hit contiguous 256-byte runs per component."""
    return (q >> 5) * 96 + (q & 31)


def _dep_off(P, N):
    """Element offset of deparams (P, 2, 3) in the accumulator (after the 3 x ceil(P N / 32) x 32 dpos entries)."""
    return ((Int64(P) * Int64(N) + 31) >> 5) * 96


def _cpa4(saddr, gptr):
    """4-byte cp.async global -> shared (completion through the per-thread commit / wait groups)."""
    prims.cp_async_shared_global(
        cute.make_ptr(Float32, saddr, cute.AddressSpace.smem, assumed_align=4), gptr, 4, _LCM.CA
    )


def _cpa16(saddr, gptr):
    """16-byte cp.async global -> shared, L1 bypass (both addresses 16-byte aligned)."""
    prims.cp_async_shared_global(
        cute.make_ptr(Float32, saddr, cute.AddressSpace.smem, assumed_align=16),
        cute.make_ptr(Float32, gptr.toint(), cute.AddressSpace.gmem, assumed_align=16),
        16,
        _LCM.CG,
    )


@cute.jit
def warp_sum(v: Float32):
    for off in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, 16 >> off)
    return v


@cute.jit
def warp_min(v: Float32):
    for off in cutlass.range_constexpr(5):
        v = cute.arch.fmin(v, cute.arch.shuffle_sync_bfly(v, 16 >> off))
    return v


@cute.jit
def warp_max(v: Float32):
    for off in cutlass.range_constexpr(5):
        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 16 >> off))
    return v


@cute.jit
def gap2(
    lx: Float32,
    ly: Float32,
    lz: Float32,
    hx: Float32,
    hy: Float32,
    hz: Float32,
    ax: Float32,
    ay: Float32,
    az: Float32,
    bx: Float32,
    by: Float32,
    bz: Float32,
):
    """Squared gap between box [l, h] and box [a, b] (a point when a == b); empty boxes give inf."""
    gx = cute.arch.fmax(cute.arch.fmax(lx - bx, ax - hx), Float32(0.0))
    gy = cute.arch.fmax(cute.arch.fmax(ly - by, ay - hy), Float32(0.0))
    gz = cute.arch.fmax(cute.arch.fmax(lz - bz, az - hz), Float32(0.0))
    return gx * gx + gy * gy + gz * gz


@cute.jit
def window(sbase: cute.Pointer, d: Float32, dh: Float32):
    """[lo, hi): every centre whose 8-width support can meet [d, dh] (lo = #pmax <= d, hi = #smin < dh)."""
    lo = Int32(0)
    hi = Int32(0)
    for s in cutlass.range_constexpr(7):
        step = 64 >> s
        lo = _seli((sbase + (PMX + (step - 1) + lo)).load() <= d, lo + step, lo)
        hi = _seli((sbase + (SMN + (step - 1) + hi)).load() < dh, hi + step, hi)
    lo = _seli((sbase + (PMX + lo)).load() <= d, lo + 1, lo)
    hi = _seli((sbase + (SMN + hi)).load() < dh, hi + 1, hi)
    return lo, hi


@cute.jit
def build_tables(
    sbase: cute.Pointer, smaddr: Int32, c: Float32, w: Float32, tid: Int32, warp: Int32, lane: Int32
):
    """Per-centre constants (CTA-shared), the window bounds and the bucketed window LUT; c / w = this thread's centre (NT == MC)."""
    m = tid
    kk = Float32(KSC) / w
    ck = c * kk
    bb = smaddr + BT * 4
    _sts4(bb + m * 16, kk, ck, kk, ck)
    if tid < MP - MC:
        _sts4(bb + (MC + tid) * 16, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    (sbase + (PMX + m)).store(c + Float32(WINF) * w)
    (sbase + (SMN + m)).store(c - Float32(WINF) * w)
    sint = cute.recast_ptr(sbase, dtype=Int32)
    if tid == 0:
        (sbase + UC0).store(c)
        (sbase + UW0).store(w)
    if tid == MC - 1:
        (sbase + UCL).store(c)
    cute.arch.sync_threads()
    c0 = (sbase + UC0).load()
    w0 = (sbase + UW0).load()
    cl = (sbase + UCL).load()
    delta = (cl - c0) * Float32(1.0 / (MC - 1))
    dv = c - (c0 + Float32(m) * delta)
    dev = cute.arch.fmax(dv, -dv)
    tol = Float32(UNI_TOL) * cute.arch.fmax(
        cute.arch.fmax(cl, -cl), cute.arch.fmax(c0, -c0)
    ) + Float32(1e-12)
    okw = cute.arch.vote_all_sync((w == w0) & (dev <= tol) & (delta > Float32(0.0)))
    if lane == 0:
        (sint + (UFW + warp)).store(_seli(okw, Int32(1), Int32(0)))
    if tid == 0:
        (sbase + UDK).store(delta * kk)
    if warp == 0:
        pp = sbase + (PMX + 4 * lane)
        v0 = pp.load()
        v1 = (pp + 1).load()
        v2 = (pp + 2).load()
        v3 = (pp + 3).load()
        p1 = cute.arch.fmax(v0, v1)
        p2 = cute.arch.fmax(p1, v2)
        p3 = cute.arch.fmax(p2, v3)
        x = p3
        for off in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_up(x, 1 << off)
            x = _sel(lane >= (1 << off), cute.arch.fmax(x, y), x)
        ex = cute.arch.shuffle_sync_up(x, 1)
        ex = _sel(lane == 0, Float32(-3.0e38), ex)
        pp.store(cute.arch.fmax(ex, v0))
        (pp + 1).store(cute.arch.fmax(ex, p1))
        (pp + 2).store(cute.arch.fmax(ex, p2))
        (pp + 3).store(cute.arch.fmax(ex, p3))
    if warp == 1:
        ps = sbase + (SMN + 4 * lane)
        v0 = ps.load()
        v1 = (ps + 1).load()
        v2 = (ps + 2).load()
        v3 = (ps + 3).load()
        s2 = cute.arch.fmin(v2, v3)
        s1 = cute.arch.fmin(v1, s2)
        s0 = cute.arch.fmin(v0, s1)
        x = s0
        for off in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_down(x, 1 << off)
            x = _sel(lane + (1 << off) < 32, cute.arch.fmin(x, y), x)
        ex = cute.arch.shuffle_sync_down(x, 1)
        ex = _sel(lane == 31, Float32(3.0e38), ex)
        ps.store(cute.arch.fmin(ex, s0))
        (ps + 1).store(cute.arch.fmin(ex, s1))
        (ps + 2).store(cute.arch.fmin(ex, s2))
        (ps + 3).store(cute.arch.fmin(ex, v3))
    cute.arch.sync_threads()
    if tid == 0:
        uf = Int32(1)
        for w_ in cutlass.range_constexpr(NW):
            uf = uf & (sint + (UFW + w_)).load()
        (sint + UFL).store(uf)
    dmax = cute.arch.fmax((sbase + (PMX + MC - 1)).load(), Float32(1e-20))
    hb = dmax * Float32(1.0 / NBK)
    for rep in cutlass.range_constexpr(NBK // NT):
        bk = tid + rep * NT
        dl = Float32(bk) * hb
        dh = Float32(bk + 1) * hb
        lo, hi = window(sbase, dl, dh)
        (sint + (LUT + bk)).store(lo | (hi << 16))
    cute.arch.sync_threads()


TBW = LUT + NBK
TBV = TBW // 4
if not (TBW % 4 == 0):
    raise AssertionError("assertion failed: TBW % 4 == 0")


@cute.jit
def load_tables(sbase: cute.Pointer, gtab: cute.Tensor, g: Int32, tid: Int32):
    """Copy the main-kernel subset: wmax plus the per-centre constants and window LUT."""
    if tid == 0:
        (sbase + (PMX + MC - 1)).store((gtab.iterator + (g * TBW + PMX + MC - 1)).load())
    nvec = (TBW - BT) // 4
    for rep in cutlass.range_constexpr((nvec + NT - 1) // NT):
        v = tid + rep * NT
        if v < nvec:
            gp = cute.make_ptr(
                Float32,
                (gtab.iterator + (g * TBW + BT + v * 4)).toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            x = cutlass.Vector(cute.arch.load(gp, cutlass.Vector[Float32, 4].mlir_type))
            sp = cute.make_ptr(
                Float32, (sbase + BT + v * 4).toint(), cute.AddressSpace.smem, assumed_align=16
            )
            cute.arch.store(sp, x)
    cute.arch.sync_threads()


@cute.jit
def load_row_table(
    smaddr: Int32,
    tab_w: Int32,
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    cbase: Int64,
    lane: Int32,
    mhi: Int32,
):
    """Row cotangent table A[m] = (gocc, gmom_x, gmom_y, gmom_z) for the reachable centres m < mhi (no pair of the group has a window past mhi), zeros for the rest and the pad entries."""
    go = cute.make_tensor(gocc.iterator + cbase, cute.make_layout(MC))
    gm = cute.make_tensor(gmom.iterator + cbase * 3, cute.make_layout(MC * 3))
    t0 = Float32(0.0)
    x0 = Float32(0.0)
    y0 = Float32(0.0)
    z0 = Float32(0.0)
    t1 = Float32(0.0)
    x1 = Float32(0.0)
    y1 = Float32(0.0)
    z1 = Float32(0.0)
    t2 = Float32(0.0)
    x2 = Float32(0.0)
    y2 = Float32(0.0)
    z2 = Float32(0.0)
    t3 = Float32(0.0)
    x3 = Float32(0.0)
    y3 = Float32(0.0)
    z3 = Float32(0.0)
    if lane < mhi:
        t0 = go[lane]
        x0 = gm[3 * lane]
        y0 = gm[3 * lane + 1]
        z0 = gm[3 * lane + 2]
    if lane + 32 < mhi:
        t1 = go[lane + 32]
        x1 = gm[3 * lane + 96]
        y1 = gm[3 * lane + 97]
        z1 = gm[3 * lane + 98]
    if lane + 64 < mhi:
        t2 = go[lane + 64]
        x2 = gm[3 * lane + 192]
        y2 = gm[3 * lane + 193]
        z2 = gm[3 * lane + 194]
    if lane + 96 < mhi:
        t3 = go[lane + 96]
        x3 = gm[3 * lane + 288]
        y3 = gm[3 * lane + 289]
        z3 = gm[3 * lane + 290]
    tb = smaddr + tab_w * 4
    _sts4(tb + lane * 16, t0, x0, y0, z0)
    _sts4(tb + (lane + 32) * 16, t1, x1, y1, z1)
    _sts4(tb + (lane + 64) * 16, t2, x2, y2, z2)
    _sts4(tb + (lane + 96) * 16, t3, x3, y3, z3)
    if lane < MP - MC:
        z = Float32(0.0)
        _sts4(tb + (MC + lane) * 16, z, z, z, z)
    cute.arch.sync_warp()


@cute.jit
def zero_tail(out_row: cute.Pointer, f0: Int32, lane: Int32, C: cutlass.Constexpr):
    """Zero words [f0, 3C) of one d_nbr_disp row (f0 a multiple of 4 words) with 16-byte stores."""
    nv = (C * 3 - f0) // 4
    for v in cutlass.range(lane, nv, 32):
        _stg4_zero(out_row + (f0 + v * 4))


def _bulk128_ok(C):
    """The slot-128 bulk zero-fill covers words [384, 3C) in ZBW128-word copies."""
    return not NO_BULK and C > 128 and (3 * C - 384) % ZBW128 == 0


def _bulk64_ok(C):
    """The slot-64 bulk zero-fill covers words [192, 3C) in ZBW64-word copies."""
    return not NO_BULK and C > 64 and (3 * C - 192) % ZBW64 == 0


@cute.jit
def bulk_zero_tail128(out_row: cute.Pointer, smaddr: Int32, lane: Int32, C: cutlass.Constexpr):
    """Zero words [384, 3C) (slots >= 128) with asynchronous shared -> global bulk copies."""
    if lane == 0:
        zsrc = cute.make_tensor(
            cute.make_ptr(Float32, smaddr + ZBUF * 4, cute.AddressSpace.smem, assumed_align=128),
            cute.make_layout(ZBW128),
        )
        zatom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyBulkS2GOp(), Float32, num_bits_per_copy=ZBW128 * 32
        )
        for q in cutlass.range_constexpr((3 * C - 384) // ZBW128):
            zg = cute.make_ptr(
                Float32,
                (out_row + (384 + q * ZBW128)).toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            cute.copy(zatom, zsrc, cute.make_tensor(zg, cute.make_layout(ZBW128)))
        cute.arch.cp_async_bulk_commit_group()


@cute.jit
def bulk_zero_tail64(out_row: cute.Pointer, smaddr: Int32, lane: Int32, C: cutlass.Constexpr):
    """Zero words [192, 3C) (slots >= 64) with two asynchronous shared -> global bulk copies."""
    if lane == 0:
        zsrc = cute.make_tensor(
            cute.make_ptr(Float32, smaddr + ZBUF * 4, cute.AddressSpace.smem, assumed_align=128),
            cute.make_layout(ZBW64),
        )
        zatom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyBulkS2GOp(), Float32, num_bits_per_copy=ZBW64 * 32
        )
        for q in cutlass.range_constexpr((3 * C - 192) // ZBW64):
            zg = cute.make_ptr(
                Float32,
                (out_row + (192 + q * ZBW64)).toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            cute.copy(zatom, zsrc, cute.make_tensor(zg, cute.make_layout(ZBW64)))
        cute.arch.cp_async_bulk_commit_group()


@cute.jit
def zero_range(out_row: cute.Pointer, f0: Int32, f1: Int32, lane: Int32):
    """Zero words [f0, f1) of one d_nbr_disp row (both multiples of 4 words) with 16-byte stores."""
    nv = (f1 - f0) // 4
    for v in cutlass.range(lane, nv, 32):
        _stg4_zero(out_row + (f0 + v * 4))


@cute.jit
def g0_stage(
    nbr_dist: cute.Tensor,
    nbr_disp: cute.Tensor,
    group_mask: cute.Tensor,
    r64: Int64,
    stb: Int32,
    lane: Int32,
    C: cutlass.Constexpr,
):
    """cp.async row r64's slot prefix into the warp's staging buffer (byte address stb): dist[0, 64) at word 0, disp[0, 64) x 3 at word 64, the group-0 mask at word 256."""
    if lane < 16:
        _cpa16(stb + lane * 16, nbr_dist.iterator + (r64 * C + lane * 4))
        _cpa16(stb + 768 + lane * 16, nbr_disp.iterator + (r64 * (C * 3) + 128 + lane * 4))
    _cpa16(stb + 256 + lane * 16, nbr_disp.iterator + (r64 * (C * 3) + lane * 4))
    if lane == 0:
        _cpa4(stb + 1024, group_mask.iterator + r64 * 2)


@cute.jit
def g0_table_stage(
    gocc: cute.Tensor, gmom: cute.Tensor, r64: Int64, raw: Int32, lane: Int32, mhi: Int32
):
    """Coalesced cp.async staging for the reachable group-0 cotangents."""
    cb = r64 * (2 * MC)
    q = lane * 4
    if q < mhi:
        _cpa16(raw + q * 4, gocc.iterator + cb + q)
    nm = mhi * 3
    for s in cutlass.range_constexpr(3):
        v = q + s * MC
        if v < nm:
            _cpa16(raw + (MC + v) * 4, gmom.iterator + cb * 3 + v)


@cute.jit
def g0_table_unpack(raw: Int32, tb: Int32, lane: Int32, mhi: Int32):
    """In-place warp transpose of raw gocc|gmom into A[m] records."""
    rp = cute.make_ptr(Float32, raw, cute.AddressSpace.smem, assumed_align=16)
    vals = []
    for q in cutlass.range_constexpr(MC // 32):
        m = lane + 32 * q
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        a2 = Float32(0.0)
        a3 = Float32(0.0)
        if m < mhi:
            gp = rp + MC + 3 * m
            a0 = (rp + m).load()
            a1 = gp.load()
            a2 = (gp + 1).load()
            a3 = (gp + 2).load()
        vals.append((a0, a1, a2, a3))
    cute.arch.sync_warp()
    for q in cutlass.range_constexpr(MC // 32):
        m = lane + 32 * q
        if m < mhi:
            a0, a1, a2, a3 = vals[q]
            _sts4(tb + m * 16, a0, a1, a2, a3)
    if lane < 4:
        z = Float32(0.0)
        _sts4(tb + (mhi + lane) * 16, z, z, z, z)


@cute.jit
def pair_grad(
    sbase: cute.Pointer,
    smaddr: Int32,
    tab_w: Int32,
    lane: Int32,
    act: Boolean,
    d: Float32,
    inv_d: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    inv_c: Float32,
    alpha: Float32,
    beta: Float32,
    lut_s: Float32,
    GEOM: cutlass.Constexpr,
    PARAMS: cutlass.Constexpr,
    UNI: cutlass.Constexpr,
):
    """Gradient of the pair's cotangent contraction: F = d/dr (3), and d/d(c, alpha, beta) (3)."""
    x = d * inv_c
    lx = cute.math.log2(x, fastmath=True)
    xa = cute.math.exp2(alpha * lx, fastmath=True)
    om = cute.arch.fmax(Float32(1.0) - xa, Float32(1e-30))
    lom = cute.math.log2(om, fastmath=True)
    omb1 = cute.math.exp2((beta - Float32(1.0)) * lom, fastmath=True)
    env = omb1 * om
    bk = cute.arch.fmin(d * lut_s, Float32(NBK - 1)).to(Int32)
    lh = (cute.recast_ptr(sbase, dtype=Int32) + (LUT + bk)).load()
    lo = lh & 0xFFFF
    hi = lh >> 16
    n = _seli(act, hi - lo, Int32(0))
    nfull = (n + 4) >> 3
    nrem = _seli(n > nfull * 8, n - nfull * 8, Int32(0))
    rot = (lane - lo) & 7
    abase = smaddr + (tab_w + lo * 4) * 4
    rbase = abase + nfull * 128
    so = Float32(0.0)
    sx = Float32(0.0)
    sy = Float32(0.0)
    sz = Float32(0.0)
    uo = Float32(0.0)
    ux = Float32(0.0)
    uy = Float32(0.0)
    uz = Float32(0.0)
    if const_expr(GEOM):
        z2 = (Float32(0.0), Float32(0.0))
        sox = z2
        syz = z2
        uox = z2
        uyz = z2
        ufl = Int32(0)
        if const_expr(UNI):
            ufl = (cute.recast_ptr(sbase, dtype=Int32) + UFL).load()
        if ufl != 0:
            dk = (sbase + UDK).load()
            kk0, ck0 = _lds2(smaddr + (BT + lo * 4) * 4)
            t0 = d * kk0 - ck0
            dk8 = dk * Float32(8.0)
            tbA = t0 - Float32(rot) * dk
            tbB = tbA + dk8
            abA = abase + (rot << 4)
            abB = abA - 128
            for blk in cutlass.range(nfull):
                for j in cutlass.range_constexpr(8):
                    wrap = rot >= Int32(8 - j)
                    a0, a1, a2, a3 = _lds4(_seli(wrap, abB, abA) + j * 16)
                    t = _sel(wrap, tbB, tbA) - Float32(float(j)) * dk
                    g = cute.math.exp2(t * (-t), fastmath=True)
                    g = cute.arch.fmax(g - Float32(GTH), Float32(0.0))
                    gg = (g, g)
                    sox = _pk_fma((a0, a1), gg, sox)
                    syz = _pk_fma((a2, a3), gg, syz)
                    u = g * t
                    uu = (u, u)
                    uox = _pk_fma((a0, a1), uu, uox)
                    uyz = _pk_fma((a2, a3), uu, uyz)
                tbA = tbA - dk8
                tbB = tbB - dk8
                abA = abA + 128
                abB = abB + 128
            ts = tbA + Float32(rot) * dk
            for q in cutlass.range(nrem):
                a0, a1, a2, a3 = _lds4(rbase + q * 16)
                t = ts
                ts = ts - dk
                g = cute.math.exp2(t * (-t), fastmath=True)
                g = cute.arch.fmax(g - Float32(GTH), Float32(0.0))
                gg = (g, g)
                sox = _pk_fma((a0, a1), gg, sox)
                syz = _pk_fma((a2, a3), gg, syz)
                u = g * t
                uu = (u, u)
                uox = _pk_fma((a0, a1), uu, uox)
                uyz = _pk_fma((a2, a3), uu, uyz)
            uox = (uox[0] * kk0, uox[1] * kk0)
            uyz = (uyz[0] * kk0, uyz[1] * kk0)
        else:
            bd0 = (BT - tab_w) * 4
            bdelta = bd0 + ((lane >> 3) & 1) * 8
            aad = [abase + (((rot + j) & 7) << 4) for j in range(8)]
            for blk in cutlass.range(nfull):
                for j in cutlass.range_constexpr(8):
                    addr = aad[j] + blk * 128
                    a0, a1, a2, a3 = _lds4(addr)
                    kk, ck = _lds2(addr + bdelta)
                    t = d * kk - ck
                    g = cute.math.exp2(t * (-t), fastmath=True)
                    g = cute.arch.fmax(g - Float32(GTH), Float32(0.0))
                    gg = (g, g)
                    sox = _pk_fma((a0, a1), gg, sox)
                    syz = _pk_fma((a2, a3), gg, syz)
                    u = g * (t * kk)
                    uu = (u, u)
                    uox = _pk_fma((a0, a1), uu, uox)
                    uyz = _pk_fma((a2, a3), uu, uyz)
            for q in cutlass.range(nrem):
                addr = rbase + q * 16
                a0, a1, a2, a3 = _lds4(addr)
                kk, ck = _lds2(addr + bd0)
                t = d * kk - ck
                g = cute.math.exp2(t * (-t), fastmath=True)
                g = cute.arch.fmax(g - Float32(GTH), Float32(0.0))
                gg = (g, g)
                sox = _pk_fma((a0, a1), gg, sox)
                syz = _pk_fma((a2, a3), gg, syz)
                u = g * (t * kk)
                uu = (u, u)
                uox = _pk_fma((a0, a1), uu, uox)
                uyz = _pk_fma((a2, a3), uu, uyz)
        so = sox[0]
        sx = sox[1]
        sy = syz[0]
        sz = syz[1]
        uo = uox[0]
        ux = uox[1]
        uy = uyz[0]
        uz = uyz[1]
    else:
        bd0 = (BT - tab_w) * 4
        bdelta = bd0 + ((lane >> 3) & 1) * 8
        for blk in cutlass.range(nfull):
            for j in cutlass.range_constexpr(8):
                e = (rot + j) & 7
                addr = abase + blk * 128 + (e << 4)
                a0, a1, a2, a3 = _lds4(addr)
                kk, ck = _lds2(addr + bdelta)
                t = d * kk - ck
                g = cute.math.exp2(t * (-t), fastmath=True)
                g = cute.arch.fmax(g - Float32(GTH), Float32(0.0))
                so = so + a0 * g
                sx = sx + a1 * g
                sy = sy + a2 * g
                sz = sz + a3 * g
        for q in cutlass.range(nrem):
            addr = rbase + q * 16
            a0, a1, a2, a3 = _lds4(addr)
            kk, ck = _lds2(addr + bd0)
            t = d * kk - ck
            g = cute.math.exp2(t * (-t), fastmath=True)
            g = cute.arch.fmax(g - Float32(GTH), Float32(0.0))
            so = so + a0 * g
            sx = sx + a1 * g
            sy = sy + a2 * g
            sz = sz + a3 * g
    s0 = so + rx * sx + ry * sy + rz * sz
    fx = Float32(0.0)
    fy = Float32(0.0)
    fz = Float32(0.0)
    if const_expr(GEOM):
        s1 = (uo + rx * ux + ry * uy + rz * uz) * Float32(INV_KSC2)
        denv = -(alpha * beta) * xa * omb1 * inv_d
        fac = (denv * s0 - env * s1) * inv_d
        fx = _sel(act, fac * rx + env * sx, Float32(0.0))
        fy = _sel(act, fac * ry + env * sy, Float32(0.0))
        fz = _sel(act, fac * rz + env * sz, Float32(0.0))
    pc = Float32(0.0)
    pa = Float32(0.0)
    pb = Float32(0.0)
    if const_expr(PARAMS):
        q = s0 * xa * omb1
        pc = _sel(act, (alpha * beta) * q * inv_c, Float32(0.0))
        pa = _sel(act, -beta * q * lx * Float32(LN2), Float32(0.0))
        pb = _sel(act, s0 * env * lom * Float32(LN2), Float32(0.0))
    return fx, fy, fz, pc, pa, pb


@cute.jit
def g1_gather(
    sbase: cute.Pointer,
    rb: Int32,
    h: Int32,
    n: Int32,
    lane: Int32,
    colrec: cute.Tensor,
    pbase: Int64,
):
    """Column side of one batch of up to 32 pairs of a row (16-bit handles [h, h + n) of the ring at rb): this lane's column index and record (issued early so that its latency overlaps the row table's)."""
    sint = cute.recast_ptr(sbase, dtype=Int32)
    ar = lane < n
    sl = _seli(ar, lane, Int32(0))
    e = _lds16(rb + ((h + sl) & (BRING - 1)) * 2)
    chk = (sint + (LISTI + (e >> 5))).load() >> 8
    j = chk * CH + (e & 31)
    xj, yj, zj, _w = _ldcol(colrec, pbase + Int64(j))
    return ar, j, xj, yj, zj


@cute.jit
def g1_pairs(
    sbase: cute.Pointer,
    smaddr: Int32,
    tab_w: Int32,
    lane: Int32,
    ar: Boolean,
    j: Int32,
    xj: Float32,
    yj: Float32,
    zj: Float32,
    acc: cute.Tensor,
    pbase: Int64,
    px: Float32,
    py: Float32,
    pz: Float32,
    inv_c: Float32,
    alpha: Float32,
    beta: Float32,
    lut_s: Float32,
    GEOM: cutlass.Constexpr,
    PARAMS: cutlass.Constexpr,
):
    """Each lane walks its own centre window for its gathered pair (pair_grad); returns this lane's row-term and parameter contributions; deposits the column term (one fp64 atomic per component)."""
    ex = px - xj
    ey = py - yj
    ez = pz - zj
    raw = ex * ex + ey * ey + ez * ez
    ed2 = cute.arch.fmax(raw, Float32(D2_TINY))
    einv = cute.math.rsqrt(ed2, fastmath=True)
    d = ed2 * einv
    inv_d = _sel(raw >= Float32(D2_TINY), einv, Float32(0.0))
    fx, fy, fz, pc, pa, pb = pair_grad(
        sbase,
        smaddr,
        tab_w,
        lane,
        ar,
        d,
        inv_d,
        ex,
        ey,
        ez,
        inv_c,
        alpha,
        beta,
        lut_s,
        GEOM,
        PARAMS,
        False,
    )
    if const_expr(GEOM):
        if ar:
            cp = acc.iterator + _acc_idx(pbase + Int64(j))
            cute.arch.atomic_add(cp, (-fx).to(Float64))
            cute.arch.atomic_add(cp + 32, (-fy).to(Float64))
            cute.arch.atomic_add(cp + 64, (-fz).to(Float64))
    return fx, fy, fz, pc, pa, pb


@cute.jit
def g1_ring_batch(
    sbase: cute.Pointer,
    smaddr: Int32,
    tab_w: Int32,
    ring: Int32,
    rd: Int32,
    nrem: Int32,
    lane: Int32,
    acc: cute.Tensor,
    pbase: Int64,
    inv_c: Float32,
    alpha: Float32,
    beta: Float32,
    lut_s: Float32,
    GEOM: cutlass.Constexpr,
    PARAMS: cutlass.Constexpr,
):
    """One batch of up to 32 compacted pairs of the warp's current row (ring entries [rd, rd + nrem)): returns the row-term and parameter contributions of this lane's pair; deposits the column term (one atomic per component)."""
    ar = lane < nrem
    sl = _seli(ar, lane, Int32(0))
    ent = ring + ((rd + sl) & (RING - 1)) * 16
    ex, ey, ez, _w = _lds4(ent)
    ej = cute.make_ptr(Int32, ent + 12, cute.AddressSpace.smem, assumed_align=4).load()
    raw = ex * ex + ey * ey + ez * ez
    ed2 = cute.arch.fmax(raw, Float32(D2_TINY))
    einv = cute.math.rsqrt(ed2, fastmath=True)
    ed = ed2 * einv
    einv = _sel(raw >= Float32(D2_TINY), einv, Float32(0.0))
    fx, fy, fz, pc, pa, pb = pair_grad(
        sbase,
        smaddr,
        tab_w,
        lane,
        ar,
        ed,
        einv,
        ex,
        ey,
        ez,
        inv_c,
        alpha,
        beta,
        lut_s,
        GEOM,
        PARAMS,
        False,
    )
    if const_expr(GEOM):
        if ar:
            cp = acc.iterator + _acc_idx(pbase + Int64(ej))
            cute.arch.atomic_add(cp, (-fx).to(Float64))
            cute.arch.atomic_add(cp + 32, (-fy).to(Float64))
            cute.arch.atomic_add(cp + 64, (-fz).to(Float64))
    return fx, fy, fz, pc, pa, pb


@cute.jit
def _ldg4_if(colrec: cute.Tensor, pbase: Int64, j: Int32, v: Boolean):
    """Column record j of the pack (zeros when not v; the test masks it by v)."""
    cx = Float32(0.0)
    cy = Float32(0.0)
    cz = Float32(0.0)
    cw = Float32(0.0)
    if v:
        cx, cy, cz, cw = _ldg4(colrec.iterator + (pbase + Int64(j)) * 4)
    return cx, cy, cz, cw


@cute.jit
def push_chunk(
    ring: Int32,
    rc: Int32,
    lmask: Int32,
    px: Float32,
    py: Float32,
    pz: Float32,
    si: Int32,
    icol: Int32,
    dcut2: Float32,
    v: Boolean,
    j: Int32,
    rec,
):
    """Test one candidate column per lane against the row (same sample, not the row's own column, d < dcut) and ballot-compact the hits into the warp ring; returns the new ring tail."""
    rx = px - rec[0]
    ry = py - rec[1]
    rz = pz - rec[2]
    d2 = rx * rx + ry * ry + rz * rz
    act = v & (rec[3].bitcast(Int32) == si) & (j != icol) & (d2 < dcut2)
    bal = cute.arch.vote_ballot_sync(act)
    posn = Int32(cute.arch.popc(bal & lmask))
    if act:
        ent = ring + ((rc + posn) & (RING - 1)) * 16
        _sts4(ent, rx, ry, rz, Float32(0.0))
        cute.make_ptr(Int32, ent + 12, cute.AddressSpace.smem, assumed_align=4).store(j)
    return rc + Int32(cute.arch.popc(bal))


@cute.kernel
def main_kernel(
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    eparams: cute.Tensor,
    group_mask: cute.Tensor,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    d_nbr_disp: cute.Tensor,
    acc: cute.Tensor,
    boxes: cute.Tensor,
    colrec: cute.Tensor,
    gtab: cute.Tensor,
    P: Int32,
    NR: Int32,
    N: Int32,
    row0: Int32,
    list_cutoff: Float32,
    ne: Int32,
    n1: Int32,
    lq: Int32,
    k0: Int32,
    GEOM: cutlass.Constexpr,
    PARAMS: cutlass.Constexpr,
    C: cutlass.Constexpr,
    NSPLIT: cutlass.Constexpr,
):
    TR = tile_rowptr.shape[1] - 1
    W = tile_cols.shape[1]
    NCH = (N + CH - 1) // CH
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = cute.arch.warp_idx()
    lane = cute.arch.lane_idx()
    sbase = cute.arch.alloc_smem(Float32, SM_WORDS, alignment=128)
    smaddr = Int32(sbase.toint())
    sint = cute.recast_ptr(sbase, dtype=Int32)
    tab_w = TAB + warp * TABW
    ring = smaddr + (BINS + warp * BINW) * 4
    lmask = (Int32(1) << lane) - 1
    qm1 = (Int32(1) << lq) - 1
    g1_idx = bid >> lq
    is_g1 = ((bid & qm1) == 0) & (g1_idx < n1)
    ng1 = (bid + qm1) >> lq
    g0_idx = bid - _seli(ng1 < n1, ng1, n1)

    if is_g1:
        nitq = P * TR * NSPLIT * ne
        rpsq = TILE // NSPLIT
        hitq = Int32(0)
        itq = g1_idx
        while itq < nitq:
            sq = (itq // ne) % NSPLIT
            t2q = (itq // ne) // NSPLIT
            aq = t2q % TR
            bq = t2q // TR
            itq = itq + n1
            if tid < rpsq:
                iq = aq * TILE + sq * rpsq + tid
                if iq < NR:
                    rpq = tile_rowptr.iterator + Int64(bq) * (TR + 1)
                    gq = (
                        group_mask.iterator + ((Int64(bq) * Int64(NR) + Int64(iq)) * 2 + 1)
                    ).load()
                    if ((rpq + aq + 1).load() > (rpq + aq).load()) & (gq != Float32(0.0)):
                        hitq = Int32(1)
        wq = cute.arch.vote_ballot_sync(hitq != 0)
        if lane == 0:
            (sint + (TAB + warp)).store(_seli(wq != 0, Int32(1), Int32(0)))
        cute.arch.sync_threads()
        g1_work = Int32(0)
        for w in cutlass.range_constexpr(NW):
            g1_work = g1_work | (sint + (TAB + w)).load()
        if g1_work != 0:
            _gdc_wait()
            load_tables(sbase, gtab, Int32(1), tid)
            cut = (eparams.iterator + 3).load()
            alpha = (eparams.iterator + 4).load()
            beta = (eparams.iterator + 5).load()
            inv_c = Float32(1.0) / cut
            wmax = (sbase + (PMX + MC - 1)).load()
            dcut = cute.arch.fmin(cut, wmax)
            dcut2 = dcut * dcut
            cull2 = dcut2 * Float32(1.0 + CULL_EPS) + Float32(1e-30)
            lut_s = Float32(NBK) / cute.arch.fmax(wmax, Float32(1e-20))
            mhi = (
                sint
                + (
                    LUT
                    + cute.arch.fmin(
                        cute.arch.fmax(dcut * lut_s, Float32(0.0)), Float32(NBK - 1)
                    ).to(Int32)
                )
            ).load() >> 16
            bk_cut = cute.arch.fmin(
                cute.arch.fmax(dcut * lut_s, Float32(0.0)), Float32(NBK - 1)
            ).to(Int32)
            span = ((sint + (LUT + bk_cut)).load() >> 16) - ((sint + LUT).load() & 0xFFFF)
            nb = _seli(span > SPAN_BIN, Int32(NBIN), Int32(1))
            _s2 = _sel(
                span > SPAN_BIN, Float32(NBIN) / cute.arch.fmax(dcut2, Float32(1e-30)), Float32(0.0)
            )
            binb = smaddr + (BINS + warp * BINW) * 4
            _mrb = smaddr + (MRING + warp * MRW) * 4
            rps = TILE // NSPLIT
            rpw = rps // NW
            nitems = P * TR * NSPLIT * ne
            item = g1_idx
            while item < nitems:
                ec = item % ne
                it2 = item // ne
                s = it2 % NSPLIT
                t2 = it2 // NSPLIT
                a = t2 % TR
                b = t2 // TR
                item = item + n1
                rp = tile_rowptr.iterator + Int64(b) * (TR + 1)
                e0f = (rp + a).load()
                e1f = (rp + a + 1).load()
                ecnt = e1f - e0f
                e0 = e0f + (ecnt * ec) // ne
                e1 = e0f + (ecnt * (ec + 1)) // ne
                pbase = Int64(b) * Int64(N)
                rbase = Int64(b) * Int64(NR)
                ibase = a * TILE + s * rps + warp * rpw
                if e1 > e0:
                    rlx = Float32(BIG)
                    rly = Float32(BIG)
                    rlz = Float32(BIG)
                    rhx = Float32(-BIG)
                    rhy = Float32(-BIG)
                    rhz = Float32(-BIG)
                    ik = ibase + lane
                    if (lane < rpw) & (ik < NR):
                        gk = (group_mask.iterator + ((rbase + Int64(ik)) * 2 + 1)).load()
                        kx, ky, kz, kw = _ldcol(colrec, pbase + Int64(row0 + ik))
                        if (gk != Float32(0.0)) & (kw >= 0):
                            rlx = kx
                            rly = ky
                            rlz = kz
                            rhx = rlx
                            rhy = rly
                            rhz = rlz
                    rlx = warp_min(rlx)
                    rly = warp_min(rly)
                    rlz = warp_min(rlz)
                    rhx = warp_max(rhx)
                    rhy = warp_max(rhy)
                    rhz = warp_max(rhz)
                    if lane == 0:
                        wb = smaddr + (WBOX + warp * 8) * 4
                        _sts4(wb, rlx, rly, rlz, rhx)
                        _sts4(wb + 16, rhy, rhz, Float32(0.0), Float32(0.0))
                    cute.arch.sync_threads()
                    dpc = Float32(0.0)
                    dpa = Float32(0.0)
                    dpb = Float32(0.0)
                    ecur = e0
                    rnd = Int32(0)
                    while ecur < e1:
                        cnt = Int32(0)
                        go = Int32(1)
                        while go != 0:
                            e = ecur + (tid >> 2)
                            cq = tid & 3
                            msk = Int32(0)
                            chk = Int32(0)
                            blx = Float32(0.0)
                            bly = Float32(0.0)
                            blz = Float32(0.0)
                            bhx = Float32(0.0)
                            bhy = Float32(0.0)
                            bhz = Float32(0.0)
                            if e < e1:
                                bt = (tile_cols.iterator + (Int64(b) * Int64(W) + Int64(e))).load()
                                chk = bt * (TILE // CH) + cq
                                if (bt >= 0) & (chk * CH < N):
                                    bp = boxes.iterator + (Int64(b) * Int64(NCH) + Int64(chk)) * 8
                                    blx, bly, blz, bhx = _ldg4(bp)
                                    bhy, bhz, _u0, _u1 = _ldg4(bp + 4)
                                    for w in cutlass.range_constexpr(NW):
                                        wl = smaddr + (WBOX + w * 8) * 4
                                        wlx, wly, wlz, whx = _lds4(wl)
                                        why, whz, _v0, _v1 = _lds4(wl + 16)
                                        g2 = gap2(
                                            blx,
                                            bly,
                                            blz,
                                            bhx,
                                            bhy,
                                            bhz,
                                            wlx,
                                            wly,
                                            wlz,
                                            whx,
                                            why,
                                            whz,
                                        )
                                        msk = msk | _seli(g2 < cull2, Int32(1 << w), Int32(0))
                            bal = cute.arch.vote_ballot_sync(msk != 0)
                            wc = Int32(cute.arch.popc(bal))
                            slot = WCNT + (rnd & 1) * NW
                            if lane == 0:
                                (sint + (slot + warp)).store(wc)
                            cute.arch.sync_threads()
                            before = Int32(0)
                            total = Int32(0)
                            for w in cutlass.range_constexpr(NW):
                                cw = (sint + (slot + w)).load()
                                before = before + _seli(w < warp, cw, Int32(0))
                                total = total + cw
                            if msk != 0:
                                li = cnt + before + Int32(cute.arch.popc(bal & lmask))
                                la = smaddr + (LISTB + li * 8) * 4
                                _sts4(la, blx, bly, blz, bhx)
                                _sts4(la + 16, bhy, bhz, Float32(0.0), Float32(0.0))
                                (sint + (LISTI + li)).store((chk << 8) | msk)
                            cnt = cnt + total
                            rnd = rnd + 1
                            ecur = ecur + NT // 4
                            go = _seli((ecur < e1) & (cnt + NT <= CAP), Int32(1), Int32(0))
                        cute.arch.sync_threads()
                        wbit = Int32(1) << warp
                        if nb == 1:
                            wr = smaddr + (WROW + warp * 32) * 4
                            jrk = ibase + lane
                            rlive = Int32(0)
                            jrx = Float32(BIG)
                            jry = Float32(BIG)
                            jrz = Float32(BIG)
                            jrw = Int32(-2)
                            if (lane < rpw) & (jrk < NR):
                                jgk = (group_mask.iterator + ((rbase + Int64(jrk)) * 2 + 1)).load()
                                jqx, jqy, jqz, jqw = _ldcol(colrec, pbase + Int64(row0 + jrk))
                                if (jgk != Float32(0.0)) & (jqw >= 0):
                                    rlive = Int32(1)
                                    jrx = jqx
                                    jry = jqy
                                    jrz = jqz
                                    jrw = jqw
                            if lane < rpw:
                                jvk = cutlass.Vector.from_elements(
                                    (jrx, jry, jrz, jrz), dtype=Float32
                                ).bitcast(Int32)
                                jvk2 = cutlass.Vector.from_elements(
                                    (jvk[0], jvk[1], jvk[2], jrw), dtype=Int32
                                )
                                cute.arch.store(
                                    cute.make_ptr(
                                        Int32,
                                        wr + lane * 16,
                                        cute.AddressSpace.smem,
                                        assumed_align=16,
                                    ),
                                    jvk2,
                                )
                            cute.arch.sync_warp()
                            rmask = cute.arch.vote_ballot_sync(rlive != 0)
                            hd = Int32(0)
                            tl = Int32(0)
                            rsx = Float32(0.0)
                            rsy = Float32(0.0)
                            rsz = Float32(0.0)
                            if (rmask != 0) & (cnt > 0):
                                for lq in cutlass.range(0, cnt, 32):
                                    li = lq + lane
                                    hmk = Int32(0)
                                    chv = Int32(0)
                                    if li < cnt:
                                        iv = (sint + (LISTI + li)).load()
                                        chv = iv >> 8
                                        if (iv & wbit) != 0:
                                            la = smaddr + (LISTB + li * 8) * 4
                                            blx, bly, blz, bhx = _lds4(la)
                                            bhy, bhz, _u0, _u1 = _lds4(la + 16)
                                            for kk in cutlass.range_constexpr(rpw):
                                                if ((rmask >> kk) & 1) != 0:
                                                    ox, oy, oz, _ow = _lds4(wr + kk * 16)
                                                    g2 = gap2(
                                                        blx,
                                                        bly,
                                                        blz,
                                                        bhx,
                                                        bhy,
                                                        bhz,
                                                        ox,
                                                        oy,
                                                        oz,
                                                        ox,
                                                        oy,
                                                        oz,
                                                    )
                                                    hmk = hmk | _seli(
                                                        g2 < cull2, Int32(1 << kk), Int32(0)
                                                    )
                                    hb = cute.arch.vote_ballot_sync(hmk != 0)
                                    has = _seli(hb != 0, Int32(1), Int32(0))
                                    nsrc = Int32(cute.arch.popc(hb ^ (hb - 1))) - 1
                                    hb = hb & (hb - 1)
                                    nj = cute.arch.shuffle_sync(chv, nsrc & 31) * CH + lane
                                    nx = Float32(0.0)
                                    ny = Float32(0.0)
                                    nz = Float32(0.0)
                                    nw = Int32(-1)
                                    if (has != 0) & (nj < N):
                                        nx, ny, nz, nw = _ldcol(colrec, pbase + Int64(nj))
                                    while has != 0:
                                        src = nsrc
                                        j = nj
                                        xj = nx
                                        yj = ny
                                        zj = nz
                                        wj = nw
                                        hm = cute.arch.shuffle_sync(hmk, src)
                                        has = _seli(hb != 0, Int32(1), Int32(0))
                                        nsrc = Int32(cute.arch.popc(hb ^ (hb - 1))) - 1
                                        hb = hb & (hb - 1)
                                        nj = cute.arch.shuffle_sync(chv, nsrc & 31) * CH + lane
                                        nx = Float32(0.0)
                                        ny = Float32(0.0)
                                        nz = Float32(0.0)
                                        nw = Int32(-1)
                                        if (has != 0) & (nj < N):
                                            nx, ny, nz, nw = _ldcol(colrec, pbase + Int64(nj))
                                        ent = ((lq + src) << 5) | lane
                                        jok = (j < N) & (wj >= 0)
                                        while hm != 0:
                                            kh = Int32(cute.arch.popc(hm ^ (hm - 1))) - 1
                                            hm = hm & (hm - 1)
                                            two = hm != 0
                                            kh2 = _seli(
                                                two, Int32(cute.arch.popc(hm ^ (hm - 1))) - 1, kh
                                            )
                                            hm = hm & (hm - 1)
                                            rv = cutlass.Vector(
                                                cute.arch.load(
                                                    cute.make_ptr(
                                                        Int32,
                                                        wr + kh * 16,
                                                        cute.AddressSpace.smem,
                                                        assumed_align=16,
                                                    ),
                                                    cutlass.Vector[Int32, 4].mlir_type,
                                                )
                                            )
                                            rv2 = cutlass.Vector(
                                                cute.arch.load(
                                                    cute.make_ptr(
                                                        Int32,
                                                        wr + kh2 * 16,
                                                        cute.AddressSpace.smem,
                                                        assumed_align=16,
                                                    ),
                                                    cutlass.Vector[Int32, 4].mlir_type,
                                                )
                                            )
                                            rvf = rv.bitcast(Float32)
                                            rvf2 = rv2.bitcast(Float32)
                                            rx = rvf[0] - xj
                                            ry = rvf[1] - yj
                                            rz = rvf[2] - zj
                                            rx2 = rvf2[0] - xj
                                            ry2 = rvf2[1] - yj
                                            rz2 = rvf2[2] - zj
                                            d2 = rx * rx + ry * ry + rz * rz
                                            d22 = rx2 * rx2 + ry2 * ry2 + rz2 * rz2
                                            act = (
                                                jok
                                                & (wj == rv[3])
                                                & (j != row0 + ibase + kh)
                                                & (d2 < dcut2)
                                            )
                                            act2 = (
                                                two
                                                & jok
                                                & (wj == rv2[3])
                                                & (j != row0 + ibase + kh2)
                                                & (d22 < dcut2)
                                            )
                                            mact = cute.arch.vote_ballot_sync(act)
                                            mact2 = cute.arch.vote_ballot_sync(act2)
                                            if mact != 0:
                                                tk = cute.arch.shuffle_sync(tl, kh)
                                                if act:
                                                    _sts16(
                                                        binb
                                                        + kh * (BRING * 2)
                                                        + (
                                                            (
                                                                tk
                                                                + Int32(
                                                                    cute.arch.popc(mact & lmask)
                                                                )
                                                            )
                                                            & (BRING - 1)
                                                        )
                                                        * 2,
                                                        ent,
                                                    )
                                                tl = tl + _seli(
                                                    lane == kh,
                                                    Int32(cute.arch.popc(mact)),
                                                    Int32(0),
                                                )
                                            if mact2 != 0:
                                                tk2 = cute.arch.shuffle_sync(tl, kh2)
                                                if act2:
                                                    _sts16(
                                                        binb
                                                        + kh2 * (BRING * 2)
                                                        + (
                                                            (
                                                                tk2
                                                                + Int32(
                                                                    cute.arch.popc(mact2 & lmask)
                                                                )
                                                            )
                                                            & (BRING - 1)
                                                        )
                                                        * 2,
                                                        ent,
                                                    )
                                                tl = tl + _seli(
                                                    lane == kh2,
                                                    Int32(cute.arch.popc(mact2)),
                                                    Int32(0),
                                                )
                                        cute.arch.sync_warp()
                                        fbr = cute.arch.vote_ballot_sync(
                                            (lane < rpw) & (tl - hd >= 32)
                                        )
                                        while fbr != 0:
                                            kf = Int32(cute.arch.popc(fbr ^ (fbr - 1))) - 1
                                            fbr = fbr & (fbr - 1)
                                            hk = cute.arch.shuffle_sync(hd, kf)
                                            rvm = cutlass.Vector(
                                                cute.arch.load(
                                                    cute.make_ptr(
                                                        Float32,
                                                        wr + kf * 16,
                                                        cute.AddressSpace.smem,
                                                        assumed_align=16,
                                                    ),
                                                    cutlass.Vector[Float32, 4].mlir_type,
                                                )
                                            )
                                            fgar, fgj, fgx, fgy, fgz = g1_gather(
                                                sbase,
                                                binb + kf * (BRING * 2),
                                                hk,
                                                Int32(32),
                                                lane,
                                                colrec,
                                                pbase,
                                            )
                                            load_row_table(
                                                smaddr,
                                                tab_w,
                                                gocc,
                                                gmom,
                                                ((rbase + Int64(ibase + kf)) * 2 + 1) * MC,
                                                lane,
                                                mhi,
                                            )
                                            fx, fy, fz, pc, pa, pb = g1_pairs(
                                                sbase,
                                                smaddr,
                                                tab_w,
                                                lane,
                                                fgar,
                                                fgj,
                                                fgx,
                                                fgy,
                                                fgz,
                                                acc,
                                                pbase,
                                                rvm[0],
                                                rvm[1],
                                                rvm[2],
                                                inv_c,
                                                alpha,
                                                beta,
                                                lut_s,
                                                GEOM,
                                                PARAMS,
                                            )
                                            if const_expr(GEOM):
                                                fx = warp_sum(fx)
                                                fy = warp_sum(fy)
                                                fz = warp_sum(fz)
                                                rsx = rsx + _sel(lane == kf, fx, Float32(0.0))
                                                rsy = rsy + _sel(lane == kf, fy, Float32(0.0))
                                                rsz = rsz + _sel(lane == kf, fz, Float32(0.0))
                                            dpc = dpc + pc
                                            dpa = dpa + pa
                                            dpb = dpb + pb
                                            hd = hd + _seli(lane == kf, Int32(32), Int32(0))
                                            cute.arch.sync_warp()
                                for kd in cutlass.range(rpw):
                                    nk = cute.arch.shuffle_sync(tl - hd, kd)
                                    if nk > 0:
                                        hk = cute.arch.shuffle_sync(hd, kd)
                                        rvd = cutlass.Vector(
                                            cute.arch.load(
                                                cute.make_ptr(
                                                    Float32,
                                                    wr + kd * 16,
                                                    cute.AddressSpace.smem,
                                                    assumed_align=16,
                                                ),
                                                cutlass.Vector[Float32, 4].mlir_type,
                                            )
                                        )
                                        gar, gj, gx, gy, gz = g1_gather(
                                            sbase,
                                            binb + kd * (BRING * 2),
                                            hk,
                                            nk,
                                            lane,
                                            colrec,
                                            pbase,
                                        )
                                        load_row_table(
                                            smaddr,
                                            tab_w,
                                            gocc,
                                            gmom,
                                            ((rbase + Int64(ibase + kd)) * 2 + 1) * MC,
                                            lane,
                                            mhi,
                                        )
                                        fx, fy, fz, pc, pa, pb = g1_pairs(
                                            sbase,
                                            smaddr,
                                            tab_w,
                                            lane,
                                            gar,
                                            gj,
                                            gx,
                                            gy,
                                            gz,
                                            acc,
                                            pbase,
                                            rvd[0],
                                            rvd[1],
                                            rvd[2],
                                            inv_c,
                                            alpha,
                                            beta,
                                            lut_s,
                                            GEOM,
                                            PARAMS,
                                        )
                                        if const_expr(GEOM):
                                            fx = warp_sum(fx)
                                            fy = warp_sum(fy)
                                            fz = warp_sum(fz)
                                            rsx = rsx + _sel(lane == kd, fx, Float32(0.0))
                                            rsy = rsy + _sel(lane == kd, fy, Float32(0.0))
                                            rsz = rsz + _sel(lane == kd, fz, Float32(0.0))
                                        dpc = dpc + pc
                                        dpa = dpa + pa
                                        dpb = dpb + pb
                                        cute.arch.sync_warp()
                                if const_expr(GEOM):
                                    if (lane < rpw) & (tl > 0):
                                        dp = acc.iterator + _acc_idx(
                                            pbase + Int64(row0 + ibase + lane)
                                        )
                                        cute.arch.atomic_add(dp, rsx.to(Float64))
                                        cute.arch.atomic_add(dp + 32, rsy.to(Float64))
                                        cute.arch.atomic_add(dp + 64, rsz.to(Float64))
                            cute.arch.sync_warp()
                        else:
                            for k in cutlass.range(rpw):
                                i = ibase + k
                                ilive = Int32(0)
                                si = Int32(-1)
                                px = Float32(0.0)
                                py = Float32(0.0)
                                pz = Float32(0.0)
                                if (i < NR) & (cnt > 0):
                                    gi = (group_mask.iterator + ((rbase + Int64(i)) * 2 + 1)).load()
                                    qx, qy, qz, qw = _ldcol(colrec, pbase + Int64(row0 + i))
                                    load_row_table(
                                        smaddr,
                                        tab_w,
                                        gocc,
                                        gmom,
                                        ((rbase + Int64(i)) * 2 + 1) * MC,
                                        lane,
                                        mhi,
                                    )
                                    si = qw
                                    if (gi != Float32(0.0)) & (si >= 0):
                                        ilive = Int32(1)
                                        px = qx
                                        py = qy
                                        pz = qz
                                if ilive != 0:
                                    icol = row0 + i
                                    rsx = Float32(0.0)
                                    rsy = Float32(0.0)
                                    rsz = Float32(0.0)
                                    rc = Int32(0)
                                    rd = Int32(0)
                                    for lq in cutlass.range(0, cnt, 32):
                                        li = lq + lane
                                        hit = Int32(0)
                                        chv = Int32(0)
                                        if li < cnt:
                                            iv = (sint + (LISTI + li)).load()
                                            chv = iv >> 8
                                            if (iv & wbit) != 0:
                                                la = smaddr + (LISTB + li * 8) * 4
                                                blx, bly, blz, bhx = _lds4(la)
                                                bhy, bhz, _u0, _u1 = _lds4(la + 16)
                                                g2 = gap2(
                                                    blx,
                                                    bly,
                                                    blz,
                                                    bhx,
                                                    bhy,
                                                    bhz,
                                                    px,
                                                    py,
                                                    pz,
                                                    px,
                                                    py,
                                                    pz,
                                                )
                                                hit = _seli(g2 < cull2, Int32(1), Int32(0))
                                        hb = cute.arch.vote_ballot_sync(hit != 0)
                                        while hb != 0:
                                            src0 = Int32(cute.arch.popc(hb ^ (hb - 1))) - 1
                                            hb = hb & (hb - 1)
                                            h1 = hb != 0
                                            src1 = _seli(
                                                h1, Int32(cute.arch.popc(hb ^ (hb - 1))) - 1, src0
                                            )
                                            hb = _seli(h1, hb & (hb - 1), hb)
                                            j0 = cute.arch.shuffle_sync(chv, src0) * CH + lane
                                            j1 = cute.arch.shuffle_sync(chv, src1) * CH + lane
                                            v0 = j0 < N
                                            v1 = h1 & (j1 < N)
                                            r0 = _ldg4_if(colrec, pbase, j0, v0)
                                            r1 = _ldg4_if(colrec, pbase, j1, v1)
                                            rc = push_chunk(
                                                ring,
                                                rc,
                                                lmask,
                                                px,
                                                py,
                                                pz,
                                                si,
                                                icol,
                                                dcut2,
                                                v0,
                                                j0,
                                                r0,
                                            )
                                            cute.arch.sync_warp()
                                            while rc - rd >= 32:
                                                fx, fy, fz, pc, pa, pb = g1_ring_batch(
                                                    sbase,
                                                    smaddr,
                                                    tab_w,
                                                    ring,
                                                    rd,
                                                    Int32(32),
                                                    lane,
                                                    acc,
                                                    pbase,
                                                    inv_c,
                                                    alpha,
                                                    beta,
                                                    lut_s,
                                                    GEOM,
                                                    PARAMS,
                                                )
                                                rsx = rsx + fx
                                                rsy = rsy + fy
                                                rsz = rsz + fz
                                                dpc = dpc + pc
                                                dpa = dpa + pa
                                                dpb = dpb + pb
                                                rd = rd + 32
                                                cute.arch.sync_warp()
                                            rc = push_chunk(
                                                ring,
                                                rc,
                                                lmask,
                                                px,
                                                py,
                                                pz,
                                                si,
                                                icol,
                                                dcut2,
                                                v1,
                                                j1,
                                                r1,
                                            )
                                            cute.arch.sync_warp()
                                            while rc - rd >= 32:
                                                fx, fy, fz, pc, pa, pb = g1_ring_batch(
                                                    sbase,
                                                    smaddr,
                                                    tab_w,
                                                    ring,
                                                    rd,
                                                    Int32(32),
                                                    lane,
                                                    acc,
                                                    pbase,
                                                    inv_c,
                                                    alpha,
                                                    beta,
                                                    lut_s,
                                                    GEOM,
                                                    PARAMS,
                                                )
                                                rsx = rsx + fx
                                                rsy = rsy + fy
                                                rsz = rsz + fz
                                                dpc = dpc + pc
                                                dpa = dpa + pa
                                                dpb = dpb + pb
                                                rd = rd + 32
                                                cute.arch.sync_warp()
                                    if rc > rd:
                                        fx, fy, fz, pc, pa, pb = g1_ring_batch(
                                            sbase,
                                            smaddr,
                                            tab_w,
                                            ring,
                                            rd,
                                            rc - rd,
                                            lane,
                                            acc,
                                            pbase,
                                            inv_c,
                                            alpha,
                                            beta,
                                            lut_s,
                                            GEOM,
                                            PARAMS,
                                        )
                                        rsx = rsx + fx
                                        rsy = rsy + fy
                                        rsz = rsz + fz
                                        dpc = dpc + pc
                                        dpa = dpa + pa
                                        dpb = dpb + pb
                                    if const_expr(GEOM):
                                        if rc > 0:
                                            rsx = warp_sum(rsx)
                                            rsy = warp_sum(rsy)
                                            rsz = warp_sum(rsz)
                                            if lane == 0:
                                                dp = acc.iterator + _acc_idx(pbase + Int64(icol))
                                                cute.arch.atomic_add(dp, rsx.to(Float64))
                                                cute.arch.atomic_add(dp + 32, rsy.to(Float64))
                                                cute.arch.atomic_add(dp + 64, rsz.to(Float64))
                                    cute.arch.sync_warp()
                        cute.arch.sync_threads()
                    if const_expr(PARAMS):
                        dpc = warp_sum(dpc)
                        dpa = warp_sum(dpa)
                        dpb = warp_sum(dpb)
                        if lane == 0:
                            (sbase + (RED + 40 + warp * 3)).store(dpc)
                            (sbase + (RED + 41 + warp * 3)).store(dpa)
                            (sbase + (RED + 42 + warp * 3)).store(dpb)
                        cute.arch.sync_threads()
                        if tid == 0:
                            tc = Float32(0.0)
                            ta = Float32(0.0)
                            tb_ = Float32(0.0)
                            for w in cutlass.range_constexpr(NW):
                                tc = tc + (sbase + (RED + 40 + w * 3)).load()
                                ta = ta + (sbase + (RED + 41 + w * 3)).load()
                                tb_ = tb_ + (sbase + (RED + 42 + w * 3)).load()
                            dq = acc.iterator + (_dep_off(P, N) + Int64(b) * 6 + 3)
                            cute.arch.atomic_add(dq, tc.to(Float64))
                            cute.arch.atomic_add(dq + 1, ta.to(Float64))
                            cute.arch.atomic_add(dq + 2, tb_.to(Float64))
    else:
        far = Float32(2.0) * list_cutoff
        PNR = P * NR
        cut = eparams.iterator.load()
        alpha = (eparams.iterator + 1).load()
        beta = (eparams.iterator + 2).load()
        rb0 = g0_idx * (NW * k0)
        stw = G0STG + warp * STGW
        stb = smaddr + stw * 4
        if const_expr(GEOM or PARAMS):
            r = rb0 + warp
            if r < PNR:
                g0_stage(nbr_dist, nbr_disp, group_mask, Int64(r), stb, lane, C)
            cute.arch.cp_async_commit_group()
            if const_expr(_bulk128_ok(C) or _bulk64_ok(C)):
                for v in cutlass.range_constexpr((ZBW // 4 + NT - 1) // NT):
                    if tid + v * NT < ZBW // 4:
                        _sts4(
                            smaddr + (ZBUF + (tid + v * NT) * 4) * 4,
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                cute.arch.fence_proxy("async.shared", space="cta")
            _gdc_wait()
            load_tables(sbase, gtab, Int32(0), tid)
            inv_c = Float32(1.0) / cut
            wmax = (sbase + (PMX + MC - 1)).load()
            dcut = cute.arch.fmin(cut, wmax)
            lut_s = Float32(NBK) / cute.arch.fmax(wmax, Float32(1e-20))
            mhi0 = (
                sint
                + (
                    LUT
                    + cute.arch.fmin(
                        cute.arch.fmax(dcut * lut_s, Float32(0.0)), Float32(NBK - 1)
                    ).to(Int32)
                )
            ).load() >> 16
            tabA = TAB + warp * TABW
            tabB = TAB2 + warp * TABW
            if r < PNR:
                g0_table_stage(gocc, gmom, Int64(r), smaddr + tabA * 4, lane, mhi0)
            cute.arch.cp_async_commit_group()
            cq = Int32(0)
            ch0 = Int32(0)
            cdc = Float32(0.0)
            cda = Float32(0.0)
            cdb = Float32(0.0)
            for k in cutlass.range(k0):
                r = rb0 + k * NW + warp
                rok = r < PNR
                r64 = Int64(_seli(rok, r, PNR - 1))
                tcur = _seli((k & 1) != 0, tabB, tabA)
                tprv = tabA + tabB - tcur
                par = (k & 1) * 1024
                rsh = NW * (C * 3)
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_warp()
                q0 = (sbase + (stw + lane)).load()
                q1 = (sbase + (stw + 32 + lane)).load()
                rx = (sbase + (stw + 64 + 3 * lane)).load()
                ry = (sbase + (stw + 65 + 3 * lane)).load()
                rz = (sbase + (stw + 66 + 3 * lane)).load()
                n1x = (sbase + (stw + 160 + 3 * lane)).load()
                n1y = (sbase + (stw + 161 + 3 * lane)).load()
                n1z = (sbase + (stw + 162 + 3 * lane)).load()
                gm0 = (sbase + (stw + 256)).load()
                cute.arch.sync_warp()
                rn = r + NW
                if (k + 1 < k0) & (rn < PNR):
                    g0_stage(nbr_dist, nbr_disp, group_mask, Int64(rn), stb, lane, C)
                cute.arch.cp_async_commit_group()
                dist_row = nbr_dist.iterator + r64 * C
                disp_row = nbr_disp.iterator + r64 * (C * 3)
                out_row = d_nbr_disp.iterator + r64 * (C * 3)
                if rok:
                    row_on = _seli(gm0 != Float32(0.0), Int32(1), Int32(0))
                    a0 = cute.arch.vote_all_sync(q0 < far)
                    a1 = cute.arch.vote_all_sync(q1 < far) & a0
                    nch = Int32(1) + _seli(a0, Int32(1), Int32(0))
                    early = Int32(1)
                    f0 = Int32(0)
                    if const_expr(GEOM):
                        f0 = _seli(row_on != 0, nch * 96, Int32(0))
                        early = _seli((row_on != 0) & a1, Int32(0), Int32(1))
                    if early != 0:
                        if const_expr(GEOM and _bulk64_ok(C)):
                            if a1:
                                zero_tail(out_row, f0, lane, C)
                            else:
                                bulk_zero_tail64(out_row, smaddr, lane, C)
                                zero_range(out_row, f0, Int32(192), lane)
                        else:
                            if const_expr(_bulk64_ok(C)):
                                bulk_zero_tail64(out_row, smaddr, lane, C)
                                zero_range(out_row, f0, Int32(192), lane)
                            else:
                                zero_tail(out_row, f0, lane, C)
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_warp()
                    if rok:
                        g0_table_unpack(smaddr + tcur * 4, smaddr + tcur * 4, lane, mhi0)
                    cute.arch.sync_warp()
                    if (k + 1 < k0) & (rn < PNR):
                        g0_table_stage(
                            gocc, gmom, Int64(rn), smaddr + (tabA + tabB - tcur) * 4, lane, mhi0
                        )
                    cute.arch.cp_async_commit_group()
                    if row_on != 0:
                        dpc = cdc
                        dpa = cda
                        dpb = cdb
                        c0 = Int32(0)
                        clim = Int32(C)
                        dist = q0
                        dn = q1
                        qh = ch0
                        qt = ch0 + cq
                        while c0 < clim:
                            lc = c0 + lane
                            live = dist < far
                            use = live & (dist > Float32(0.0))
                            all_live = cute.arch.vote_all_sync(live)
                            next_live = cute.arch.vote_all_sync(dn < far)
                            dn2 = far
                            nrx = Float32(0.0)
                            nry = Float32(0.0)
                            nrz = Float32(0.0)
                            if all_live & next_live & (c0 + 64 < C):
                                dn2 = (dist_row + (lc + 64)).load()
                                nrx = (disp_row + (3 * lc + 192)).load()
                                nry = (disp_row + (3 * lc + 193)).load()
                                nrz = (disp_row + (3 * lc + 194)).load()
                            d2 = rx * rx + ry * ry + rz * rz
                            act = use & (d2 < dcut * dcut)
                            if const_expr(GEOM):
                                if lane < 24:
                                    _stg4_zero(out_row + ((lc - lane) * 3 + lane * 4))
                            bal = cute.arch.vote_ballot_sync(act)
                            posn = Int32(cute.arch.popc(bal & lmask))
                            if act:
                                _sts4(
                                    ring + ((qt + posn) & (RING - 1)) * 16,
                                    rx,
                                    ry,
                                    rz,
                                    Float32(lc + par),
                                )
                            qt = qt + Int32(cute.arch.popc(bal))
                            cute.arch.sync_warp()
                            if qt - qh >= 32:
                                ex, ey, ez, el = _lds4(ring + ((qh + lane) & (RING - 1)) * 16)
                                ed2 = cute.arch.fmax(ex * ex + ey * ey + ez * ez, Float32(D2_TINY))
                                einv = cute.math.rsqrt(ed2, fastmath=True)
                                ed = ed2 * einv
                                eli = el.to(Int32)
                                prv = (eli & 1024) != par
                                fx, fy, fz, pc, pa, pb = pair_grad(
                                    sbase,
                                    smaddr,
                                    _seli(prv, tprv, tcur),
                                    lane,
                                    Boolean(True),
                                    ed,
                                    einv,
                                    ex,
                                    ey,
                                    ez,
                                    inv_c,
                                    alpha,
                                    beta,
                                    lut_s,
                                    GEOM,
                                    PARAMS,
                                    False,
                                )
                                if const_expr(GEOM):
                                    op = out_row + (3 * (eli & 1023) - _seli(prv, rsh, Int32(0)))
                                    op.store(fx)
                                    (op + 1).store(fy)
                                    (op + 2).store(fz)
                                if const_expr(PARAMS):
                                    dpc = dpc + pc
                                    dpa = dpa + pa
                                    dpb = dpb + pb
                                qh = qh + 32
                                cute.arch.sync_warp()
                            c0 = c0 + 32
                            clim = _seli(all_live, clim, c0)
                            dist = dn
                            dn = dn2
                            rx = n1x
                            ry = n1y
                            rz = n1z
                            n1x = nrx
                            n1y = nry
                            n1z = nrz
                        carry = Int32(0)
                        if (k + 2 == k0) & (rn < PNR) & (qt > qh):
                            if (r // NR) == (rn // NR):
                                gmn = (group_mask.iterator + Int64(rn) * 2).load()
                                carry = _seli(gmn != Float32(0.0), Int32(1), Int32(0))
                        cq = Int32(0)
                        ch0 = Int32(0)
                        cdc = Float32(0.0)
                        cda = Float32(0.0)
                        cdb = Float32(0.0)
                        if carry != 0:
                            cq = qt - qh
                            ch0 = qh
                            cdc = dpc
                            cda = dpa
                            cdb = dpb
                        if (carry == 0) & (qt > qh):
                            ex, ey, ez, el = _lds4(ring + ((qh + lane) & (RING - 1)) * 16)
                            lact = lane < qt - qh
                            ed2 = cute.arch.fmax(ex * ex + ey * ey + ez * ez, Float32(D2_TINY))
                            einv = cute.math.rsqrt(ed2, fastmath=True)
                            ed = ed2 * einv
                            eli = el.to(Int32)
                            prv = (eli & 1024) != par
                            fx, fy, fz, pc, pa, pb = pair_grad(
                                sbase,
                                smaddr,
                                _seli(prv, tprv, tcur),
                                lane,
                                lact,
                                ed,
                                einv,
                                ex,
                                ey,
                                ez,
                                inv_c,
                                alpha,
                                beta,
                                lut_s,
                                GEOM,
                                PARAMS,
                                False,
                            )
                            if const_expr(GEOM):
                                if lact:
                                    op = out_row + (3 * (eli & 1023) - _seli(prv, rsh, Int32(0)))
                                    op.store(fx)
                                    (op + 1).store(fy)
                                    (op + 2).store(fz)
                            if const_expr(PARAMS):
                                dpc = dpc + pc
                                dpa = dpa + pa
                                dpb = dpb + pb
                        if early == 0:
                            if const_expr(GEOM and _bulk128_ok(C)):
                                if c0 <= 128:
                                    bulk_zero_tail128(out_row, smaddr, lane, C)
                                    zero_range(out_row, c0 * 3, Int32(384), lane)
                                else:
                                    zero_tail(out_row, c0 * 3, lane, C)
                            else:
                                zero_tail(out_row, c0 * 3, lane, C)
                        if const_expr(PARAMS):
                            dpc = warp_sum(dpc)
                            dpa = warp_sum(dpa)
                            dpb = warp_sum(dpb)
                            if (
                                (lane == 0)
                                & (carry == 0)
                                & (
                                    (dpc != Float32(0.0))
                                    | (dpa != Float32(0.0))
                                    | (dpb != Float32(0.0))
                                )
                            ):
                                dq = acc.iterator + (_dep_off(P, N) + Int64(r // NR) * 6)
                                cute.arch.atomic_add(dq, dpc.to(Float64))
                                cute.arch.atomic_add(dq + 1, dpa.to(Float64))
                                cute.arch.atomic_add(dq + 2, dpb.to(Float64))
                        cute.arch.sync_warp()
                cute.arch.sync_warp()
            cute.arch.cp_async_wait_group(0)
            if const_expr(_bulk128_ok(C) or _bulk64_ok(C)):
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        else:
            for k in cutlass.range(k0):
                r = rb0 + k * NW + warp
                if r < PNR:
                    zero_tail(d_nbr_disp.iterator + Int64(r) * (C * 3), Int32(0), lane, C)
        _gdc_wait()


@cute.kernel
def prep_kernel(
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    acc: cute.Tensor,
    boxes: cute.Tensor,
    colrec: cute.Tensor,
    gtab: cute.Tensor,
    P: Int32,
    N: Int32,
    nz: Int32,
    nbx: Int32,
):
    """Blocks [0, nz): zero the fp64 accumulator (dpos | deparams)."""
    _gdc_launch()
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = cute.arch.warp_idx()
    lane = cute.arch.lane_idx()
    sbase = cute.arch.alloc_smem(Float32, TBW, alignment=128)
    bid2 = bid - 2
    if bid < 2:
        g = bid
        cg = (centers.iterator + (g * MC + tid)).load()
        wg = (width.iterator + (g * MC + tid)).load()
        build_tables(sbase, Int32(sbase.toint()), cg, wg, tid, warp, lane)
        for rep in cutlass.range_constexpr((TBV + NT - 1) // NT):
            v = tid + rep * NT
            if v < TBV:
                sp = cute.make_ptr(
                    Float32, (sbase + v * 4).toint(), cute.AddressSpace.smem, assumed_align=16
                )
                x = cutlass.Vector(cute.arch.load(sp, cutlass.Vector[Float32, 4].mlir_type))
                gp = cute.make_ptr(
                    Float32,
                    (gtab.iterator + (g * TBW + v * 4)).toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                cute.arch.store(gp, x)
    else:
        if bid2 < nz:
            na = _dep_off(P, N) + Int64(P) * 6
            base = (Int64(bid2) * NT + Int64(tid)) * 4
            if base + 4 <= na:
                z2 = cutlass.Vector.from_elements((Float64(0.0), Float64(0.0)), dtype=Float64)
                cute.arch.store(
                    cute.make_ptr(
                        Float64,
                        (acc.iterator + base).toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    z2,
                )
                cute.arch.store(
                    cute.make_ptr(
                        Float64,
                        (acc.iterator + (base + 2)).toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    z2,
                )
            else:
                for j in cutlass.range_constexpr(4):
                    idx = base + j
                    if idx < na:
                        (acc.iterator + idx).store(Float64(0.0))
        else:
            NCH = (N + CH - 1) // CH
            q = (bid2 - nz) * NW + warp
            if q < P * NCH:
                b = q // NCH
                ch = q % NCH
                j = ch * CH + lane
                lx = Float32(BIG)
                ly = Float32(BIG)
                lz = Float32(BIG)
                hx = Float32(-BIG)
                hy = Float32(-BIG)
                hz = Float32(-BIG)
                if j < N:
                    cj = Int64(b) * Int64(N) + Int64(j)
                    am = (amask.iterator + cj).load()
                    sd = (sid.iterator + cj).load()
                    pj = pos.iterator + cj * 3
                    qx = pj.load()
                    qy = (pj + 1).load()
                    qz = (pj + 2).load()
                    cx = Float32(0.0)
                    cy = Float32(0.0)
                    cz = Float32(0.0)
                    cw = Int32(-1)
                    if (am != 0) & (sd >= 0):
                        lx = qx
                        ly = qy
                        lz = qz
                        hx = lx
                        hy = ly
                        hz = lz
                        cx = lx
                        cy = ly
                        cz = lz
                        cw = sd
                    vf = cutlass.Vector.from_elements((cx, cy, cz, cz), dtype=Float32).bitcast(
                        Int32
                    )
                    vr = cutlass.Vector.from_elements((vf[0], vf[1], vf[2], cw), dtype=Int32)
                    cp_ = cute.make_ptr(
                        Int32,
                        (colrec.iterator + cj * 4).toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    cute.arch.store(cp_, vr)
                lx = warp_min(lx)
                ly = warp_min(ly)
                lz = warp_min(lz)
                hx = warp_max(hx)
                hy = warp_max(hy)
                hz = warp_max(hz)
                if lane == 0:
                    bp = boxes.iterator + Int64(q) * 8
                    _stg4(bp, lx, ly, lz, hx)
                    _stg4(bp + 4, hy, hz, Float32(0.0), Float32(0.0))


@cute.kernel
def fin_kernel(acc: cute.Tensor, deparams: cute.Tensor, dpos: cute.Tensor, P: Int32, N: Int32):
    """dpos / deparams = the fp64 accumulator rounded to fp32 (every element written): thread q = column q of the blocked-planar accumulator -> dpos[q, 0:3]; the first P * 6 threads also write deparams."""
    _gdc_wait()
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    q = Int64(bid) * NT + Int64(tid)
    if q < Int64(P) * Int64(N):
        src = acc.iterator + _acc_idx(q)
        ax = src.load()
        ay = (src + 32).load()
        az = (src + 64).load()
        op = dpos.iterator + q * 3
        op.store(ax.to(Float32))
        (op + 1).store(ay.to(Float32))
        (op + 2).store(az.to(Float32))
    if q < Int64(P) * 6:
        (deparams.iterator + q).store((acc.iterator + (_dep_off(P, N) + q)).load().to(Float32))


@cute.jit
def host_fn(
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    eparams: cute.Tensor,
    group_mask: cute.Tensor,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    deparams: cute.Tensor,
    d_nbr_disp: cute.Tensor,
    dpos: cute.Tensor,
    boxes: cute.Tensor,
    acc: cute.Tensor,
    colrec: cute.Tensor,
    gtab: cute.Tensor,
    P: Int32,
    NR: Int32,
    N: Int32,
    row0: Int32,
    list_cutoff: Float32,
    ne: Int32,
    n1: Int32,
    n0: Int32,
    nz: Int32,
    nbx: Int32,
    lq: Int32,
    k0: Int32,
    nf: Int32,
    stream,
    GEOM: cutlass.Constexpr,
    PARAMS: cutlass.Constexpr,
    C: cutlass.Constexpr,
    NSPLIT: cutlass.Constexpr,
):
    prep_kernel(pos, amask, sid, centers, width, acc, boxes, colrec, gtab, P, N, nz, nbx).launch(
        grid=(nz + nbx + 2, 1, 1), block=(NT, 1, 1), stream=stream
    )
    main_kernel(
        nbr_disp,
        nbr_dist,
        pos,
        amask,
        sid,
        centers,
        width,
        eparams,
        group_mask,
        tile_rowptr,
        tile_cols,
        gocc,
        gmom,
        d_nbr_disp,
        acc,
        boxes,
        colrec,
        gtab,
        P,
        NR,
        N,
        row0,
        list_cutoff,
        ne,
        n1,
        lq,
        k0,
        GEOM,
        PARAMS,
        C,
        NSPLIT,
    ).launch(grid=(n1 + n0, 1, 1), block=(NT, 1, 1), stream=stream, use_pdl=not NO_PDL)
    fin_kernel(acc, deparams, dpos, P, N).launch(
        grid=(nf, 1, 1), block=(NT, 1, 1), stream=stream, use_pdl=not NO_PDL
    )


_cache = {}


def _fake(dtype, shape, align=4):
    return make_fake_compact_tensor(
        dtype, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=align
    )


def _compile(geom, params, C, G, M, nsplit):
    global NO_PK, NO_PDL, NO_BULK
    _cc = torch.cuda.get_device_capability()[0]
    NO_PK = _cc < 10
    NO_PDL = NO_BULK = _cc < 9
    PNR = cute.sym_int()
    PN = cute.sym_int()
    P_ = cute.sym_int()
    T1 = cute.sym_int()
    W_ = cute.sym_int()
    NB = cute.sym_int()
    NA = cute.sym_int()
    args = (
        _fake(Float32, (PNR, C * 3), 16),
        _fake(Float32, (PNR, C), 16),
        _fake(Float32, (PN, 3)),
        _fake(Int32, (PN,)),
        _fake(Int32, (PN,)),
        _fake(Float32, (G, M)),
        _fake(Float32, (G, M)),
        _fake(Float32, (G, 3)),
        _fake(Float32, (PNR, G)),
        _fake(Int32, (P_, T1)),
        _fake(Int32, (P_, W_)),
        _fake(Float32, (PNR, G * M), 16),
        _fake(Float32, (PNR, G * M * 3), 16),
        _fake(Float32, (P_, G * 3)),
        _fake(Float32, (PNR, C * 3), 16),
        _fake(Float32, (PN, 3)),
        _fake(Float32, (NB, 8), 16),
        _fake(Float64, (NA,), 16),
        _fake(Float32, (PN, 4), 16),
        _fake(Float32, (2 * TBW,), 16),
    )
    i0 = Int32(0)
    return cute.compile(
        host_fn,
        *args,
        i0,
        i0,
        i0,
        i0,
        Float32(6.0),
        i0,
        i0,
        i0,
        i0,
        i0,
        i0,
        i0,
        i0,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        bool(geom),
        bool(params),
        C,
        nsplit,
        options="--enable-tvm-ffi",
    )


def _get(geom, params, C, G, M, nsplit):
    key = (geom, params, C, G, M, nsplit)
    fn = _cache.get(key)
    if fn is None:
        fn = _compile(geom, params, C, G, M, nsplit)
        _cache[key] = fn
    return fn


def _split(P, TR, W):
    """(nsplit, ne): row slices per row tile and CSR e-chunks per item so that the group-1 item grid fills the machine, keeping >= ~8 listed column tiles per e-chunk (shapes only: W / (P TR) listed tiles per row tile)."""
    base = max(1, P * TR)
    tpr = max(1, W // base)
    if 128 <= base < 512 and tpr <= 4:
        return (4 if base >= 256 else 8), 1
    if base >= 512:
        target = 2048
    elif 256 <= base < 512 and tpr >= 256:
        target = 12288
    elif 128 <= base < 256 and 128 <= tpr < 192:
        target = 6144
    elif 16 <= base < 32 and 32 <= tpr < 64:
        target = 768
    else:
        target = 8192
    k = (target + base - 1) // base
    nsplit = 4
    tmin = 4 if tpr >= 64 else 8
    while nsplit < k and nsplit < 16:
        nsplit *= 2
    ne = max(1, min(64, (k + nsplit - 1) // nsplit, (tpr + tmin - 1) // tmin))
    return nsplit, ne


@torch.no_grad()
def run(
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    group_mask,
    list_cutoff,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    row0,
    gocc,
    gmom,
    deparams,
    d_nbr_disp,
    dpos,
):
    P, NR, C = nbr_dist.shape
    N = pos.shape[1]
    G, M = centers.shape
    if not (G == 2 and M == MC and C % 32 == 0):
        raise AssertionError("assertion failed: G == 2 and M == MC and C % 32 == 0")
    geom = int(want_geom) != 0
    params = int(want_params) != 0
    TR = tile_rowptr.shape[1] - 1
    nch = (N + CH - 1) // CH
    dev = pos.device
    boxes = torch.empty((P * nch, 8), dtype=torch.float32, device=dev)
    nacc = (P * N + 31) // 32 * 96 + P * 6
    acc = torch.empty((nacc,), dtype=torch.float64, device=dev)
    colrec = torch.empty((P * N, 4), dtype=torch.float32, device=dev)
    gtab = torch.empty((2 * TBW,), dtype=torch.float32, device=dev)
    nsplit, ne = _split(P, TR, tile_cols.shape[1])
    nitems = P * TR * nsplit * ne
    if geom or params:
        n1 = min(nitems, 2816) if 512 <= P * TR < 2048 else nitems
        if 512 <= P * TR < 1024:
            n1 = min(n1, 1536)
    else:
        n1 = 0
    PNR = P * NR
    k0 = max(1, min(8, PNR // (NW * 148 * 7 * 2)))
    if 512 <= P * TR < 1024:
        k0 = 2
    if 1024 <= P * TR < 2048:
        k0 = 10
    n0 = (PNR + NW * k0 - 1) // (NW * k0)
    nz = (nacc + NT * 4 - 1) // (NT * 4)
    nbx = (P * nch + NW - 1) // NW
    lq = 0
    while lq < 30 and (n1 == 0 or n1 * (2 << lq) <= n1 + n0):
        lq += 1
    fn = _get(geom, params, C, G, M, nsplit)
    fn(
        nbr_disp.view(P * NR, C * 3),
        nbr_dist.view(P * NR, C),
        pos.view(P * N, 3),
        amask.view(P * N),
        sid.view(P * N),
        centers,
        width,
        eparams,
        group_mask.view(P * NR, G),
        tile_rowptr,
        tile_cols,
        gocc.view(P * NR, G * M),
        gmom.view(P * NR, G * M * 3),
        deparams.view(P, G * 3),
        d_nbr_disp.view(P * NR, C * 3),
        dpos.view(P * N, 3),
        boxes,
        acc,
        colrec,
        gtab,
        P,
        NR,
        N,
        int(row0),
        float(list_cutoff),
        ne,
        n1,
        n0,
        nz,
        nbx,
        lq,
        k0,
        (max(P * N, P * 6) + NT - 1) // NT,
    )
