# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chi v3 image-list builder, 64-bit extents, local columns) -- CuTe DSL, B300."""

import math
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.experimental import primitives as prims
from cutlass.runtime import make_fake_stream

Float32 = cutlass.Float32
Int32 = cutlass.Int32
Int64 = cutlass.Int64
Boolean = cutlass.Boolean
RN = cute.math.RoundingMode.NEAREST_EVEN

TILE = 32
REC = 16
CW = 8
FILL_V = 8
RB = 128
RW = 8
RT = RW * 32
RPW = RB // RW
SW = 48
WL = 576
UNR = 3
DIRECT_N = 1024
DIRECT_W = 4
DIRECT_CFG = ((300, 4), (350, 8), (1024, 4))
HS = 4096
HPT = HS // RT
MAXG = 2048
GMW = MAXG // 32
SCAN_T = 1024
SCAN_V = 4 * SCAN_T
MARGIN_REL = 1.0e-4
MARGIN_ABS = 1.0e-4
BIN_REL = 1.0e-2
BIN_ABS = 1.0e-2
N_CAP = 8.0
LIST_EPS = 1.0e-12
CH = 256
LEAD_OFF = 4096
CS_OFF = 2048
GEO_OFF = 4224
GEO_STAGE = True
EVICT_FIRST = Int64(0x12F0000000000000)
INT_MAX = 2147483647
NOSTORE = False
SPLIT_GRP = 3.5
MINB = 2
WLB = 704


def _add(a, b):
    return cute.math.add(a, b, rounding=RN)


def _sub(a, b):
    return cute.math.add(a, -b, rounding=RN)


def _mul(a, b):
    return cute.math.mul(a, b, rounding=RN)


def _fma(a, b, c):
    return cute.math.fma(a, b, c, rounding=RN)


def _absf(a):
    return cute.math.absf(a)


NO_REDUX_F32 = False
NO_PDL = False
NO_BULK = False


@cute.jit
def _gdc_wait():
    if cutlass.const_expr(not NO_PDL):
        cute.arch.griddepcontrol_wait()


@cute.jit
def _gdc_launch():
    if cutlass.const_expr(not NO_PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _wfmin(v: Float32):
    if cutlass.const_expr(NO_REDUX_F32):
        for o in cutlass.range_constexpr(5):
            v = cute.arch.fmin(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> o))
        return v
    return cute.arch.warp_redux_sync(v, "fmin")


@cute.jit
def _wfmax(v: Float32):
    if cutlass.const_expr(NO_REDUX_F32):
        for o in cutlass.range_constexpr(5):
            v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> o))
        return v
    return cute.arch.warp_redux_sync(v, "fmax")


@cute.jit
def _norm_bin(s: Float32):
    """Column norm for the cell grid only (not the pinned shift window): approximate sqrt."""
    return s * cute.math.rsqrt(s, approx=True, ftz=True) if s > Float32(0.0) else Float32(0.0)


@cute.jit
def _bin_axis(f: Float32, nrm: Float32, q: Float32, wb: Float32):
    """Bin of one fractional coordinate: (cell, g)."""
    wf = _mul(nrm, wb)
    rwf = cute.arch.rcp_approx(wf)
    c = Int32(0)
    g = Int32(0)
    if q != Float32(0.0):
        gt = cute.math.floor(rwf)
        gt = cute.math.min(gt, Float32(1048576.0))
        g = Int32(gt)
        g = g if g >= 3 else Int32(1)
        u = _sub(f, cute.math.floor(f))
        c = Int32(cute.math.floor(_mul(u, Float32(g))))
        c = cute.math.min(cute.math.max(c, Int32(0)), g - 1)
    else:
        bt = cute.math.floor(f * rwf)
        bt = cute.math.min(cute.math.max(bt, Float32(-16777216.0)), Float32(16777216.0))
        c = Int32(bt)
    return c, g


@cute.jit
def _bin_cell(
    x: Float32,
    y: Float32,
    z: Float32,
    v00: Float32,
    v01: Float32,
    v02: Float32,
    v10: Float32,
    v11: Float32,
    v12: Float32,
    v20: Float32,
    v21: Float32,
    v22: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    wb: Float32,
):
    """Cell of a position on its sample's grid (inv v, pbc q): (c0, c1, c2, g0, g1, g2, f0, f1, f2)."""
    f0 = _fma(z, v20, _fma(y, v10, _mul(x, v00)))
    f1 = _fma(z, v21, _fma(y, v11, _mul(x, v01)))
    f2 = _fma(z, v22, _fma(y, v12, _mul(x, v02)))
    n0 = _norm_bin(_add(_add(_mul(v00, v00), _mul(v10, v10)), _mul(v20, v20)))
    n1 = _norm_bin(_add(_add(_mul(v01, v01), _mul(v11, v11)), _mul(v21, v21)))
    n2 = _norm_bin(_add(_add(_mul(v02, v02), _mul(v12, v12)), _mul(v22, v22)))
    c0, g0 = _bin_axis(f0, n0, q0, wb)
    c1, g1 = _bin_axis(f1, n1, q1, wb)
    c2, g2 = _bin_axis(f2, n2, q2, wb)
    return c0, c1, c2, g0, g1, g2, f0, f1, f2


@cute.jit
def _bucket(s: Int32, c0: Int32, c1: Int32, c2: Int32, Hm1: Int32):
    """Hash of the cell (sid, c0, c1, c2) into [0, H) (int32 wrap-around arithmetic, murmur3 finaliser)."""
    k = (
        c0 * Int32(-1640531535)
        + c1 * Int32(-2048144777)
        + c2 * Int32(-1028477379)
        + s * Int32(668265263)
    )
    k = k ^ ((k >> 16) & Int32(0xFFFF))
    k = k * Int32(-2048144789)
    k = k ^ ((k >> 13) & Int32(0x7FFFF))
    k = k * Int32(-1028477387)
    k = k ^ ((k >> 16) & Int32(0xFFFF))
    return k & Hm1


@cute.jit
def _nbr(c: Int32, g: Int32, o: Int32):
    """Neighbour cell c + o on one axis: (cell, ok)."""
    cc = c + o
    ok = Boolean(True)
    if g >= 3:
        cc = cc + g if cc < 0 else cc
        cc = cc - g if cc >= g else cc
    else:
        if g == 1:
            ok = o == 0
            cc = c
    return cc, ok


@cute.jit
def _half_box(on: Boolean, x: Float32, y: Float32, z: Float32):
    """Centre and inflated half-width of the lanes' points with on set (an empty set gives a hugely negative half-width, so it never passes a test)."""
    inf = Float32(3.0e38)
    lox = _wfmin(x if on else inf)
    loy = _wfmin(y if on else inf)
    loz = _wfmin(z if on else inf)
    hix = _wfmax(x if on else -inf)
    hiy = _wfmax(y if on else -inf)
    hiz = _wfmax(z if on else -inf)
    return (
        (lox + hix) * 0.5,
        (loy + hiy) * 0.5,
        (loz + hiz) * 0.5,
        (hix - lox) * 0.5 * (1.0 + 1.0e-5) + 1.0e-6,
        (hiy - loy) * 0.5 * (1.0 + 1.0e-5) + 1.0e-6,
        (hiz - loz) * 0.5 * (1.0 + 1.0e-5) + 1.0e-6,
    )


@cute.jit
def _tile_record(
    lane: Int32,
    valid: Boolean,
    x: Float32,
    y: Float32,
    z: Float32,
    s: Int32,
    rec_addr: Int64,
):
    """Warp-reduce the fractional box / sid range of the lanes' real atoms and write the record (lane 0)."""
    smin = cute.arch.warp_redux_sync(s if valid else Int32(2147483647), "min")
    smax = cute.arch.warp_redux_sync(s if valid else Int32(-1), "max")
    px = cute.arch.shuffle_sync_up(x, 1)
    py = cute.arch.shuffle_sync_up(y, 1)
    pz = cute.arch.shuffle_sync_up(z, 1)
    pv = cute.arch.shuffle_sync_up(Int32(1) if valid else Int32(0), 1) != 0
    gx = x - px
    gy = y - py
    gz = z - pz
    gap = gx * gx + gy * gy + gz * gz
    key = Int32(0)
    if valid & pv & (lane > 0):
        key = (
            cutlass.Vector.from_elements((gap,), dtype=Float32).bitcast(Int32)[0] & Int32(-32)
        ) | lane
    key = cute.arch.warp_redux_sync(key, "max")
    k = key & 31
    k = k if k > 0 else Int32(32)
    c0x, c0y, c0z, w0x, w0y, w0z = _half_box(valid & (lane < k), x, y, z)
    c1x, c1y, c1z, w1x, w1y, w1z = _half_box(valid & (lane >= k), x, y, z)
    if lane == 0:
        sf = cutlass.Vector.from_elements((smin, smax), dtype=Int32).bitcast(Float32)
        r0 = cutlass.Vector.from_elements((c0x, c0y, c0z, w0x), dtype=Float32).ir_value()
        r1 = cutlass.Vector.from_elements((w0y, w0z, sf[0], sf[1]), dtype=Float32).ir_value()
        r2 = cutlass.Vector.from_elements((c1x, c1y, c1z, w1x), dtype=Float32).ir_value()
        r3 = cutlass.Vector.from_elements(
            (w1y, w1z, Float32(0.0), Float32(0.0)), dtype=Float32
        ).ir_value()
        cute.arch.store(
            cute.make_ptr(Float32, rec_addr, cute.AddressSpace.gmem, assumed_align=16), r0
        )
        cute.arch.store(
            cute.make_ptr(Float32, rec_addr + 16, cute.AddressSpace.gmem, assumed_align=16), r1
        )
        cute.arch.store(
            cute.make_ptr(Float32, rec_addr + 32, cute.AddressSpace.gmem, assumed_align=16), r2
        )
        cute.arch.store(
            cute.make_ptr(Float32, rec_addr + 48, cute.AddressSpace.gmem, assumed_align=16), r3
        )


@cute.jit
def _box_ok(
    f0: Float32,
    f1: Float32,
    f2: Float32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    wx: Float32,
    wy: Float32,
    wz: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    rr2: Float32,
    lam: Float32,
):
    """Fractional slab test of one box (centre c, inflated half-width w) for the row at f (see _bbox_test)."""
    F0 = f0 - c0
    F1 = f1 - c1
    F2 = f2 - c2
    g0 = _absf(F0 - cute.math.roundeven(F0) * q0)
    g1 = _absf(F1 - cute.math.roundeven(F1) * q1)
    g2 = _absf(F2 - cute.math.roundeven(F2) * q2)
    e0 = g0 - wx
    e1 = g1 - wy
    e2 = g2 - wz
    sp = (e0 < R0) & (e1 < R1) & (e2 < R2)
    e0 = cute.math.max(e0, Float32(0.0))
    e1 = cute.math.max(e1, Float32(0.0))
    e2 = cute.math.max(e2, Float32(0.0))
    return sp & (lam * (e0 * e0 + e1 * e1 + e2 * e2) < rr2)


@cute.jit
def _identity_box_ok(
    px: Float32,
    py: Float32,
    pz: Float32,
    cx: Float32,
    cy: Float32,
    cz: Float32,
    wx: Float32,
    wy: Float32,
    wz: Float32,
    rr2: Float32,
):
    ex = cute.math.max(_absf(px - cx) - wx, Float32(0.0))
    ey = cute.math.max(_absf(py - cy) - wy, Float32(0.0))
    ez = cute.math.max(_absf(pz - cz) - wz, Float32(0.0))
    return ex * ex + ey * ey + ez * ez < rr2


@cute.jit
def _bbox_test(
    a: Int64,
    s_i: Int32,
    gen: Boolean,
    f0: Float32,
    f1: Float32,
    f2: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    rr2: Float32,
    lam: Float32,
    px: Float32,
    py: Float32,
    pz: Float32,
):
    """Conservative: False only if no atom of the tile record at address a can give a listed image."""
    r0 = cutlass.Vector(
        cute.arch.load(
            cute.make_ptr(Int32, a, cute.AddressSpace.gmem, assumed_align=16),
            cutlass.Vector[Int32, 4].mlir_type,
        ),
        dtype=Int32,
    )
    r1 = cutlass.Vector(
        cute.arch.load(
            cute.make_ptr(Int32, a + 16, cute.AddressSpace.gmem, assumed_align=16),
            cutlass.Vector[Int32, 4].mlir_type,
        ),
        dtype=Int32,
    )
    r2 = cutlass.Vector(
        cute.arch.load(
            cute.make_ptr(Int32, a + 32, cute.AddressSpace.gmem, assumed_align=16),
            cutlass.Vector[Int32, 4].mlir_type,
        ),
        dtype=Int32,
    )
    r3 = cutlass.Vector(
        cute.arch.load(
            cute.make_ptr(Int32, a + 48, cute.AddressSpace.gmem, assumed_align=16),
            cutlass.Vector[Int32, 4].mlir_type,
        ),
        dtype=Int32,
    )
    fa = r0.bitcast(Float32)
    fb = r1.bitcast(Float32)
    fc = r2.bitcast(Float32)
    fd = r3.bitcast(Float32)
    smin = r1[2]
    smax = r1[3]
    sp0 = Boolean(False)
    sp1 = Boolean(False)
    if gen:
        sp0 = _box_ok(
            f0, f1, f2, fa[0], fa[1], fa[2], fa[3], fb[0], fb[1], q0, q1, q2, R0, R1, R2, rr2, lam
        )
        sp1 = _box_ok(
            f0, f1, f2, fc[0], fc[1], fc[2], fc[3], fd[0], fd[1], q0, q1, q2, R0, R1, R2, rr2, lam
        )
    else:
        sp0 = _identity_box_ok(px, py, pz, fa[0], fa[1], fa[2], fa[3], fb[0], fb[1], rr2)
        sp1 = _identity_box_ok(px, py, pz, fc[0], fc[1], fc[2], fc[3], fd[0], fd[1], rr2)
    return (smin <= s_i) & (s_i <= smax) & (sp0 | sp1 | (smin != smax))


@cute.jit
def _list_dist(dd: Float32):
    """THE list distance of every list_images route (large_rows, small_rows, nbl_impl, square_direct; every arch): 0 if d2 <= 1e-12 (the self image, exact) else sqrt.approx.ftz(d2), within 2 ulp of the torch reference's sqrt_rn."""
    eps = Float32(LIST_EPS)
    dcl = dd if dd > eps else eps
    dist = cute.math.sqrt(dcl, approx=True, ftz=True)
    return Float32(0.0) if dd <= eps else dist


@cute.jit
def _write_slot(
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    row_c: Int64,
    slot: Int32,
    r0: Float32,
    r1: Float32,
    r2: Float32,
    dd: Float32,
    j: Int32,
):
    if cutlass.const_expr(not NOSTORE):
        dist = _list_dist(dd)
        off = row_c + Int64(slot)
        fDisp[off * 3 + 0] = r0
        fDisp[off * 3 + 1] = r1
        fDisp[off * 3 + 2] = r2
        fDist[off] = dist
        fCol[off] = j


@cute.jit
def _tile_images(
    j: Int32,
    vj: Boolean,
    xj: Float32,
    yj: Float32,
    zj: Float32,
    lane: Int32,
    cnt: Int32,
    row_c: Int64,
    cap: Int32,
    rc2: Float32,
    px: Float32,
    py: Float32,
    pz: Float32,
    v00: Float32,
    v01: Float32,
    v02: Float32,
    v10: Float32,
    v11: Float32,
    v12: Float32,
    v20: Float32,
    v21: Float32,
    v22: Float32,
    m00: Float32,
    m01: Float32,
    m02: Float32,
    m10: Float32,
    m11: Float32,
    m12: Float32,
    m20: Float32,
    m21: Float32,
    m22: Float32,
    e00: Float32,
    e01: Float32,
    e02: Float32,
    e10: Float32,
    e11: Float32,
    e12: Float32,
    e20: Float32,
    e21: Float32,
    e22: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    nc0: Int32,
    nc1: Int32,
    nc2: Int32,
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
):
    """Multi-image rows: every image of one column tile (lane = column j, vj = same-sample real column) for the row, in shift-lexicographic order per column; returns the new row count."""
    nimg = Int32(0)
    b0 = Float32(0.0)
    b1 = Float32(0.0)
    b2 = Float32(0.0)
    lo0 = Int32(0)
    hi0 = Int32(-1)
    lo1 = Int32(0)
    hi1 = Int32(-1)
    lo2 = Int32(0)
    hi2 = Int32(-1)
    k0 = Float32(0.0)
    k1 = Float32(0.0)
    k2 = Float32(0.0)
    kd = Float32(0.0)
    if vj:
        d0 = _sub(px, xj)
        d1 = _sub(py, yj)
        d2 = _sub(pz, zj)
        f0 = _fma(d2, v20, _fma(d1, v10, _mul(d0, v00)))
        f1 = _fma(d2, v21, _fma(d1, v11, _mul(d0, v01)))
        f2 = _fma(d2, v22, _fma(d1, v12, _mul(d0, v02)))
        w0 = _fma(-cute.math.roundeven(f0), q0, f0)
        w1 = _fma(-cute.math.roundeven(f1), q1, f1)
        w2 = _fma(-cute.math.roundeven(f2), q2, f2)
        b0 = _fma(w2, m20, _fma(w1, m10, _mul(w0, m00)))
        b1 = _fma(w2, m21, _fma(w1, m11, _mul(w0, m01)))
        b2 = _fma(w2, m22, _fma(w1, m12, _mul(w0, m02)))
        lo0 = cute.math.max(Int32(cute.math.ceil(-R0 - w0)), -nc0)
        hi0 = cute.math.min(Int32(cute.math.floor(R0 - w0)), nc0)
        lo1 = cute.math.max(Int32(cute.math.ceil(-R1 - w1)), -nc1)
        hi1 = cute.math.min(Int32(cute.math.floor(R1 - w1)), nc1)
        lo2 = cute.math.max(Int32(cute.math.ceil(-R2 - w2)), -nc2)
        hi2 = cute.math.min(Int32(cute.math.floor(R2 - w2)), nc2)
        for n0 in cutlass.range(lo0, hi0 + 1):
            a0 = Float32(n0)
            for n1 in cutlass.range(lo1, hi1 + 1):
                a1 = Float32(n1)
                p0 = _fma(a1, e10, _mul(a0, e00))
                p1 = _fma(a1, e11, _mul(a0, e01))
                p2 = _fma(a1, e12, _mul(a0, e02))
                for n2 in cutlass.range(lo2, hi2 + 1):
                    a2 = Float32(n2)
                    r0 = _add(b0, _fma(a2, e20, p0))
                    r1 = _add(b1, _fma(a2, e21, p1))
                    r2 = _add(b2, _fma(a2, e22, p2))
                    dd = _add(_add(_mul(r0, r0), _mul(r2, r2)), _mul(r1, r1))
                    if dd < rc2:
                        if nimg == 0:
                            k0 = r0
                            k1 = r1
                            k2 = r2
                            kd = dd
                        nimg = nimg + 1
    if cute.arch.vote_any_sync(nimg > 1):
        incl = nimg
        for sft in cutlass.range_constexpr(5):
            off = 1 << sft
            y = cute.arch.shuffle_sync_up(incl, off)
            incl = incl + (y if lane >= off else Int32(0))
        slot = cnt + incl - nimg
        if nimg > 0:
            if slot < cap:
                _write_slot(fDisp, fDist, fCol, row_c, slot, k0, k1, k2, kd, j)
        if nimg > 1:
            kk = Int32(0)
            for n0 in cutlass.range(lo0, hi0 + 1):
                a0 = Float32(n0)
                for n1 in cutlass.range(lo1, hi1 + 1):
                    a1 = Float32(n1)
                    p0 = _fma(a1, e10, _mul(a0, e00))
                    p1 = _fma(a1, e11, _mul(a0, e01))
                    p2 = _fma(a1, e12, _mul(a0, e02))
                    for n2 in cutlass.range(lo2, hi2 + 1):
                        a2 = Float32(n2)
                        r0 = _add(b0, _fma(a2, e20, p0))
                        r1 = _add(b1, _fma(a2, e21, p1))
                        r2 = _add(b2, _fma(a2, e22, p2))
                        dd = _add(_add(_mul(r0, r0), _mul(r2, r2)), _mul(r1, r1))
                        if dd < rc2:
                            if kk > 0:
                                if slot + kk < cap:
                                    _write_slot(
                                        fDisp, fDist, fCol, row_c, slot + kk, r0, r1, r2, dd, j
                                    )
                            kk = kk + 1
        cnt = cnt + cute.arch.shuffle_sync(incl, 31)
    else:
        bm = cute.arch.vote_ballot_sync(nimg > 0)
        slot = cnt + cute.arch.popc(bm & cute.arch.lanemask_lt())
        if nimg > 0:
            if slot < cap:
                _write_slot(fDisp, fDist, fCol, row_c, slot, k0, k1, k2, kd, j)
        cnt = cnt + cute.arch.popc(bm)
    return cnt


@cute.jit
def _pad_range(
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    row_c: Int64,
    a: Int32,
    b: Int32,
    lane: Int32,
    far: Float32,
):
    """Padding slots [a, b) of the row (b % 4 == 0, 16-byte aligned rows): <= 3 head slots scalar, then 16-byte stores."""
    a4 = (a + 3) & (-4)
    a4 = a4 if a4 < b else b
    sh = a + lane
    if sh < a4:
        cute.arch.store(
            cute.make_ptr(
                Float32,
                fDist.iterator.toint() + (row_c + Int64(sh)) * 4,
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            far,
            cop="cs",
        )
        cute.arch.store(
            cute.make_ptr(
                Int32,
                fCol.iterator.toint() + (row_c + Int64(sh)) * 4,
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            Int32(0),
            cop="cs",
        )
    fh = a * 3 + lane
    if fh < a4 * 3:
        cute.arch.store(
            cute.make_ptr(
                Float32,
                fDisp.iterator.toint() + (row_c * 3 + Int64(fh)) * 4,
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            Float32(0.0),
            cop="cs",
        )
    far4 = cutlass.Vector.from_elements((far, far, far, far), dtype=Float32).ir_value()
    zf4 = cutlass.Vector.from_elements(
        (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)), dtype=Float32
    ).ir_value()
    zi4 = cutlass.Vector.from_elements(
        (Int32(0), Int32(0), Int32(0), Int32(0)), dtype=Int32
    ).ir_value()
    dist_base = fDist.iterator.toint() + (row_c + Int64(a4)) * 4
    col_base = fCol.iterator.toint() + (row_c + Int64(a4)) * 4
    nv = (b - a4) >> 2
    for v in cutlass.range(lane, nv, 32):
        o = Int64(v) * 16
        cute.arch.store(
            cute.make_ptr(Float32, dist_base + o, cute.AddressSpace.gmem, assumed_align=16),
            far4,
            cop="cs",
        )
        cute.arch.store(
            cute.make_ptr(Int32, col_base + o, cute.AddressSpace.gmem, assumed_align=16),
            zi4,
            cop="cs",
        )
    disp_base = fDisp.iterator.toint() + (row_c + Int64(a4)) * 12
    nv3 = ((b - a4) * 3) >> 2
    for v in cutlass.range(lane, nv3, 32):
        o = Int64(v) * 16
        cute.arch.store(
            cute.make_ptr(Float32, disp_base + o, cute.AddressSpace.gmem, assumed_align=16),
            zf4,
            cop="cs",
        )


@cute.jit
def _pad_bulk(
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    row_c: Int64,
    a: Int32,
    C: Int32,
    lane: Int32,
    far: Float32,
    sFar: cute.Tensor,
    sZero: cute.Tensor,
):
    a4 = (a + 3) & (-4)
    a4 = a4 if a4 < C else C
    sh = a + lane
    if sh < a4:
        fDist[row_c + Int64(sh)] = far
        fCol[row_c + Int64(sh)] = Int32(0)
    fh = a * 3 + lane
    if fh < a4 * 3:
        fDisp[row_c * 3 + Int64(fh)] = Float32(0.0)
    if lane == 0:
        db = fDisp.iterator.toint() + row_c * 12
        qb = fDist.iterator.toint() + row_c * 4
        cb = fCol.iterator.toint() + row_c * 4
        for s in cutlass.range(a4, C, CH):
            n = C - s
            n = n if n < CH else Int32(CH)
            prims.cp_async_bulk_global_shared_cta(
                cute.make_ptr(
                    Float32, db + Int64(s) * 12, cute.AddressSpace.gmem, assumed_align=16
                ),
                sZero.iterator,
                n * 12,
                l2_cache_hint=EVICT_FIRST,
            )
            prims.cp_async_bulk_global_shared_cta(
                cute.make_ptr(Float32, qb + Int64(s) * 4, cute.AddressSpace.gmem, assumed_align=16),
                sFar.iterator,
                n * 4,
                l2_cache_hint=EVICT_FIRST,
            )
            prims.cp_async_bulk_global_shared_cta(
                cute.make_ptr(Int32, cb + Int64(s) * 4, cute.AddressSpace.gmem, assumed_align=16),
                cute.recast_ptr(sZero.iterator, dtype=Int32),
                n * 4,
                l2_cache_hint=EVICT_FIRST,
            )
        prims.cp_async_bulk_commit_group()
        prims.cp_async_bulk_wait_group(0, read=True)


@cute.jit
def _load_col(colp_base: Int64, t: Int32, lane: Int32, N: Int32):
    """The lane's packed column record of tile t (index clamped into the pack; validity is checked by the caller)."""
    j = t * TILE + lane
    jc = j if j < N else N - 1
    jc = jc if jc > 0 else Int32(0)
    vi = cute.arch.load(
        cute.make_ptr(Int32, colp_base + Int64(jc) * 16, cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Vector[Int32, 4].mlir_type,
    )
    v = cutlass.Vector(vi, dtype=Int32)
    vf = v.bitcast(Float32)
    return vf[0], vf[1], vf[2], v[3]


@cute.jit
def _cta_scan(v: Int32, sRed: cute.Tensor, lane: Int32, w: Int32, nw: cutlass.Constexpr):
    """CTA-wide exclusive prefix of v over threads (thread order) and the total."""
    incl = v
    for sft in cutlass.range_constexpr(5):
        off = 1 << sft
        y = cute.arch.shuffle_sync_up(incl, off)
        incl = incl + (y if lane >= off else Int32(0))
    if lane == 31:
        sRed[w] = incl
    cute.arch.sync_threads()
    pre = Int32(0)
    tot = Int32(0)
    for k in cutlass.range_constexpr(nw):
        tk = sRed[k]
        pre = pre + (tk if k < w else Int32(0))
        tot = tot + tk
    cute.arch.sync_threads()
    return pre + incl - v, tot


@cute.kernel
def _zero_kernel(fCnt: cute.Tensor, H: Int32):
    """Zero 16 counters per thread with aligned vector stores; first launch, with the column pass PDL-dependent."""
    _gdc_launch()
    bx, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    base = fCnt.iterator.toint() + (Int64(bx) * 4096 + Int64(tid) * 4) * 4
    z = cutlass.Vector.from_elements(
        (Int32(0), Int32(0), Int32(0), Int32(0)), dtype=Int32
    ).ir_value()
    for k in cutlass.range_constexpr(4):
        cute.arch.store(
            cute.make_ptr(Int32, base + k * 4096, cute.AddressSpace.gmem, assumed_align=16), z
        )


@cute.kernel
def _col_kernel(
    fPos: cute.Tensor,
    fInv: cute.Tensor,
    fPbc: cute.Tensor,
    fAmask: cute.Tensor,
    fSid: cute.Tensor,
    fWs: cute.Tensor,
    fCnt: cute.Tensor,
    N: Int32,
    NT: Int32,
    Hm1: Int32,
    wb: Float32,
    off_trec: Int64,
    off_pb: Int64,
):
    """One warp per 32-column tile: packed columns, tile record, (tile, bucket) pairs counted per bucket."""
    _gdc_launch()
    bx, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    w = cute.arch.warp_idx()
    t = bx * CW + w
    ws_addr = fWs.iterator.toint()
    if t < NT:
        j = t * TILE + lane
        jl = Int64(j)
        j0 = Int64(t) * TILE
        wv0 = Float32(0.0)
        if lane < 9:
            wv0 = fInv[j0 * 9 + Int64(lane)]
        else:
            if lane < 12:
                wv0 = fPbc[j0 * 3 + Int64(lane - 9)]
        x = Float32(0.0)
        y = Float32(0.0)
        z = Float32(0.0)
        s = Int32(-1)
        valid = Boolean(False)
        if j < N:
            s = fSid[jl]
            am = fAmask[jl]
            valid = (am == 1) & (s >= 0)
            x = fPos[jl * 3 + 0]
            y = fPos[jl * 3 + 1]
            z = fPos[jl * 3 + 2]
            key = s if valid else Int32(-1)
            kf = cutlass.Vector.from_elements((key,), dtype=Int32).bitcast(Float32)[0]
            rec = cutlass.Vector.from_elements((x, y, z, kf), dtype=Float32).ir_value()
            cute.arch.store(
                cute.make_ptr(Float32, ws_addr + jl * 16, cute.AddressSpace.gmem, assumed_align=16),
                rec,
            )
        vm = cute.arch.vote_ballot_sync(valid)
        f0 = Float32(0.0)
        f1 = Float32(0.0)
        f2 = Float32(0.0)
        h = Int32(-1)
        if vm != 0:
            rl = cute.arch.popc((vm & (Int32(0) - vm)) - 1)
            s_rep = cute.arch.shuffle_sync(s, rl)
            jr = Int64(t * TILE + rl)
            wv = wv0
            if rl != 0:
                if lane < 9:
                    wv = fInv[jr * 9 + Int64(lane)]
                else:
                    if lane < 12:
                        wv = fPbc[jr * 3 + Int64(lane - 9)]
            v00 = cute.arch.shuffle_sync(wv, 0)
            v01 = cute.arch.shuffle_sync(wv, 1)
            v02 = cute.arch.shuffle_sync(wv, 2)
            v10 = cute.arch.shuffle_sync(wv, 3)
            v11 = cute.arch.shuffle_sync(wv, 4)
            v12 = cute.arch.shuffle_sync(wv, 5)
            v20 = cute.arch.shuffle_sync(wv, 6)
            v21 = cute.arch.shuffle_sync(wv, 7)
            v22 = cute.arch.shuffle_sync(wv, 8)
            q0 = cute.arch.shuffle_sync(wv, 9)
            q1 = cute.arch.shuffle_sync(wv, 10)
            q2 = cute.arch.shuffle_sync(wv, 11)
            if valid & (s != s_rep):
                v00 = fInv[jl * 9 + 0]
                v01 = fInv[jl * 9 + 1]
                v02 = fInv[jl * 9 + 2]
                v10 = fInv[jl * 9 + 3]
                v11 = fInv[jl * 9 + 4]
                v12 = fInv[jl * 9 + 5]
                v20 = fInv[jl * 9 + 6]
                v21 = fInv[jl * 9 + 7]
                v22 = fInv[jl * 9 + 8]
                q0 = fPbc[jl * 3 + 0]
                q1 = fPbc[jl * 3 + 1]
                q2 = fPbc[jl * 3 + 2]
            c0, c1, c2, g0, g1, g2, f0, f1, f2 = _bin_cell(
                x, y, z, v00, v01, v02, v10, v11, v12, v20, v21, v22, q0, q1, q2, wb
            )
            if valid:
                h = _bucket(s, c0, c1, c2, Hm1)
        _tile_record(lane, valid, f0, f1, f2, s, ws_addr + (off_trec + Int64(t) * REC) * 4)
        same = Int32(cute.arch.match_sync(0xFFFFFFFF, h, "any"))
        emit = (h >= 0) & ((same & cute.arch.lanemask_lt()) == 0)
        _gdc_wait()
        if emit:
            old = cute.arch.atomic_exch(fCnt.iterator + h, j + 1, scope="gpu")
            fWs[off_pb + jl] = old


@cute.jit
def _cand(
    sL: cute.Tensor,
    lbase: Int32,
    k: Int32,
    nl: Int32,
    mixed: Boolean,
    ws_addr: Int64,
    s_i: Int32,
    stride: cutlass.Constexpr,
    skey: cutlass.Constexpr,
    dirn: Int32 = 1,
):
    """Candidate k of a list (SoA x | y | z | j [| key] with the given stride): (j, valid, x, y, z)."""
    xj = Float32(0.0)
    yj = Float32(0.0)
    zj = Float32(0.0)
    j = Int32(0)
    vj = Boolean(False)
    if k < nl:
        p = lbase + dirn * k
        if cutlass.const_expr(skey):
            xj = sL[p]
            yj = sL[p + stride]
            zj = sL[p + 2 * stride]
            j = cutlass.Vector.from_elements((sL[p + 3 * stride],), dtype=Float32).bitcast(Int32)[0]
        else:
            pa = lbase + dirn * k * 4
            a = sL.iterator.toint() + Int64(pa) * 4
            vi = cute.arch.load(
                cute.make_ptr(Int32, a, cute.AddressSpace.smem, assumed_align=16),
                cutlass.Vector[Int32, 4].mlir_type,
            )
            vv = cutlass.Vector(vi, dtype=Int32)
            vf = vv.bitcast(Float32)
            xj = vf[0]
            yj = vf[1]
            zj = vf[2]
            j = vv[3]
        vj = Boolean(True)
        if cutlass.const_expr(skey):
            vj = (
                cutlass.Vector.from_elements((sL[p + 4 * stride],), dtype=Float32).bitcast(Int32)[0]
                == s_i
            )
        elif mixed:
            kj = cute.arch.load(
                cute.make_ptr(
                    Int32, ws_addr + Int64(j) * 16 + 12, cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32,
            )
            vj = kj == s_i
    return j, vj, xj, yj, zj


@cute.jit
def _single_r(
    px: Float32,
    py: Float32,
    pz: Float32,
    xj: Float32,
    yj: Float32,
    zj: Float32,
    v00: Float32,
    v01: Float32,
    v02: Float32,
    v10: Float32,
    v11: Float32,
    v12: Float32,
    v20: Float32,
    v21: Float32,
    v22: Float32,
    m00: Float32,
    m01: Float32,
    m02: Float32,
    m10: Float32,
    m11: Float32,
    m12: Float32,
    m20: Float32,
    m21: Float32,
    m22: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    gen: Boolean,
):
    """Pinned r = b (shift 0) and d2 of one pair."""
    d0 = _sub(px, xj)
    d1 = _sub(py, yj)
    d2 = _sub(pz, zj)
    b0 = d0
    b1 = d1
    b2 = d2
    if gen:
        f0 = _fma(d2, v20, _fma(d1, v10, _mul(d0, v00)))
        f1 = _fma(d2, v21, _fma(d1, v11, _mul(d0, v01)))
        f2 = _fma(d2, v22, _fma(d1, v12, _mul(d0, v02)))
        w0 = _fma(-cute.math.roundeven(f0), q0, f0)
        w1 = _fma(-cute.math.roundeven(f1), q1, f1)
        w2 = _fma(-cute.math.roundeven(f2), q2, f2)
        b0 = _fma(w2, m20, _fma(w1, m10, _mul(w0, m00)))
        b1 = _fma(w2, m21, _fma(w1, m11, _mul(w0, m01)))
        b2 = _fma(w2, m22, _fma(w1, m12, _mul(w0, m02)))
    dd = _add(_add(_mul(b0, b0), _mul(b2, b2)), _mul(b1, b1))
    return b0, b1, b2, dd


@cute.jit
def _single_rc(
    px: Float32,
    py: Float32,
    pz: Float32,
    xj: Float32,
    yj: Float32,
    zj: Float32,
    v00: Float32,
    v01: Float32,
    v02: Float32,
    v10: Float32,
    v11: Float32,
    v12: Float32,
    v20: Float32,
    v21: Float32,
    v22: Float32,
    m00: Float32,
    m01: Float32,
    m02: Float32,
    m10: Float32,
    m11: Float32,
    m12: Float32,
    m20: Float32,
    m21: Float32,
    m22: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    gen: cutlass.Constexpr,
):
    """_single_r with the cell class resolved at compile time (no predicated-off arithmetic in the walk loop)."""
    d0 = _sub(px, xj)
    d1 = _sub(py, yj)
    d2 = _sub(pz, zj)
    b0 = d0
    b1 = d1
    b2 = d2
    if cutlass.const_expr(gen):
        f0 = _fma(d2, v20, _fma(d1, v10, _mul(d0, v00)))
        f1 = _fma(d2, v21, _fma(d1, v11, _mul(d0, v01)))
        f2 = _fma(d2, v22, _fma(d1, v12, _mul(d0, v02)))
        w0 = _fma(-cute.math.roundeven(f0), q0, f0)
        w1 = _fma(-cute.math.roundeven(f1), q1, f1)
        w2 = _fma(-cute.math.roundeven(f2), q2, f2)
        b0 = _fma(w2, m20, _fma(w1, m10, _mul(w0, m00)))
        b1 = _fma(w2, m21, _fma(w1, m11, _mul(w0, m01)))
        b2 = _fma(w2, m22, _fma(w1, m12, _mul(w0, m02)))
    dd = _add(_add(_mul(b0, b0), _mul(b2, b2)), _mul(b1, b1))
    return b0, b1, b2, dd


@cute.jit
def _cand_fast2(
    sL: cute.Tensor,
    lbase: Int32,
    dirn: Int32,
    k: Int32,
    ws_addr: Int64,
    s_i: Int32,
    stride: cutlass.Constexpr,
    mixed: cutlass.Constexpr,
):
    """_cand_fast with the sample check resolved at compile time."""
    p = lbase + dirn * k * 4
    a = sL.iterator.toint() + Int64(p) * 4
    vi = cute.arch.load(
        cute.make_ptr(Int32, a, cute.AddressSpace.smem, assumed_align=16),
        cutlass.Vector[Int32, 4].mlir_type,
    )
    vv = cutlass.Vector(vi, dtype=Int32)
    vf = vv.bitcast(Float32)
    xj = vf[0]
    yj = vf[1]
    zj = vf[2]
    j = vv[3] & Int32(INT_MAX)
    vj = Boolean(True)
    if cutlass.const_expr(mixed):
        kj = cute.arch.load(
            cute.make_ptr(
                Int32, ws_addr + Int64(j) * 16 + 12, cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32,
        )
        vj = kj == s_i
    return j, vj, xj, yj, zj


@cute.jit
def _walk_single_fast(
    sL: cute.Tensor,
    lbase: Int32,
    dirn: Int32,
    nl: Int32,
    ws_addr: Int64,
    s_i: Int32,
    px: Float32,
    py: Float32,
    pz: Float32,
    v00: Float32,
    v01: Float32,
    v02: Float32,
    v10: Float32,
    v11: Float32,
    v12: Float32,
    v20: Float32,
    v21: Float32,
    v22: Float32,
    m00: Float32,
    m01: Float32,
    m02: Float32,
    m10: Float32,
    m11: Float32,
    m12: Float32,
    m20: Float32,
    m21: Float32,
    m22: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    rc2: Float32,
    C: Int32,
    cnt0: Int32,
    dB: Int64,
    qB: Int64,
    cB: Int64,
    lane: Int32,
    stride: cutlass.Constexpr,
    gen: cutlass.Constexpr,
    mixed: cutlass.Constexpr,
):
    """Single-image walk over a NaN-padded list: two candidate batches per step (independent arithmetic chains), placed in order (batch A, then batch B)."""
    cnt = cnt0
    ltm = cute.arch.lanemask_lt()
    nl32 = (nl + 31) & Int32(-32)
    n64 = nl32 & Int32(-64)
    for b in cutlass.range(0, n64, 64):
        ja, va, xa, ya, za = _cand_fast2(sL, lbase, dirn, b + lane, ws_addr, s_i, stride, mixed)
        jb, vb, xb, yb, zb = _cand_fast2(
            sL, lbase, dirn, b + 32 + lane, ws_addr, s_i, stride, mixed
        )
        ra0, ra1, ra2, dda = _single_rc(
            px,
            py,
            pz,
            xa,
            ya,
            za,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            gen,
        )
        rb0, rb1, rb2, ddb = _single_rc(
            px,
            py,
            pz,
            xb,
            yb,
            zb,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            gen,
        )
        cnt = _place_fast(va & (dda < rc2), cnt, C, ra0, ra1, ra2, dda, ja, dB, qB, cB, ltm)
        cnt = _place_fast(vb & (ddb < rc2), cnt, C, rb0, rb1, rb2, ddb, jb, dB, qB, cB, ltm)
    if n64 < nl32:
        jt, vt, xt, yt, zt = _cand_fast2(sL, lbase, dirn, n64 + lane, ws_addr, s_i, stride, mixed)
        rt0, rt1, rt2, ddt = _single_rc(
            px,
            py,
            pz,
            xt,
            yt,
            zt,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            gen,
        )
        cnt = _place_fast(vt & (ddt < rc2), cnt, C, rt0, rt1, rt2, ddt, jt, dB, qB, cB, ltm)
    return cnt


@cute.jit
def _pair_loop(
    sL: cute.Tensor,
    lbase: Int32,
    dirn: Int32,
    nl: Int32,
    pxa: Float32,
    pya: Float32,
    pza: Float32,
    pxb: Float32,
    pyb: Float32,
    pzb: Float32,
    v00: Float32,
    v01: Float32,
    v02: Float32,
    v10: Float32,
    v11: Float32,
    v12: Float32,
    v20: Float32,
    v21: Float32,
    v22: Float32,
    m00: Float32,
    m01: Float32,
    m02: Float32,
    m10: Float32,
    m11: Float32,
    m12: Float32,
    m20: Float32,
    m21: Float32,
    m22: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    rc2: Float32,
    C: Int32,
    cnta0: Int32,
    cntb0: Int32,
    dBa: Int64,
    qBa: Int64,
    cBa: Int64,
    dBb: Int64,
    qBb: Int64,
    cBb: Int64,
    lane: Int32,
    stride: cutlass.Constexpr,
    gen: cutlass.Constexpr,
):
    """Walk two rows over one single-sample, single-image list, sharing each candidate load."""
    cnta = cnta0
    cntb = cntb0
    ltm = cute.arch.lanemask_lt()
    nl32 = (nl + 31) & Int32(-32)
    n96 = (nl32 // 96) * 96
    for b in cutlass.range(0, n96, 96):
        cs = []
        for q in cutlass.range_constexpr(3):
            cs.append(  # noqa: PERF401
                _cand_fast2(sL, lbase, dirn, b + q * 32 + lane, Int64(0), Int32(0), stride, False)
            )  # noqa: PERF401
        ra = []
        for q in cutlass.range_constexpr(3):
            ra.append(  # noqa: PERF401
                _single_rc(
                    pxa,
                    pya,
                    pza,
                    cs[q][2],
                    cs[q][3],
                    cs[q][4],  # noqa: PERF401
                    v00,
                    v01,
                    v02,
                    v10,
                    v11,
                    v12,
                    v20,
                    v21,
                    v22,
                    m00,
                    m01,
                    m02,
                    m10,
                    m11,
                    m12,
                    m20,
                    m21,
                    m22,
                    q0,
                    q1,
                    q2,
                    gen,
                )
            )
        for q in cutlass.range_constexpr(3):
            cnta = _place_fast(
                ra[q][3] < rc2,
                cnta,
                C,
                ra[q][0],
                ra[q][1],
                ra[q][2],
                ra[q][3],
                cs[q][0],
                dBa,
                qBa,
                cBa,
                ltm,
            )
        rb = []
        for q in cutlass.range_constexpr(3):
            rb.append(  # noqa: PERF401
                _single_rc(
                    pxb,
                    pyb,
                    pzb,
                    cs[q][2],
                    cs[q][3],
                    cs[q][4],  # noqa: PERF401
                    v00,
                    v01,
                    v02,
                    v10,
                    v11,
                    v12,
                    v20,
                    v21,
                    v22,
                    m00,
                    m01,
                    m02,
                    m10,
                    m11,
                    m12,
                    m20,
                    m21,
                    m22,
                    q0,
                    q1,
                    q2,
                    gen,
                )
            )
        for q in cutlass.range_constexpr(3):
            cntb = _place_fast(
                rb[q][3] < rc2,
                cntb,
                C,
                rb[q][0],
                rb[q][1],
                rb[q][2],
                rb[q][3],
                cs[q][0],
                dBb,
                qBb,
                cBb,
                ltm,
            )
    for b in cutlass.range(n96, nl32, 32):
        j, vj, xj, yj, zj = _cand_fast2(
            sL, lbase, dirn, b + lane, Int64(0), Int32(0), stride, False
        )
        ra0, ra1, ra2, dda = _single_rc(
            pxa,
            pya,
            pza,
            xj,
            yj,
            zj,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            gen,
        )
        rb0, rb1, rb2, ddb = _single_rc(
            pxb,
            pyb,
            pzb,
            xj,
            yj,
            zj,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            gen,
        )
        cnta = _place_fast(dda < rc2, cnta, C, ra0, ra1, ra2, dda, j, dBa, qBa, cBa, ltm)
        cntb = _place_fast(ddb < rc2, cntb, C, rb0, rb1, rb2, ddb, j, dBb, qBb, cBb, ltm)
    return cnta, cntb


@cute.jit
def _walk_pair(
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    sL: cute.Tensor,
    lbase: Int32,
    dirn: Int32,
    nl: Int32,
    sW: cute.Tensor,
    wb: Int32,
    pxa: Float32,
    pya: Float32,
    pza: Float32,
    pxb: Float32,
    pyb: Float32,
    pzb: Float32,
    row_ca: Int64,
    row_cb: Int64,
    cnta0: Int32,
    cntb0: Int32,
    lane: Int32,
    C: Int32,
    rc2: Float32,
    stride: cutlass.Constexpr,
):
    v00 = sW[wb + 12]
    v01 = sW[wb + 13]
    v02 = sW[wb + 14]
    v10 = sW[wb + 15]
    v11 = sW[wb + 16]
    v12 = sW[wb + 17]
    v20 = sW[wb + 18]
    v21 = sW[wb + 19]
    v22 = sW[wb + 20]
    q0 = sW[wb + 21]
    q1 = sW[wb + 22]
    q2 = sW[wb + 23]
    m00 = sW[wb + 29]
    m01 = sW[wb + 30]
    m02 = sW[wb + 31]
    m10 = sW[wb + 32]
    m11 = sW[wb + 33]
    m12 = sW[wb + 34]
    m20 = sW[wb + 35]
    m21 = sW[wb + 36]
    m22 = sW[wb + 37]
    gen = sW[wb + 42] != Float32(0.0)
    dBa = fDisp.iterator.toint() + row_ca * 12
    qBa = fDist.iterator.toint() + row_ca * 4
    cBa = fCol.iterator.toint() + row_ca * 4
    dBb = fDisp.iterator.toint() + row_cb * 12
    qBb = fDist.iterator.toint() + row_cb * 4
    cBb = fCol.iterator.toint() + row_cb * 4
    cnta = cnta0
    cntb = cntb0
    if gen:
        cnta, cntb = _pair_loop(
            sL,
            lbase,
            dirn,
            nl,
            pxa,
            pya,
            pza,
            pxb,
            pyb,
            pzb,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            rc2,
            C,
            cnta,
            cntb,
            dBa,
            qBa,
            cBa,
            dBb,
            qBb,
            cBb,
            lane,
            stride,
            True,
        )
    else:
        cnta, cntb = _pair_loop(
            sL,
            lbase,
            dirn,
            nl,
            pxa,
            pya,
            pza,
            pxb,
            pyb,
            pzb,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            rc2,
            C,
            cnta,
            cntb,
            dBa,
            qBa,
            cBa,
            dBb,
            qBb,
            cBb,
            lane,
            stride,
            False,
        )
    return cnta, cntb


@cute.jit
def _write_slot_fast(
    dB: Int64,
    qB: Int64,
    cB: Int64,
    slot: Int32,
    r0: Float32,
    r1: Float32,
    r2: Float32,
    dd: Float32,
    j: Int32,
):
    """One live slot through precomputed row base addresses (bytes); dist = ``_list_dist`` (sqrt_rn, 0 for the self image)."""
    dist = _list_dist(dd)
    o = Int64(slot)
    cute.arch.store(
        cute.make_ptr(Float32, dB + o * 12, cute.AddressSpace.gmem, assumed_align=4), r0, cop="cs"
    )
    cute.arch.store(
        cute.make_ptr(Float32, dB + o * 12 + 4, cute.AddressSpace.gmem, assumed_align=4),
        r1,
        cop="cs",
    )
    cute.arch.store(
        cute.make_ptr(Float32, dB + o * 12 + 8, cute.AddressSpace.gmem, assumed_align=4),
        r2,
        cop="cs",
    )
    cute.arch.store(
        cute.make_ptr(Float32, qB + o * 4, cute.AddressSpace.gmem, assumed_align=4), dist, cop="cs"
    )
    cute.arch.store(
        cute.make_ptr(Int32, cB + o * 4, cute.AddressSpace.gmem, assumed_align=4), j, cop="cs"
    )


@cute.jit
def _place_fast(
    keep: Boolean,
    cnt: Int32,
    cap: Int32,
    r0: Float32,
    r1: Float32,
    r2: Float32,
    dd: Float32,
    j: Int32,
    dB: Int64,
    qB: Int64,
    cB: Int64,
    ltm: Int32,
):
    """_place through precomputed row base addresses (ltm = the lane's lanemask_lt, read once per row)."""
    bm = cute.arch.vote_ballot_sync(keep)
    slot = cnt + cute.arch.popc(bm & ltm)
    if keep & (slot < cap):
        _write_slot_fast(dB, qB, cB, slot, r0, r1, r2, dd, j)
    return cnt + cute.arch.popc(bm)


@cute.jit
def _cand_fast(
    sL: cute.Tensor,
    lbase: Int32,
    dirn: Int32,
    k: Int32,
    mixed: Boolean,
    ws_addr: Int64,
    s_i: Int32,
    stride: cutlass.Constexpr,
):
    """Candidate k of a NaN-padded list (no bounds check: entries past the list hold x = NaN, j = 0, which never pass d2 < rc2)."""
    p = lbase + dirn * k
    xj = sL[p]
    yj = sL[p + stride]
    zj = sL[p + 2 * stride]
    j = cutlass.Vector.from_elements((sL[p + 3 * stride],), dtype=Float32).bitcast(Int32)[
        0
    ] & Int32(INT_MAX)
    vj = Boolean(True)
    if mixed:
        kj = cute.arch.load(
            cute.make_ptr(
                Int32, ws_addr + Int64(j) * 16 + 12, cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32,
        )
        vj = kj == s_i
    return j, vj, xj, yj, zj


@cute.jit
def _place(
    keep: Boolean,
    cnt: Int32,
    row_c: Int64,
    cap: Int32,
    r0: Float32,
    r1: Float32,
    r2: Float32,
    dd: Float32,
    j: Int32,
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
):
    """Ballot / popc placement of a batch with <= 1 image per lane at the row's running count; returns the count."""
    bm = cute.arch.vote_ballot_sync(keep)
    if bm != 0:
        slot = cnt + cute.arch.popc(bm & cute.arch.lanemask_lt())
        if keep & (slot < cap):
            _write_slot(fDisp, fDist, fCol, row_c, slot, r0, r1, r2, dd, j)
        cnt = cnt + cute.arch.popc(bm)
    return cnt


@cute.jit
def _group_pt_ok2(sW: cute.Tensor, wb: Int32, s0: Float32, s1: Float32, s2: Float32):
    """Point (fractional s) within reach of box A / box B of the row group: (ok_a, ok_b)."""
    q0 = sW[wb + 21]
    q1 = sW[wb + 22]
    q2 = sW[wb + 23]
    R0 = sW[wb + 24]
    R1 = sW[wb + 25]
    R2 = sW[wb + 26]
    rr2 = sW[wb + 27]
    lam = sW[wb + 28]
    oa = _box_ok(
        s0,
        s1,
        s2,
        sW[wb + 0],
        sW[wb + 1],
        sW[wb + 2],
        sW[wb + 3],
        sW[wb + 4],
        sW[wb + 5],
        q0,
        q1,
        q2,
        R0,
        R1,
        R2,
        rr2,
        lam,
    )
    ob = _box_ok(
        s0,
        s1,
        s2,
        sW[wb + 6],
        sW[wb + 7],
        sW[wb + 8],
        sW[wb + 9],
        sW[wb + 10],
        sW[wb + 11],
        q0,
        q1,
        q2,
        R0,
        R1,
        R2,
        rr2,
        lam,
    )
    return oa, ob


@cute.jit
def _pt_ok2_regs(
    s0: Float32,
    s1: Float32,
    s2: Float32,
    a0: Float32,
    a1: Float32,
    a2: Float32,
    aw0: Float32,
    aw1: Float32,
    aw2: Float32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    cw0: Float32,
    cw1: Float32,
    cw2: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    rr2: Float32,
    lam: Float32,
):
    """_group_pt_ok2 with the group geometry already in registers."""
    oa = _box_ok(s0, s1, s2, a0, a1, a2, aw0, aw1, aw2, q0, q1, q2, R0, R1, R2, rr2, lam)
    ob = _box_ok(s0, s1, s2, c0, c1, c2, cw0, cw1, cw2, q0, q1, q2, R0, R1, R2, rr2, lam)
    return oa, ob


@cute.jit
def _group_rec_ok(
    sW: cute.Tensor,
    wb: Int32,
    s_w: Int32,
    smin: Int32,
    smax: Int32,
    c0x: Float32,
    c0y: Float32,
    c0z: Float32,
    w0x: Float32,
    w0y: Float32,
    w0z: Float32,
    c1x: Float32,
    c1y: Float32,
    c1z: Float32,
    w1x: Float32,
    w1y: Float32,
    w1z: Float32,
):
    """Conservative test of a tile record (two boxes, sid range) against the two boxes of a row group: for any row / column pair |f_i - s_j - m| >= |c - c_t - m| - (W + W_t), so the point test of _box_ok with the summed half-widths never drops a pair that can give an image."""
    q0 = sW[wb + 21]
    q1 = sW[wb + 22]
    q2 = sW[wb + 23]
    R0 = sW[wb + 24]
    R1 = sW[wb + 25]
    R2 = sW[wb + 26]
    rr2 = sW[wb + 27]
    lam = sW[wb + 28]
    ok = smin != smax
    for gbx in cutlass.range_constexpr(2):
        o = 6 * gbx
        c0 = sW[wb + o + 0]
        c1 = sW[wb + o + 1]
        c2 = sW[wb + o + 2]
        W0 = sW[wb + o + 3]
        W1 = sW[wb + o + 4]
        W2 = sW[wb + o + 5]
        ok = ok | _box_ok(
            c0,
            c1,
            c2,
            c0x,
            c0y,
            c0z,
            w0x + W0,
            w0y + W1,
            w0z + W2,
            q0,
            q1,
            q2,
            R0,
            R1,
            R2,
            rr2,
            lam,
        )
        ok = ok | _box_ok(
            c0,
            c1,
            c2,
            c1x,
            c1y,
            c1z,
            w1x + W0,
            w1y + W1,
            w1z + W2,
            q0,
            q1,
            q2,
            R0,
            R1,
            R2,
            rr2,
            lam,
        )
    return (smin <= s_w) & (s_w <= smax) & ok


@cute.jit
def _build_lists(
    sGM: cute.Tensor,
    sT: cute.Tensor,
    sL: cute.Tensor,
    ws_addr: Int64,
    N: Int32,
    w: Int32,
    lane: Int32,
    lbase: Int32,
    m: Int32,
    ktile0: Int32,
    single: Boolean,
    wsmin: Int32,
    fv00: Float32,
    fv01: Float32,
    fv02: Float32,
    fv10: Float32,
    fv11: Float32,
    fv12: Float32,
    fv20: Float32,
    fv21: Float32,
    fv22: Float32,
    gA0: Float32,
    gA1: Float32,
    gA2: Float32,
    gAw0: Float32,
    gAw1: Float32,
    gAw2: Float32,
    gB0: Float32,
    gB1: Float32,
    gB2: Float32,
    gBw0: Float32,
    gBw1: Float32,
    gBw2: Float32,
    gq0: Float32,
    gq1: Float32,
    gq2: Float32,
    gR0: Float32,
    gR1: Float32,
    gR2: Float32,
    grr2: Float32,
    glam: Float32,
):
    """One build chunk of the warp's group: the columns of its surviving tiles (from ktile0, ascending) near either of its two boxes (fractional box tests), appended to its list (up from slot 0) until the pool is full."""
    ltm = cute.arch.lanemask_lt()
    cntL = Int32(0)
    stop = Int32(0)
    ktile = ktile0
    wi = ktile >> 5
    while (wi * 32 < m) & (stop == 0):
        kb = wi * 32
        msk = sGM[w * GMW + wi]
        if wi == (ktile >> 5):
            msk = msk & ~((Int32(1) << (ktile & 31)) - 1)
        while (msk != 0) & (stop == 0):
            mm = msk
            tks = []
            kqs = []
            lbs = []
            for q in cutlass.range_constexpr(UNR):
                lbq = mm & (Int32(0) - mm)
                hasq = mm != 0
                kqq = kb + cute.arch.popc(lbq - 1)
                kqq = kqq if hasq else kb
                tqq = sT[kqq]
                tks.append(tqq if hasq else Int32(-1))
                kqs.append(kqq)
                lbs.append(lbq)
                mm = mm ^ lbq
            cols = [_load_col(ws_addr, tks[q], lane, N) for q in range(UNR)]
            room = cntL + 32 * UNR <= WL
            if room:
                for q in cutlass.range_constexpr(UNR):
                    xq, yq, zq, kyq = cols[q]
                    jq = tks[q] * TILE + lane
                    keep = (jq < N) & (kyq >= 0) & (tks[q] >= 0)
                    if single:
                        keep = keep & (kyq == wsmin)
                        if keep:
                            s0 = xq * fv00 + yq * fv10 + zq * fv20
                            s1 = xq * fv01 + yq * fv11 + zq * fv21
                            s2 = xq * fv02 + yq * fv12 + zq * fv22
                            oka_, okb_ = _pt_ok2_regs(
                                s0,
                                s1,
                                s2,
                                gA0,
                                gA1,
                                gA2,
                                gAw0,
                                gAw1,
                                gAw2,
                                gB0,
                                gB1,
                                gB2,
                                gBw0,
                                gBw1,
                                gBw2,
                                gq0,
                                gq1,
                                gq2,
                                gR0,
                                gR1,
                                gR2,
                                grr2,
                                glam,
                            )
                            keep = oka_ | okb_
                    cmk = cute.arch.vote_ballot_sync(keep)
                    nk = cute.arch.popc(cmk)
                    jf = cutlass.Vector.from_elements((jq,), dtype=Int32).bitcast(Float32)[0]
                    ent = cutlass.Vector.from_elements((xq, yq, zq, jf), dtype=Float32).ir_value()
                    if keep:
                        pl = lbase + 4 * (cntL + cute.arch.popc(cmk & ltm))
                        cute.arch.store(
                            cute.make_ptr(
                                Float32,
                                sL.iterator.toint() + Int64(pl) * 4,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            ent,
                        )
                    cntL = cntL + nk
                    msk = msk ^ lbs[q]
            else:
                for q in cutlass.range_constexpr(UNR):
                    if (tks[q] >= 0) & (stop == 0):
                        xq, yq, zq, kyq = cols[q]
                        jq = tks[q] * TILE + lane
                        keep = (jq < N) & (kyq >= 0)
                        if single:
                            keep = keep & (kyq == wsmin)
                            if keep:
                                s0 = xq * fv00 + yq * fv10 + zq * fv20
                                s1 = xq * fv01 + yq * fv11 + zq * fv21
                                s2 = xq * fv02 + yq * fv12 + zq * fv22
                                oka_, okb_ = _pt_ok2_regs(
                                    s0,
                                    s1,
                                    s2,
                                    gA0,
                                    gA1,
                                    gA2,
                                    gAw0,
                                    gAw1,
                                    gAw2,
                                    gB0,
                                    gB1,
                                    gB2,
                                    gBw0,
                                    gBw1,
                                    gBw2,
                                    gq0,
                                    gq1,
                                    gq2,
                                    gR0,
                                    gR1,
                                    gR2,
                                    grr2,
                                    glam,
                                )
                                keep = oka_ | okb_
                        cmk = cute.arch.vote_ballot_sync(keep)
                        nk = cute.arch.popc(cmk)
                        over = cntL + nk > WL
                        if over:
                            stop = Int32(1)
                            ktile = kqs[q]
                        else:
                            jf = cutlass.Vector.from_elements((jq,), dtype=Int32).bitcast(Float32)[
                                0
                            ]
                            ent = cutlass.Vector.from_elements(
                                (xq, yq, zq, jf), dtype=Float32
                            ).ir_value()
                            if keep:
                                pl = lbase + 4 * (cntL + cute.arch.popc(cmk & ltm))
                                cute.arch.store(
                                    cute.make_ptr(
                                        Float32,
                                        sL.iterator.toint() + Int64(pl) * 4,
                                        cute.AddressSpace.smem,
                                        assumed_align=16,
                                    ),
                                    ent,
                                )
                            cntL = cntL + nk
                            msk = msk ^ lbs[q]
        if stop == 0:
            wi = wi + 1
    return cntL, stop, ktile


@cute.jit
def _walk_list(
    fPos: cute.Tensor,
    fCell: cute.Tensor,
    fInv: cute.Tensor,
    fPbc: cute.Tensor,
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    fWs: cute.Tensor,
    sL: cute.Tensor,
    lbase: Int32,
    dirn: Int32,
    nl: Int32,
    il: Int64,
    s_i: Int32,
    mixed: Boolean,
    sW: cute.Tensor,
    wb: Int32,
    row_c: Int64,
    cnt0: Int32,
    lane: Int32,
    C: Int32,
    rc: Float32,
    rc2: Float32,
    px: Float32,
    py: Float32,
    pz: Float32,
    stride: cutlass.Constexpr = WL,
    skey: cutlass.Constexpr = False,
):
    """The row's images over the warp's candidate list (nl columns, SoA x | y | z | j at sL[lbase + {0, 1, 2, 3} WL + k], ascending j); returns the running count."""
    cnt = cnt0
    v00 = Float32(1.0)
    v01 = Float32(0.0)
    v02 = Float32(0.0)
    v10 = Float32(0.0)
    v11 = Float32(1.0)
    v12 = Float32(0.0)
    v20 = Float32(0.0)
    v21 = Float32(0.0)
    v22 = Float32(1.0)
    m00 = Float32(1.0)
    m01 = Float32(0.0)
    m02 = Float32(0.0)
    m10 = Float32(0.0)
    m11 = Float32(1.0)
    m12 = Float32(0.0)
    m20 = Float32(0.0)
    m21 = Float32(0.0)
    m22 = Float32(1.0)
    q0 = Float32(0.0)
    q1 = Float32(0.0)
    q2 = Float32(0.0)
    R0 = Float32(0.0)
    R1 = Float32(0.0)
    R2 = Float32(0.0)
    nc0 = Int32(0)
    nc1 = Int32(0)
    nc2 = Int32(0)
    multi = Boolean(False)
    gen = Boolean(False)
    if mixed:
        v00 = fInv[il * 9 + 0]
        v01 = fInv[il * 9 + 1]
        v02 = fInv[il * 9 + 2]
        v10 = fInv[il * 9 + 3]
        v11 = fInv[il * 9 + 4]
        v12 = fInv[il * 9 + 5]
        v20 = fInv[il * 9 + 6]
        v21 = fInv[il * 9 + 7]
        v22 = fInv[il * 9 + 8]
        m00 = fCell[il * 9 + 0]
        m01 = fCell[il * 9 + 1]
        m02 = fCell[il * 9 + 2]
        m10 = fCell[il * 9 + 3]
        m11 = fCell[il * 9 + 4]
        m12 = fCell[il * 9 + 5]
        m20 = fCell[il * 9 + 6]
        m21 = fCell[il * 9 + 7]
        m22 = fCell[il * 9 + 8]
        q0 = fPbc[il * 3 + 0]
        q1 = fPbc[il * 3 + 1]
        q2 = fPbc[il * 3 + 2]
        rec0 = cute.math.sqrt(
            _add(_add(_mul(v00, v00), _mul(v10, v10)), _mul(v20, v20)), rounding=RN
        )
        rec1 = cute.math.sqrt(
            _add(_add(_mul(v01, v01), _mul(v11, v11)), _mul(v21, v21)), rounding=RN
        )
        rec2 = cute.math.sqrt(
            _add(_add(_mul(v02, v02), _mul(v12, v12)), _mul(v22, v22)), rounding=RN
        )
        nc0 = Int32(
            _mul(
                cute.math.min(cute.math.floor(_add(_mul(rc, rec0), Float32(0.5))), Float32(N_CAP)),
                q0,
            )
        )
        nc1 = Int32(
            _mul(
                cute.math.min(cute.math.floor(_add(_mul(rc, rec1), Float32(0.5))), Float32(N_CAP)),
                q1,
            )
        )
        nc2 = Int32(
            _mul(
                cute.math.min(cute.math.floor(_add(_mul(rc, rec2), Float32(0.5))), Float32(N_CAP)),
                q2,
            )
        )
        R0 = rc * rec0 * (1.0 + MARGIN_REL) + MARGIN_ABS
        R1 = rc * rec1 * (1.0 + MARGIN_REL) + MARGIN_ABS
        R2 = rc * rec2 * (1.0 + MARGIN_REL) + MARGIN_ABS
        multi = (nc0 != 0) | (nc1 != 0) | (nc2 != 0)
        gen = (
            (q0 != 0.0)
            | (q1 != 0.0)
            | (q2 != 0.0)
            | (m00 != 1.0)
            | (m11 != 1.0)
            | (m22 != 1.0)
            | (v00 != 1.0)
            | (v11 != 1.0)
            | (v22 != 1.0)
            | (m01 != 0.0)
            | (m02 != 0.0)
            | (m10 != 0.0)
            | (m12 != 0.0)
            | (m20 != 0.0)
            | (m21 != 0.0)
            | (v01 != 0.0)
            | (v02 != 0.0)
            | (v10 != 0.0)
            | (v12 != 0.0)
            | (v20 != 0.0)
            | (v21 != 0.0)
        )
    else:
        v00 = sW[wb + 12]
        v01 = sW[wb + 13]
        v02 = sW[wb + 14]
        v10 = sW[wb + 15]
        v11 = sW[wb + 16]
        v12 = sW[wb + 17]
        v20 = sW[wb + 18]
        v21 = sW[wb + 19]
        v22 = sW[wb + 20]
        q0 = sW[wb + 21]
        q1 = sW[wb + 22]
        q2 = sW[wb + 23]
        R0 = sW[wb + 24]
        R1 = sW[wb + 25]
        R2 = sW[wb + 26]
        m00 = sW[wb + 29]
        m01 = sW[wb + 30]
        m02 = sW[wb + 31]
        m10 = sW[wb + 32]
        m11 = sW[wb + 33]
        m12 = sW[wb + 34]
        m20 = sW[wb + 35]
        m21 = sW[wb + 36]
        m22 = sW[wb + 37]
        nc0 = Int32(sW[wb + 38])
        nc1 = Int32(sW[wb + 39])
        nc2 = Int32(sW[wb + 40])
        multi = sW[wb + 41] != Float32(0.0)
        gen = sW[wb + 42] != Float32(0.0)
    e00 = _mul(m00, q0)
    e01 = _mul(m01, q0)
    e02 = _mul(m02, q0)
    e10 = _mul(m10, q1)
    e11 = _mul(m11, q1)
    e12 = _mul(m12, q1)
    e20 = _mul(m20, q2)
    e21 = _mul(m21, q2)
    e22 = _mul(m22, q2)
    ws_addr = fWs.iterator.toint()
    if multi:
        for b in cutlass.range(0, nl, 32):
            j, vj, xj, yj, zj = _cand(
                sL, lbase, b + lane, nl, mixed, ws_addr, s_i, stride, skey, dirn
            )
            if cute.arch.vote_any_sync(vj):
                cnt = _tile_images(
                    j,
                    vj,
                    xj,
                    yj,
                    zj,
                    lane,
                    cnt,
                    row_c,
                    C,
                    rc2,
                    px,
                    py,
                    pz,
                    v00,
                    v01,
                    v02,
                    v10,
                    v11,
                    v12,
                    v20,
                    v21,
                    v22,
                    m00,
                    m01,
                    m02,
                    m10,
                    m11,
                    m12,
                    m20,
                    m21,
                    m22,
                    e00,
                    e01,
                    e02,
                    e10,
                    e11,
                    e12,
                    e20,
                    e21,
                    e22,
                    q0,
                    q1,
                    q2,
                    R0,
                    R1,
                    R2,
                    nc0,
                    nc1,
                    nc2,
                    fDisp,
                    fDist,
                    fCol,
                )
    else:
        if cutlass.const_expr(not skey):
            dB = fDisp.iterator.toint() + row_c * 12
            qB = fDist.iterator.toint() + row_c * 4
            cB = fCol.iterator.toint() + row_c * 4
            if gen:
                if mixed:
                    cnt = _walk_single_fast(
                        sL,
                        lbase,
                        dirn,
                        nl,
                        ws_addr,
                        s_i,
                        px,
                        py,
                        pz,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        rc2,
                        C,
                        cnt,
                        dB,
                        qB,
                        cB,
                        lane,
                        stride,
                        True,
                        True,
                    )
                else:
                    cnt = _walk_single_fast(
                        sL,
                        lbase,
                        dirn,
                        nl,
                        ws_addr,
                        s_i,
                        px,
                        py,
                        pz,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        rc2,
                        C,
                        cnt,
                        dB,
                        qB,
                        cB,
                        lane,
                        stride,
                        True,
                        False,
                    )
            else:
                if mixed:
                    cnt = _walk_single_fast(
                        sL,
                        lbase,
                        dirn,
                        nl,
                        ws_addr,
                        s_i,
                        px,
                        py,
                        pz,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        rc2,
                        C,
                        cnt,
                        dB,
                        qB,
                        cB,
                        lane,
                        stride,
                        False,
                        True,
                    )
                else:
                    cnt = _walk_single_fast(
                        sL,
                        lbase,
                        dirn,
                        nl,
                        ws_addr,
                        s_i,
                        px,
                        py,
                        pz,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        rc2,
                        C,
                        cnt,
                        dB,
                        qB,
                        cB,
                        lane,
                        stride,
                        False,
                        False,
                    )
        else:
            dBs = fDisp.iterator.toint() + row_c * 12
            qBs = fDist.iterator.toint() + row_c * 4
            cBs = fCol.iterator.toint() + row_c * 4
            ltms = cute.arch.lanemask_lt()
            if gen:
                for b in cutlass.range(0, nl, 64):
                    ja, va, xa, ya, za = _cand(
                        sL, lbase, b + lane, nl, mixed, ws_addr, s_i, stride, skey, 1
                    )
                    jb, vb, xb, yb, zb = _cand(
                        sL, lbase, b + 32 + lane, nl, mixed, ws_addr, s_i, stride, skey, 1
                    )
                    ra0, ra1, ra2, dda = _single_rc(
                        px,
                        py,
                        pz,
                        xa,
                        ya,
                        za,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        True,
                    )
                    rb0, rb1, rb2, ddb = _single_rc(
                        px,
                        py,
                        pz,
                        xb,
                        yb,
                        zb,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        True,
                    )
                    cnt = _place_fast(
                        va & (dda < rc2), cnt, C, ra0, ra1, ra2, dda, ja, dBs, qBs, cBs, ltms
                    )
                    cnt = _place_fast(
                        vb & (ddb < rc2), cnt, C, rb0, rb1, rb2, ddb, jb, dBs, qBs, cBs, ltms
                    )
            else:
                for b in cutlass.range(0, nl, 64):
                    ja, va, xa, ya, za = _cand(
                        sL, lbase, b + lane, nl, mixed, ws_addr, s_i, stride, skey, 1
                    )
                    jb, vb, xb, yb, zb = _cand(
                        sL, lbase, b + 32 + lane, nl, mixed, ws_addr, s_i, stride, skey, 1
                    )
                    ra0, ra1, ra2, dda = _single_rc(
                        px,
                        py,
                        pz,
                        xa,
                        ya,
                        za,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        False,
                    )
                    rb0, rb1, rb2, ddb = _single_rc(
                        px,
                        py,
                        pz,
                        xb,
                        yb,
                        zb,
                        v00,
                        v01,
                        v02,
                        v10,
                        v11,
                        v12,
                        v20,
                        v21,
                        v22,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        m20,
                        m21,
                        m22,
                        q0,
                        q1,
                        q2,
                        False,
                    )
                    cnt = _place_fast(
                        va & (dda < rc2), cnt, C, ra0, ra1, ra2, dda, ja, dBs, qBs, cBs, ltms
                    )
                    cnt = _place_fast(
                        vb & (ddb < rc2), cnt, C, rb0, rb1, rb2, ddb, jb, dBs, qBs, cBs, ltms
                    )
    return cnt


@cute.jit
def _range_count(
    sHash: cute.Tensor,
    fCnt: cute.Tensor,
    fWs: cute.Tensor,
    tid: Int32,
    lo: Int32,
    hi: Int32,
    full: Boolean,
    off_pb: Int64,
    N: Int32,
):
    """This thread's share (hash slots [tid HPT, (tid + 1) HPT)) of the gathered entries with tile id in [lo, hi)."""
    c = Int32(0)
    for qq in cutlass.range_constexpr(HPT):
        hv = sHash[tid + qq * RT]
        if hv != 0:
            link = fCnt[Int64(hv - 1)]
            steps = Int32(0)
            while (link != 0) & (steps < N):
                node = link - 1
                te = node >> 5
                c = c + (Int32(1) if full | ((te >= lo) & (te < hi)) else Int32(0))
                link = fWs[off_pb + Int64(node)]
                steps = steps + 1
    return c


@cute.kernel
def _row_kernel(
    fPos: cute.Tensor,
    fCell: cute.Tensor,
    fInv: cute.Tensor,
    fPbc: cute.Tensor,
    fAmask: cute.Tensor,
    fSid: cute.Tensor,
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    fCount: cute.Tensor,
    fWs: cute.Tensor,
    fCnt: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    row0: Int32,
    Hm1: Int32,
    off_trec: Int64,
    off_pb: Int64,
    off_start: Int64,
    off_ent: Int64,
    rc: Float32,
    rc2: Float32,
    far: Float32,
    wb: Float32,
    diag: cutlass.Constexpr,
    bulk: cutlass.Constexpr,
):
    bx, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    w = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    sT = smem.allocate_tensor(Int32, cute.make_layout(MAXG), byte_alignment=16)
    sL = smem.allocate_tensor(Float32, cute.make_layout(RW * WL * 4), byte_alignment=16)
    sHash = smem.allocate_tensor(Int32, cute.make_layout(HS), byte_alignment=16)
    sBuf = cute.make_tensor(cute.recast_ptr(sL.iterator, dtype=Int32), cute.make_layout(MAXG))
    sBk = cute.make_tensor(cute.recast_ptr(sL.iterator, dtype=Int32), cute.make_layout(HS))
    sGM = smem.allocate_tensor(Int32, cute.make_layout(RW * GMW), byte_alignment=16)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(RB), byte_alignment=16)
    sRed = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    sW = smem.allocate_tensor(Float32, cute.make_layout(RW * SW), byte_alignment=16)
    sRowS = smem.allocate_tensor(Int32, cute.make_layout(RB), byte_alignment=16)
    sRowP = smem.allocate_tensor(Float32, cute.make_layout(3 * RB), byte_alignment=16)
    sGrp = smem.allocate_tensor(Int32, cute.make_layout(RW * 8), byte_alignment=16)
    sQ = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    if cutlass.const_expr(bulk):
        sFar = smem.allocate_tensor(Float32, cute.make_layout(CH), byte_alignment=128)
        sZero = smem.allocate_tensor(Float32, cute.make_layout(3 * CH), byte_alignment=128)
    else:
        sFar = smem.allocate_tensor(Float32, cute.make_layout(1), byte_alignment=16)
        sZero = smem.allocate_tensor(Float32, cute.make_layout(1), byte_alignment=16)
    ws_addr = fWs.iterator.toint()
    trec_base = ws_addr + off_trec * 4
    rbase = bx * RB
    for qq in cutlass.range_constexpr(HPT):
        sHash[tid + qq * RT] = Int32(0)
    sCS = cute.make_tensor(cute.recast_ptr(sL.iterator + CS_OFF, dtype=Int32), cute.make_layout(RT))
    sCS[tid] = Int32(0)
    if tid < RB:
        sCnt[tid] = Int32(0)
    if cutlass.const_expr(bulk):
        for qq in cutlass.range(tid, CH, RT):
            sFar[qq] = far
        for qq in cutlass.range(tid, 3 * CH, RT):
            sZero[qq] = Float32(0.0)
    if tid == 0:
        sQ[3] = Int32(0)
    if cutlass.const_expr(bulk):
        cute.arch.fence_proxy("async.shared", space="cta")
    rvalid = Boolean(False)
    sr = Int32(-1)
    c0 = Int32(0)
    c1 = Int32(0)
    c2 = Int32(0)
    g0 = Int32(1)
    g1 = Int32(1)
    g2 = Int32(1)
    f0_ = Float32(0.0)
    f1_ = Float32(0.0)
    f2_ = Float32(0.0)
    x = Float32(0.0)
    y = Float32(0.0)
    z = Float32(0.0)
    rg0 = rbase + tid
    if (tid < RB) & (rg0 < NR):
        il = Int64(row0) + Int64(rg0)
        sr = fSid[il]
        rvalid = (fAmask[il] == 1) & (sr >= 0)
        xa_ = fPos[il * 3 + 0]
        ya_ = fPos[il * 3 + 1]
        za_ = fPos[il * 3 + 2]
        ia0 = fInv[il * 9 + 0]
        ia1 = fInv[il * 9 + 1]
        ia2 = fInv[il * 9 + 2]
        ia3 = fInv[il * 9 + 3]
        ia4 = fInv[il * 9 + 4]
        ia5 = fInv[il * 9 + 5]
        ia6 = fInv[il * 9 + 6]
        ia7 = fInv[il * 9 + 7]
        ia8 = fInv[il * 9 + 8]
        qa0 = fPbc[il * 3 + 0]
        qa1 = fPbc[il * 3 + 1]
        qa2 = fPbc[il * 3 + 2]
        if cutlass.const_expr(GEO_STAGE):
            gb_ = GEO_OFF + tid * 21
            gvals = (
                ia0,
                ia1,
                ia2,
                ia3,
                ia4,
                ia5,
                ia6,
                ia7,
                ia8,
                qa0,
                qa1,
                qa2,
                fCell[il * 9 + 0],
                fCell[il * 9 + 1],
                fCell[il * 9 + 2],
                fCell[il * 9 + 3],
                fCell[il * 9 + 4],
                fCell[il * 9 + 5],
                fCell[il * 9 + 6],
                fCell[il * 9 + 7],
                fCell[il * 9 + 8],
            )
            for k in cutlass.range_constexpr(21):
                sL[gb_ + k] = gvals[k]
        if rvalid:
            x = xa_
            y = ya_
            z = za_
            c0, c1, c2, g0, g1, g2, f0_, f1_, f2_ = _bin_cell(
                x, y, z, ia0, ia1, ia2, ia3, ia4, ia5, ia6, ia7, ia8, qa0, qa1, qa2, wb
            )
    if tid < RB:
        bb = tid * 9
        sBk[bb + 0] = c0
        sBk[bb + 1] = c1
        sBk[bb + 2] = c2
        sBk[bb + 3] = g0
        sBk[bb + 4] = g1
        sBk[bb + 5] = g2
        sBk[bb + 6] = cutlass.Vector.from_elements((f0_,), dtype=Float32).bitcast(Int32)[0]
        sBk[bb + 7] = cutlass.Vector.from_elements((f1_,), dtype=Float32).bitcast(Int32)[0]
        sBk[bb + 8] = cutlass.Vector.from_elements((f2_,), dtype=Float32).bitcast(Int32)[0]
        sRowS[tid] = sr if rvalid else Int32(-1)
        sRowP[3 * tid + 0] = x
        sRowP[3 * tid + 1] = y
        sRowP[3 * tid + 2] = z
    cute.arch.sync_threads()
    r = tid % RB
    _half = tid // RB
    bb = r * 9
    c0 = sBk[bb + 0]
    c1 = sBk[bb + 1]
    c2 = sBk[bb + 2]
    g0 = sBk[bb + 3]
    g1 = sBk[bb + 4]
    g2 = sBk[bb + 5]
    sr = sRowS[r]
    rvalid = sr >= 0
    lead = Boolean(False)
    if (tid < RB) & rvalid:
        lead = Boolean(True)
        if tid > 0:
            pb = (tid - 1) * 9
            lead = (
                (sRowS[tid - 1] != sr)
                | (sBk[pb + 0] != c0)
                | (sBk[pb + 1] != c1)
                | (sBk[pb + 2] != c2)
            )
    if lead:
        pcs = _bucket(sr, c0, c1, c2, Int32(RT - 1))
        probes = Int32(0)
        while probes < RT:
            cur = sCS[pcs]
            if cur == 0:
                cur = cute.arch.atomic_cas(sCS.iterator + pcs, cmp=Int32(0), val=tid + 1)
            if cur == 0:
                probes = Int32(RT)
            else:
                rp = (cur - 1) * 9
                if (
                    (sRowS[cur - 1] == sr)
                    & (sBk[rp + 0] == c0)
                    & (sBk[rp + 1] == c1)
                    & (sBk[rp + 2] == c2)
                ):
                    lead = Boolean(False)
                    probes = Int32(RT)
                else:
                    pcs = (pcs + 1) & (RT - 1)
                    probes = probes + 1
    sLead = cute.make_tensor(
        cute.recast_ptr(sL.iterator + LEAD_OFF, dtype=Int32), cute.make_layout(RB)
    )
    if lead:
        loff = cute.arch.atomic_add(sQ.iterator + 3, Int32(1))
        sLead[loff] = tid
    cute.arch.sync_threads()
    nlead = sQ[3]
    for it in cutlass.range(tid, nlead * 27, RT):
        lr = sLead[it // 27]
        o = it % 27
        lb = lr * 9
        o0 = o // 9 - 1
        o1 = (o // 3) % 3 - 1
        o2 = o % 3 - 1
        n0, ok0 = _nbr(sBk[lb + 0], sBk[lb + 3], o0)
        n1, ok1 = _nbr(sBk[lb + 1], sBk[lb + 4], o1)
        n2, ok2 = _nbr(sBk[lb + 2], sBk[lb + 5], o2)
        key = Int32(0)
        if ok0 & ok1 & ok2:
            key = _bucket(sRowS[lr], n0, n1, n2, Hm1) + 1
        if key != 0:
            p = key & (HS - 1)
            probes = Int32(0)
            while probes < HS:
                cur = sHash[p]
                if cur == key:
                    probes = Int32(HS)
                else:
                    if cur == 0:
                        old = cute.arch.atomic_cas(sHash.iterator + p, cmp=Int32(0), val=key)
                        if (old == 0) | (old == key):
                            probes = Int32(HS)
                        else:
                            p = (p + 1) & (HS - 1)
                            probes = probes + 1
                    else:
                        p = (p + 1) & (HS - 1)
                        probes = probes + 1
    wr0 = w * RPW
    rl = lane if lane < RPW else Int32(RPW - 1)
    rgl = rbase + wr0 + rl
    vrow = Boolean(False)
    sl_ = Int32(-1)
    lf0 = Float32(0.0)
    lf1 = Float32(0.0)
    lf2 = Float32(0.0)
    lv00 = Float32(1.0)
    lv01 = Float32(0.0)
    lv02 = Float32(0.0)
    lv10 = Float32(0.0)
    lv11 = Float32(1.0)
    lv12 = Float32(0.0)
    lv20 = Float32(0.0)
    lv21 = Float32(0.0)
    lv22 = Float32(1.0)
    lq0 = Float32(0.0)
    lq1 = Float32(0.0)
    lq2 = Float32(0.0)
    lm00 = Float32(1.0)
    lm01 = Float32(0.0)
    lm02 = Float32(0.0)
    lm10 = Float32(0.0)
    lm11 = Float32(1.0)
    lm12 = Float32(0.0)
    lm20 = Float32(0.0)
    lm21 = Float32(0.0)
    lm22 = Float32(1.0)
    if (lane < RPW) & (rgl < NR):
        ilr = Int64(row0) + Int64(rgl)
        if cutlass.const_expr(GEO_STAGE):
            sl_ = sRowS[wr0 + rl]
            vrow = sl_ >= 0
            gw_ = GEO_OFF + (wr0 + rl) * 21
            tv00 = sL[gw_ + 0]
            tv01 = sL[gw_ + 1]
            tv02 = sL[gw_ + 2]
            tv10 = sL[gw_ + 3]
            tv11 = sL[gw_ + 4]
            tv12 = sL[gw_ + 5]
            tv20 = sL[gw_ + 6]
            tv21 = sL[gw_ + 7]
            tv22 = sL[gw_ + 8]
            tq0 = sL[gw_ + 9]
            tq1 = sL[gw_ + 10]
            tq2 = sL[gw_ + 11]
            tm00 = sL[gw_ + 12]
            tm01 = sL[gw_ + 13]
            tm02 = sL[gw_ + 14]
            tm10 = sL[gw_ + 15]
            tm11 = sL[gw_ + 16]
            tm12 = sL[gw_ + 17]
            tm20 = sL[gw_ + 18]
            tm21 = sL[gw_ + 19]
            tm22 = sL[gw_ + 20]
        else:
            sl_ = fSid[ilr]
            vrow = (fAmask[ilr] == 1) & (sl_ >= 0)
            tv00 = fInv[ilr * 9 + 0]
            tv01 = fInv[ilr * 9 + 1]
            tv02 = fInv[ilr * 9 + 2]
            tv10 = fInv[ilr * 9 + 3]
            tv11 = fInv[ilr * 9 + 4]
            tv12 = fInv[ilr * 9 + 5]
            tv20 = fInv[ilr * 9 + 6]
            tv21 = fInv[ilr * 9 + 7]
            tv22 = fInv[ilr * 9 + 8]
            tq0 = fPbc[ilr * 3 + 0]
            tq1 = fPbc[ilr * 3 + 1]
            tq2 = fPbc[ilr * 3 + 2]
            tm00 = fCell[ilr * 9 + 0]
            tm01 = fCell[ilr * 9 + 1]
            tm02 = fCell[ilr * 9 + 2]
            tm10 = fCell[ilr * 9 + 3]
            tm11 = fCell[ilr * 9 + 4]
            tm12 = fCell[ilr * 9 + 5]
            tm20 = fCell[ilr * 9 + 6]
            tm21 = fCell[ilr * 9 + 7]
            tm22 = fCell[ilr * 9 + 8]
        if vrow:
            lv00 = tv00
            lv01 = tv01
            lv02 = tv02
            lv10 = tv10
            lv11 = tv11
            lv12 = tv12
            lv20 = tv20
            lv21 = tv21
            lv22 = tv22
            lq0 = tq0
            lq1 = tq1
            lq2 = tq2
            lm00 = tm00
            lm01 = tm01
            lm02 = tm02
            lm10 = tm10
            lm11 = tm11
            lm12 = tm12
            lm20 = tm20
            lm21 = tm21
            lm22 = tm22
            br = (wr0 + rl) * 9
            lf0 = cutlass.Vector.from_elements((sBk[br + 6],), dtype=Int32).bitcast(Float32)[0]
            lf1 = cutlass.Vector.from_elements((sBk[br + 7],), dtype=Int32).bitcast(Float32)[0]
            lf2 = cutlass.Vector.from_elements((sBk[br + 8],), dtype=Int32).bitcast(Float32)[0]
    vmw = cute.arch.vote_ballot_sync(vrow)
    wsmin = cute.arch.warp_redux_sync(sl_ if vrow else Int32(2147483647), "min")
    wsmax = cute.arch.warp_redux_sync(sl_ if vrow else Int32(-1), "max")
    single = (vmw != 0) & (wsmin == wsmax)
    mixed = (vmw != 0) & (wsmin != wsmax)
    lead = cute.arch.popc((vmw & (Int32(0) - vmw)) - 1) & 31
    wv00 = cute.arch.shuffle_sync(lv00, lead)
    wv01 = cute.arch.shuffle_sync(lv01, lead)
    wv02 = cute.arch.shuffle_sync(lv02, lead)
    wv10 = cute.arch.shuffle_sync(lv10, lead)
    wv11 = cute.arch.shuffle_sync(lv11, lead)
    wv12 = cute.arch.shuffle_sync(lv12, lead)
    wv20 = cute.arch.shuffle_sync(lv20, lead)
    wv21 = cute.arch.shuffle_sync(lv21, lead)
    wv22 = cute.arch.shuffle_sync(lv22, lead)
    wq0 = cute.arch.shuffle_sync(lq0, lead)
    wq1 = cute.arch.shuffle_sync(lq1, lead)
    wq2 = cute.arch.shuffle_sync(lq2, lead)
    wm00 = Float32(1.0)
    wm01 = Float32(0.0)
    wm02 = Float32(0.0)
    wm10 = Float32(0.0)
    wm11 = Float32(1.0)
    wm12 = Float32(0.0)
    wm20 = Float32(0.0)
    wm21 = Float32(0.0)
    wm22 = Float32(1.0)
    if vmw != 0:
        wm00 = cute.arch.shuffle_sync(lm00, lead)
        wm01 = cute.arch.shuffle_sync(lm01, lead)
        wm02 = cute.arch.shuffle_sync(lm02, lead)
        wm10 = cute.arch.shuffle_sync(lm10, lead)
        wm11 = cute.arch.shuffle_sync(lm11, lead)
        wm12 = cute.arch.shuffle_sync(lm12, lead)
        wm20 = cute.arch.shuffle_sync(lm20, lead)
        wm21 = cute.arch.shuffle_sync(lm21, lead)
        wm22 = cute.arch.shuffle_sync(lm22, lead)
    wn0 = cute.math.sqrt(
        _add(_add(_mul(wv00, wv00), _mul(wv10, wv10)), _mul(wv20, wv20)), rounding=RN
    )
    wn1 = cute.math.sqrt(
        _add(_add(_mul(wv01, wv01), _mul(wv11, wv11)), _mul(wv21, wv21)), rounding=RN
    )
    wn2 = cute.math.sqrt(
        _add(_add(_mul(wv02, wv02), _mul(wv12, wv12)), _mul(wv22, wv22)), rounding=RN
    )
    finf = Float32(3.0e38)
    q0_ = lf0 if vrow else finf
    q1_ = lf1 if vrow else finf
    q2_ = lf2 if vrow else finf
    h0_ = lf0 if vrow else -finf
    h1_ = lf1 if vrow else -finf
    h2_ = lf2 if vrow else -finf
    pl = [q0_, q1_, q2_]
    ph = [h0_, h1_, h2_]
    sl = [q0_, q1_, q2_]
    sh = [h0_, h1_, h2_]
    for sft in cutlass.range_constexpr(5):
        off = 1 << sft
        for a in cutlass.range_constexpr(3):
            t0 = cute.arch.shuffle_sync_up(pl[a], off)
            t1 = cute.arch.shuffle_sync_up(ph[a], off)
            t2 = cute.arch.shuffle_sync_down(sl[a], off)
            t3 = cute.arch.shuffle_sync_down(sh[a], off)
            pl[a] = cute.math.min(pl[a], t0) if lane >= off else pl[a]
            ph[a] = cute.math.max(ph[a], t1) if lane >= off else ph[a]
            sl[a] = cute.math.min(sl[a], t2) if lane + off < 32 else sl[a]
            sh[a] = cute.math.max(sh[a], t3) if lane + off < 32 else sh[a]
    rch = (rc * wn0, rc * wn1, rc * wn2)
    vA = Float32(1.0)
    vB = Float32(1.0)
    for a in cutlass.range_constexpr(3):
        aL = cute.arch.shuffle_sync_up(pl[a], 1)
        aH = cute.arch.shuffle_sync_up(ph[a], 1)
        vA = vA * cute.math.max(aH - aL + 2.0 * rch[a], Float32(0.0))
        vB = vB * cute.math.max(sh[a] - sl[a] + 2.0 * rch[a], Float32(0.0))
    nA = cute.arch.popc(vmw & cute.arch.lanemask_lt())
    nB = cute.arch.popc(vmw) - nA
    gkey = Int32(INT_MAX)
    if (lane > 0) & (lane < RPW) & (nA > 0) & (nB > 0):
        cst = (Float32(nA) + Float32(SPLIT_GRP)) * vA + (Float32(nB) + Float32(SPLIT_GRP)) * vB
        gkey = (
            cutlass.Vector.from_elements((cst,), dtype=Float32).bitcast(Int32)[0] & Int32(-32)
        ) | lane
    gkey = cute.arch.warp_redux_sync(gkey, "min")
    gk = gkey & 31
    gk = gk if gkey != Int32(INT_MAX) else Int32(32)
    ca0, ca1, ca2, Wa0, Wa1, Wa2 = _half_box(vrow & (lane < gk), lf0, lf1, lf2)
    cb0, cb1, cb2, Wb0, Wb1, Wb2 = _half_box(vrow & (lane >= gk), lf0, lf1, lf2)
    wnc0 = Int32(
        _mul(cute.math.min(cute.math.floor(_add(_mul(rc, wn0), Float32(0.5))), Float32(N_CAP)), wq0)
    )
    wnc1 = Int32(
        _mul(cute.math.min(cute.math.floor(_add(_mul(rc, wn1), Float32(0.5))), Float32(N_CAP)), wq1)
    )
    wnc2 = Int32(
        _mul(cute.math.min(cute.math.floor(_add(_mul(rc, wn2), Float32(0.5))), Float32(N_CAP)), wq2)
    )
    wmulti = (wnc0 != 0) | (wnc1 != 0) | (wnc2 != 0)
    wgen = (
        (wq0 != 0.0)
        | (wq1 != 0.0)
        | (wq2 != 0.0)
        | (wm00 != 1.0)
        | (wm11 != 1.0)
        | (wm22 != 1.0)
        | (wv00 != 1.0)
        | (wv11 != 1.0)
        | (wv22 != 1.0)
        | (wm01 != 0.0)
        | (wm02 != 0.0)
        | (wm10 != 0.0)
        | (wm12 != 0.0)
        | (wm20 != 0.0)
        | (wm21 != 0.0)
        | (wv01 != 0.0)
        | (wv02 != 0.0)
        | (wv10 != 0.0)
        | (wv12 != 0.0)
        | (wv20 != 0.0)
        | (wv21 != 0.0)
    )
    rrr = rc * (1.0 + MARGIN_REL) + MARGIN_ABS
    gi00 = wv00 * wv00 + wv10 * wv10 + wv20 * wv20
    gi11 = wv01 * wv01 + wv11 * wv11 + wv21 * wv21
    gi22 = wv02 * wv02 + wv12 * wv12 + wv22 * wv22
    gi01 = _absf(wv00 * wv01 + wv10 * wv11 + wv20 * wv21)
    gi02 = _absf(wv00 * wv02 + wv10 * wv12 + wv20 * wv22)
    gi12 = _absf(wv01 * wv02 + wv11 * wv12 + wv21 * wv22)
    rs0 = gi00 + gi01 + gi02
    rs1 = gi01 + gi11 + gi12
    rs2 = gi02 + gi12 + gi22
    wst = (
        ca0,
        ca1,
        ca2,
        Wa0,
        Wa1,
        Wa2,
        cb0,
        cb1,
        cb2,
        Wb0,
        Wb1,
        Wb2,
        wv00,
        wv01,
        wv02,
        wv10,
        wv11,
        wv12,
        wv20,
        wv21,
        wv22,
        wq0,
        wq1,
        wq2,
        rc * wn0 * (1.0 + MARGIN_REL) + MARGIN_ABS,
        rc * wn1 * (1.0 + MARGIN_REL) + MARGIN_ABS,
        rc * wn2 * (1.0 + MARGIN_REL) + MARGIN_ABS,
        rrr * rrr,
        Float32(1.0) / (cute.math.max(cute.math.max(rs0, rs1), rs2) * (1.0 + 1.0e-3)),
        wm00,
        wm01,
        wm02,
        wm10,
        wm11,
        wm12,
        wm20,
        wm21,
        wm22,
        Float32(wnc0),
        Float32(wnc1),
        Float32(wnc2),
        Float32(1.0) if wmulti else Float32(0.0),
        Float32(1.0) if wgen else Float32(0.0),
    )
    wbw = w * SW
    if lane == 0:
        for q in cutlass.range_constexpr(43):
            sW[wbw + q] = wst[q]
        sGrp[w * 8 + 3] = Int32(1) if mixed else Int32(0)
        sGrp[w * 8 + 4] = wsmin
    _gdc_wait()
    cute.arch.sync_threads()
    rcont = Int32(1)
    lo = Int32(0)
    hi = Int32(INT_MAX)
    m = Int32(0)
    c_all = _range_count(sHash, fCnt, fWs, tid, Int32(0), Int32(INT_MAX), Boolean(True), off_pb, N)
    _x, tot_all = _cta_scan(c_all, sRed, lane, w, RW)
    while rcont != 0:
        hi = Int32(INT_MAX)
        full = lo == 0
        if tot_all > MAXG:
            full = Boolean(False)
            a = lo + 1
            bb = Int32(INT_MAX)
            for _it in cutlass.range(31):
                mid = a + ((bb - a + 1) >> 1)
                cm = _range_count(sHash, fCnt, fWs, tid, lo, mid, Boolean(False), off_pb, N)
                _y, ctot = _cta_scan(cm, sRed, lane, w, RW)
                if a < bb:
                    if ctot <= MAXG:
                        a = mid
                    else:
                        bb = mid - 1
            hi = a
        rcont = Int32(1) if hi < INT_MAX else Int32(0)
        cg = _range_count(sHash, fCnt, fWs, tid, lo, hi, full, off_pb, N)
        goff, gtot = _cta_scan(cg, sRed, lane, w, RW)
        for qq in cutlass.range_constexpr(HPT):
            hv = sHash[tid + qq * RT]
            if hv != 0:
                link = fCnt[Int64(hv - 1)]
                steps = Int32(0)
                while (link != 0) & (steps < N):
                    node = link - 1
                    te = node >> 5
                    if full | ((te >= lo) & (te < hi)):
                        sBuf[goff] = te
                        goff = goff + 1
                    link = fWs[off_pb + Int64(node)]
                    steps = steps + 1
        npad = Int32(64)
        while npad < gtot:
            npad = npad * 2
        for k in cutlass.range(gtot + tid, npad, RT):
            sBuf[k] = Int32(INT_MAX)
        cute.arch.sync_threads()
        kk = Int32(2)
        while kk <= npad:
            jj = kk >> 1
            while jj > 0:
                for pp in cutlass.range(tid, npad >> 1, RT):
                    i0 = ((pp & (Int32(0) - jj)) << 1) | (pp & (jj - 1))
                    i1 = i0 + jj
                    va = sBuf[i0]
                    vb = sBuf[i1]
                    asc = (i0 & kk) == 0
                    if (va > vb) == asc:
                        sBuf[i0] = vb
                        sBuf[i1] = va
                cute.arch.sync_threads()
                jj = jj >> 1
            kk = kk * 2
        ept = npad // RT
        ept = ept if ept > 0 else Int32(1)
        ub = tid * ept
        cu = Int32(0)
        for q in cutlass.range(ept):
            k = ub + q
            if k < npad:
                vk = sBuf[k]
                if vk != INT_MAX:
                    first = Boolean(True)
                    if k > 0:
                        first = sBuf[k - 1] != vk
                    if first:
                        cu = cu + 1
        uoff, m = _cta_scan(cu, sRed, lane, w, RW)
        for q in cutlass.range(ept):
            k = ub + q
            if k < npad:
                vk = sBuf[k]
                if vk != INT_MAX:
                    first = Boolean(True)
                    if k > 0:
                        first = sBuf[k - 1] != vk
                    if first:
                        sT[uoff] = vk
                        uoff = uoff + 1
        cute.arch.sync_threads()
        for kbm in cutlass.range(w * 32, m, RT):
            km = kbm + lane
            kmc = km if km < m else Int32(0)
            aa = trec_base + Int64(sT[kmc]) * (REC * 4)
            v0 = cutlass.Vector(
                cute.arch.load(
                    cute.make_ptr(Int32, aa, cute.AddressSpace.gmem, assumed_align=16),
                    cutlass.Vector[Int32, 4].mlir_type,
                ),
                dtype=Int32,
            )
            v1 = cutlass.Vector(
                cute.arch.load(
                    cute.make_ptr(Int32, aa + 16, cute.AddressSpace.gmem, assumed_align=16),
                    cutlass.Vector[Int32, 4].mlir_type,
                ),
                dtype=Int32,
            )
            v2 = cutlass.Vector(
                cute.arch.load(
                    cute.make_ptr(Int32, aa + 32, cute.AddressSpace.gmem, assumed_align=16),
                    cutlass.Vector[Int32, 4].mlir_type,
                ),
                dtype=Int32,
            )
            v3 = cutlass.Vector(
                cute.arch.load(
                    cute.make_ptr(Int32, aa + 48, cute.AddressSpace.gmem, assumed_align=16),
                    cutlass.Vector[Int32, 4].mlir_type,
                ),
                dtype=Int32,
            )
            ra = v0.bitcast(Float32)
            rbv = v1.bitcast(Float32)
            rcv = v2.bitcast(Float32)
            rdv = v3.bitcast(Float32)
            rsmin = v1[2]
            rsmax = v1[3]
            for gm in cutlass.range_constexpr(RW):
                okm = Boolean(False)
                if km < m:
                    okm = (sGrp[gm * 8 + 3] != 0) | _group_rec_ok(
                        sW,
                        gm * SW,
                        sGrp[gm * 8 + 4],
                        rsmin,
                        rsmax,
                        ra[0],
                        ra[1],
                        ra[2],
                        ra[3],
                        rbv[0],
                        rbv[1],
                        rcv[0],
                        rcv[1],
                        rcv[2],
                        rcv[3],
                        rdv[0],
                        rdv[1],
                    )
                wm = cute.arch.vote_ballot_sync(okm)
                if lane == 0:
                    sGM[gm * GMW + (kbm >> 5)] = wm
        cute.arch.sync_threads()
        ktile = Int32(0)
        more = Int32(1) if (vmw != 0) & (diag != 1) else Int32(0)
        cont = Int32(1)
        lbase = w * (WL * 4)
        while cont != 0:
            cntL = Int32(0)
            if more != 0:
                fv00 = sW[wbw + 12]
                fv01 = sW[wbw + 13]
                fv02 = sW[wbw + 14]
                fv10 = sW[wbw + 15]
                fv11 = sW[wbw + 16]
                fv12 = sW[wbw + 17]
                fv20 = sW[wbw + 18]
                fv21 = sW[wbw + 19]
                fv22 = sW[wbw + 20]
                gA0 = sW[wbw + 0]
                gA1 = sW[wbw + 1]
                gA2 = sW[wbw + 2]
                gAw0 = sW[wbw + 3]
                gAw1 = sW[wbw + 4]
                gAw2 = sW[wbw + 5]
                gB0 = sW[wbw + 6]
                gB1 = sW[wbw + 7]
                gB2 = sW[wbw + 8]
                gBw0 = sW[wbw + 9]
                gBw1 = sW[wbw + 10]
                gBw2 = sW[wbw + 11]
                gq0 = sW[wbw + 21]
                gq1 = sW[wbw + 22]
                gq2 = sW[wbw + 23]
                gR0 = sW[wbw + 24]
                gR1 = sW[wbw + 25]
                gR2 = sW[wbw + 26]
                grr2 = sW[wbw + 27]
                glam = sW[wbw + 28]
                stop = Int32(0)
                cntL, stop, ktile = _build_lists(
                    sGM,
                    sT,
                    sL,
                    ws_addr,
                    N,
                    w,
                    lane,
                    lbase,
                    m,
                    ktile,
                    single,
                    wsmin,
                    fv00,
                    fv01,
                    fv02,
                    fv10,
                    fv11,
                    fv12,
                    fv20,
                    fv21,
                    fv22,
                    gA0,
                    gA1,
                    gA2,
                    gAw0,
                    gAw1,
                    gAw2,
                    gB0,
                    gB1,
                    gB2,
                    gBw0,
                    gBw1,
                    gBw2,
                    gq0,
                    gq1,
                    gq2,
                    gR0,
                    gR1,
                    gR2,
                    grr2,
                    glam,
                )
                more = stop
            pe = (cntL + 31) & Int32(-32)
            qnan = cutlass.Vector.from_elements((Int32(0x7FC00000),), dtype=Int32).bitcast(Float32)[
                0
            ]
            for kp in cutlass.range(cntL + lane, pe, 32):
                pp = lbase + 4 * kp
                sL[pp + 0] = qnan
                sL[pp + 3] = Float32(0.0)
            if lane == 0:
                sGrp[w * 8 + 0] = cntL
                sGrp[w * 8 + 2] = more
            cute.arch.sync_threads()
            rq = w * 2
            while rq < RB:
                gq = rq // RPW
                nlg = sGrp[gq * 8]
                srow = sRowS[rq]
                rq2 = rq + 1
                gq2 = rq2 // RPW
                nlg2 = Int32(0)
                srow2 = Int32(-1)
                if rq2 < RB:
                    nlg2 = sGrp[gq2 * 8]
                    srow2 = sRowS[rq2]
                wa = (nlg > 0) & (srow >= 0) & (diag != 2)
                wb2 = (nlg2 > 0) & (srow2 >= 0) & (diag != 2)
                pair = (
                    wa
                    & wb2
                    & (gq2 == gq)
                    & (sGrp[gq * 8 + 3] == 0)
                    & (sW[gq * SW + 41] == Float32(0.0))
                )
                if pair:
                    rga = rbase + rq
                    cnta = Int32(0)
                    cntb = Int32(0)
                    cnta, cntb = _walk_pair(
                        fDisp,
                        fDist,
                        fCol,
                        sL,
                        gq * (WL * 4),
                        Int32(1),
                        nlg,
                        sW,
                        gq * SW,
                        sRowP[3 * rq + 0],
                        sRowP[3 * rq + 1],
                        sRowP[3 * rq + 2],
                        sRowP[3 * rq2 + 0],
                        sRowP[3 * rq2 + 1],
                        sRowP[3 * rq2 + 2],
                        Int64(rga) * Int64(C),
                        Int64(rga + 1) * Int64(C),
                        sCnt[rq],
                        sCnt[rq2],
                        lane,
                        C,
                        rc2,
                        WL,
                    )
                    cute.arch.sync_warp()
                    if lane == 0:
                        sCnt[rq] = cnta
                        sCnt[rq2] = cntb
                else:
                    ntr = Int32(2) if rq2 < RB else Int32(1)
                    for t_ in cutlass.range(ntr):
                        rqx = rq + t_
                        sec_ = t_ != 0
                        wx = wb2 if sec_ else wa
                        if wx:
                            gqx = gq2 if sec_ else gq
                            nlx = nlg2 if sec_ else nlg
                            srx = srow2 if sec_ else srow
                            rgx = rbase + rqx
                            cnt = _walk_list(
                                fPos,
                                fCell,
                                fInv,
                                fPbc,
                                fDisp,
                                fDist,
                                fCol,
                                fWs,
                                sL,
                                gqx * (WL * 4),
                                Int32(1),
                                nlx,
                                Int64(row0) + Int64(rgx),
                                srx,
                                sGrp[gqx * 8 + 3] != 0,
                                sW,
                                gqx * SW,
                                Int64(rgx) * Int64(C),
                                sCnt[rqx],
                                lane,
                                C,
                                rc,
                                rc2,
                                sRowP[3 * rqx + 0],
                                sRowP[3 * rqx + 1],
                                sRowP[3 * rqx + 2],
                                WL,
                                False,
                            )
                            cute.arch.sync_warp()
                            if lane == 0:
                                sCnt[rqx] = cnt
                rq = rq + 2 * RW
            cute.arch.sync_threads()
            cont = Int32(0)
            for gx in cutlass.range_constexpr(RW):
                cont = cont | sGrp[gx * 8 + 2]
            cute.arch.sync_threads()
        cute.arch.sync_threads()
        lo = hi
    for rr in cutlass.range(RPW):
        rw = wr0 + rr
        rgw = rbase + rw
        if rgw < NR:
            cnt = sCnt[rw]
            a = cnt if cnt < C else C
            row_c = Int64(rgw) * Int64(C)
            if cutlass.const_expr(bulk):
                _pad_bulk(fDisp, fDist, fCol, row_c, a, C, lane, far, sFar, sZero)
            else:
                _pad_range(fDisp, fDist, fCol, row_c, a, C, lane, far)
            if lane == 0:
                fCount[Int64(rgw)] = cnt


@cute.kernel
def _direct_kernel(
    fPos: cute.Tensor,
    fCell: cute.Tensor,
    fInv: cute.Tensor,
    fPbc: cute.Tensor,
    fAmask: cute.Tensor,
    fSid: cute.Tensor,
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    fCount: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    row0: Int32,
    rc: Float32,
    rc2: Float32,
    far: Float32,
):
    """Small packs (N <= DIRECT_N, a constant): ONE launch, no column structure."""
    bx, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    w = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    sL = smem.allocate_tensor(Float32, cute.make_layout(5 * DIRECT_N), byte_alignment=16)
    rg = bx * DIRECT_W + w
    if (rg < NR) & (lane < 3):
        ilp = Int64(row0) + Int64(rg)
        if cutlass.const_expr(not NO_BULK):
            if lane == 0:
                prims.prefetch_l2(
                    cute.make_ptr(
                        Float32,
                        fInv.iterator.toint() + ilp * 36,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                )
            elif lane == 1:
                prims.prefetch_l2(
                    cute.make_ptr(
                        Float32,
                        fCell.iterator.toint() + ilp * 36,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                )
            else:
                prims.prefetch_l2(
                    cute.make_ptr(
                        Float32,
                        fPbc.iterator.toint() + ilp * 12,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                )
    NPT = (DIRECT_N + DIRECT_W * 32 - 1) // (DIRECT_W * 32)
    lds = []
    for u in cutlass.range_constexpr(NPT):
        k = tid + u * (DIRECT_W * 32)
        kc = k if k < N else N - 1
        kl = Int64(kc)
        lds.append((fSid[kl], fAmask[kl], fPos[kl * 3 + 0], fPos[kl * 3 + 1], fPos[kl * 3 + 2]))
    for u in cutlass.range_constexpr(NPT):
        k = tid + u * (DIRECT_W * 32)
        if k < N:
            sk, am, xk, yk, zk = lds[u]
            key = sk if (am == 1) & (sk >= 0) else Int32(-1)
            sL[k] = xk
            sL[k + DIRECT_N] = yk
            sL[k + 2 * DIRECT_N] = zk
            sL[k + 3 * DIRECT_N] = cutlass.Vector.from_elements((k,), dtype=Int32).bitcast(Float32)[
                0
            ]
            sL[k + 4 * DIRECT_N] = cutlass.Vector.from_elements((key,), dtype=Int32).bitcast(
                Float32
            )[0]
    cute.arch.sync_threads()
    if rg < NR:
        il = Int64(row0) + Int64(rg)
        s_i = fSid[il]
        cnt = Int32(0)
        row_c = Int64(rg) * Int64(C)
        if (fAmask[il] == 1) & (s_i >= 0):
            cnt = _walk_list(
                fPos,
                fCell,
                fInv,
                fPbc,
                fDisp,
                fDist,
                fCol,
                fCount,
                sL,
                Int32(0),
                Int32(1),
                N,
                il,
                s_i,
                Boolean(True),
                sL,
                Int32(0),
                row_c,
                cnt,
                lane,
                C,
                rc,
                rc2,
                fPos[il * 3 + 0],
                fPos[il * 3 + 1],
                fPos[il * 3 + 2],
                DIRECT_N,
                True,
            )
        cute.arch.sync_warp()
        a = cnt if cnt < C else C
        _pad_range(fDisp, fDist, fCol, row_c, a, C, lane, far)
        if lane == 0:
            fCount[Int64(rg)] = cnt


@cute.jit
def _host(
    mPos: cute.Tensor,
    mCell: cute.Tensor,
    mInv: cute.Tensor,
    mPbc: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mCount: cute.Tensor,
    mWs: cute.Tensor,
    mCnt: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    row0: Int32,
    H: Int32,
    SB: Int32,
    NB: Int32,
    off_trec: Int64,
    off_pb: Int64,
    off_start: Int64,
    off_ent: Int64,
    off_bsum: Int64,
    wsz: Int64,
    rc: Float32,
    rc2: Float32,
    far: Float32,
    wb: Float32,
    stream: cuda.CUstream,
    diag: cutlass.Constexpr,
    direct: cutlass.Constexpr,
    bulk: cutlass.Constexpr,
):
    N64 = Int64(N)
    NR64 = Int64(NR)
    C64 = Int64(C)
    fPos = cute.make_tensor(mPos.iterator, cute.make_layout(N64 * 3))
    fCell = cute.make_tensor(mCell.iterator, cute.make_layout(N64 * 9))
    fInv = cute.make_tensor(mInv.iterator, cute.make_layout(N64 * 9))
    fPbc = cute.make_tensor(mPbc.iterator, cute.make_layout(N64 * 3))
    fAmask = cute.make_tensor(mAmask.iterator, cute.make_layout(N64))
    fSid = cute.make_tensor(mSid.iterator, cute.make_layout(N64))
    fDisp = cute.make_tensor(mDisp.iterator, cute.make_layout(NR64 * C64 * 3))
    fDist = cute.make_tensor(mDist.iterator, cute.make_layout(NR64 * C64))
    fCol = cute.make_tensor(mCol.iterator, cute.make_layout(NR64 * C64))
    fCount = cute.make_tensor(mCount.iterator, cute.make_layout(NR64))
    fWs = cute.make_tensor(mWs.iterator, cute.make_layout(wsz))
    fCnt = cute.make_tensor(mCnt.iterator, cute.make_layout(Int64(H)))
    if cutlass.const_expr(direct):
        _direct_kernel(
            fPos,
            fCell,
            fInv,
            fPbc,
            fAmask,
            fSid,
            fDisp,
            fDist,
            fCol,
            fCount,
            N,
            NR,
            C,
            row0,
            rc,
            rc2,
            far,
        ).launch(grid=((NR - 1) // DIRECT_W + 1, 1, 1), block=(DIRECT_W * 32, 1, 1), stream=stream)
    else:
        NT = (N - 1) // TILE + 1
        Hm1 = H - 1
        _zero_kernel(fCnt, H).launch(grid=(H // 4096, 1, 1), block=(256, 1, 1), stream=stream)
        _col_kernel(
            fPos, fInv, fPbc, fAmask, fSid, fWs, fCnt, N, NT, Hm1, wb, off_trec, off_pb
        ).launch(
            grid=((NT - 1) // CW + 1, 1, 1),
            block=(CW * 32, 1, 1),
            stream=stream,
            use_pdl=not NO_PDL,
        )
        _row_kernel(
            fPos,
            fCell,
            fInv,
            fPbc,
            fAmask,
            fSid,
            fDisp,
            fDist,
            fCol,
            fCount,
            fWs,
            fCnt,
            N,
            NR,
            C,
            row0,
            Hm1,
            off_trec,
            off_pb,
            off_start,
            off_ent,
            rc,
            rc2,
            far,
            wb,
            diag,
            bulk,
        ).launch(
            grid=((NR - 1) // RB + 1, 1, 1),
            block=(RT, 1, 1),
            stream=stream,
            use_pdl=not NO_PDL,
            min_blocks_per_mp=MINB,
            preferred_smem_carveout=100,
        )


_compiled = {}


def _compile(diag=0, direct=False, rb=128, dw=4, bulk=False):
    global RB, RPW, DIRECT_N, DIRECT_W
    if direct:
        DIRECT_N, DIRECT_W = DIRECT_CFG[rb]
    global NO_REDUX_F32, NO_PDL, NO_BULK
    _cc = torch.cuda.get_device_capability()[0]
    NO_REDUX_F32 = _cc < 10
    NO_PDL = NO_BULK = _cc < 9
    RB, RPW = rb, rb // RW
    f32, i32 = cutlass.Float32, cutlass.Int32
    N = cute.SymInt()
    NR = cute.SymInt()
    C = cute.SymInt()
    W = cute.SymInt(width=64)
    Hs = cute.SymInt()

    def fake(dt, shape):
        return make_fake_compact_tensor(
            dt, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=16
        )

    args = (
        fake(f32, (N, 3)),
        fake(f32, (N, 3, 3)),
        fake(f32, (N, 3, 3)),
        fake(f32, (N, 3)),
        fake(i32, (N,)),
        fake(i32, (N,)),
        fake(f32, (NR, C, 3)),
        fake(f32, (NR, C)),
        fake(i32, (NR, C)),
        fake(i32, (NR,)),
        fake(i32, (W,)),
        fake(i32, (Hs,)),
        Int32(1),
        Int32(1),
        Int32(32),
        Int32(0),
        Int32(4096),
        Int32(4096),
        Int32(1),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(1),
        Float32(6.0),
        Float32(36.0),
        Float32(12.0),
        Float32(6.07),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    return cute.compile(_host, *args, diag, direct, bulk, options="--enable-tvm-ffi")


def _get(diag=0, direct=False, rb=128, dw=4, bulk=False):
    key = (diag, direct, rb, dw, bulk, torch.cuda.get_device_capability())
    fn = _compiled.get(key)
    if fn is None:
        fn = _compile(diag, direct, rb, dw, bulk)
        _compiled[key] = fn
    return fn


def _f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def _a4(x):
    return (x + 3) & ~3


_sms = {}


def _pick_rb(NR, cands, dev):
    sms = _sms.get(dev.index)
    if sms is None:
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _sms[dev.index] = sms
    slots = 2 * sms
    best = None
    for rb in cands:
        waves = (-(-NR // rb)) / slots
        eff = waves / math.ceil(waves)
        if best is None or eff > best[0] + 0.02:
            best = (eff, rb)
    return best[1]


@torch.no_grad()
def run(pos, cell, inv, pbc, amask, sid, cutoff, C, row0, NR, nbr_disp, nbr_dist, nbr_col, nbr_cnt):
    N = int(amask.shape[0])
    C = int(C)
    row0 = int(row0)
    NR = int(NR)
    cut = float(cutoff)
    NT = (N + TILE - 1) // TILE
    rc2 = _f32(cut * cut)
    far = _f32(2.0 * cut)
    if N <= DIRECT_CFG[-1][0]:
        cfg = 0 if N <= DIRECT_CFG[0][0] else (1 if N <= DIRECT_CFG[1][0] else 2)
        fn = _get(0, True, cfg, DIRECT_CFG[cfg][1], False)
        fn(
            pos,
            cell,
            inv,
            pbc,
            amask,
            sid,
            nbr_disp,
            nbr_dist,
            nbr_col,
            nbr_cnt,
            nbr_cnt,
            nbr_cnt,
            N,
            NR,
            C,
            row0,
            4096,
            4096,
            1,
            0,
            0,
            0,
            0,
            0,
            NR,
            cut,
            rc2,
            far,
            0.0,
        )
        return
    H = SCAN_V
    while H < 4 * N and H < (1 << 30):
        H *= 2
    SB = max(SCAN_V, H // 1024)
    NB = H // SB
    off_trec = _a4(4 * N)
    off_pb = _a4(off_trec + REC * NT)
    off_start = _a4(off_pb + TILE * NT)
    off_ent = _a4(off_start + H + 1)
    off_bsum = _a4(off_ent + TILE * NT)
    wsz = _a4(off_bsum + NB)
    dev = pos.device
    ws = torch.empty(wsz, dtype=torch.int32, device=dev)
    cnt = torch.empty(H, dtype=torch.int32, device=dev)
    wb = cut * (1.0 + BIN_REL) + BIN_ABS
    rb = 32 if NR <= 16384 else _pick_rb(NR, (64, 56) if cut >= 9.0 else (128, 120, 112, 104), dev)
    fn = _get(0, False, rb, 4, C >= 512 and torch.cuda.get_device_capability(dev)[0] >= 9)
    fn(
        pos,
        cell,
        inv,
        pbc,
        amask,
        sid,
        nbr_disp,
        nbr_dist,
        nbr_col,
        nbr_cnt,
        ws,
        cnt,
        N,
        NR,
        C,
        row0,
        H,
        SB,
        NB,
        off_trec,
        off_pb,
        off_start,
        off_ent,
        off_bsum,
        wsz,
        cut,
        rc2,
        far,
        wb,
    )
