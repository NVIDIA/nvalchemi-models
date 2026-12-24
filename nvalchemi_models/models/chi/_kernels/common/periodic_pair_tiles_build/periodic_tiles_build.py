# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tile-sparse periodic dense table build (contract v3) in CuTe DSL."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from arch_gate import NO_PDL, gdc_launch_dependents, gdc_wait
from cutlass import Boolean, Float32, Float64, Int32, Int64, const_expr

RT = 128
CT = 32
EMPTY = -1e30
LOG2E = 1.4426950408889634
NT = 512
NW = NT // 32
TARGET_THREADS = 131072
FUSE_MAX = 8192
SYM_DENSITY = 0.04
MODE_COUNT = 0
MODE_FILL = 1
GROUP_COUNT = True
GROUP_FILL = False


def tile_config(N, CAPE):
    """(CPT, K): columns per thread and shift slices per pair (pure function of the shape)."""
    TR = (N + RT - 1) // RT
    TC = (N + CT - 1) // CT
    pairs = TR * TC * RT * CT
    target = TARGET_THREADS
    if N > 120 and pairs <= 40960:
        target = pairs
    if N <= 64:
        target = 8 * TARGET_THREADS
    if 768 <= N < 1536 and 200000 <= CAPE < 500000:
        target = 2 * TARGET_THREADS
    if pairs >= 1048576 and 4 * CAPE >= pairs:
        target = 4 * TARGET_THREADS
    cpt, k = 8, 1
    while cpt > 1 and pairs * k // cpt < target:
        cpt //= 2
    while (k < 16 and k * (CT // cpt) < NT or cpt == 1 and k < 128) and pairs * k // cpt < target:
        k *= 2
    return cpt, k


def unit_geom(CPT, K):
    """Column groups, column splits, groups/unit, rows/unit, and units/tile."""
    NCG = CT // CPT
    CSPLIT = max(1, NCG * K // NT)
    NCGU = NCG // CSPLIT
    RR = max(1, NT // (NCG * K))
    return NCG, CSPLIT, NCGU, RR, (RT // RR) * CSPLIT


@cute.jit
def floorf(x: Float32) -> Float32:
    return cute.math.floor(x)


@cute.jit
def ceilf(x: Float32) -> Float32:
    return cute.math.ceil(x)


@cute.jit
def roundf(x: Float32) -> Float32:
    return cute.math.roundeven(x)


@cute.jit
def divmod_small(t: Int32, d: Int32, rd: Float32):
    """Exact divmod for the in-scope nonnegative tile indices using a corrected fp32 estimate."""
    q = Int32(floorf((Float32(t) + Float32(0.5)) * rd))
    r = t - q * d
    if r < 0:
        q = q - 1
        r = r + d
    if r >= d:
        q = q + 1
        r = r - d
    return q, r


@cute.jit
def warp_incl_scan(v: Int32, lane: Int32) -> Int32:
    for i in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync_up(v, 1 << i)
        v = v + (o if lane >= (1 << i) else Int32(0))
    return v


@cute.jit
def block_excl_scan(v: Int32, sW, lane: Int32, warp: Int32):
    """Exclusive scan over the CTA (thread order); returns (prefix, total)."""
    incl = warp_incl_scan(v, lane)
    if lane == 31:
        sW[warp] = incl
    cute.arch.barrier()
    prior = Int32(0)
    if lane < warp:
        prior = sW[lane]
    before = cute.arch.warp_redux_sync(prior, "add")
    return before + incl - v, sW[NW - 1]


@cute.jit
def block_excl_scan3(v: Int32, w: Int32, x: Int32, sW, lane: Int32, warp: Int32):
    """Three exclusive scans over the CTA at once; returns (prefixes, totals)."""
    iv = warp_incl_scan(v, lane)
    iw = warp_incl_scan(w, lane)
    ix = warp_incl_scan(x, lane)
    if lane == 31:
        sW[warp] = iv
        sW[32 + warp] = iw
        sW[64 + warp] = ix
    cute.arch.barrier()
    if warp == 0:
        a = Int32(0)
        c = Int32(0)
        e = Int32(0)
        if lane < NW:
            a = sW[lane]
            c = sW[32 + lane]
            e = sW[64 + lane]
        for i in cutlass.range_constexpr(4):
            off = 1 << i
            oa = cute.arch.shuffle_sync_up(a, off, mask_and_clamp=0)
            oc = cute.arch.shuffle_sync_up(c, off, mask_and_clamp=0)
            oe = cute.arch.shuffle_sync_up(e, off, mask_and_clamp=0)
            a = a + (oa if lane >= off else Int32(0))
            c = c + (oc if lane >= off else Int32(0))
            e = e + (oe if lane >= off else Int32(0))
        if lane < NW:
            sW[lane] = a
            sW[32 + lane] = c
            sW[64 + lane] = e
    cute.arch.barrier()
    bv = Int32(0)
    bw = Int32(0)
    bx = Int32(0)
    if warp > 0:
        bv = sW[warp - 1]
        bw = sW[32 + warp - 1]
        bx = sW[64 + warp - 1]
    return bv + iv - v, bw + iw - w, bx + ix - x, sW[NW - 1], sW[32 + NW - 1], sW[64 + NW - 1]


@cute.jit
def sym_fits(sP, W: cutlass.Constexpr) -> Boolean:
    """Mirror mode is exact when every pair's band count fits a W-bit field: a pair's images inside c1 satisfy |f_k - n_k| <= R_k and |n_k| <= nb_k, so at most prod_k min(floor(2 R_k) + 1, 2 nb_k + 1)."""
    bound = Float32(1.0)
    for k in cutlass.range_constexpr(3):
        nk = cute.arch.fmin(
            floorf(Float32(2.0) * sP[18 + k]) + Float32(1.0),
            Float32(2.0) * sP[21 + k] + Float32(1.0),
        )
        bound = bound * nk
    return bound <= Float32((1 << W) - 1)


@cute.jit
def setup_geom_coop(cell, inv, pbc, prm, delta: Float64, tid: Int32, sP):
    """Cooperative atom-0 setup; padding slots are last, so atom 0 is the first live atom."""
    if tid < 9:
        sP[tid] = cell[tid]
        sP[9 + tid] = inv[tid]
    if tid < 3:
        f0 = inv[tid]
        f1 = inv[3 + tid]
        f2 = inv[6 + tid]
        cv = prm[0] * cute.math.sqrt(cute.fma(f0, f0, cute.fma(f1, f1, f2 * f2)))
        jl = ceilf(cv * Float32(1.0 - 2.0**-19))
        jv = ceilf(cv * Float32(1.0 + 2.0**-19))
        if jl != jv:
            e0 = Float64(f0)
            e1 = Float64(f1)
            e2 = Float64(f2)
            cvk = Float64(prm[0]) * cute.math.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
            ji = Int32(cvk)
            ji = ji + (Int32(1) if Float64(ji) < cvk else Int32(0))
            jv = Float32(ji)
        nbk = jv + Float32(1.0)
        if pbc[tid] <= Float32(0.5):
            nbk = Float32(0.0)
        sP[18 + tid] = cv + Float32(1e-4)
        sP[21 + tid] = nbk
    if tid == 0:
        sP[24] = Float32(Float64(prm[0]) - delta)


@cute.jit
def pair_s1(
    mode: cutlass.Constexpr,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    f0: Float32,
    f1: Float32,
    f2: Float32,
    c00: Float32,
    c01: Float32,
    c02: Float32,
    c10: Float32,
    c11: Float32,
    c12: Float32,
    c20: Float32,
    c21: Float32,
    c22: Float32,
    diag: Boolean,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    nb0: Float32,
    nb1: Float32,
    nb2: Float32,
    c1sq: Float32,
    cdsq: Float32,
    inv_c1sq: Float32,
    halpha: Float32,
    beta: Float32,
    m2: Float32,
    anchor: Float32,
    cdf: Float32,
    inv_delta: Float32,
    ent_pair,
    ent_t,
    ent_b,
    CAPE: Int32,
    pair_id: Int32,
    cnt: Int32,
    anyin: Int32,
    ssum: Float32,
    off: Int32,
    mir,
    mpid: Int32,
    moff: Int32,
):
    """Reach < 0.5: test the sole possible lattice shift without dynamic loops."""
    n0 = cute.arch.fmin(cute.arch.fmax(roundf(f0), -nb0), nb0)
    n1 = cute.arch.fmin(cute.arch.fmax(roundf(f1), -nb1), nb1)
    n2 = cute.arch.fmin(cute.arch.fmax(roundf(f2), -nb2), nb2)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    if diag:
        rx = cute.fma(-n0, c00, dx)
        ry = cute.fma(-n1, c11, dy)
        rz = cute.fma(-n2, c22, dz)
    else:
        rx = cute.fma(-n2, c20, cute.fma(-n1, c10, cute.fma(-n0, c00, dx)))
        ry = cute.fma(-n2, c21, cute.fma(-n1, c11, cute.fma(-n0, c01, dy)))
        rz = cute.fma(-n2, c22, cute.fma(-n1, c12, cute.fma(-n0, c02, dz)))
    d2 = cute.fma(rx, rx, cute.fma(ry, ry, rz * rz))
    inside = d2 < c1sq
    lbv = Float32(EMPTY)
    if const_expr(mode == MODE_COUNT):
        anyin = anyin | (Int32(1) if inside else Int32(0))
        cnt = cnt + (Int32(1) if (inside and d2 > cdsq) else Int32(0))
    else:
        if inside:
            x2 = d2 * inv_c1sq
            lx = cute.math.log2(x2, approx=True, ftz=True)
            xa = cute.math.exp2(halpha * lx, approx=True, ftz=True)
            om = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
            lo = cute.math.log2(om, approx=True, ftz=True)
            env = cute.math.exp2(beta * lo, approx=True, ftz=True)
            b2 = m2 * (Float32(1.0) - env)
            if d2 <= cdsq:
                lbv = b2
            else:
                dd = cute.math.sqrt(d2, approx=True, ftz=True)
                u = (dd - cdf) * inv_delta
                u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
                tt = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
                if off < CAPE:
                    ent_pair[off] = pair_id
                    ent_t[off] = tt
                    ent_b[off] = b2
                off = off + 1
                if mir:
                    if moff < CAPE:
                        ent_pair[moff] = mpid
                        ent_t[moff] = tt
                        ent_b[moff] = b2
                    moff = moff - 1
    return cnt, anyin, lbv, off, moff


@cute.jit
def group_pass(
    sG,
    base: Int32,
    cg: Int32,
    f0: Float32,
    f1: Float32,
    f2: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    nb0: Float32,
    nb1: Float32,
    nb2: Float32,
    CPT: cutlass.Constexpr,
) -> Boolean:
    """Conservative fractional-box test for a row and one group of CPT columns."""
    ok = Boolean(True)
    if const_expr(CPT > 1):
        q = base + 6 * cg
        d = f0 - sG[q]
        n = cute.arch.fmin(cute.arch.fmax(roundf(d), -nb0), nb0)
        e = d - n
        gap = cute.arch.fmax(e, -e) - sG[q + 1] - R0
        d = f1 - sG[q + 2]
        n = cute.arch.fmin(cute.arch.fmax(roundf(d), -nb1), nb1)
        e = d - n
        gap = cute.arch.fmax(gap, cute.arch.fmax(e, -e) - sG[q + 3] - R1)
        d = f2 - sG[q + 4]
        n = cute.arch.fmin(cute.arch.fmax(roundf(d), -nb2), nb2)
        e = d - n
        gap = cute.arch.fmax(gap, cute.arch.fmax(e, -e) - sG[q + 5] - R2)
        ok = gap <= Float32(0.0)
    return ok


@cute.jit
def pair_s2(
    mode: cutlass.Constexpr,
    DIAG: cutlass.Constexpr,
    GUARD: cutlass.Constexpr,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    f0: Float32,
    f1: Float32,
    f2: Float32,
    c00: Float32,
    c01: Float32,
    c02: Float32,
    c10: Float32,
    c11: Float32,
    c12: Float32,
    c20: Float32,
    c21: Float32,
    c22: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    nb0: Float32,
    nb1: Float32,
    nb2: Float32,
    c1sq: Float32,
    cdsq: Float32,
    inv_c1sq: Float32,
    halpha: Float32,
    beta: Float32,
    m2: Float32,
    anchor: Float32,
    cdf: Float32,
    inv_delta: Float32,
    ent_pair,
    ent_t,
    ent_b,
    CAPE: Int32,
    pair_id: Int32,
    cnt: Int32,
    anyin: Int32,
    ssum: Float32,
    off: Int32,
    mir,
    mpid: Int32,
    moff: Int32,
):
    """Reach < 1: test the at-most 2x2x2 shifts in contract enumeration order."""
    one = Float32(1.0)
    b0 = cute.arch.fmax(cute.arch.fmin(floorf(f0), nb0 - one), -nb0)
    b1 = cute.arch.fmax(cute.arch.fmin(floorf(f1), nb1 - one), -nb1)
    b2f = cute.arch.fmax(cute.arch.fmin(floorf(f2), nb2 - one), -nb2)
    g0 = (b0, b0 + one)
    g1 = (b1, b1 + one)
    g2 = (b2f, b2f + one)
    v0 = (Boolean(True), nb0 >= one)
    v1 = (Boolean(True), nb1 >= one)
    v2 = (Boolean(True), nb2 >= one)
    sx = (dx, dx)
    syz = ((dx, dx), (dx, dx))
    if const_expr(DIAG):
        rzs0 = cute.fma(-g2[0], c22, dz)
        rzs1 = cute.fma(-g2[1], c22, dz)
        az = (rzs0 * rzs0, rzs1 * rzs1)
        ry0 = cute.fma(-g1[0], c11, dy)
        ry1 = cute.fma(-g1[1], c11, dy)
        syz = (
            (cute.fma(ry0, ry0, az[0]), cute.fma(ry0, ry0, az[1])),
            (cute.fma(ry1, ry1, az[0]), cute.fma(ry1, ry1, az[1])),
        )
        sx = (cute.fma(-g0[0], c00, dx), cute.fma(-g0[1], c00, dx))
    r0x, r0y, r0z = dx, dy, dz
    if const_expr(not DIAG):
        r0x = cute.fma(-b2f, c20, cute.fma(-b1, c10, cute.fma(-b0, c00, dx)))
        r0y = cute.fma(-b2f, c21, cute.fma(-b1, c11, cute.fma(-b0, c01, dy)))
        r0z = cute.fma(-b2f, c22, cute.fma(-b1, c12, cute.fma(-b0, c02, dz)))
    for i0 in cutlass.range_constexpr(2):
        q0x, q0y, q0z = r0x, r0y, r0z
        if const_expr(not DIAG and i0 == 1):
            q0x, q0y, q0z = q0x - c00, q0y - c01, q0z - c02
        for i1 in cutlass.range_constexpr(2):
            q1x, q1y, q1z = q0x, q0y, q0z
            if const_expr(not DIAG and i1 == 1):
                q1x, q1y, q1z = q1x - c10, q1y - c11, q1z - c12
            v01 = v0[i0] and v1[i1]
            for i2 in cutlass.range_constexpr(2):
                d2 = Float32(0.0)
                if const_expr(DIAG):
                    d2 = cute.fma(sx[i0], sx[i0], syz[i1][i2])
                else:
                    rx, ry, rz = q1x, q1y, q1z
                    if const_expr(i2 == 1):
                        rx, ry, rz = rx - c20, ry - c21, rz - c22
                    d2 = cute.fma(rx, rx, cute.fma(ry, ry, rz * rz))
                inside = v01 and v2[i2] and d2 < c1sq
                if const_expr(mode == MODE_COUNT):
                    anyin = anyin | (Int32(1) if inside else Int32(0))
                    cnt = cnt + (Int32(1) if (inside and d2 > cdsq) else Int32(0))
                else:
                    if const_expr(GUARD):
                        if inside:
                            x2 = d2 * inv_c1sq
                            lx = cute.math.log2(x2, approx=True, ftz=True)
                            xa = cute.math.exp2(halpha * lx, approx=True, ftz=True)
                            om = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
                            lo = cute.math.log2(om, approx=True, ftz=True)
                            env = cute.math.exp2(beta * lo, approx=True, ftz=True)
                            b2 = m2 * (Float32(1.0) - env)
                            if d2 <= cdsq:
                                core_exp = b2 - anchor
                                ssum = ssum + cute.math.exp2(core_exp, approx=True, ftz=True)
                            else:
                                dd = cute.math.sqrt(d2, approx=True, ftz=True)
                                u = (dd - cdf) * inv_delta
                                u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
                                tt = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
                                if off < CAPE:
                                    ent_pair[off] = pair_id
                                    ent_t[off] = tt
                                    ent_b[off] = b2
                                off = off + 1
                                if mir:
                                    if moff < CAPE:
                                        ent_pair[moff] = mpid
                                        ent_t[moff] = tt
                                        ent_b[moff] = b2
                                    moff = moff - 1
                    else:
                        x2 = d2 * inv_c1sq
                        lx = cute.math.log2(x2, approx=True, ftz=True)
                        xa = cute.math.exp2(halpha * lx, approx=True, ftz=True)
                        om = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
                        lo = cute.math.log2(om, approx=True, ftz=True)
                        env = cute.math.exp2(beta * lo, approx=True, ftz=True)
                        b2 = m2 * (Float32(1.0) - env)
                        core = d2 <= cdsq
                        core_exp = b2 - anchor
                        e = cute.math.exp2(core_exp, approx=True, ftz=True)
                        ssum = ssum + (e if (inside and core) else Float32(0.0))
                        if inside and not core:
                            dd = cute.math.sqrt(d2, approx=True, ftz=True)
                            u = (dd - cdf) * inv_delta
                            u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
                            tt = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
                            if off < CAPE:
                                ent_pair[off] = pair_id
                                ent_t[off] = tt
                                ent_b[off] = b2
                            off = off + 1
                            if mir:
                                if moff < CAPE:
                                    ent_pair[moff] = mpid
                                    ent_t[moff] = tt
                                    ent_b[moff] = b2
                                moff = moff - 1
    return cnt, anyin, ssum, off, moff


@cute.jit
def pair_three(
    mode: cutlass.Constexpr,
    DIAG: cutlass.Constexpr,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    f0: Float32,
    f1: Float32,
    f2: Float32,
    c00: Float32,
    c01: Float32,
    c02: Float32,
    c10: Float32,
    c11: Float32,
    c12: Float32,
    c20: Float32,
    c21: Float32,
    c22: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    nb0: Float32,
    nb1: Float32,
    nb2: Float32,
    c1sq: Float32,
    cdsq: Float32,
    inv_c1sq: Float32,
    halpha: Float32,
    beta: Float32,
    m2: Float32,
    anchor: Float32,
    cdf: Float32,
    inv_delta: Float32,
    ent_pair,
    ent_t,
    ent_b,
    CAPE: Int32,
    pair_id: Int32,
    cnt: Int32,
    anyin: Int32,
    ssum: Float32,
    off: Int32,
    mir,
    mpid: Int32,
    moff: Int32,
):
    """Unrolled 3x3x3 shift box for 0.5 < Rk < 1.5, in contract shift order."""
    one = Float32(1.0)
    b0 = cute.arch.fmin(cute.arch.fmax(roundf(f0), -nb0), nb0) - one
    b1 = cute.arch.fmin(cute.arch.fmax(roundf(f1), -nb1), nb1) - one
    b2f = cute.arch.fmin(cute.arch.fmax(roundf(f2), -nb2), nb2) - one
    g0 = (b0, b0 + one, b0 + Float32(2.0))
    g1 = (b1, b1 + one, b1 + Float32(2.0))
    g2 = (b2f, b2f + one, b2f + Float32(2.0))
    v0 = (-g0[0] <= nb0, Boolean(True), g0[2] <= nb0)
    v1 = (-g1[0] <= nb1, Boolean(True), g1[2] <= nb1)
    v2 = (-g2[0] <= nb2, Boolean(True), g2[2] <= nb2)
    sx = (dx, dx, dx)
    syz = ((dx, dx, dx), (dx, dx, dx), (dx, dx, dx))
    if const_expr(DIAG):
        rz3 = (cute.fma(-g2[0], c22, dz), cute.fma(-g2[1], c22, dz), cute.fma(-g2[2], c22, dz))
        az = (rz3[0] * rz3[0], rz3[1] * rz3[1], rz3[2] * rz3[2])
        ry3 = (cute.fma(-g1[0], c11, dy), cute.fma(-g1[1], c11, dy), cute.fma(-g1[2], c11, dy))
        syz = tuple(tuple(cute.fma(ry3[a], ry3[a], az[b]) for b in range(3)) for a in range(3))
        sx = (cute.fma(-g0[0], c00, dx), cute.fma(-g0[1], c00, dx), cute.fma(-g0[2], c00, dx))
    for i0 in cutlass.range_constexpr(3):
        q0x = dx
        q0y = dy
        q0z = dz
        if const_expr(not DIAG):
            q0x = cute.fma(-g0[i0], c00, dx)
            q0y = cute.fma(-g0[i0], c01, dy)
            q0z = cute.fma(-g0[i0], c02, dz)
        for i1 in cutlass.range_constexpr(3):
            q1x = q0x
            q1y = q0y
            q1z = q0z
            if const_expr(not DIAG):
                q1x = cute.fma(-g1[i1], c10, q0x)
                q1y = cute.fma(-g1[i1], c11, q0y)
                q1z = cute.fma(-g1[i1], c12, q0z)
            v01 = v0[i0] and v1[i1]
            for i2 in cutlass.range_constexpr(3):
                d2 = Float32(0.0)
                if const_expr(DIAG):
                    d2 = cute.fma(sx[i0], sx[i0], syz[i1][i2])
                else:
                    rx = cute.fma(-g2[i2], c20, q1x)
                    ry = cute.fma(-g2[i2], c21, q1y)
                    rz = cute.fma(-g2[i2], c22, q1z)
                    d2 = cute.fma(rx, rx, cute.fma(ry, ry, rz * rz))
                inside = v01 and v2[i2] and d2 < c1sq
                core = d2 <= cdsq
                if const_expr(mode == MODE_COUNT):
                    anyin = anyin | (Int32(1) if inside else Int32(0))
                    cnt = cnt + (Int32(1) if (inside and not core) else Int32(0))
                else:
                    if inside:
                        x2 = d2 * inv_c1sq
                        lx = cute.math.log2(x2, approx=True, ftz=True)
                        xa = cute.math.exp2(halpha * lx, approx=True, ftz=True)
                        om = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
                        lo = cute.math.log2(om, approx=True, ftz=True)
                        env = cute.math.exp2(beta * lo, approx=True, ftz=True)
                        b2 = m2 * (Float32(1.0) - env)
                        if core:
                            ssum = ssum + cute.math.exp2(b2 - anchor, approx=True, ftz=True)
                        else:
                            dd = cute.math.sqrt(d2, approx=True, ftz=True)
                            u = (dd - cdf) * inv_delta
                            u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
                            tt = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
                            if off < CAPE:
                                ent_pair[off] = pair_id
                                ent_t[off] = tt
                                ent_b[off] = b2
                            off = off + 1
                            if mir:
                                if moff < CAPE:
                                    ent_pair[moff] = mpid
                                    ent_t[moff] = tt
                                    ent_b[moff] = b2
                                moff = moff - 1
    return cnt, anyin, ssum, off, moff


@cute.jit
def pair_box(
    mode: cutlass.Constexpr,
    DIAG: cutlass.Constexpr,
    K: cutlass.Constexpr,
    kf: Float32,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    f0: Float32,
    f1: Float32,
    f2: Float32,
    c00: Float32,
    c01: Float32,
    c02: Float32,
    c10: Float32,
    c11: Float32,
    c12: Float32,
    c20: Float32,
    c21: Float32,
    c22: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    nb0: Float32,
    nb1: Float32,
    nb2: Float32,
    c1sq: Float32,
    cdsq: Float32,
    inv_c1sq: Float32,
    halpha: Float32,
    beta: Float32,
    m2: Float32,
    anchor: Float32,
    cdf: Float32,
    inv_delta: Float32,
    ent_pair,
    ent_t,
    ent_b,
    CAPE: Int32,
    pair_id: Int32,
    cnt: Int32,
    anyin: Int32,
    ssum: Float32,
    off: Int32,
    mir,
    mpid: Int32,
    moff: Int32,
):
    """Images of one pair (difference d = p_i - p_j, in shift order."""
    lo0 = cute.arch.fmax(ceilf(f0 - R0), -nb0)
    hi0 = cute.arch.fmin(floorf(f0 + R0), nb0)
    lo1 = cute.arch.fmax(ceilf(f1 - R1), -nb1)
    hi1 = cute.arch.fmin(floorf(f1 + R1), nb1)
    lo2 = cute.arch.fmax(ceilf(f2 - R2), -nb2)
    hi2 = cute.arch.fmin(floorf(f2 + R2), nb2)
    l1s = lo1
    h1e = hi1
    if const_expr(K > 1):
        n0c = cute.arch.fmax(hi0 - lo0 + Float32(1.0), Float32(0.0))
        n1c = cute.arch.fmax(hi1 - lo1 + Float32(1.0), Float32(0.0))
        nl = n0c * n1c
        if hi2 < lo2:
            nl = Float32(0.0)
        pb = floorf(kf * nl * Float32(1.0 / K))
        pe = floorf((kf + Float32(1.0)) * nl * Float32(1.0 / K))
        n1d = cute.arch.fmax(n1c, Float32(1.0))
        rc = cute.arch.rcp_approx(n1d)
        a0 = floorf((pb + Float32(0.5)) * rc)
        a1 = floorf((pe - Float32(0.5)) * rc)
        l1s = lo1 + (pb - a0 * n1d)
        h1e = lo1 + (pe - Float32(1.0) - a1 * n1d)
        hi0 = lo0 + a1
        if pe <= pb:
            hi0 = lo0 + a0 - Float32(1.0)
        lo0 = lo0 + a0
    g0 = lo0
    while g0 <= hi0:
        q0x = dx
        q0y = dy
        q0z = dz
        if const_expr(DIAG):
            q0x = cute.fma(-g0, c00, dx)
        else:
            q0x = cute.fma(-g0, c00, dx)
            q0y = cute.fma(-g0, c01, dy)
            q0z = cute.fma(-g0, c02, dz)
        l1 = lo1
        h1 = hi1
        if const_expr(K > 1):
            if g0 == lo0:
                l1 = l1s
            if g0 == hi0:
                h1 = h1e
        g1 = l1
        while g1 <= h1:
            q1x = q0x
            q1y = q0y
            q1z = q0z
            if const_expr(DIAG):
                q1y = cute.fma(-g1, c11, dy)
            else:
                q1x = cute.fma(-g1, c10, q0x)
                q1y = cute.fma(-g1, c11, q0y)
                q1z = cute.fma(-g1, c12, q0z)
            g2 = lo2
            while g2 <= hi2:
                d2 = Float32(0.0)
                if const_expr(DIAG):
                    rz = cute.fma(-g2, c22, dz)
                    d2 = cute.fma(q1x, q1x, cute.fma(q1y, q1y, rz * rz))
                else:
                    rx = cute.fma(-g2, c20, q1x)
                    ry = cute.fma(-g2, c21, q1y)
                    rz = cute.fma(-g2, c22, q1z)
                    d2 = cute.fma(rx, rx, cute.fma(ry, ry, rz * rz))
                if d2 < c1sq:
                    if const_expr(mode == MODE_COUNT):
                        anyin = Int32(1)
                        if d2 > cdsq:
                            cnt = cnt + 1
                    else:
                        x2 = d2 * inv_c1sq
                        lx = cute.math.log2(x2, approx=True, ftz=True)
                        xa = cute.math.exp2(halpha * lx, approx=True, ftz=True)
                        om = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
                        lo = cute.math.log2(om, approx=True, ftz=True)
                        env = cute.math.exp2(beta * lo, approx=True, ftz=True)
                        if d2 <= cdsq:
                            core_exp = cute.fma(-m2, env, m2 - anchor)
                            ssum = ssum + cute.math.exp2(core_exp, approx=True, ftz=True)
                        else:
                            b2 = m2 * (Float32(1.0) - env)
                            dd = cute.math.sqrt(d2, approx=True, ftz=True)
                            u = (dd - cdf) * inv_delta
                            u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
                            tt = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
                            if off < CAPE:
                                ent_pair[off] = pair_id
                                ent_t[off] = tt
                                ent_b[off] = b2
                            off = off + 1
                            if mir:
                                if moff < CAPE:
                                    ent_pair[moff] = mpid
                                    ent_t[moff] = tt
                                    ent_b[moff] = b2
                                moff = moff - 1
                g2 = g2 + Float32(1.0)
            g1 = g1 + Float32(1.0)
        g0 = g0 + Float32(1.0)
    return cnt, anyin, ssum, off, moff


@cute.jit
def scan_tables(
    partial,
    tUB,
    tTS,
    tTI,
    tOrd,
    tile_rowptr,
    tile_cols,
    ent_off,
    counts,
    sS,
    write_out,
    symm,
    T_: Int32,
    TR: Int32,
    TC: Int32,
    NCH: cutlass.Constexpr,
    CAPT: Int32,
    CAPE: Int32,
    tid: Int32,
    lane: Int32,
    warp: Int32,
    WARP_SCAN: cutlass.Constexpr,
    SYM: cutlass.Constexpr,
    clr: Int32,
    flag,
):
    """Tile scan of the count-pass output by one CTA: tUB[e] = entry base of scan entry e (NCH per tile, tile order), tTS[slot] = tile of each kept slot (< min(nnz, CAPT))."""
    U = T_ * NCH
    for i in cutlass.range(tid, U, NT):
        tUB[i] = partial[i]
    cute.arch.barrier()
    nnz = Int32(0)
    nent = Int32(0)
    nhv = Int32(0)
    rTC = Float32(1.0) / Float32(TC)
    if const_expr(WARP_SCAN == 1):
        if warp == 0:
            t = lane
            active = t < T_
            nk = Int32(0)
            ne = Int32(0)
            if active:
                f = Int32(0)
                for g in cutlass.range_constexpr(NCH):
                    v = tUB[t * NCH + g]
                    f = f | (v & 1)
                    ne = ne + (v >> 1)
                nk = f
            ik = warp_incl_scan(nk, lane)
            ie = warp_incl_scan(ne, lane)
            nnz = cute.arch.shuffle_sync(ik, 31, mask=0xFFFFFFFF)
            nent = cute.arch.shuffle_sync(ie, 31, mask=0xFFFFFFFF)
            slot = ik - nk
            eb = ie - ne
            keep = Int32(1) - clr * (Int32(1) if (nnz > CAPT or nent > CAPE) else Int32(0))
            if active:
                a, b = divmod_small(t, TC, rTC)
                base_t = eb
                for g in cutlass.range_constexpr(NCH):
                    v = tUB[t * NCH + g]
                    tUB[t * NCH + g] = eb
                    eb = eb + (v >> 1)
                if write_out:
                    if b == 0:
                        tile_rowptr[a] = slot * keep
                if nk != 0:
                    if slot < CAPT:
                        tTS[slot] = t
                        if write_out:
                            tile_cols[slot] = b
                            ent_off[slot] = Int64(base_t)
                    if write_out:
                        if slot == CAPT:
                            ent_off[slot] = Int64(base_t)
            if lane == 0:
                sS[0] = nnz
                sS[32] = nent
        cute.arch.barrier()
        nnz = sS[0]
        nent = sS[32]
        nhv = nnz
    elif const_expr(WARP_SCAN == 2):
        nwarp = (T_ + 31) // 32
        t = tid
        active = t < T_
        nk = Int32(0)
        ne = Int32(0)
        nh = Int32(0)
        ik = Int32(0)
        ie = Int32(0)
        ih = Int32(0)
        a = Int32(0)
        b = Int32(0)
        if warp < nwarp:
            if active:
                for g in cutlass.range_constexpr(NCH):
                    v = tUB[t * NCH + g]
                    nk = nk | (v & 1)
                    ne = ne + (v >> 1)
                a, b = divmod_small(t, TC, rTC)
                nh = nk
                if const_expr(SYM):
                    if symm and a > (b >> 2):
                        nh = Int32(0)
            ik = warp_incl_scan(nk, lane)
            ie = warp_incl_scan(ne, lane)
            ih = warp_incl_scan(nh, lane)
            if lane == 31:
                sS[warp] = ik
                sS[32 + warp] = ie
                sS[64 + warp] = ih
        cute.arch.barrier()
        wk = Int32(0)
        we = Int32(0)
        wh = Int32(0)
        if lane < nwarp:
            wk = sS[lane]
            we = sS[32 + lane]
            wh = sS[64 + lane]
        pk = wk if lane < warp else Int32(0)
        pe = we if lane < warp else Int32(0)
        ph = wh if lane < warp else Int32(0)
        before_k = cute.arch.warp_redux_sync(pk, "add")
        before_e = cute.arch.warp_redux_sync(pe, "add")
        before_h = cute.arch.warp_redux_sync(ph, "add")
        nnz = cute.arch.warp_redux_sync(wk, "add")
        nent = cute.arch.warp_redux_sync(we, "add")
        nhv = cute.arch.warp_redux_sync(wh, "add")
        keep = Int32(1) - clr * (Int32(1) if (nnz > CAPT or nent > CAPE) else Int32(0))
        if warp < nwarp:
            if active:
                slot = before_k + ik - nk
                eb = before_e + ie - ne
                hidx = before_h + ih - nh
                base_t = eb
                for g in cutlass.range_constexpr(NCH):
                    v = tUB[t * NCH + g]
                    tUB[t * NCH + g] = eb
                    eb = eb + (v >> 1)
                if write_out:
                    if b == 0:
                        tile_rowptr[a] = slot * keep
                if nk != 0:
                    if slot < CAPT:
                        tTS[slot] = t
                        if write_out:
                            tile_cols[slot] = b
                            ent_off[slot] = Int64(base_t)
                    if const_expr(SYM):
                        tTI[t] = slot
                        if nh != 0:
                            tOrd[hidx] = slot
                        else:
                            tOrd[nhv + slot - hidx] = slot
                    if write_out:
                        if slot == CAPT:
                            ent_off[slot] = Int64(base_t)
    else:
        per = (T_ + NT - 1) // NT
        t0 = tid * per
        t1 = t0 + per
        t1 = t1 if t1 < T_ else T_
        nk = Int32(0)
        ne = Int32(0)
        nh = Int32(0)
        for t in cutlass.range(t0, t1):
            f = Int32(0)
            for g in cutlass.range_constexpr(NCH):
                v = tUB[t * NCH + g]
                f = f | (v & 1)
                ne = ne + (v >> 1)
            nk = nk + f
            if const_expr(SYM):
                hv = f
                if symm:
                    a, b = divmod_small(t, TC, rTC)
                    if a > (b >> 2):
                        hv = Int32(0)
                nh = nh + hv
        ek, ee, eh, nnz, nent, nhv = block_excl_scan3(nk, ne, nh, sS, lane, warp)
        keep = Int32(1) - clr * (Int32(1) if (nnz > CAPT or nent > CAPE) else Int32(0))
        slot = ek
        eb = ee
        hidx = eh
        for t in cutlass.range(t0, t1):
            a, b = divmod_small(t, TC, rTC)
            f = Int32(0)
            base_t = eb
            for g in cutlass.range_constexpr(NCH):
                v = tUB[t * NCH + g]
                tUB[t * NCH + g] = eb
                f = f | (v & 1)
                eb = eb + (v >> 1)
            if write_out:
                if b == 0:
                    tile_rowptr[a] = slot * keep
            if f != 0:
                if slot < CAPT:
                    tTS[slot] = t
                    if write_out:
                        tile_cols[slot] = b
                        ent_off[slot] = Int64(base_t)
                if const_expr(SYM):
                    tTI[t] = slot
                    lw = Boolean(False)
                    if symm:
                        lw = a > (b >> 2)
                    if lw:
                        tOrd[nhv + slot - hidx] = slot
                    else:
                        tOrd[hidx] = slot
                        hidx = hidx + 1
                if write_out:
                    if slot == CAPT:
                        ent_off[slot] = Int64(base_t)
                slot = slot + 1
    if write_out:
        if tid == 0:
            ovf = Int32(1) if (nnz > CAPT or nent > CAPE) else Int32(0)
            kp = Int32(1) - clr * ovf
            tile_rowptr[TR] = nnz * kp
            counts[0] = nnz * kp
            counts[1] = nent * kp
            counts[2] = ovf
            if clr != 0:
                flag[0] = flag[0] + ovf
        for i in cutlass.range(nnz + tid, CAPT + 1, NT):
            ent_off[i] = Int64(nent)
        for i in cutlass.range(nnz + tid, CAPT, NT):
            tile_cols[i] = Int32(-1)
    return nnz, nent, nhv


@cute.jit
def load_geom(sP):
    return (
        sP[0],
        sP[1],
        sP[2],
        sP[3],
        sP[4],
        sP[5],
        sP[6],
        sP[7],
        sP[8],
        sP[9],
        sP[10],
        sP[11],
        sP[12],
        sP[13],
        sP[14],
        sP[15],
        sP[16],
        sP[17],
        sP[18],
        sP[19],
        sP[20],
        sP[21],
        sP[22],
        sP[23],
        sP[24],
    )


@cute.jit
def finalize_unit(
    sW,
    partial,
    uprev: Int32,
    par: Int32,
    lane: Int32,
    TC: Int32,
    rTC: Float32,
    symm,
    NCH: cutlass.Constexpr,
    NSB: cutlass.Constexpr,
    SYM: cutlass.Constexpr,
):
    """Warp 0: the deferred scan entries of the previous unit, (band total << 1) | keep."""
    pb_ = (Int32(1) - par) * 2 * NW
    tc = Int32(0)
    ta = Int32(0)
    if lane < NW:
        tc = sW[pb_ + lane]
        ta = sW[pb_ + NW + lane]
    if const_expr(SYM):
        WPS = NW // NSB
        for q in cutlass.range_constexpr(5):
            if const_expr((1 << q) < WPS):
                tc = tc + cute.arch.shuffle_sync_bfly(tc, 1 << q)
                ta = ta | cute.arch.shuffle_sync_bfly(ta, 1 << q)
        if lane < NW and lane % WPS == 0:
            val = tc * 2 + ta
            tp = uprev // NCH
            chp = uprev - tp * NCH
            pabs = chp * NSB + lane // WPS
            partial[tp * 4 + pabs] = val
            if symm:
                ap, bp = divmod_small(tp, TC, rTC)
                if ap < (bp >> 2) and 4 * ap + pabs < TC:
                    partial[((bp >> 2) * TC + 4 * ap + pabs) * 4 + (bp & 3)] = val
    else:
        tc = cute.arch.warp_redux_sync(tc, "add")
        ta = cute.arch.warp_redux_sync(ta, "max")
        if lane == 0:
            partial[uprev] = tc * 2 + ta


@cute.kernel
def count_kernel(
    pos: cute.Tensor,
    cell: cute.Tensor,
    inv: cute.Tensor,
    pbc: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    prm: cute.Tensor,
    tcnt: cute.Tensor,
    partial: cute.Tensor,
    delta: Float64,
    N: Int32,
    TC: Int32,
    U: Int32,
    NHU: Int32,
    CPT: cutlass.Constexpr,
    K: cutlass.Constexpr,
    S3: cutlass.Constexpr,
    SYM: cutlass.Constexpr,
    LIGHT: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    gdc_launch_dependents()
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(Float32, cute.make_layout(6 * 2 * CT), byte_alignment=16)
    sG = smem.allocate_tensor(Float32, cute.make_layout(6 * 2 * CT), byte_alignment=16)
    sW = smem.allocate_tensor(Int32, cute.make_layout(4 * NW), byte_alignment=16)
    sP = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)

    NCG, CSPLIT, NCGU, RR, NCH = unit_geom(CPT, K)
    NSB = RR // 32 if SYM else 1
    W = 32 // CPT
    k = tid % K
    kf = Float32(k)
    cgl = (tid // K) % NCGU
    rl = tid // (K * NCGU)
    setup_geom_coop(cell, inv, pbc, prm, delta, tid, sP)
    cute.arch.barrier()
    (
        c00,
        c01,
        c02,
        c10,
        c11,
        c12,
        c20,
        c21,
        c22,
        i00,
        i01,
        i02,
        i10,
        i11,
        i12,
        i20,
        i21,
        i22,
        R0,
        R1,
        R2,
        nb0,
        nb1,
        nb2,
        cdf,
    ) = load_geom(sP)
    diag = (
        c01 == Float32(0.0)
        and c02 == Float32(0.0)
        and c10 == Float32(0.0)
        and c12 == Float32(0.0)
        and c20 == Float32(0.0)
        and c21 == Float32(0.0)
    )
    diagx = Boolean(False)
    if const_expr(not S3 and not LIGHT):
        diagx = diag
    diagb = Boolean(False)
    if const_expr(not S3 and not (CPT == 8 and K == 1) and K <= 16):
        diagb = diag
    path = Int32(0)
    if const_expr(K == 1):
        rmax = cute.arch.fmax(R0, cute.arch.fmax(R1, R2))
        if rmax < Float32(1.0):
            path = Int32(1)
        if rmax < Float32(0.5):
            path = Int32(2)
        if const_expr(S3):
            if (
                R0 > Float32(0.5)
                and R1 > Float32(0.5)
                and R2 > Float32(0.5)
                and R0 < Float32(1.5)
                and R1 < Float32(1.5)
                and R2 < Float32(1.5)
                and rmax > Float32(1.25)
                and nb0 > Float32(0.0)
                and nb1 > Float32(0.0)
                and nb2 > Float32(0.0)
            ):
                path = Int32(3)
    c1 = prm[0]
    c1sq = c1 * c1
    cdsq = cdf * cdf
    fz = Float32(0.0)
    rTC = Float32(1.0) / Float32(TC)
    symm = Boolean(False)
    nwork = U
    if const_expr(SYM):
        symm = sym_fits(sP, W)
        if symm:
            nwork = NHU
            T4 = (U // NCH) * 4
            for i in cutlass.range(bid * NT + tid, T4, nblk * NT):
                tq = i >> 2
                pq = i & 3
                aq, bq = divmod_small(tq, TC, rTC)
                if aq > (bq >> 2) and 4 * aq + pq >= TC:
                    partial[i] = Int32(0)

    par = Int32(0)
    uprev = Int32(-1)
    for v in cutlass.range(bid, nwork, nblk):
        u = v
        a = Int32(0)
        b = Int32(0)
        t = Int32(0)
        ch = Int32(0)
        if const_expr(SYM):
            if symm:
                n = v // NCH
                ch = v - n * NCH
                while n >= TC - 4 * a:
                    n = n - (TC - 4 * a)
                    a = a + 1
                b = 4 * a + n
                t = a * TC + b
                u = t * NCH + ch
            else:
                t = u // NCH
                ch = u - t * NCH
                a, b = divmod_small(t, TC, rTC)
        else:
            t = u // NCH
            ch = u - t * NCH
            a, b = divmod_small(t, TC, rTC)
        if tid < CT:
            j = b * CT + tid
            jc = j if j < N else N - 1
            qlive = j < N and amask[jc] != 0 and sid[jc] >= 0
            far = Float32(0.0) if qlive else Float32(1.0e6)
            qx = pos[3 * jc] + far
            qy = pos[3 * jc + 1] + far
            qz = pos[3 * jc + 2] + far
            o = par * CT + tid
            sQ[o] = qx
            sQ[2 * CT + o] = qy
            sQ[4 * CT + o] = qz
            sQ[6 * CT + o] = cute.fma(qz, i20, cute.fma(qy, i10, qx * i00))
            sQ[8 * CT + o] = cute.fma(qz, i21, cute.fma(qy, i11, qx * i01))
            sQ[10 * CT + o] = cute.fma(qz, i22, cute.fma(qy, i12, qx * i02))
            if const_expr(CPT > 1):
                if path == 2:
                    f0c = sQ[6 * CT + o]
                    f1c = sQ[8 * CT + o]
                    f2c = sQ[10 * CT + o]
                    lo0, hi0 = f0c, f0c
                    lo1, hi1 = f1c, f1c
                    lo2, hi2 = f2c, f2c
                    for q in cutlass.range_constexpr(3):
                        sh = 1 << q
                        if const_expr(sh < CPT):
                            lo0 = cute.arch.fmin(lo0, cute.arch.shuffle_sync_bfly(lo0, sh))
                            hi0 = cute.arch.fmax(hi0, cute.arch.shuffle_sync_bfly(hi0, sh))
                            lo1 = cute.arch.fmin(lo1, cute.arch.shuffle_sync_bfly(lo1, sh))
                            hi1 = cute.arch.fmax(hi1, cute.arch.shuffle_sync_bfly(hi1, sh))
                            lo2 = cute.arch.fmin(lo2, cute.arch.shuffle_sync_bfly(lo2, sh))
                            hi2 = cute.arch.fmax(hi2, cute.arch.shuffle_sync_bfly(hi2, sh))
                    if tid % CPT == 0:
                        g = par * 6 * CT + 6 * (tid // CPT)
                        half = Float32(0.5)
                        eps = Float32(1e-5)
                        sG[g] = half * (lo0 + hi0)
                        sG[g + 1] = half * (hi0 - lo0) + eps
                        sG[g + 2] = half * (lo1 + hi1)
                        sG[g + 3] = half * (hi1 - lo1) + eps
                        sG[g + 4] = half * (lo2 + hi2)
                        sG[g + 5] = half * (hi2 - lo2) + eps
        cg = (ch % CSPLIT) * NCGU + cgl
        i = a * RT + (ch // CSPLIT) * RR + rl
        ic = i if i < N else N - 1
        live = i < N and amask[ic] != 0 and sid[ic] >= 0
        px = pos[3 * ic]
        py = pos[3 * ic + 1]
        pz = pos[3 * ic + 2]
        fx = cute.fma(pz, i20, cute.fma(py, i10, px * i00))
        fy = cute.fma(pz, i21, cute.fma(py, i11, px * i01))
        fzz = cute.fma(pz, i22, cute.fma(py, i12, px * i02))
        cute.arch.barrier()
        if warp == 0:
            if uprev >= 0:
                finalize_unit(sW, partial, uprev, par, lane, TC, rTC, symm, NCH, NSB, SYM)
        cnt = Int32(0)
        anyin = Int32(0)
        fpk = Int32(0)
        gp = Boolean(True)
        if const_expr(K == 1):
            if path == 2:
                gp = group_pass(sG, par * 6 * CT, cg, fx, fy, fzz, R0, R1, R2, nb0, nb1, nb2, CPT)
        if live and gp:
            if const_expr(K == 1):
                if path == 2:
                    for cc in cutlass.range_constexpr(CPT):
                        o = par * CT + cg * CPT + cc
                        c0 = cnt
                        hit = Int32(0)
                        cnt, hit, sd, od, mo_ = pair_s1(
                            MODE_COUNT,
                            px - sQ[o],
                            py - sQ[2 * CT + o],
                            pz - sQ[4 * CT + o],
                            fx - sQ[6 * CT + o],
                            fy - sQ[8 * CT + o],
                            fzz - sQ[10 * CT + o],
                            c00,
                            c01,
                            c02,
                            c10,
                            c11,
                            c12,
                            c20,
                            c21,
                            c22,
                            diag,
                            R0,
                            R1,
                            R2,
                            nb0,
                            nb1,
                            nb2,
                            c1sq,
                            cdsq,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            tcnt,
                            tcnt,
                            tcnt,
                            Int32(0),
                            Int32(0),
                            cnt,
                            hit,
                            fz,
                            Int32(0),
                            Boolean(False),
                            Int32(0),
                            Int32(0),
                        )
                        anyin = anyin | (hit << cc)
                        if const_expr(SYM):
                            fpk = fpk | ((cnt - c0 + 2 * hit) << (W * cc))
                elif path == 1 and const_expr(not LIGHT):
                    if diagx:
                        for cc in cutlass.range(CPT):
                            o = par * CT + cg * CPT + cc
                            c0 = cnt
                            cnt, anyin, sd, od, mo_ = pair_s2(
                                MODE_COUNT,
                                True,
                                CPT < 8,
                                px - sQ[o],
                                py - sQ[2 * CT + o],
                                pz - sQ[4 * CT + o],
                                fx - sQ[6 * CT + o],
                                fy - sQ[8 * CT + o],
                                fzz - sQ[10 * CT + o],
                                c00,
                                c01,
                                c02,
                                c10,
                                c11,
                                c12,
                                c20,
                                c21,
                                c22,
                                R0,
                                R1,
                                R2,
                                nb0,
                                nb1,
                                nb2,
                                c1sq,
                                cdsq,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                tcnt,
                                tcnt,
                                tcnt,
                                Int32(0),
                                Int32(0),
                                cnt,
                                anyin,
                                fz,
                                Int32(0),
                                Boolean(False),
                                Int32(0),
                                Int32(0),
                            )
                            if const_expr(SYM):
                                fpk = fpk | ((cnt - c0) << (W * cc))
                    else:
                        for cc in cutlass.range(CPT):
                            o = par * CT + cg * CPT + cc
                            c0 = cnt
                            cnt, anyin, sd, od, mo_ = pair_s2(
                                MODE_COUNT,
                                False,
                                CPT < 8,
                                px - sQ[o],
                                py - sQ[2 * CT + o],
                                pz - sQ[4 * CT + o],
                                fx - sQ[6 * CT + o],
                                fy - sQ[8 * CT + o],
                                fzz - sQ[10 * CT + o],
                                c00,
                                c01,
                                c02,
                                c10,
                                c11,
                                c12,
                                c20,
                                c21,
                                c22,
                                R0,
                                R1,
                                R2,
                                nb0,
                                nb1,
                                nb2,
                                c1sq,
                                cdsq,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                tcnt,
                                tcnt,
                                tcnt,
                                Int32(0),
                                Int32(0),
                                cnt,
                                anyin,
                                fz,
                                Int32(0),
                                Boolean(False),
                                Int32(0),
                                Int32(0),
                            )
                            if const_expr(SYM):
                                fpk = fpk | ((cnt - c0) << (W * cc))
                elif path == 3:
                    for cc in cutlass.range_constexpr(CPT):
                        o = par * CT + cg * CPT + cc
                        c0 = cnt
                        cnt, anyin, sd, od, mo_ = pair_three(
                            MODE_COUNT,
                            False,
                            px - sQ[o],
                            py - sQ[2 * CT + o],
                            pz - sQ[4 * CT + o],
                            fx - sQ[6 * CT + o],
                            fy - sQ[8 * CT + o],
                            fzz - sQ[10 * CT + o],
                            c00,
                            c01,
                            c02,
                            c10,
                            c11,
                            c12,
                            c20,
                            c21,
                            c22,
                            R0,
                            R1,
                            R2,
                            nb0,
                            nb1,
                            nb2,
                            c1sq,
                            cdsq,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            tcnt,
                            tcnt,
                            tcnt,
                            Int32(0),
                            Int32(0),
                            cnt,
                            anyin,
                            fz,
                            Int32(0),
                            Boolean(False),
                            Int32(0),
                            Int32(0),
                        )
                        if const_expr(SYM):
                            fpk = fpk | ((cnt - c0) << (W * cc))
                else:
                    if diagb:
                        for cc in cutlass.range(CPT):
                            o = par * CT + cg * CPT + cc
                            c0 = cnt
                            cnt, anyin, sd, od, mo_ = pair_box(
                                MODE_COUNT,
                                True,
                                K,
                                kf,
                                px - sQ[o],
                                py - sQ[2 * CT + o],
                                pz - sQ[4 * CT + o],
                                fx - sQ[6 * CT + o],
                                fy - sQ[8 * CT + o],
                                fzz - sQ[10 * CT + o],
                                c00,
                                c01,
                                c02,
                                c10,
                                c11,
                                c12,
                                c20,
                                c21,
                                c22,
                                R0,
                                R1,
                                R2,
                                nb0,
                                nb1,
                                nb2,
                                c1sq,
                                cdsq,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                tcnt,
                                tcnt,
                                tcnt,
                                Int32(0),
                                Int32(0),
                                cnt,
                                anyin,
                                fz,
                                Int32(0),
                                Boolean(False),
                                Int32(0),
                                Int32(0),
                            )
                            if const_expr(SYM):
                                fpk = fpk | ((cnt - c0) << (W * cc))
                    else:
                        for cc in cutlass.range(CPT):
                            o = par * CT + cg * CPT + cc
                            c0 = cnt
                            cnt, anyin, sd, od, mo_ = pair_box(
                                MODE_COUNT,
                                False,
                                K,
                                kf,
                                px - sQ[o],
                                py - sQ[2 * CT + o],
                                pz - sQ[4 * CT + o],
                                fx - sQ[6 * CT + o],
                                fy - sQ[8 * CT + o],
                                fzz - sQ[10 * CT + o],
                                c00,
                                c01,
                                c02,
                                c10,
                                c11,
                                c12,
                                c20,
                                c21,
                                c22,
                                R0,
                                R1,
                                R2,
                                nb0,
                                nb1,
                                nb2,
                                c1sq,
                                cdsq,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                fz,
                                tcnt,
                                tcnt,
                                tcnt,
                                Int32(0),
                                Int32(0),
                                cnt,
                                anyin,
                                fz,
                                Int32(0),
                                Boolean(False),
                                Int32(0),
                                Int32(0),
                            )
                            if const_expr(SYM):
                                fpk = fpk | ((cnt - c0) << (W * cc))
            else:
                if diagb:
                    for cc in cutlass.range(CPT):
                        o = par * CT + cg * CPT + cc
                        cnt, anyin, sd, od, mo_ = pair_box(
                            MODE_COUNT,
                            True,
                            K,
                            kf,
                            px - sQ[o],
                            py - sQ[2 * CT + o],
                            pz - sQ[4 * CT + o],
                            fx - sQ[6 * CT + o],
                            fy - sQ[8 * CT + o],
                            fzz - sQ[10 * CT + o],
                            c00,
                            c01,
                            c02,
                            c10,
                            c11,
                            c12,
                            c20,
                            c21,
                            c22,
                            R0,
                            R1,
                            R2,
                            nb0,
                            nb1,
                            nb2,
                            c1sq,
                            cdsq,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            tcnt,
                            tcnt,
                            tcnt,
                            Int32(0),
                            Int32(0),
                            cnt,
                            anyin,
                            fz,
                            Int32(0),
                            Boolean(False),
                            Int32(0),
                            Int32(0),
                        )
                else:
                    for cc in cutlass.range(CPT):
                        o = par * CT + cg * CPT + cc
                        cnt, anyin, sd, od, mo_ = pair_box(
                            MODE_COUNT,
                            False,
                            K,
                            kf,
                            px - sQ[o],
                            py - sQ[2 * CT + o],
                            pz - sQ[4 * CT + o],
                            fx - sQ[6 * CT + o],
                            fy - sQ[8 * CT + o],
                            fzz - sQ[10 * CT + o],
                            c00,
                            c01,
                            c02,
                            c10,
                            c11,
                            c12,
                            c20,
                            c21,
                            c22,
                            R0,
                            R1,
                            R2,
                            nb0,
                            nb1,
                            nb2,
                            c1sq,
                            cdsq,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            fz,
                            tcnt,
                            tcnt,
                            tcnt,
                            Int32(0),
                            Int32(0),
                            cnt,
                            anyin,
                            fz,
                            Int32(0),
                            Boolean(False),
                            Int32(0),
                            Int32(0),
                        )
        packed = cnt
        if const_expr(SYM):
            if symm:
                packed = fpk
        tcnt[u * NT + tid] = packed
        wc = cute.arch.warp_redux_sync(cnt, "add")
        wa = Int32(0)
        if cute.arch.vote_any_sync(anyin != 0):
            wa = Int32(1)
        if lane == 0:
            sW[par * 2 * NW + warp] = wc
            sW[par * 2 * NW + NW + warp] = wa
        uprev = u
        par = Int32(1) - par
    cute.arch.barrier()
    if warp == 0:
        if uprev >= 0:
            finalize_unit(sW, partial, uprev, par, lane, TC, rTC, symm, NCH, NSB, SYM)


@cute.kernel
def scan_kernel(
    cell: cute.Tensor,
    inv: cute.Tensor,
    pbc: cute.Tensor,
    prm: cute.Tensor,
    partial: cute.Tensor,
    gUB: cute.Tensor,
    gTS: cute.Tensor,
    gTI: cute.Tensor,
    gOrd: cute.Tensor,
    gN: cute.Tensor,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    ent_off: cute.Tensor,
    counts: cute.Tensor,
    flag: cute.Tensor,
    delta: Float64,
    TR: Int32,
    TC: Int32,
    CAPT: Int32,
    CAPE: Int32,
    clr: Int32,
    NCH: cutlass.Constexpr,
    SYM: cutlass.Constexpr,
    CPT: cutlass.Constexpr,
    USC: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    sS = smem.allocate_tensor(Int32, cute.make_layout(96), byte_alignment=16)
    sP = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
    sU = smem.allocate_tensor(Int32, cute.make_layout(USC if USC > 0 else 1), byte_alignment=16)
    setup_geom_coop(cell, inv, pbc, prm, delta, tid, sP)
    gdc_wait()
    gdc_launch_dependents()
    cute.arch.barrier()
    symm = Boolean(False)
    if const_expr(SYM):
        symm = sym_fits(sP, 32 // CPT)
    T_ = TR * TC
    if const_expr(USC > 0):
        nnz, nent, nhv = scan_tables(
            partial,
            sU,
            gTS,
            gTI,
            gOrd,
            tile_rowptr,
            tile_cols,
            ent_off,
            counts,
            sS,
            True,
            symm,
            T_,
            TR,
            TC,
            NCH,
            CAPT,
            CAPE,
            tid,
            lane,
            warp,
            0,
            SYM,
            clr,
            flag,
        )
        cute.arch.barrier()
        for i in cutlass.range(tid, T_ * NCH, NT):
            gUB[i] = sU[i]
    else:
        nnz, nent, nhv = scan_tables(
            partial,
            gUB,
            gTS,
            gTI,
            gOrd,
            tile_rowptr,
            tile_cols,
            ent_off,
            counts,
            sS,
            True,
            symm,
            T_,
            TR,
            TC,
            NCH,
            CAPT,
            CAPE,
            tid,
            lane,
            warp,
            0,
            SYM,
            clr,
            flag,
        )
    cute.arch.barrier()
    missing_lower = Int32(0)
    if const_expr(SYM):
        if symm:
            rTC = Float32(1.0) / Float32(TC)
            for t in cutlass.range(tid, T_, NT):
                a, b = divmod_small(t, TC, rTC)
                if a > (b >> 2):
                    any_keep = Int32(0)
                    any_empty = Int32(0)
                    for p in cutlass.range_constexpr(NCH):
                        keep = partial[t * NCH + p] & 1
                        any_keep = any_keep | keep
                        any_empty = any_empty | (keep ^ 1)
                    if any_keep != 0 and any_empty != 0:
                        missing_lower = Int32(1)
            warp_missing = cute.arch.vote_any_sync(missing_lower != 0)
            if lane == 0:
                sS[warp] = Int32(1) if warp_missing else Int32(0)
            cute.arch.barrier()
    if tid == 0:
        gN[0] = nhv
        gN[2] = nnz
        gN[3] = nent
        missing = Int32(1)
        if const_expr(SYM):
            if symm:
                missing = Int32(0)
                for w in cutlass.range_constexpr(NW):
                    missing = missing | sS[w]
        gN[1] = missing


@cute.kernel
def fill_kernel(
    pos: cute.Tensor,
    cell: cute.Tensor,
    inv: cute.Tensor,
    pbc: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    prm: cute.Tensor,
    tcnt: cute.Tensor,
    partial: cute.Tensor,
    gUB: cute.Tensor,
    gTS: cute.Tensor,
    gTI: cute.Tensor,
    gOrd: cute.Tensor,
    gN: cute.Tensor,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    lb: cute.Tensor,
    ent_off: cute.Tensor,
    ent_pair: cute.Tensor,
    ent_t: cute.Tensor,
    ent_b: cute.Tensor,
    counts: cute.Tensor,
    flag: cute.Tensor,
    delta: Float64,
    N: Int32,
    TR: Int32,
    TC: Int32,
    CAPT: Int32,
    CAPE: Int32,
    clr: Int32,
    CPT: cutlass.Constexpr,
    K: cutlass.Constexpr,
    FUSED: cutlass.Constexpr,
    UMAX: cutlass.Constexpr,
    TMAX: cutlass.Constexpr,
    S3: cutlass.Constexpr,
    SYM: cutlass.Constexpr,
    LIGHT: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    NCG, CSPLIT, NCGU, RR, NCH = unit_geom(CPT, K)
    NSB = RR // 32 if SYM else 1
    SPT = 4 if SYM else NCH
    W = 32 // CPT
    WMASK = (1 << W) - 1 if W < 32 else -1
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(Float32, cute.make_layout(6 * CT), byte_alignment=16)
    sW = smem.allocate_tensor(Int32, cute.make_layout(96), byte_alignment=16)
    sW2 = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    sRed = smem.allocate_tensor(Float32, cute.make_layout(NW), byte_alignment=16)
    sP = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
    sUB = smem.allocate_tensor(Int32, cute.make_layout(UMAX), byte_alignment=16)
    sTS = smem.allocate_tensor(Int32, cute.make_layout(TMAX), byte_alignment=16)
    SYMF = SYM and FUSED
    sTI = smem.allocate_tensor(Int32, cute.make_layout(TMAX if SYMF else 1), byte_alignment=16)
    sOrd = smem.allocate_tensor(Int32, cute.make_layout(TMAX if SYMF else 1), byte_alignment=16)
    sPM = smem.allocate_tensor(Int32, cute.make_layout(RR * 33 if SYM else 1), byte_alignment=16)
    STAGE = CPT >= 4 and TMAX < 4096
    sL = smem.allocate_tensor(
        Float32, cute.make_layout(RR * (CT + 1) if STAGE else 1), byte_alignment=16
    )

    k = tid % K
    kf = Float32(k)
    cgl = (tid // K) % NCGU
    rl = tid // (K * NCGU)
    setup_geom_coop(cell, inv, pbc, prm, delta, tid, sP)
    gdc_wait()
    cute.arch.barrier()
    symm = Boolean(False)
    if const_expr(SYM):
        symm = sym_fits(sP, W)
    nnz = Int32(0)
    nent = Int32(0)
    nhv = Int32(0)
    missing_lower = Int32(1)
    if const_expr(FUSED):
        scan_mode = 1 if TMAX == 32 else (2 if TMAX <= 256 else 0)
        nnz, nent, nhv = scan_tables(
            partial,
            sUB,
            sTS,
            sTI,
            sOrd,
            tile_rowptr,
            tile_cols,
            ent_off,
            counts,
            sW,
            bid == 0,
            symm,
            TR * TC,
            TR,
            TC,
            SPT,
            CAPT,
            CAPE,
            tid,
            lane,
            warp,
            scan_mode,
            SYM,
            clr,
            flag,
        )
    else:
        nnz = gN[2]
        nent = gN[3]
        if const_expr(SYM):
            nhv = gN[0]
            missing_lower = gN[1]
    cute.arch.barrier()
    (
        c00,
        c01,
        c02,
        c10,
        c11,
        c12,
        c20,
        c21,
        c22,
        i00,
        i01,
        i02,
        i10,
        i11,
        i12,
        i20,
        i21,
        i22,
        R0,
        R1,
        R2,
        nb0,
        nb1,
        nb2,
        cdf,
    ) = load_geom(sP)
    diag = (
        c01 == Float32(0.0)
        and c02 == Float32(0.0)
        and c10 == Float32(0.0)
        and c12 == Float32(0.0)
        and c20 == Float32(0.0)
        and c21 == Float32(0.0)
    )
    diagx = Boolean(False)
    if const_expr(not S3 and not LIGHT):
        diagx = diag
    diagb = Boolean(False)
    if const_expr(not S3 and not (CPT == 8 and K == 1) and K <= 16):
        diagb = diag
    path = Int32(0)
    if const_expr(K == 1):
        rmax = cute.arch.fmax(R0, cute.arch.fmax(R1, R2))
        if rmax < Float32(1.0):
            path = Int32(1)
        if rmax < Float32(0.5):
            path = Int32(2)
        if const_expr(S3):
            if (
                R0 > Float32(0.5)
                and R1 > Float32(0.5)
                and R2 > Float32(0.5)
                and R0 < Float32(1.5)
                and R1 < Float32(1.5)
                and R2 < Float32(1.5)
                and rmax > Float32(1.25)
                and nb0 > Float32(0.0)
                and nb1 > Float32(0.0)
                and nb2 > Float32(0.0)
            ):
                path = Int32(3)
    c1 = prm[0]
    alpha = prm[1]
    beta = prm[2]
    mval = prm[3]
    m2 = mval * Float32(LOG2E)
    anchor = cute.arch.fmax(m2, Float32(0.0))
    c1sq = c1 * c1
    cdsq = cdf * cdf
    inv_c1sq = Float32(1.0) / c1sq
    halpha = Float32(0.5) * alpha
    inv_delta = Float32(1.0) / Float32(delta)

    tail_stride = nblk * NT
    for i in cutlass.range(nent + bid * NT + tid, CAPE, tail_stride * 2):
        ent_pair[i] = Int32(0)
        ent_t[i] = Float32(0.0)
        ent_b[i] = Float32(EMPTY)
        j = i + tail_stride
        if j < CAPE:
            ent_pair[j] = Int32(0)
            ent_t[j] = Float32(0.0)
            ent_b[j] = Float32(EMPTY)

    nval = nnz if nnz < CAPT else CAPT
    rTC = Float32(1.0) / Float32(TC)
    nwork = CAPT
    if const_expr(SYM and not FUSED):
        if missing_lower == 0:
            nwork = nhv + CAPT - nval
    for su in cutlass.range(bid, nwork * NCH, nblk):
        widx = su // NCH
        sidx = widx
        if const_expr(SYM and not FUSED):
            if missing_lower == 0 and widx >= nhv:
                sidx = nval + widx - nhv
        ch = su - widx * NCH
        s = sidx
        t = Int32(0)
        a = Int32(0)
        b = Int32(0)
        active = Boolean(False)
        valid = Boolean(True)
        if sidx < nval:
            if const_expr(SYM):
                if const_expr(FUSED):
                    s = sOrd[sidx]
                else:
                    s = gOrd[sidx]
            valid = s < CAPT
            if valid:
                if const_expr(FUSED):
                    t = sTS[s]
                else:
                    t = gTS[s]
                a, b = divmod_small(t, TC, rTC)
                active = a * RT + (ch // CSPLIT) * RR < N
        if valid:
            if active:
                lower = Boolean(False)
                upper = Boolean(False)
                if const_expr(SYM):
                    if symm:
                        lower = a > (b >> 2)
                        upper = a < (b >> 2)
                if lower:
                    for p in cutlass.range_constexpr(NSB):
                        pabs = ch * NSB + p
                        if (partial[t * 4 + pabs] & 1) == 0:
                            for q in cutlass.range(tid, 32 * CT, NT):
                                lb[(s * RT + 32 * pabs) * CT + q] = Float32(EMPTY)
                else:
                    if tid < CT:
                        j = b * CT + tid
                        jc = j if j < N else N - 1
                        qlive = j < N and amask[jc] != 0 and sid[jc] >= 0
                        far = Float32(0.0) if qlive else Float32(1.0e6)
                        qx = pos[3 * jc] + far
                        qy = pos[3 * jc + 1] + far
                        qz = pos[3 * jc + 2] + far
                        sQ[tid] = qx
                        sQ[CT + tid] = qy
                        sQ[2 * CT + tid] = qz
                        sQ[3 * CT + tid] = cute.fma(qz, i20, cute.fma(qy, i10, qx * i00))
                        sQ[4 * CT + tid] = cute.fma(qz, i21, cute.fma(qy, i11, qx * i01))
                        sQ[5 * CT + tid] = cute.fma(qz, i22, cute.fma(qy, i12, qx * i02))
                    cg = (ch % CSPLIT) * NCGU + cgl
                    lrow = (ch // CSPLIT) * RR + rl
                    i = a * RT + lrow
                    ic = i if i < N else N - 1
                    live = i < N and amask[ic] != 0 and sid[ic] >= 0
                    px = pos[3 * ic]
                    py = pos[3 * ic + 1]
                    pz = pos[3 * ic + 2]
                    fx = cute.fma(pz, i20, cute.fma(py, i10, px * i00))
                    fy = cute.fma(pz, i21, cute.fma(py, i11, px * i01))
                    fzz = cute.fma(pz, i22, cute.fma(py, i12, px * i02))
                    u = t * NCH + ch
                    cntv = tcnt[u * NT + tid]
                    hitmask = Int32(-1)
                    tot = cntv
                    if const_expr(SYM):
                        if symm:
                            tot = Int32(0)
                            hm = Int32(0)
                            for x in cutlass.range_constexpr(CPT):
                                fv = (cntv >> (W * x)) & WMASK
                                if path == 2:
                                    tot = tot + (fv & 1)
                                    hm = hm | (((fv >> 1) & 1) << x)
                                else:
                                    tot = tot + fv
                            if path == 2:
                                hitmask = hm
                            if upper:
                                for x in cutlass.range_constexpr(CPT):
                                    fv = (cntv >> (W * x)) & WMASK
                                    if path == 2:
                                        fv = fv & 1
                                    sPM[rl * 33 + cg * CPT + x] = fv
                    ubase = Int32(0)
                    if const_expr(FUSED):
                        ubase = sUB[u * NSB]
                    else:
                        ubase = gUB[u * NSB]
                    excl, tot_ = block_excl_scan(tot, sW, lane, warp)
                    off = ubase + excl
                    mir_e = Boolean(False)
                    mok = Boolean(False)
                    sm = Int32(0)
                    mrow0 = Int32(0)
                    mcol = Int32(0)
                    if const_expr(SYM):
                        if upper:
                            if tid < NSB:
                                p = tid
                                pabs0 = ch * NSB + p
                                mbp = Int32(0)
                                if 4 * a + pabs0 < TC:
                                    if const_expr(FUSED):
                                        mbp = sUB[((b >> 2) * TC + 4 * a + pabs0) * 4 + (b & 3)]
                                        mbp = mbp - (sUB[u * NSB + p] - ubase)
                                    else:
                                        mbp = gUB[((b >> 2) * TC + 4 * a + pabs0) * 4 + (b & 3)]
                                        mbp = mbp - (gUB[u * NSB + p] - ubase)
                                smp = CAPT
                                if (partial[t * 4 + pabs0] & 1) != 0:
                                    if const_expr(FUSED):
                                        smp = sTI[(b >> 2) * TC + 4 * a + pabs0]
                                    else:
                                        smp = gTI[(b >> 2) * TC + 4 * a + pabs0]
                                sPM[p * 33 + 32] = mbp
                                sW2[NW + pabs0] = smp
                            E = RR // 16
                            L0 = tid * E
                            pb = L0 >> 10
                            cb = (L0 >> 5) & 31
                            r0 = L0 & 31
                            lsum = Int32(0)
                            for e in cutlass.range_constexpr(E):
                                lsum = lsum + sPM[(32 * pb + r0 + e) * 33 + cb]
                            ex2, tt2 = block_excl_scan(lsum, sW2, lane, warp)
                            mb = sPM[pb * 33 + 32]
                            run_ = mb + ex2
                            for e in cutlass.range_constexpr(E):
                                q = (32 * pb + r0 + e) * 33 + cb
                                vv = sPM[q]
                                run_ = run_ + vv
                                sPM[q] = run_ - 1
                            cute.arch.barrier()
                            mir_e = Boolean(True)
                            mp = lrow >> 5
                            mrow0 = 32 * (b & 3)
                            mcol = lrow & 31
                            sm = sW2[NW + mp]
                            mok = sm < CAPT
                    if const_expr(K == 1):
                        if path == 2:
                            for cc in cutlass.range_constexpr(CPT):
                                col = cg * CPT + cc
                                lbv = Float32(EMPTY)
                                moff = Int32(0)
                                mpid = Int32(0)
                                if const_expr(SYM):
                                    if mir_e:
                                        moff = sPM[rl * 33 + col]
                                        mpid = (mrow0 + col) * 32 + mcol
                                if const_expr(SYM):
                                    if (hitmask & (Int32(1) << cc)) != 0:
                                        cd_, ad_, lbv, off, moff = pair_s1(
                                            MODE_FILL,
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            diag,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            Float32(0.0),
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                else:
                                    if live and (hitmask & (Int32(1) << cc)) != 0:
                                        cd_, ad_, lbv, off, moff = pair_s1(
                                            MODE_FILL,
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            diag,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            Float32(0.0),
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                if const_expr(STAGE):
                                    sL[rl * (CT + 1) + col] = lbv
                                else:
                                    lb[(s * RT + lrow) * CT + col] = lbv
                                if mok:
                                    lb[(sm * RT + mrow0 + col) * CT + mcol] = lbv
                        elif path == 1 and const_expr(not LIGHT):
                            if diagx:
                                for cc in cutlass.range(CPT):
                                    col = cg * CPT + cc
                                    ssum = Float32(0.0)
                                    moff = Int32(0)
                                    mpid = Int32(0)
                                    if const_expr(SYM):
                                        if mir_e:
                                            moff = sPM[rl * 33 + col]
                                            mpid = (mrow0 + col) * 32 + mcol
                                    if live:
                                        cd_, ad_, ssum, off, moff = pair_s2(
                                            MODE_FILL,
                                            True,
                                            CPT < 8 or (FUSED and TMAX <= 256),
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            ssum,
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                                    if mok:
                                        lb[(sm * RT + mrow0 + col) * CT + mcol] = val
                            else:
                                for cc in cutlass.range(CPT):
                                    col = cg * CPT + cc
                                    ssum = Float32(0.0)
                                    moff = Int32(0)
                                    mpid = Int32(0)
                                    if const_expr(SYM):
                                        if mir_e:
                                            moff = sPM[rl * 33 + col]
                                            mpid = (mrow0 + col) * 32 + mcol
                                    if live:
                                        cd_, ad_, ssum, off, moff = pair_s2(
                                            MODE_FILL,
                                            False,
                                            CPT < 8 or (FUSED and TMAX <= 256),
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            ssum,
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                                    if mok:
                                        lb[(sm * RT + mrow0 + col) * CT + mcol] = val
                        elif path == 3:
                            if diag:
                                for cc in cutlass.range(CPT):
                                    col = cg * CPT + cc
                                    ssum = Float32(0.0)
                                    moff = Int32(0)
                                    mpid = Int32(0)
                                    if const_expr(SYM):
                                        if mir_e:
                                            moff = sPM[rl * 33 + col]
                                            mpid = (mrow0 + col) * 32 + mcol
                                    if live:
                                        cd_, ad_, ssum, off, moff = pair_three(
                                            MODE_FILL,
                                            True,
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            ssum,
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                                    if mok:
                                        lb[(sm * RT + mrow0 + col) * CT + mcol] = val
                            else:
                                for cc in cutlass.range(CPT):
                                    col = cg * CPT + cc
                                    ssum = Float32(0.0)
                                    moff = Int32(0)
                                    mpid = Int32(0)
                                    if const_expr(SYM):
                                        if mir_e:
                                            moff = sPM[rl * 33 + col]
                                            mpid = (mrow0 + col) * 32 + mcol
                                    if live:
                                        cd_, ad_, ssum, off, moff = pair_three(
                                            MODE_FILL,
                                            False,
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            ssum,
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                                    if mok:
                                        lb[(sm * RT + mrow0 + col) * CT + mcol] = val
                        else:
                            if diagb:
                                for cc in cutlass.range(CPT):
                                    col = cg * CPT + cc
                                    ssum = Float32(0.0)
                                    moff = Int32(0)
                                    mpid = Int32(0)
                                    if const_expr(SYM):
                                        if mir_e:
                                            moff = sPM[rl * 33 + col]
                                            mpid = (mrow0 + col) * 32 + mcol
                                    if live:
                                        cd_, ad_, ssum, off, moff = pair_box(
                                            MODE_FILL,
                                            True,
                                            K,
                                            kf,
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            ssum,
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                                    if mok:
                                        lb[(sm * RT + mrow0 + col) * CT + mcol] = val
                            else:
                                for cc in cutlass.range(CPT):
                                    col = cg * CPT + cc
                                    ssum = Float32(0.0)
                                    moff = Int32(0)
                                    mpid = Int32(0)
                                    if const_expr(SYM):
                                        if mir_e:
                                            moff = sPM[rl * 33 + col]
                                            mpid = (mrow0 + col) * 32 + mcol
                                    if live:
                                        cd_, ad_, ssum, off, moff = pair_box(
                                            MODE_FILL,
                                            False,
                                            K,
                                            kf,
                                            px - sQ[col],
                                            py - sQ[CT + col],
                                            pz - sQ[2 * CT + col],
                                            fx - sQ[3 * CT + col],
                                            fy - sQ[4 * CT + col],
                                            fzz - sQ[5 * CT + col],
                                            c00,
                                            c01,
                                            c02,
                                            c10,
                                            c11,
                                            c12,
                                            c20,
                                            c21,
                                            c22,
                                            R0,
                                            R1,
                                            R2,
                                            nb0,
                                            nb1,
                                            nb2,
                                            c1sq,
                                            cdsq,
                                            inv_c1sq,
                                            halpha,
                                            beta,
                                            m2,
                                            anchor,
                                            cdf,
                                            inv_delta,
                                            ent_pair,
                                            ent_t,
                                            ent_b,
                                            CAPE,
                                            lrow * CT + col,
                                            Int32(0),
                                            Int32(0),
                                            ssum,
                                            off,
                                            mir_e,
                                            mpid,
                                            moff,
                                        )
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                                    if mok:
                                        lb[(sm * RT + mrow0 + col) * CT + mcol] = val
                    else:
                        if diagb:
                            for cc in cutlass.range(CPT):
                                col = cg * CPT + cc
                                ssum = Float32(0.0)
                                moff = Int32(0)
                                if live:
                                    cd_, ad_, ssum, off, moff = pair_box(
                                        MODE_FILL,
                                        True,
                                        K,
                                        kf,
                                        px - sQ[col],
                                        py - sQ[CT + col],
                                        pz - sQ[2 * CT + col],
                                        fx - sQ[3 * CT + col],
                                        fy - sQ[4 * CT + col],
                                        fzz - sQ[5 * CT + col],
                                        c00,
                                        c01,
                                        c02,
                                        c10,
                                        c11,
                                        c12,
                                        c20,
                                        c21,
                                        c22,
                                        R0,
                                        R1,
                                        R2,
                                        nb0,
                                        nb1,
                                        nb2,
                                        c1sq,
                                        cdsq,
                                        inv_c1sq,
                                        halpha,
                                        beta,
                                        m2,
                                        anchor,
                                        cdf,
                                        inv_delta,
                                        ent_pair,
                                        ent_t,
                                        ent_b,
                                        CAPE,
                                        lrow * CT + col,
                                        Int32(0),
                                        Int32(0),
                                        ssum,
                                        off,
                                        Boolean(False),
                                        Int32(0),
                                        moff,
                                    )
                                for q in cutlass.range_constexpr(5):
                                    sh = 1 << q
                                    if const_expr(sh < K):
                                        ssum = ssum + cute.arch.shuffle_sync_bfly(ssum, sh)
                                if const_expr(K > 32):
                                    if lane == 0:
                                        sRed[warp] = ssum
                                    cute.arch.barrier()
                                    if k == 0:
                                        for w2 in cutlass.range_constexpr(1, K // 32):
                                            ssum = ssum + sRed[warp + w2]
                                    cute.arch.barrier()
                                if k == 0:
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                        else:
                            for cc in cutlass.range(CPT):
                                col = cg * CPT + cc
                                ssum = Float32(0.0)
                                moff = Int32(0)
                                if live:
                                    cd_, ad_, ssum, off, moff = pair_box(
                                        MODE_FILL,
                                        False,
                                        K,
                                        kf,
                                        px - sQ[col],
                                        py - sQ[CT + col],
                                        pz - sQ[2 * CT + col],
                                        fx - sQ[3 * CT + col],
                                        fy - sQ[4 * CT + col],
                                        fzz - sQ[5 * CT + col],
                                        c00,
                                        c01,
                                        c02,
                                        c10,
                                        c11,
                                        c12,
                                        c20,
                                        c21,
                                        c22,
                                        R0,
                                        R1,
                                        R2,
                                        nb0,
                                        nb1,
                                        nb2,
                                        c1sq,
                                        cdsq,
                                        inv_c1sq,
                                        halpha,
                                        beta,
                                        m2,
                                        anchor,
                                        cdf,
                                        inv_delta,
                                        ent_pair,
                                        ent_t,
                                        ent_b,
                                        CAPE,
                                        lrow * CT + col,
                                        Int32(0),
                                        Int32(0),
                                        ssum,
                                        off,
                                        Boolean(False),
                                        Int32(0),
                                        moff,
                                    )
                                for q in cutlass.range_constexpr(5):
                                    sh = 1 << q
                                    if const_expr(sh < K):
                                        ssum = ssum + cute.arch.shuffle_sync_bfly(ssum, sh)
                                if const_expr(K > 32):
                                    if lane == 0:
                                        sRed[warp] = ssum
                                    cute.arch.barrier()
                                    if k == 0:
                                        for w2 in cutlass.range_constexpr(1, K // 32):
                                            ssum = ssum + sRed[warp + w2]
                                    cute.arch.barrier()
                                if k == 0:
                                    val = Float32(EMPTY)
                                    if ssum > Float32(0.0):
                                        val = anchor + cute.math.log2(ssum, approx=True, ftz=True)
                                    if const_expr(STAGE):
                                        sL[rl * (CT + 1) + col] = val
                                    else:
                                        lb[(s * RT + lrow) * CT + col] = val
                    cute.arch.barrier()
                    if const_expr(STAGE):
                        UW = NCGU * CPT
                        c0 = (ch % CSPLIT) * UW
                        lrow0 = (ch // CSPLIT) * RR
                        for q in cutlass.range(tid, RR * UW, NT):
                            r2 = q // UW
                            c2 = q - r2 * UW
                            lb[(s * RT + lrow0 + r2) * CT + c0 + c2] = sL[r2 * (CT + 1) + c0 + c2]
            else:
                UW = NCGU * CPT
                for q in cutlass.range(tid, RR * UW, NT):
                    lb[
                        (s * RT + (ch // CSPLIT) * RR + q // UW) * CT + (ch % CSPLIT) * UW + q % UW
                    ] = Float32(EMPTY)


@cute.jit
def _build(
    pos: cute.Tensor,
    cell: cute.Tensor,
    inv: cute.Tensor,
    pbc: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    prm: cute.Tensor,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    lb: cute.Tensor,
    ent_off: cute.Tensor,
    ent_pair: cute.Tensor,
    ent_t: cute.Tensor,
    ent_b: cute.Tensor,
    counts: cute.Tensor,
    tcnt: cute.Tensor,
    partial: cute.Tensor,
    gUB: cute.Tensor,
    gTS: cute.Tensor,
    gTI: cute.Tensor,
    gOrd: cute.Tensor,
    gN: cute.Tensor,
    flag: cute.Tensor,
    delta: Float64,
    N: Int32,
    TR: Int32,
    TC: Int32,
    CAPT: Int32,
    CAPE: Int32,
    GRID1: Int32,
    GRID3: Int32,
    NHU: Int32,
    clr: Int32,
    stream: cuda.CUstream,
    CPT: cutlass.Constexpr,
    K: cutlass.Constexpr,
    FUSED: cutlass.Constexpr,
    UMAX: cutlass.Constexpr,
    TMAX: cutlass.Constexpr,
    S3: cutlass.Constexpr,
    SYM: cutlass.Constexpr,
    USC: cutlass.Constexpr,
    LIGHT: cutlass.Constexpr,
):
    NCG, CSPLIT, NCGU, RR, NCH = unit_geom(CPT, K)
    SPT = 4 if SYM else NCH
    count_kernel(
        pos,
        cell,
        inv,
        pbc,
        amask,
        sid,
        prm,
        tcnt,
        partial,
        delta,
        N,
        TC,
        TR * TC * NCH,
        NHU,
        CPT,
        K,
        S3,
        SYM,
        LIGHT,
    ).launch(
        grid=[GRID1, 1, 1],
        block=[NT, 1, 1],
        stream=stream,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
        use_pdl=FUSED and not NO_PDL,
    )
    if const_expr(not FUSED):
        scan_kernel(
            cell,
            inv,
            pbc,
            prm,
            partial,
            gUB,
            gTS,
            gTI,
            gOrd,
            gN,
            tile_rowptr,
            tile_cols,
            ent_off,
            counts,
            flag,
            delta,
            TR,
            TC,
            CAPT,
            CAPE,
            clr,
            SPT,
            SYM,
            CPT,
            USC,
        ).launch(grid=[1, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=not NO_PDL)
    fill_kernel(
        pos,
        cell,
        inv,
        pbc,
        amask,
        sid,
        prm,
        tcnt,
        partial,
        gUB,
        gTS,
        gTI,
        gOrd,
        gN,
        tile_rowptr,
        tile_cols,
        lb,
        ent_off,
        ent_pair,
        ent_t,
        ent_b,
        counts,
        flag,
        delta,
        N,
        TR,
        TC,
        CAPT,
        CAPE,
        clr,
        CPT,
        K,
        FUSED,
        UMAX,
        TMAX,
        S3,
        SYM,
        LIGHT,
    ).launch(
        grid=[GRID3, 1, 1],
        block=[NT, 1, 1],
        stream=stream,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
        use_pdl=not NO_PDL,
    )


_compiled = {}
_nsm = {}


def _fake1d(dtype):
    n = cute.sym_int()
    return cute.runtime.make_fake_tensor(dtype, (n,), stride=(1,), assumed_align=dtype.width // 8)


def _get_compiled(CPT, K, FUSED, UMAX, TMAX, S3, SYM, USC, LIGHT):
    key = (CPT, K, FUSED, UMAX, TMAX, S3, SYM, USC, LIGHT)
    fn = _compiled.get(key)
    if fn is None:
        args = [
            _fake1d(Float32),
            _fake1d(Float32),
            _fake1d(Float32),
            _fake1d(Float32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Float32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Float32),
            _fake1d(Int64),
            _fake1d(Int32),
            _fake1d(Float32),
            _fake1d(Float32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Int32),
            _fake1d(Int32),
            Float64(0.5),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            CPT,
            K,
            FUSED,
            UMAX,
            TMAX,
            S3,
            SYM,
            USC,
            LIGHT,
        ]
        fn = cute.compile(_build, *args, options="--enable-tvm-ffi")
        _compiled[key] = fn
    return fn


def _pow2(x):
    p = 32
    while p < x:
        p *= 2
    return p


@torch.no_grad()
def run(
    pos,
    cell,
    inv,
    pbc,
    amask,
    sid,
    prm,
    delta,
    n_rows,
    shift_nb,
    cap_t,
    cap_e,
    band_hint,
    tile_rowptr,
    tile_cols,
    lb,
    ent_off,
    ent_pair,
    ent_t,
    ent_b,
    counts,
    flag=None,
):
    """``flag`` (optional, a 1-element int32 tensor): on an overflow the build writes empty tables (rowptr and counts[0:2] = 0; counts[2] = 1) and adds 1 to ``flag``; without it the TRUE counts stay (the eager regrow)."""
    N = int(pos.shape[1])
    TR = (N + RT - 1) // RT
    TC = (N + CT - 1) // CT
    CAPT = int(tile_cols.shape[1])
    CAPE = int(ent_pair.shape[1])
    CPT, K = tile_config(N, CAPE)
    dev = pos.device
    nsm = _nsm.get(dev.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        _nsm[dev.index] = nsm
    T_ = TR * TC
    NHT = sum(max(0, TC - 4 * a) for a in range(TR))
    SYM = K == 1 and CPT >= 2 and TR >= 2 and CAPE >= SYM_DENSITY * N * N
    if SYM:
        while CPT > 2 and NHT * (8 // CPT) < 2 * nsm:
            CPT //= 2
        SYM = NHT * (8 // CPT) * 2 >= 3 * nsm
        if not SYM:
            CPT, K = tile_config(N, CAPE)
    NCG, CSPLIT, NCGU, RR, NCH = unit_geom(CPT, K)
    nunits = T_ * NCH
    USC = 0
    if SYM:
        SPT = 4
        FUSED = T_ <= 256
        UMAX = _pow2(T_ * 4) if FUSED else 32
        TMAX = _pow2(T_) if FUSED else 32
        if not FUSED and T_ * 4 <= 16384:
            USC = _pow2(T_ * 4)
    else:
        SPT = NCH
        FUSED = nunits <= FUSE_MAX and T_ <= FUSE_MAX
        UMAX = _pow2(nunits) if FUSED else 32
        TMAX = _pow2(T_) if FUSED else 32
        if FUSED and CPT == 8 and K == 1 and 1024 < TMAX <= 4096:
            UMAX = 4096
            TMAX = 4096
    S3 = 768 <= N < 1536 and CAPE >= 600000
    nscan = T_ * SPT
    NHU = NHT * NCH
    gsz = 0 if FUSED else nscan + 3 * T_
    scratch = torch.empty(nunits * NT + nscan + 4 + gsz + 1, dtype=torch.int32, device=dev)
    tcnt = scratch[: nunits * NT]
    o = nunits * NT
    partial = scratch[o : o + nscan]
    o += nscan
    gN = scratch[o : o + 4]
    o += 4
    if FUSED:
        gUB = scratch[o : o + 1]
        gTS = gUB
        gTI = gUB
        gOrd = gUB
    else:
        gUB = scratch[o : o + nscan]
        o += nscan
        gTS = scratch[o : o + T_]
        gTI = scratch[o + T_ : o + 2 * T_]
        gOrd = scratch[o + 2 * T_ : o + 3 * T_]
    grid_cap = 2 * nsm
    if not SYM:
        unit_row = TC * NCH
        aligned_cap = (grid_cap // unit_row) * unit_row
        if aligned_cap * 32 >= grid_cap * 31:
            grid_cap = aligned_cap
    LIGHT = 10 * CAPE < T_ * RT * CT
    fn = _get_compiled(CPT, K, FUSED, UMAX, TMAX, S3, SYM, USC, LIGHT)
    fn(
        pos.reshape(-1),
        cell.reshape(-1),
        inv.reshape(-1),
        pbc.reshape(-1),
        amask.reshape(-1),
        sid.reshape(-1),
        prm.reshape(-1),
        tile_rowptr.reshape(-1),
        tile_cols.reshape(-1),
        lb.reshape(-1),
        ent_off.reshape(-1),
        ent_pair.reshape(-1),
        ent_t.reshape(-1),
        ent_b.reshape(-1),
        counts.reshape(-1),
        tcnt,
        partial,
        gUB,
        gTS,
        gTI,
        gOrd,
        gN,
        counts.reshape(-1)[2:3] if flag is None else flag.reshape(-1),
        float(delta),
        N,
        TR,
        TC,
        CAPT,
        CAPE,
        min(NHU if SYM else nunits, grid_cap),
        min(CAPT * NCH, grid_cap),
        NHU,
        0 if flag is None else 1,
    )
