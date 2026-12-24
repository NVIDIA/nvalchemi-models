# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Int64
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.experimental import primitives as prims
from list_bwd_six_term_dense import DM_T, TC_T, k_dmma, prep_body

DH = 128
NB = 64
CD = 24
NCH = 19
CAP_KNEE = 8.0
CAP_W = 2.0
GATE_KNEE = 9.0
GATE_W = 1.0
HARD = -1.0e4
EPS2 = 1e-12
RECW = 7
NG32 = 23
SLW = 2
LIST_MINB = 10
LACC = 68
LIST_WARPS_PER_SM = 12
DENSE_MINB = 2
BATCH = 8
LIST_BATCH = 4
LIST_HPC = 4
WS_BUDGET = 2 << 30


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
def ld4v(t: cute.Tensor, off, frag):
    cute.autovec_copy(cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)), frag)


@cute.jit
def st4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(frag, cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)))


@cute.jit
def atom4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.arch.atomic_add(gptr(t, off, Float32, 16), frag.load(), scope="gpu")


@cute.jit
def atom1(t: cute.Tensor, off, v):
    cute.arch.atomic_add(t.iterator + off, v, scope="gpu")


@cute.jit
def wsum(v):
    for o in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << o)
    return v


@cute.jit
def cta_sync(LW: cutlass.Constexpr[int]):
    if cutlass.const_expr(LW == 1):
        cute.arch.sync_warp()
    else:
        cute.arch.barrier()


@cute.jit
def lane_col_sum(sacc: cute.Tensor, off):
    s0 = sacc[off]
    s1 = sacc[off + LACC]
    s2 = sacc[off + 2 * LACC]
    s3 = sacc[off + 3 * LACC]
    for l2 in cutlass.range_constexpr(1, 8):
        s0 = s0 + sacc[off + (4 * l2) * LACC]
        s1 = s1 + sacc[off + (4 * l2 + 1) * LACC]
        s2 = s2 + sacc[off + (4 * l2 + 2) * LACC]
        s3 = s3 + sacc[off + (4 * l2 + 3) * LACC]
    return (s0 + s1) + (s2 + s3)


@cute.jit
def fabs(x):
    return cute.arch.fmax(x, -x)


@cute.jit
def cap_fn(x):
    ax = fabs(x)
    c = x
    g = Float32(1.0)
    if ax > Float32(CAP_KNEE):
        e = cute.math.exp((ax - Float32(CAP_KNEE)) * Float32(-2.0 / CAP_W))
        r = Float32(1.0) / (Float32(1.0) + e)
        y = Float32(CAP_KNEE) + Float32(CAP_W) * ((Float32(1.0) - e) * r)
        c = y if x >= Float32(0.0) else -y
        g = Float32(4.0) * e * r * r
    return c, g


@cute.jit
def cap_fn64(xd):
    ax = xd if xd >= Float64(0.0) else -xd
    c = xd
    g = Float32(1.0)
    if ax > Float64(CAP_KNEE):
        e2 = cute.math.exp((ax - Float64(CAP_KNEE)) * Float64(2.0 / CAP_W))
        th = Float64(1.0) - Float64(2.0) / (e2 + Float64(1.0))
        y = Float64(CAP_KNEE) + Float64(CAP_W) * th
        c = y if xd >= Float64(0.0) else -y
        g = Float32(Float64(1.0) - th * th)
    return c, g


@cute.jit
def gate_sat(x):
    ax = fabs(x)
    c = x
    g = Float32(1.0)
    if ax > Float32(GATE_KNEE):
        e = cute.math.exp((ax - Float32(GATE_KNEE)) * Float32(-2.0 / GATE_W))
        r = Float32(1.0) / (Float32(1.0) + e)
        y = Float32(GATE_KNEE) + Float32(GATE_W) * ((Float32(1.0) - e) * r)
        c = y if x >= Float32(0.0) else -y
        g = Float32(4.0) * e * r * r
    return c, g


@cute.jit
def taper_fn(d, c, rdl):
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    return t, tp


@cute.jit
def envelope(d, c, a, b):
    xd = d / Float64(c)
    env = Float32(0.0)
    om = Float64(1.0)
    ed = Float32(0.0)
    ec = Float32(0.0)
    ea = Float32(0.0)
    eb = Float32(0.0)
    if xd < Float64(1.0):
        env = Float32(1.0)
        om = Float64(0.0)
        if xd > Float64(0.0):
            ad = Float64(a)
            bd = Float64(b)
            lx = cute.math.log(xd)
            xa = cute.math.exp(ad * lx)
            if xa < Float64(1.0):
                li = cute.math.log1p(-xa)
                om = -cute.math.expm1(bd * li)
                envd = cute.math.exp(bd * li)
                env = Float32(envd)
                ipm1 = cute.math.exp((bd - Float64(1.0)) * li)
                ed = Float32(-bd * ad * ipm1 * xa / d)
                ec = Float32(bd * ad * ipm1 * xa / Float64(c))
                ea = Float32(-bd * ipm1 * xa * lx)
                eb = Float32(envd * li)
            else:
                env = Float32(0.0)
                om = Float64(1.0)
    return env, om, ed, ec, ea, eb


@cute.jit
def mono_dot(g, x, y, z, cubic):
    acc = g[0] * x + g[1] * y + g[2] * z
    acc = acc + g[3] * (x * x) + g[4] * (y * y) + g[5] * (z * z)
    acc = acc + g[6] * (x * y) + g[7] * (x * z) + g[8] * (y * z)
    c3 = g[9] * (x * x * x) + g[10] * (y * y * y) + g[11] * (z * z * z)
    c3 = c3 + g[12] * (x * x * y) + g[13] * (x * x * z) + g[14] * (y * y * x) + g[15] * (y * y * z)
    c3 = c3 + g[16] * (z * z * x) + g[17] * (z * z * y) + g[18] * (x * y * z)
    return acc + c3 * cubic


@cute.jit
def mono_grad_neg(g, x, y, z, cubic):
    gx = g[0] + Float32(2.0) * g[3] * x + g[6] * y + g[7] * z
    gy = g[1] + Float32(2.0) * g[4] * y + g[6] * x + g[8] * z
    gz = g[2] + Float32(2.0) * g[5] * z + g[7] * x + g[8] * y
    gx = gx + cubic * (
        Float32(3.0) * g[9] * x * x
        + Float32(2.0) * g[12] * x * y
        + Float32(2.0) * g[13] * x * z
        + g[14] * y * y
        + g[16] * z * z
        + g[18] * y * z
    )
    gy = gy + cubic * (
        Float32(3.0) * g[10] * y * y
        + g[12] * x * x
        + Float32(2.0) * g[14] * x * y
        + Float32(2.0) * g[15] * y * z
        + g[17] * z * z
        + g[18] * x * z
    )
    gz = gz + cubic * (
        Float32(3.0) * g[11] * z * z
        + g[13] * x * x
        + g[15] * y * y
        + Float32(2.0) * g[16] * x * z
        + Float32(2.0) * g[17] * y * z
        + g[18] * x * y
    )
    return -gx, -gy, -gz


@cute.jit
def real_sh(ux, uy, uz, Y: cute.Tensor):
    x2 = ux * ux
    y2 = uy * uy
    z2 = uz * uz
    two = Float64(2.0)
    three = Float64(3.0)
    four = Float64(4.0)
    Y[0] = Float64(1.0)
    Y[1] = ux
    Y[2] = uy
    Y[3] = uz
    Y[4] = ux * uy
    Y[5] = uy * uz
    Y[6] = two * z2 - x2 - y2
    Y[7] = ux * uz
    Y[8] = x2 - y2
    Y[9] = uy * (three * x2 - y2)
    Y[10] = ux * uy * uz
    Y[11] = uy * (four * z2 - x2 - y2)
    Y[12] = uz * (two * z2 - three * x2 - three * y2)
    Y[13] = ux * (four * z2 - x2 - y2)
    Y[14] = uz * (x2 - y2)
    Y[15] = ux * (x2 - three * y2)


@cute.jit
def real_sh_scalar(a: cutlass.Constexpr[int], ux, uy, uz):
    ux = Float64(ux)
    uy = Float64(uy)
    uz = Float64(uz)
    x2 = ux * ux
    y2 = uy * uy
    z2 = uz * uz
    two = Float64(2.0)
    three = Float64(3.0)
    four = Float64(4.0)
    if cutlass.const_expr(a == 0):
        y = Float64(1.0)
    elif cutlass.const_expr(a == 1):
        y = ux
    elif cutlass.const_expr(a == 2):
        y = uy
    elif cutlass.const_expr(a == 3):
        y = uz
    elif cutlass.const_expr(a == 4):
        y = ux * uy
    elif cutlass.const_expr(a == 5):
        y = uy * uz
    elif cutlass.const_expr(a == 6):
        y = two * z2 - x2 - y2
    elif cutlass.const_expr(a == 7):
        y = ux * uz
    elif cutlass.const_expr(a == 8):
        y = x2 - y2
    elif cutlass.const_expr(a == 9):
        y = uy * (three * x2 - y2)
    elif cutlass.const_expr(a == 10):
        y = ux * uy * uz
    elif cutlass.const_expr(a == 11):
        y = uy * (four * z2 - x2 - y2)
    elif cutlass.const_expr(a == 12):
        y = uz * (two * z2 - three * x2 - three * y2)
    elif cutlass.const_expr(a == 13):
        y = ux * (four * z2 - x2 - y2)
    elif cutlass.const_expr(a == 14):
        y = uz * (x2 - y2)
    else:
        y = ux * (x2 - three * y2)
    return Float32(y)


@cute.jit
def sh_grad(G: cute.Tensor, x, y, z):
    x2 = x * x
    y2 = y * y
    z2 = z * z
    gx = G[1] + G[4] * y + G[6] * (Float32(-2.0) * x) + G[7] * z + G[8] * (Float32(2.0) * x)
    gy = G[2] + G[4] * x + G[5] * z + G[6] * (Float32(-2.0) * y) + G[8] * (Float32(-2.0) * y)
    gz = G[3] + G[5] * y + G[6] * (Float32(4.0) * z) + G[7] * x
    gx = (
        gx
        + G[9] * (Float32(6.0) * x * y)
        + G[10] * (y * z)
        + G[11] * (Float32(-2.0) * x * y)
        + G[12] * (Float32(-6.0) * x * z)
    )
    gy = (
        gy
        + G[9] * (Float32(3.0) * x2 - Float32(3.0) * y2)
        + G[10] * (x * z)
        + G[11] * (Float32(4.0) * z2 - x2 - Float32(3.0) * y2)
        + G[12] * (Float32(-6.0) * y * z)
    )
    gz = (
        gz
        + G[10] * (x * y)
        + G[11] * (Float32(8.0) * y * z)
        + G[12] * (Float32(6.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2)
    )
    gx = (
        gx
        + G[13] * (Float32(4.0) * z2 - Float32(3.0) * x2 - y2)
        + G[14] * (Float32(2.0) * x * z)
        + G[15] * (Float32(3.0) * x2 - Float32(3.0) * y2)
    )
    gy = (
        gy
        + G[13] * (Float32(-2.0) * x * y)
        + G[14] * (Float32(-2.0) * y * z)
        + G[15] * (Float32(-6.0) * x * y)
    )
    gz = gz + G[13] * (Float32(8.0) * x * z) + G[14] * (x2 - y2)
    return gx, gy, gz


@cute.jit
def slot_geom(
    mDisp: cute.Tensor,
    soff,
    dist,
    c0,
    a0,
    b0,
    sw,
    rdl,
    Y: cute.Tensor,
    SH: cute.Tensor,
    SD: cute.Tensor,
):
    rx = ld(mDisp, soff * Int64(3))
    ry = ld(mDisp, soff * Int64(3) + Int64(1))
    rz = ld(mDisp, soff * Int64(3) + Int64(2))
    d64 = Float64(0.0)
    ux = Float64(0.0)
    uy = Float64(0.0)
    uz = Float64(0.0)
    if dist > Float32(0.0):
        d64 = cute.math.sqrt(
            Float64(rx) * Float64(rx) + Float64(ry) * Float64(ry) + Float64(rz) * Float64(rz)
        )
        rd = Float64(1.0) / d64
        ux = -Float64(rx) * rd
        uy = -Float64(ry) * rd
        uz = -Float64(rz) * rd
    d = Float32(d64)
    env, om, ed, ec, ea, eb = envelope(d64, c0, a0, b0)
    t, tp = taper_fn(d, c0, rdl)
    if env > Float32(0.0):
        real_sh(ux, uy, uz, Y)
        sig = Float64(sw) * Float64(0.5)
        rsig = Float64(1.0) / sig
        for r in cutlass.range_constexpr(4):
            z = (d64 - (sig + Float64(sw) * Float64(r))) * rsig
            e = cute.math.exp(Float64(-0.5) * z * z)
            SH[r] = e
            SD[r] = Float32(-z * rsig * e)
    return rx, ry, rz, d, Float32(ux), Float32(uy), Float32(uz), env, om, ed, ec, ea, eb, t, tp


@cute.jit
def gate_dot_spool(sgq: cute.Tensor, Y: cute.Tensor, SH: cute.Tensor, scache: cute.Tensor, crow):
    acc = Float32(0.0)
    gv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for r in cutlass.range_constexpr(4):
        part = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        part.fill(Float32(0.0))
        for a4 in cutlass.range_constexpr(4):
            ld4(scache, Int64(crow + 16 * r + 4 * a4), gv4)
            for e in cutlass.range_constexpr(4):
                b = 16 * r + 4 * a4 + e
                gv = gv4[e]
                product = Float32(sgq[b]) * gv
                part[e] = cute.math.fma(product, Float32(Y[4 * a4 + e]), part[e])
        ps = (part[0] + part[1]) + (part[2] + part[3])
        acc = cute.math.fma(ps, Float32(SH[r]), acc)
    return acc


@cute.jit
def load_geo_b1(mG32: cute.Tensor, mG64: cute.Tensor, soff, GS, Y: cute.Tensor, SH: cute.Tensor):
    t = ld(mG32, Int64(4) * GS + soff)
    env = Float32(1.0)
    mom = ld(mG64, soff)
    for r in cutlass.range_constexpr(4):
        SH[r] = Float64(ld(mG32, Int64(19 + r) * GS + soff))
    ux = ld(mG32, Int64(1) * GS + soff)
    uy = ld(mG32, Int64(2) * GS + soff)
    uz = ld(mG32, Int64(3) * GS + soff)
    for a in cutlass.range_constexpr(16):
        Y[a] = real_sh_scalar(a, ux, uy, uz)
    return env, mom, t


@cute.kernel
def k_init(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgk: cute.Tensor,
    mDnbr: cute.Tensor,
    mDnbrA: cute.Tensor,
    mDpos: cute.Tensor,
    mDposA: cute.Tensor,
    mDpar: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mRst: cute.Tensor,
    mG32: cute.Tensor,
    mG64: cute.Tensor,
    mGnd: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mTcStats: cute.Tensor,
    mCw: cute.Tensor,
    list_cutoff: Float32,
    far: Float32,
    P: Int32,
    N: Int64,
    NR: Int32,
    C: Int32,
    H: Int32,
    HL: Int32,
    row0: Int32,
    WS: Int32,
    sdq_p: Int64,
    sdq_h: Int64,
    sdq_n: Int64,
    sdk_p: Int64,
    sdk_h: Int64,
    sdk_n: Int64,
    sdv_p: Int64,
    sdv_h: Int64,
    sdv_n: Int64,
    sgo_p: Int64,
    sgo_n: Int64,
    sgo_h: Int64,
    NB0: Int32,
    NB1: Int32,
    NB2: Int32,
    NB3: Int32,
    NB4: Int32,
    NB5: Int32,
    WANT_GEOM: cutlass.Constexpr[bool],
    ROLE: cutlass.Constexpr[int],
):
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    z4.fill(0.0)
    f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    if cutlass.const_expr(ROLE == 1):
        wrow = Int64(bx) * Int64(4) + Int64(tidx // 32)
        while wrow < Int64(WS):
            if wrow < Int64(P) * Int64(NR):
                geo_topo_row(
                    mDisp,
                    mDist,
                    mCol,
                    mPar,
                    mG32,
                    mG64,
                    mGnd,
                    mHm,
                    mRst,
                    wrow,
                    wrow,
                    Int64(WS) * Int64(C),
                    C,
                    H,
                    HL,
                    list_cutoff,
                    far,
                )
            wrow = wrow + Int64(NB4) * Int64(4)
        cute.arch.griddepcontrol_wait()
        wrow = Int64(bx) * Int64(4) + Int64(tidx // 32)
        while wrow < Int64(WS):
            if wrow < Int64(P) * Int64(NR):
                count_row(mRst, mCw, wrow, wrow, C, NR, N)
            wrow = wrow + Int64(NB4) * Int64(4)
    else:
        if bx < NB4 + NB5 + NB0:
            lb = bx - NB4 - NB5
            lane = cute.arch.lane_idx()
            nw = Int64(NB0) * Int64(4)
            HD = Int64(H) - Int64(HL)
            rtot = Int64(P) * HD * N
            r = Int64(lb) * Int64(4) + Int64(tidx // 32)
            n = r % N
            ph = r // N
            hd = ph % HD
            p = ph // HD
            dn = nw % N
            dph = nw // N
            dhd = dph % HD
            dp = dph // HD
            while r < rtot:
                h = hd + Int64(HL)
                st4(
                    mDk,
                    p * Int64(sdk_p) + h * Int64(sdk_h) + n * Int64(sdk_n) + Int64(4 * lane),
                    z4,
                )
                st4(
                    mDv,
                    p * Int64(sdv_p) + h * Int64(sdv_h) + n * Int64(sdv_n) + Int64(4 * lane),
                    z4,
                )
                if n < Int64(NR):
                    st4(
                        mDq,
                        p * Int64(sdq_p) + h * Int64(sdq_h) + n * Int64(sdq_n) + Int64(4 * lane),
                        z4,
                    )
                r = r + nw
                n = n + dn
                hd = hd + dhd
                if n >= N:
                    n = n - N
                    hd = hd + Int64(1)
                p = p + dp
                if hd >= HD:
                    hd = hd - HD
                    p = p + Int64(1)
        elif bx < NB4 + NB5 + NB0 + NB1:
            lb = bx - NB4 - NB5 - NB0
            stride = Int64(NB1) * Int64(128)
            t0 = Int64(lb) * Int64(128) + Int64(tidx)
            tot = Int64(P) * Int64(N) * Int64(HL) * Int64(16)
            t = t0
            while t < tot:
                st4(mDgk, t * Int64(4), z4)
                t = t + stride
        elif bx < NB4 + NB5 + NB0 + NB1 + NB2:
            lb = bx - NB4 - NB5 - NB0 - NB1
            stride = Int64(NB2) * Int64(128)
            t0 = Int64(lb) * Int64(128) + Int64(tidx)
            tot = Int64(P) * Int64(NR) * Int64(C) * Int64(3) // Int64(4)
            t = t0
            while t < tot:
                ld4(mDnbrA, t * Int64(4), f4)
                st4(mDnbr, t * Int64(4), f4)
                t = t + stride
        else:
            lb = bx - NB4 - NB5 - NB0 - NB1 - NB2
            stride = Int64(NB3) * Int64(128)
            t0 = Int64(lb) * Int64(128) + Int64(tidx)
            tot = Int64(P) * Int64(N) * Int64(3)
            t = t0
            while t < tot:
                if cutlass.const_expr(WANT_GEOM):
                    st(mDpos, t, Float32(0.0))
                else:
                    st(mDpos, t, ld(mDposA, t))
                t = t + stride
            t = t0
            while t < Int64(P) * Int64(6):
                st(mDpar, t, Float32(0.0))
                t = t + stride
            t = t0
            while t < Int64(P) * N:
                st(mCw, t, Int32(0))
                t = t + stride


@cute.jit
def row_active(mHm: cute.Tensor, row64, H: Int32, HL: Int32):
    lane = cute.arch.lane_idx()
    hm = Float32(0.0)
    if lane < HL:
        hm = ld(mHm, row64 * Int64(H) + Int64(lane))
    return cute.arch.vote_ballot_sync(hm != Float32(0.0))


@cute.jit
def meta_words(C: Int32):
    return Int64(5) * Int64(C) + Int64(3)


@cute.jit
def geo_topo_row(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mG32: cute.Tensor,
    mG64: cute.Tensor,
    mGnd: cute.Tensor,
    mHm: cute.Tensor,
    mRst: cute.Tensor,
    row64,
    wrow,
    GS,
    C: Int32,
    H: Int32,
    HL: Int32,
    list_cutoff: Float32,
    far: Float32,
):
    lane = cute.arch.lane_idx()
    meta_base = wrow * meta_words(C)
    rst_base = meta_base + Int64(2)
    rmap_base = meta_base + Int64(C) + Int64(3)
    wcol_base = meta_base + Int64(2) * Int64(C) + Int64(3)
    raw_base = meta_base + Int64(3) * Int64(C) + Int64(3)
    nwin = Int32(0)
    nruns = Int32(0)
    if row_active(mHm, row64, H, HL) != 0:
        c0 = ld(mPar, 0)
        a0 = ld(mPar, 1)
        b0 = ld(mPar, 2)
        m0 = ld(mPar, 3)
        rdl = Float32(1.0) / ld(mPar, 8)
        sw = list_cutoff * Float32(0.25)
        Y = cute.make_rmem_tensor(cute.make_layout(16), Float64)
        SH = cute.make_rmem_tensor(cute.make_layout(4), Float64)
        SD = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        lmask = ~(Int32(-1) << lane)
        lmask_le = ~(Int32(-2) << lane)
        prevc = Int32(-1)
        l0 = Int32(0)
        done = Int32(0)
        while l0 < C and done == 0:
            sidx = row64 * Int64(C) + Int64(l0 + lane)
            dist = ld(mDist, sidx)
            live = dist < far
            lbal = cute.arch.vote_ballot_sync(live)
            inwin = False
            cv = Int32(-1)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            d = Float32(0.0)
            ux = Float32(0.0)
            uy = Float32(0.0)
            uz = Float32(0.0)
            env = Float32(0.0)
            om = Float64(1.0)
            ed = Float32(0.0)
            ec = Float32(0.0)
            ea = Float32(0.0)
            eb = Float32(0.0)
            t = Float32(0.0)
            tp = Float32(0.0)
            if live:
                cv = ld(mCol, sidx)
                rx, ry, rz, d, ux, uy, uz, env, om, ed, ec, ea, eb, t, tp = slot_geom(
                    mDisp, sidx, dist, c0, a0, b0, sw, rdl, Y, SH, SD
                )
                inwin = env > Float32(0.0)
            wbal = cute.arch.vote_ballot_sync(inwin)
            below = wbal & lmask
            src = Int32(0)
            if below != 0:
                src = Int32(31) - Int32(cute.arch.clz(below))
            cps = cute.arch.shuffle_sync(cv, src)
            cp = prevc
            if below != 0:
                cp = cps
            start = inwin and cv != cp
            sbal = cute.arch.vote_ballot_sync(start)
            kk = nwin + Int32(cute.arch.popc(below))
            if inwin:
                widx = wrow * Int64(C) + Int64(kk)
                st(mG32, widx, d)
                st(mG32, Int64(1) * GS + widx, ux)
                st(mG32, Int64(2) * GS + widx, uy)
                st(mG32, Int64(3) * GS + widx, uz)
                st(mG32, Int64(4) * GS + widx, t)
                st(mG32, Int64(5) * GS + widx, tp)
                st(mG32, Int64(6) * GS + widx, ed)
                st(mG32, Int64(7) * GS + widx, ec)
                st(mG32, Int64(8) * GS + widx, ea)
                st(mG32, Int64(9) * GS + widx, eb)
                st(mG32, Int64(10) * GS + widx, rx)
                for r in cutlass.range_constexpr(4):
                    st(mG32, Int64(11 + r) * GS + widx, SD[r])
                    st(mG32, Int64(19 + r) * GS + widx, Float32(SH[r]))
                st(mG32, Int64(17) * GS + widx, ry)
                st(mG32, Int64(18) * GS + widx, rz)
                st(mG64, widx, Float64(m0) * om)
                for c in cutlass.range_constexpr(3):
                    st(mGnd, Int64(c) * GS + widx, Float64(0.0))
                st(mRst, wcol_base + Int64(kk), cv)
                st(
                    mRst,
                    rmap_base + Int64(kk),
                    nruns + Int32(cute.arch.popc(sbal & lmask_le)) - Int32(1),
                )
                st(mRst, raw_base + Int64(kk), l0 + lane)
            if start:
                st(mRst, rst_base + Int64(nruns + Int32(cute.arch.popc(sbal & lmask))), kk)
            if wbal != 0:
                prevc = cute.arch.shuffle_sync(cv, Int32(31) - Int32(cute.arch.clz(wbal)))
            nruns = nruns + Int32(cute.arch.popc(sbal))
            nwin = nwin + Int32(cute.arch.popc(wbal))
            if cute.arch.popc(lbal) < 32:
                done = Int32(1)
            l0 = l0 + 32
    if lane == 0:
        st(mRst, meta_base, nwin)
        st(mRst, meta_base + Int64(1), nruns)
        st(mRst, rst_base + Int64(nruns), nwin)
    cute.arch.sync_warp()
    stats_base = wrow * Int64(C)
    for r in cutlass.range(lane, nruns, 32):
        s0 = ld(mRst, rst_base + Int64(r))
        s1 = ld(mRst, rst_base + Int64(r) + Int64(1))
        tmax = Float32(-1.0)
        ncnt = Float32(0.0)
        for k in cutlass.range(s0, s1):
            tk = ld(mG32, Int64(4) * GS + stats_base + Int64(k))
            if tk > tmax:
                tmax = tk
                ncnt = Float32(1.0)
            elif tk == tmax:
                ncnt = ncnt + Float32(1.0)
        st(mG32, Int64(15) * GS + stats_base + Int64(r), tmax)
        st(mG32, Int64(16) * GS + stats_base + Int64(r), ncnt)


@cute.jit
def fin_row(
    mDist: cute.Tensor,
    mHm: cute.Tensor,
    mGnd: cute.Tensor,
    mDnbrA: cute.Tensor,
    mDnbr: cute.Tensor,
    mRst: cute.Tensor,
    row64,
    wrow,
    GS,
    C: Int32,
    H: Int32,
    HL: Int32,
    far: Float32,
):
    lane = cute.arch.lane_idx()
    meta_base = wrow * meta_words(C)
    nwin = ld(mRst, meta_base)
    raw_base = meta_base + Int64(3) * Int64(C) + Int64(3)
    for lv in cutlass.range(lane, nwin, 32):
        original = ld(mRst, raw_base + Int64(lv))
        sidx = row64 * Int64(C) + Int64(original)
        widx = wrow * Int64(C) + Int64(lv)
        for c in cutlass.range_constexpr(3):
            g = Float32(ld(mGnd, Int64(c) * GS + widx))
            a = ld(mDnbrA, sidx * Int64(3) + Int64(c))
            st(mDnbr, sidx * Int64(3) + Int64(c), a + g if g != Float32(0.0) else a)


@cute.jit
def count_row(mRst: cute.Tensor, mCw: cute.Tensor, row64, wrow, C: Int32, NR: Int32, N: Int64):
    lane = cute.arch.lane_idx()
    meta_base = wrow * meta_words(C)
    nruns = ld(mRst, meta_base + Int64(1))
    rst_base = meta_base + Int64(2)
    wcol_base = meta_base + Int64(2) * Int64(C) + Int64(3)
    cpos_base = meta_base + Int64(4) * Int64(C) + Int64(3)
    pn = (row64 // Int64(NR)) * N
    for r in cutlass.range(lane, nruns, 32):
        s0 = ld(mRst, rst_base + Int64(r))
        j = ld(mRst, wcol_base + Int64(s0))
        pos = cute.arch.atomic_add(mCw.iterator + (pn + Int64(j)), Int32(1), scope="gpu")
        st(mRst, cpos_base + Int64(r), pos)


SCAN_T = 1024


@cute.kernel
def k_scan(mCw: cute.Tensor, P: Int32, N: Int64):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    scan_body(mCw, P, N)


@cute.kernel
def k_scan_prep(
    mCw: cute.Tensor,
    P: Int32,
    N: Int64,
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mCp: cute.Tensor,
    mTrow: cute.Tensor,
    mTre: cute.Tensor,
    mMsk: cute.Tensor,
    mPar: cute.Tensor,
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mHm: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mRf: cute.Tensor,
    NR: Int32,
    row0: Int32,
    H: Int32,
    HL: Int32,
    TR: Int32,
    T: Int32,
    W: Int64,
    NRB: Int32,
    sgo_p: Int64,
    sgo_n: Int64,
    sgo_h: Int64,
):
    bq, _, _ = cute.arch.block_idx()
    if bq == 0:
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        scan_body(mCw, P, N)
    else:
        cute.arch.griddepcontrol_launch_dependents()
        prep_body(
            bq - 1,
            mRowptr,
            mCols,
            mCp,
            mTrow,
            mTre,
            mMsk,
            mPar,
            mPos,
            mAmask,
            mSid,
            mHm,
            mLse,
            mGo,
            mO32,
            mRf,
            P,
            N,
            NR,
            row0,
            H,
            HL,
            TR,
            T,
            W,
            NRB,
            sgo_p,
            sgo_n,
            sgo_h,
        )
        cute.arch.griddepcontrol_wait()


@cute.jit
def scan_body(mCw: cute.Tensor, P: Int32, N: Int64):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wid = tidx // 32
    smem = cutlass.utils.SmemAllocator()
    swarp = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    K = Int64(P) * N
    cv = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    carry = Int32(0)
    base = Int64(0)
    while base < K:
        k0 = base + Int64(4 * tidx)
        for e in cutlass.range_constexpr(4):
            cv[e] = Int32(0)
            if k0 + Int64(e) < K:
                cv[e] = ld(mCw, k0 + Int64(e))
        tsum = (cv[0] + cv[1]) + (cv[2] + cv[3])
        x = tsum
        for o in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_up(x, offset=1 << o)
            if lane >= (1 << o):
                x = x + y
        if lane == 31:
            swarp[wid] = x
        cute.arch.barrier()
        if wid == 0:
            v = swarp[lane]
            for o in cutlass.range_constexpr(5):
                y = cute.arch.shuffle_sync_up(v, offset=1 << o)
                if lane >= (1 << o):
                    v = v + y
            swarp[lane] = v
        cute.arch.barrier()
        wpre = Int32(0)
        if wid > 0:
            wpre = swarp[wid - 1]
        excl = carry + wpre + x - tsum
        for e in cutlass.range_constexpr(4):
            if k0 + Int64(e) < K:
                st(mCw, K + k0 + Int64(e), excl)
                st(mCw, k0 + Int64(e), Int32(0))
            excl = excl + cv[e]
        carry = carry + swarp[31]
        cute.arch.barrier()
        base = base + Int64(4 * SCAN_T)
    if tidx == 0:
        st(mCw, K + K, carry)


COL_W = 4
COL_EB = 4
COL_HPW = 2


@cute.jit
def warp_sort32(x):
    lane = cute.arch.lane_idx()
    for kb in cutlass.range_constexpr(1, 6):
        for jb in cutlass.range_constexpr(kb - 1, -1, -1):
            jj = 1 << jb
            y = cute.arch.shuffle_sync_bfly(x, offset=jj)
            up = (lane & Int32(1 << kb)) == Int32(0)
            lower = (lane & Int32(jj)) == Int32(0)
            keep_min = up == lower
            mn = x if x < y else y
            mx = y if x < y else x
            x = mn if keep_min else mx
    return x


@cute.kernel
def k_col(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mRec: cute.Tensor,
    mCw: cute.Tensor,
    mDk: cute.Tensor,
    mDq: cute.Tensor,
    mDv: cute.Tensor,
    P: Int32,
    N: Int64,
    NR: Int32,
    C: Int32,
    H: Int32,
    HL: Int32,
    WS: Int32,
    RB: Int64,
    ACC: Int32,
    sq_p: Int64,
    sq_h: Int64,
    sq_n: Int64,
    sgo_p: Int64,
    sgo_n: Int64,
    sgo_h: Int64,
    sdk_p: Int64,
    sdk_h: Int64,
    sdk_n: Int64,
    sdv_p: Int64,
    sdv_h: Int64,
    sdv_n: Int64,
    sdq_p: Int64,
    sdq_h: Int64,
    sdq_n: Int64,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wid = tidx // 32
    bx, by, _ = cute.arch.block_idx()
    hb64 = Int64(by) * Int64(COL_HPW)
    K = Int64(P) * N
    TS = Int64(WS) * Int64(C) * Int64(HL)
    entb = Int64(2) * K + Int64(1)
    qb = cute.make_rmem_tensor(cute.make_layout((4, COL_EB, COL_HPW)), Float32)
    gb = cute.make_rmem_tensor(cute.make_layout((4, COL_EB, COL_HPW)), Float32)
    dk4 = cute.make_rmem_tensor(cute.make_layout((4, COL_HPW)), Float32)
    dv4 = cute.make_rmem_tensor(cute.make_layout((4, COL_HPW)), Float32)
    dkp = cute.make_rmem_tensor(cute.make_layout((4, COL_HPW)), Float32)
    dvp = cute.make_rmem_tensor(cute.make_layout((4, COL_HPW)), Float32)
    mpv = cute.make_rmem_tensor(cute.make_layout(COL_HPW), Float32)
    mdx = cute.make_rmem_tensor(cute.make_layout(COL_HPW), Float32)
    mhm = cute.make_rmem_tensor(cute.make_layout(COL_HPW), Float32)
    spv = cute.make_rmem_tensor(cute.make_layout(COL_HPW), Float32)
    sdx = cute.make_rmem_tensor(cute.make_layout(COL_HPW), Float32)
    shm = cute.make_rmem_tensor(cute.make_layout(COL_HPW), Float32)
    f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    key = Int64(bx) * Int64(COL_W) + Int64(wid)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    if key < K:
        p64 = key // N
        j64 = key % N
        e0 = ld(mCw, K + key)
        e1 = ld(mCw, K + key + Int64(1))
        dk4.fill(0.0)
        dv4.fill(0.0)
        for ec in cutlass.range(e0, e1, 32):
            dkp.fill(Float32(0.0))
            dvp.fill(Float32(0.0))
            mi = Int32(0x3FFFFFF)
            msort = Int32(0x3FFFFFF)
            mpv.fill(0.0)
            mdx.fill(0.0)
            mhm.fill(0.0)
            if ec + lane < e1:
                ev = ld(mCw, entb + Int64(ec + lane))
                w = ev // C
                r = ev - w * C
                i64 = (RB + Int64(w)) % Int64(NR)
                for k in cutlass.range_constexpr(COL_HPW):
                    hk = hb64 + Int64(k)
                    hmk = ld(mHm, (p64 * Int64(NR) + i64) * Int64(H) + hk)
                    ridx = (hk * Int64(WS) + Int64(w)) * Int64(C) + Int64(r)
                    mhm[k] = hmk
                    if hmk != Float32(0.0):
                        mpv[k] = ld(mRec, ridx)
                        mdx[k] = ld(mRec, ridx + Int64(5) * TS)
                mi = Int32(i64)
                msort = w
            srt = warp_sort32(msort * Int32(32) + lane)
            src = srt & Int32(31)
            si = cute.arch.shuffle_sync(mi, src)
            for k in cutlass.range_constexpr(COL_HPW):
                spv[k] = cute.arch.shuffle_sync(mpv[k], src)
                sdx[k] = cute.arch.shuffle_sync(mdx[k], src)
                shm[k] = cute.arch.shuffle_sync(mhm[k], src)
            nc = e1 - ec
            if nc > 32:
                nc = Int32(32)
            for eb in cutlass.range(0, nc, COL_EB):
                for u in cutlass.range_constexpr(COL_EB):
                    iu = cute.arch.shuffle_sync(si, eb + u)
                    if eb + u < nc:
                        for k in cutlass.range_constexpr(COL_HPW):
                            hk = hb64 + Int64(k)
                            ld4(
                                mQ,
                                p64 * Int64(sq_p)
                                + hk * Int64(sq_h)
                                + Int64(iu) * Int64(sq_n)
                                + Int64(4 * lane),
                                qb[None, u, k],
                            )
                            ld4(
                                mGo,
                                p64 * Int64(sgo_p)
                                + Int64(iu) * Int64(sgo_n)
                                + hk * Int64(sgo_h)
                                + Int64(4 * lane),
                                gb[None, u, k],
                            )
                for u in cutlass.range_constexpr(COL_EB):
                    for k in cutlass.range_constexpr(COL_HPW):
                        pu = cute.arch.shuffle_sync(spv[k], eb + u)
                        xu = cute.arch.shuffle_sync(sdx[k], eb + u)
                        hu = cute.arch.shuffle_sync(shm[k], eb + u)
                        if eb + u < nc:
                            for e in cutlass.range_constexpr(4):
                                dkp[e, k] = dkp[e, k] + xu * qb[e, u, k]
                                dvp[e, k] = dvp[e, k] + pu * (gb[e, u, k] * hu)
            for k in cutlass.range_constexpr(COL_HPW):
                for e in cutlass.range_constexpr(4):
                    dk4[e, k] = dk4[e, k] + dkp[e, k]
                    dv4[e, k] = dv4[e, k] + dvp[e, k]
        for k in cutlass.range_constexpr(COL_HPW):
            hk = hb64 + Int64(k)
            koff = p64 * Int64(sdk_p) + hk * Int64(sdk_h) + j64 * Int64(sdk_n) + Int64(4 * lane)
            voff = p64 * Int64(sdv_p) + hk * Int64(sdv_h) + j64 * Int64(sdv_n) + Int64(4 * lane)
            if ACC != Int32(0):
                ld4(mDk, koff, f4)
                for e in cutlass.range_constexpr(4):
                    dk4[e, k] = f4[e] + dk4[e, k]
                ld4(mDv, voff, f4)
                for e in cutlass.range_constexpr(4):
                    dv4[e, k] = f4[e] + dv4[e, k]
            st4(mDk, koff, dk4[None, k])
            st4(mDv, voff, dv4[None, k])


@cute.kernel
def k_geo_slab(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mG32: cute.Tensor,
    mG64: cute.Tensor,
    mGnd: cute.Tensor,
    mDnbrA: cute.Tensor,
    mDnbr: cute.Tensor,
    mHm: cute.Tensor,
    mRst: cute.Tensor,
    mTcs: cute.Tensor,
    mDposA: cute.Tensor,
    mDposOut: cute.Tensor,
    mCw: cute.Tensor,
    P: Int32,
    N: Int64,
    NR: Int32,
    C: Int32,
    H: Int32,
    HL: Int32,
    WS: Int32,
    RB: Int64,
    NB4: Int32,
    NB5: Int32,
    NBP: Int32,
    list_cutoff: Float32,
    far: Float32,
    DO_GEO: cutlass.Constexpr[bool],
    DO_FIN: cutlass.Constexpr[bool],
    DO_POS: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    if bx < NB4:
        GS = Int64(WS) * Int64(C)
        total_rows = Int64(P) * Int64(NR)
        wrow = Int64(bx) * Int64(4) + Int64(tidx // 32)
        while wrow < Int64(WS):
            if cutlass.const_expr(DO_FIN):
                rprev = RB + wrow
                if cutlass.const_expr(DO_GEO):
                    rprev = RB - Int64(WS) + wrow
                if rprev < total_rows:
                    fin_row(mDist, mHm, mGnd, mDnbrA, mDnbr, mRst, rprev, wrow, GS, C, H, HL, far)
            if cutlass.const_expr(DO_GEO):
                row64 = RB + wrow
                if row64 < total_rows:
                    geo_topo_row(
                        mDisp,
                        mDist,
                        mCol,
                        mPar,
                        mG32,
                        mG64,
                        mGnd,
                        mHm,
                        mRst,
                        row64,
                        wrow,
                        GS,
                        C,
                        H,
                        HL,
                        list_cutoff,
                        far,
                    )
                    cute.arch.sync_warp()
                    count_row(mRst, mCw, row64, wrow, C, NR, N)
            wrow = wrow + Int64(NB4) * Int64(4)
    if cutlass.const_expr(DO_POS):
        if bx >= NB4:
            cute.arch.griddepcontrol_wait()
            stride = Int64(NBP) * Int64(128)
            t = Int64(bx - NB4) * Int64(128) + Int64(tidx)
            total = Int64(P) * N * Int64(3)
            while t < total:
                g = ld(mTcs, t)
                a = ld(mDposA, t)
                st(mDposOut, t, a + g if g != Float32(0.0) else a)
                t = t + stride


@cute.kernel
def k_list(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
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
    mDnbrA: cute.Tensor,
    mDpos: cute.Tensor,
    mDposA: cute.Tensor,
    mDposOut: cute.Tensor,
    mRst: cute.Tensor,
    mRec: cute.Tensor,
    mRecI: cute.Tensor,
    mG32: cute.Tensor,
    mG64: cute.Tensor,
    mS32: cute.Tensor,
    mS64: cute.Tensor,
    mGnd: cute.Tensor,
    mCw: cute.Tensor,
    P: Int32,
    N: Int64,
    NR: Int32,
    C: Int32,
    H: Int32,
    HL: Int32,
    WS: Int32,
    RB: Int64,
    scale: Float32,
    scale64: Float64,
    list_cutoff: Float32,
    cubic: Float32,
    far: Float32,
    sq_p: Int64,
    sq_h: Int64,
    sq_n: Int64,
    sk_p: Int64,
    sk_h: Int64,
    sk_n: Int64,
    sv_p: Int64,
    sv_h: Int64,
    sv_n: Int64,
    sgo_p: Int64,
    sgo_n: Int64,
    sgo_h: Int64,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    sdq_p: Int64,
    sdq_h: Int64,
    sdq_n: Int64,
    sdk_p: Int64,
    sdk_h: Int64,
    sdk_n: Int64,
    sdv_p: Int64,
    sdv_h: Int64,
    sdv_n: Int64,
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    WAIT_DENSE: cutlass.Constexpr[bool],
    LW: cutlass.Constexpr[int],
    HPC: cutlass.Constexpr[int],
    LATE_WAIT: cutlass.Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wid = tid // 32
    hw = Int32(0)
    if cutlass.const_expr(HPC > 1):
        hw = tid // 32
        wid = Int32(0)
    bf, _, _ = cute.arch.block_idx()
    NGRP = HL // Int32(HPC)
    bi = bf // NGRP
    bh = (bf % NGRP) * Int32(HPC) + hw
    rvalid = True
    GS = Int64(WS) * Int64(C)
    TS = GS * Int64(HL)
    smem = cutlass.utils.SmemAllocator()
    spool_all = smem.allocate_tensor(
        Float32, cute.make_layout(HPC * LW * 32 * LACC), byte_alignment=16
    )
    base32 = spool_all.iterator + hw * (LW * 32 * LACC)
    spool = cute.make_tensor(base32, cute.make_layout(LW * 32 * LACC))
    STW = 260
    sstage_all = smem.allocate_tensor(Float32, cute.make_layout(HPC * STW), byte_alignment=16)
    sbase = sstage_all.iterator + hw * STW
    sq32 = cute.make_tensor(sbase, cute.make_layout(DH))
    sgo32 = cute.make_tensor(sbase + 128, cute.make_layout(DH))
    sdo = cute.make_tensor(cute.recast_ptr(sbase + 256, dtype=Float64), cute.make_layout(1))
    sacc = spool
    sgq_all = smem.allocate_tensor(Float32, cute.make_layout(HPC * NB), byte_alignment=16)
    sgd_all = smem.allocate_tensor(Float32, cute.make_layout(HPC * 32), byte_alignment=16)
    sgq = cute.make_tensor(sgq_all.iterator + hw * NB, cute.make_layout(NB))
    sgd = cute.make_tensor(sgd_all.iterator + hw * 32, cute.make_layout(32))
    sred = smem.allocate_tensor(Float64, cute.make_layout(2 * LW), byte_alignment=16)
    sdq = smem.allocate_tensor(
        Float32, cute.make_layout(LW * DH if LW > 1 else 4), byte_alignment=16
    )
    sdg = smem.allocate_tensor(
        Float32, cute.make_layout(LW * NB if LW > 1 else 4), byte_alignment=16
    )
    sparam = smem.allocate_tensor(Float32, cute.make_layout(HPC * 3), byte_alignment=16)
    if cutlass.const_expr(not LATE_WAIT):
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    row64 = RB + Int64(bi)
    p64 = row64 // Int64(NR)
    i64 = row64 % Int64(NR)
    h64 = Int64(bh)
    hm = ld(mHm, (p64 * Int64(NR) + i64) * Int64(H) + h64)
    n4 = (C * Int32(3)) // Int32(4)
    c_lo = Int32(0)
    c_hi = Int32(0)
    row4 = Int64(0)
    cpa = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cpb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    if rvalid:
        share = (n4 + HL - Int32(1)) // HL
        c_lo = bh * share
        c_hi = c_lo + share
        if c_hi > n4:
            c_hi = n4
        row4 = row64 * Int64(n4)
    t4a = c_lo + wid * Int32(32) + lane
    t4b = t4a + Int32(32 * LW)
    if t4a < c_hi:
        ld4(mDnbrA, (row4 + Int64(t4a)) * Int64(4), cpa)
    if t4b < c_hi:
        ld4(mDnbrA, (row4 + Int64(t4b)) * Int64(4), cpb)
    if cutlass.const_expr(HPC > 1):
        if not rvalid:
            hm = Float32(0.0)
    _c0 = ld(mPar, 0)
    _a0 = ld(mPar, 1)
    _b0 = ld(mPar, 2)
    m0 = ld(mPar, 3)
    pdl = ld(mPar, 8)
    lse_v = ld(mLse, (p64 * Int64(H) + h64) * Int64(NR) + i64)
    meta_base = Int64(bi) * meta_words(C)
    nlive_raw = ld(mRst, meta_base)
    nruns_raw = ld(mRst, meta_base + Int64(1))
    if bf % NGRP == Int32(0) and hw == Int32(0) and wid == Int32(0):
        Kc = Int64(P) * N
        fpn = p64 * N
        for r_ in cutlass.range(lane, nruns_raw, 32):
            s0_ = ld(mRst, meta_base + Int64(2) + Int64(r_))
            j_ = ld(mRst, meta_base + Int64(2) * Int64(C) + Int64(3) + Int64(s0_))
            pos_ = ld(mRst, meta_base + Int64(4) * Int64(C) + Int64(3) + Int64(r_))
            slot_ = ld(mCw, Kc + fpn + Int64(j_)) + pos_
            st(mCw, Int64(2) * Kc + Int64(1) + Int64(slot_), bi * C + r_)
    qoff = p64 * Int64(sq_p) + h64 * Int64(sq_h) + i64 * Int64(sq_n)
    gooff = p64 * Int64(sgo_p) + i64 * Int64(sgo_n) + h64 * Int64(sgo_h)
    gqoff = p64 * Int64(sgq_p) + i64 * Int64(sgq_n) + h64 * Int64(sgq_h)
    dqoff = p64 * Int64(sdq_p) + h64 * Int64(sdq_h) + i64 * Int64(sdq_n)
    dgqoff = ((p64 * Int64(NR) + i64) * Int64(HL) + h64) * Int64(NB)
    f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    q4s = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    o4s = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    ddoff = ((p64 * Int64(NR) + i64) * Int64(HL) + h64) * Int64(CD)
    if wid == 0:
        ld4(mQ, qoff + Int64(4 * lane), q4s)
        ld4(mGo, gooff + Int64(4 * lane), f4)
        ld4(mO32, ((p64 * Int64(NR) + i64) * Int64(H) + h64) * Int64(DH) + Int64(4 * lane), o4s)
        gqv0 = ld(mGq, gqoff + Int64(2 * lane))
        gqv1 = ld(mGq, gqoff + Int64(2 * lane + 1))
        ddv = Float32(0.0)
        if lane < NCH:
            ddv = ld(mDD, ddoff + Int64(lane))
        for e in cutlass.range_constexpr(4):
            sq32[4 * lane + e] = Float32(q4s[e])
            sgo32[4 * lane + e] = f4[e] * hm
        do64 = Float64(0.0)
        for e in cutlass.range_constexpr(4):
            do64 = do64 + Float64((f4[e] * hm) * o4s[e])
        for o in cutlass.range_constexpr(5):
            do64 = do64 + cute.arch.shuffle_sync_bfly(do64, offset=1 << o)
        if lane == 0:
            sdo[0] = do64
        sgq[2 * lane] = gqv0
        sgq[2 * lane + 1] = gqv1
        if lane < NCH:
            sgd[lane] = ddv * hm
    live_rh = hm != Float32(0.0)
    cta_sync(LW)
    if t4a < c_hi:
        st4(mDnbr, (row4 + Int64(t4a)) * Int64(4), cpa)
    if t4b < c_hi:
        st4(mDnbr, (row4 + Int64(t4b)) * Int64(4), cpb)
    for t4 in cutlass.range(t4b + Int32(32 * LW), c_hi, Int32(32 * LW)):
        ld4(mDnbrA, (row4 + Int64(t4)) * Int64(4), cpa)
        st4(mDnbr, (row4 + Int64(t4)) * Int64(4), cpa)
    dqc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    dqc.fill(0.0)
    _rdl = Float32(1.0) / pdl
    _sw = list_cutoff * Float32(0.25)
    floor = cute.math.exp(m0)
    _slot_base = (p64 * Int64(NR) + i64) * Int64(C)
    geo_base = Int64(bi) * Int64(C)
    wrow = h64 * Int64(WS) + Int64(bi)
    nlive = Int32(0)
    nruns = Int32(0)
    if live_rh:
        nlive = nlive_raw
        nruns = nruns_raw
    rst_base = meta_base + Int64(2)
    rmap_base = meta_base + Int64(C) + Int64(3)
    wcol_base = meta_base + Int64(2) * Int64(C) + Int64(3)
    rpw = (nruns + Int32(LW - 1)) // Int32(LW)
    rlo = wid * rpw
    rhi = rlo + rpw
    if rhi > nruns:
        rhi = nruns
    gdf_tail = C - nruns
    srec_base = wrow * Int64(C)
    rec_base = wrow * Int64(C)
    Y = cute.make_rmem_tensor(cute.make_layout(16), Float32)
    SH = cute.make_rmem_tensor(cute.make_layout(4), Float64)
    SD = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    G = cute.make_rmem_tensor(cute.make_layout(16), Float32)
    g4 = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
    k4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    _v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    kp0 = cute.make_rmem_tensor(cute.make_layout((4, DH // 32)), Float32)
    vp0 = cute.make_rmem_tensor(cute.make_layout((4, DH // 32)), Float32)
    b1_chunks = Int32(0)
    if nlive > wid * Int32(32):
        b1_chunks = (nlive - wid * Int32(32) + Int32(32 * LW - 1)) // Int32(32 * LW)
    for b1_rev in cutlass.range(b1_chunks):
        lb = wid * Int32(32) + (b1_chunks - Int32(1) - b1_rev) * Int32(32 * LW)
        lv = lb + lane
        j_b1 = Int32(0)
        env_b1 = Float32(0.0)
        mom_b1 = Float64(0.0)
        t_b1 = Float32(0.0)
        if lv < nlive:
            j_b1 = ld(mRst, wcol_base + Int64(lv))
            env_b1, mom_b1, t_b1 = load_geo_b1(mG32, mG64, geo_base + Int64(lv), GS, Y, SH)
        for pp in cutlass.range_constexpr(16):
            owner = Int32(2 * pp) + lane // Int32(16)
            src_j = cute.arch.shuffle_sync(j_b1, owner)
            gkoff = p64 * Int64(sgk_p) + Int64(src_j) * Int64(sgk_n) + h64 * Int64(sgk_h)
            crow = (wid * Int32(32) + owner) * Int32(LACC) + Int32(4) * (lane % Int32(16))
            valid_bytes = Int32(16) if lb + owner < nlive else Int32(0)
            prims.cp_async_shared_global(
                gptr(spool, Int64(crow), Float32, 16),
                gptr(mGk, gkoff + Int64(4 * (lane % Int32(16))), Float32, 16),
                16,
                _LCM.CA,
                cp_size=valid_bytes,
            )
            if cutlass.const_expr(pp % 4 == 3):
                cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        if lv < nlive:
            srec = srec_base + Int64(lv)
            w64 = Float64(0.0)
            s = Float32(0.0)
            sp = Float32(-1.0)
            if env_b1 > Float32(0.0):
                sraw = gate_dot_spool(sgq, Y, SH, spool, (wid * Int32(32) + lane) * Int32(LACC))
                s, sp = gate_sat(sraw)
                w64 = cute.math.exp(mom_b1 + Float64(t_b1) * Float64(s))
            st(mS64, srec, w64)
            st(mS32, srec, s)
            st(mS32, srec + Int64(1) * TS, sp)
        cute.arch.sync_warp()
    cta_sync(LW)
    dpart = Float64(0.0)
    psum = Float32(0.0)
    grp = lane // 8
    sub = lane % 8
    kj = Int32(0)
    kden = Float32(0.0)
    kpv = Float32(0.0)
    kxs = Float32(0.0)
    ktmax = Float32(0.0)
    kdpv = Float32(0.0)
    kncnt = Float32(0.0)
    kcx = Float32(0.0)
    kdpvlo = Float32(0.0)
    for rb in cutlass.range(rlo, rhi, 32):
        r = rb + lane
        den64 = Float32(0.0)
        tmax = Float32(-1.0)
        ncnt = Float32(0.0)
        gdfw = Float32(0.0)
        nin = Int32(0)
        gdf1 = Float32(0.0)
        j = Int32(0)
        if r < rhi:
            s0 = ld(mRst, rst_base + Int64(r))
            s1 = ld(mRst, rst_base + Int64(r) + Int64(1))
            j = ld(mRst, wcol_base + Int64(s0))
            tmax = ld(mG32, Int64(15) * GS + geo_base + Int64(r))
            ncnt = ld(mG32, Int64(16) * GS + geo_base + Int64(r))
            for lv in cutlass.range(s0, s1):
                srec = srec_base + Int64(lv)
                sp_l = ld(mS32, srec + Int64(1) * TS)
                w64 = ld(mS64, srec)
                rx = ld(mG32, Int64(10) * GS + geo_base + Int64(lv))
                ry = ld(mG32, Int64(17) * GS + geo_base + Int64(lv))
                rz = ld(mG32, Int64(18) * GS + geo_base + Int64(lv))
                if sp_l >= Float32(0.0):
                    gdf_l = mono_dot(sgd, -rx, -ry, -rz, cubic)
                    if s1 - s0 > Int32(1):
                        if lv < gdf_tail:
                            st(mRec, rec_base + Int64(5) * TS + Int64(nruns + lv), gdf_l)
                        elif lv < Int32(2) * gdf_tail:
                            st(mRec, rec_base + Int64(6) * TS + Int64(nruns + lv - gdf_tail), gdf_l)
                    den64 = den64 + Float32(w64)
                    gdf1 = gdf_l
                    gdfw = cute.math.fma(Float32(w64), gdf1, gdfw)
                    nin = nin + 1
        den = Float32(den64)
        nrun = rhi - rb
        if nrun > Int32(32):
            nrun = Int32(32)
        route_lane = (lane % Int32(4)) * Int32(8)
        xd_lane = Float32(0.0)
        dp_lane = Float32(0.0)
        for pair_begin in cutlass.range(0, nrun, 4):
            myp0 = pair_begin + grp
            if myp0 >= nrun:
                myp0 = Int32(-1)
            jp0 = cute.arch.shuffle_sync(j, myp0 if myp0 >= 0 else Int32(0))
            if myp0 >= 0:
                koff = p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(jp0) * Int64(sk_n)
                voff = p64 * Int64(sv_p) + h64 * Int64(sv_h) + Int64(jp0) * Int64(sv_n)
                for i4 in cutlass.range_constexpr(DH // 32):
                    c4 = 4 * (sub + 8 * i4)
                    ld4(mK, koff + Int64(c4), kp0[None, i4])
                    ld4(mV, voff + Int64(c4), vp0[None, i4])
            for pp in cutlass.range_constexpr(1):
                mypp = myp0
                kpp = kp0
                vpp = vp0
                xa0 = Float32(0.0)
                xa1 = Float32(0.0)
                xa2 = Float32(0.0)
                xa3 = Float32(0.0)
                ya0 = Float32(0.0)
                ya1 = Float32(0.0)
                ya2 = Float32(0.0)
                ya3 = Float32(0.0)
                if mypp >= 0:
                    for i4 in cutlass.range_constexpr(DH // 32):
                        c4 = 4 * (sub + 8 * i4)
                        xa0 = cute.math.fma(Float32(sq32[c4]), kpp[0, i4], xa0)
                        xa1 = cute.math.fma(Float32(sq32[c4 + 1]), kpp[1, i4], xa1)
                        xa2 = cute.math.fma(Float32(sq32[c4 + 2]), kpp[2, i4], xa2)
                        xa3 = cute.math.fma(Float32(sq32[c4 + 3]), kpp[3, i4], xa3)
                        ya0 = cute.math.fma(sgo32[c4], vpp[0, i4], ya0)
                        ya1 = cute.math.fma(sgo32[c4 + 1], vpp[1, i4], ya1)
                        ya2 = cute.math.fma(sgo32[c4 + 2], vpp[2, i4], ya2)
                        ya3 = cute.math.fma(sgo32[c4 + 3], vpp[3, i4], ya3)
                xa = (xa0 + xa1) + (xa2 + xa3)
                ya = (ya0 + ya1) + (ya2 + ya3)
                for o in cutlass.range_constexpr(3):
                    xa = xa + cute.arch.shuffle_sync_bfly(xa, offset=1 << o)
                    ya = ya + cute.arch.shuffle_sync_bfly(ya, offset=1 << o)
                xa_owner = cute.arch.shuffle_sync(xa, route_lane)
                ya_owner = cute.arch.shuffle_sync(ya, route_lane)
                if lane >= pair_begin and lane < pair_begin + Int32(4) and lane < nrun:
                    xd_lane = xa_owner
                    dp_lane = ya_owner
        if r < rhi:
            rec = rec_base + Int64(r)
            pv = Float32(0.0)
            xs = Float32(0.0)
            cxs = Float32(0.0)
            dpvlo = Float32(0.0)
            gdg = Float32(0.0)
            dpv = Float32(0.0)
            if den > Float32(0.0):
                xd = Float64(xd_lane) * scale64
                dpv64 = Float64(dp_lane) - sdo[0]
                gdg64 = Float64(gdfw) / Float64(den64)
                if nin == 1:
                    gdg64 = Float64(gdf1)
                gdg = Float32(gdg64)
                dpg = dpv64 + gdg64
                dpv = Float32(dpg)
                dpvlo = Float32(dpg - Float64(dpv))
                bias = cute.math.log(den64 if den64 > floor else floor)
                cx, cg = cap_fn64(xd)
                xs = cg
                cxs = Float32(cx)
                pexp = Float32(Float64(tmax) * cx + bias - Float64(lse_v))
                pv = cute.math.exp(pexp)
                dpart = dpart + Float64(pv) * gdg64
                psum = psum + pv
            st(mRec, rec, pv)
            st(mRec, rec + Int64(1) * TS, xs)
            st(mRec, rec + Int64(2) * TS, -den if nin == 1 else den)
            st(mRec, rec + Int64(3) * TS, gdg)
            st(mRec, rec + Int64(4) * TS, dpv)
            st(mRec, rec + Int64(5) * TS, cxs)
            st(mRec, rec + Int64(6) * TS, dpvlo)
            kj = j
            kden = den
            kpv = pv
            kxs = xs
            ktmax = tmax
            kdpv = dpv
            kncnt = ncnt
            kcx = cxs
            kdpvlo = dpvlo
        cute.arch.sync_warp()
    psum = wsum(psum)
    for o in cutlass.range_constexpr(5):
        dpart = dpart + cute.arch.shuffle_sync_bfly(dpart, offset=1 << o)
    if cutlass.const_expr(LW > 1):
        if lane == 0:
            sred[2 * wid] = Float64(psum)
            sred[2 * wid + 1] = dpart
        cute.arch.barrier()
        psum = Float32(sred[0])
        dpart = sred[1]
        for w_ in cutlass.range_constexpr(1, LW):
            psum = psum + Float32(sred[2 * w_])
            dpart = dpart + sred[2 * w_ + 1]
    rps = Float32(1.0) / psum
    delta64 = dpart * Float64(rps)
    q4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(4):
        q4[e] = Float32(sq32[4 * lane + e])
        o4[e] = sgo32[4 * lane + e]
    _a4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    sv = cute.make_rmem_tensor(cute.make_layout(LIST_BATCH), Int32)
    kb = cute.make_rmem_tensor(cute.make_layout((4, LIST_BATCH)), Float32)
    kn = cute.make_rmem_tensor(cute.make_layout((4, LIST_BATCH)), Float32)
    svn = cute.make_rmem_tensor(cute.make_layout(LIST_BATCH), Int32)
    dqt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    last_rb = rlo + ((rhi - rlo - Int32(1)) // Int32(32)) * Int32(32)
    for rb in cutlass.range(rlo, rhi, 32):
        dqt.fill(Float32(0.0))
        r = rb + lane
        _pvl = Float32(0.0)
        dxl = Float32(0.0)
        jl = Int32(0)
        if r < rhi:
            rec = rec_base + Int64(r)
            den = Float32(0.0)
            pv0 = Float32(0.0)
            xs = Float32(0.0)
            tmax = Float32(0.0)
            dpv = Float32(0.0)
            ncnt = Float32(0.0)
            cx = Float32(0.0)
            dpvlo = Float32(0.0)
            if rb == last_rb:
                jl = kj
                den = kden
                pv0 = kpv
                xs = kxs
                tmax = ktmax
                dpv = kdpv
                ncnt = kncnt
                cx = kcx
                dpvlo = kdpvlo
            else:
                s0 = ld(mRst, rst_base + Int64(r))
                jl = ld(mRst, wcol_base + Int64(s0))
                den_signed = ld(mRec, rec + Int64(2) * TS)
                den = -den_signed if den_signed < Float32(0.0) else den_signed
                pv0 = ld(mRec, rec)
                xs = ld(mRec, rec + Int64(1) * TS)
                tmax = ld(mG32, Int64(15) * GS + geo_base + Int64(r))
                dpv = ld(mRec, rec + Int64(4) * TS)
                ncnt = ld(mG32, Int64(16) * GS + geo_base + Int64(r))
                cx = ld(mRec, rec + Int64(5) * TS)
                dpvlo = ld(mRec, rec + Int64(6) * TS)
            dx = Float32(0.0)
            dzb = Float32(0.0)
            dtn = Float32(0.0)
            if den > Float32(0.0):
                pv = pv0 * rps
                st(mRec, rec, pv)
                _pvl = pv
                dz = pv * Float32((Float64(dpv) + Float64(dpvlo)) - delta64)
                cg = xs
                dx = dz * tmax * cg * scale
                dtn = dz * cx / ncnt
                dzb = dz if den > floor else Float32(0.0)
            st(mRec, rec + Int64(4) * TS, dzb)
            st(mRec, rec + Int64(1) * TS, dtn)
            st(mRec, rec + Int64(5) * TS, dx)
            dxl = dx
        nrun = rhi - rb
        if nrun > Int32(32):
            nrun = Int32(32)
        for u in cutlass.range_constexpr(LIST_BATCH):
            svn[u] = Int32(u) if Int32(u) < nrun else Int32(-1)
        next_base = Int32(LIST_BATCH)
        for u in cutlass.range_constexpr(LIST_BATCH):
            su = svn[u] if svn[u] >= 0 else Int32(0)
            jsu = cute.arch.shuffle_sync(jl, su)
            ld4v(
                mK,
                p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(jsu) * Int64(sk_n) + Int64(4 * lane),
                kn[None, u],
            )
        cur0 = svn[0]
        while cur0 >= 0:
            for u in cutlass.range_constexpr(LIST_BATCH):
                sv[u] = svn[u]
                for e in cutlass.range_constexpr(4):
                    kb[e, u] = kn[e, u]
            for u in cutlass.range_constexpr(LIST_BATCH):
                snext = next_base + Int32(u)
                svn[u] = snext if snext < nrun else Int32(-1)
            next_base = next_base + Int32(LIST_BATCH)
            cur0 = svn[0]
            if cur0 >= 0:
                for u in cutlass.range_constexpr(LIST_BATCH):
                    su = svn[u] if svn[u] >= 0 else svn[0]
                    jsu = cute.arch.shuffle_sync(jl, su)
                    ld4v(
                        mK,
                        p64 * Int64(sk_p)
                        + h64 * Int64(sk_h)
                        + Int64(jsu) * Int64(sk_n)
                        + Int64(4 * lane),
                        kn[None, u],
                    )
            for u in cutlass.range_constexpr(LIST_BATCH):
                if sv[u] >= 0:
                    su = sv[u]
                    dxs = cute.arch.shuffle_sync(dxl, su)
                    for e in cutlass.range_constexpr(4):
                        dqt[e] = dqt[e] + dxs * kb[e, u]
        for e in cutlass.range_constexpr(4):
            dqc[e] = dqc[e] + dqt[e]
    if cutlass.const_expr(LW > 1):
        for e in cutlass.range_constexpr(4):
            sdq[wid * DH + 4 * lane + e] = dqc[e]
    else:
        if rvalid:
            st4(mDq, dqoff + Int64(4 * lane), dqc)
    cta_sync(LW)
    arow = (wid * 32 + lane) * LACC
    acc4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    SHf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    ER = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    HR = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    dpc = Float32(0.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    podd = (lane & Int32(1)) == Int32(1)
    kA = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for lb in cutlass.range(wid * 32, nlive, 32 * LW):
        lv = lb + lane
        first = lb == wid * 32
        _keep = Float32(0.0) if first else Float32(1.0)
        inl = lv < nlive
        le = lv if inl else nlive - Int32(1)
        srec = srec_base + Int64(le)
        r = ld(mRst, rmap_base + Int64(le))
        j = ld(mRst, wcol_base + Int64(le))
        s = ld(mS32, srec)
        sp = ld(mS32, srec + Int64(1) * TS)
        gslot = geo_base + Int64(le)
        ux = ld(mG32, Int64(1) * GS + gslot)
        uy = ld(mG32, Int64(2) * GS + gslot)
        uz = ld(mG32, Int64(3) * GS + gslot)
        t = ld(mG32, Int64(4) * GS + gslot)
        for rr in cutlass.range_constexpr(4):
            SHf[rr] = ld(mG32, Int64(19 + rr) * GS + gslot)
        rec = rec_base + Int64(r)
        den_signed = ld(mRec, rec + Int64(2) * TS)
        single = den_signed < Float32(0.0)
        den = -den_signed if single else den_signed
        pv = ld(mRec, rec)
        tmax = t
        dzb = ld(mRec, rec + Int64(4) * TS)
        dtn = ld(mRec, rec + Int64(1) * TS)
        act = inl and sp >= Float32(0.0) and den > Float32(0.0)
        gkoff = p64 * Int64(sgk_p) + Int64(j) * Int64(sgk_n) + h64 * Int64(sgk_h)
        dgkoff = ((p64 * N + Int64(j)) * Int64(HL) + h64) * Int64(NB)
        jpart = cute.arch.shuffle_sync_bfly(j, offset=1)
        apart = cute.arch.shuffle_sync_bfly(Int32(1) if act else Int32(0), offset=1)
        pact = apart != Int32(0)
        poff = ((p64 * N + Int64(jpart)) * Int64(HL) + h64) * Int64(NB)
        dgka_base = (poff if podd else dgkoff) + (Int64(4) if podd else Int64(0))
        dgkb_base = (dgkoff if podd else poff) + (Int64(4) if podd else Int64(0))
        dgka_live = pact if podd else act
        dgkb_live = act if podd else pact
        share = Float32(1.0)
        dell = dzb
        if not single and act:
            w = Float32(ld(mS64, srec))
            gdg = ld(mRec, rec + Int64(3) * TS)
            tmax = ld(mG32, Int64(15) * GS + geo_base + Int64(r))
            gdf = Float32(0.0)
            if le < gdf_tail:
                gdf = ld(mRec, rec_base + Int64(5) * TS + Int64(nruns + le))
            elif le < Int32(2) * gdf_tail:
                gdf = ld(mRec, rec_base + Int64(6) * TS + Int64(nruns + le - gdf_tail))
            else:
                rx = ld(mG32, Int64(10) * GS + gslot)
                ry = ld(mG32, Int64(17) * GS + gslot)
                rz = ld(mG32, Int64(18) * GS + gslot)
                gdf = mono_dot(sgd, -rx, -ry, -rz, cubic)
            share = w / den
            dell = share * (dzb + pv * (gdf - gdg))
        if not act:
            share = Float32(0.0)
            dell = Float32(0.0)
        dt = dell * s
        if t == tmax:
            dt = dt + dtn
        dsr = dell * t * sp
        denv = -m0 * dell
        us = pv * share
        for rr in cutlass.range_constexpr(4):
            ER[rr] = dsr * SHf[rr]
            HR[rr] = Float32(0.0)
        for a in cutlass.range_constexpr(16):
            G[a] = Float32(0.0)
        if not first:
            ld4(mGk, gkoff, g4[None, 0])
        for q in cutlass.range_constexpr(16):
            a4i = 2 * (q // 8) + (q % 2)
            rr = (q // 2) % 4
            ch = 4 * rr + a4i
            if q < 15:
                if not first:
                    qn = q + 1
                    chn = 4 * ((qn // 2) % 4) + 2 * (qn // 8) + (qn % 2)
                    ld4(mGk, gkoff + Int64(4 * chn), g4[None, 1 - (q & 1)])
            if first:
                ld4(sacc, Int64(arow + 4 * ch), g4[None, q & 1])
                acc4.fill(Float32(0.0))
            else:
                ld4(sacc, Int64(arow + 4 * ch), acc4)
            for e in cutlass.range_constexpr(4):
                b = 4 * ch + e
                a = 4 * a4i + e
                ya = real_sh_scalar(a, ux, uy, uz)
                php = ER[rr] * ya
                gqb = sgq[b]
                gv = g4[e, q & 1] if act else Float32(0.0)
                acc4[e] = cute.math.fma(php, gv, acc4[e])
                k4[e] = gqb * php
                gg = gqb * gv
                G[a] = cute.math.fma(gg, ER[rr], G[a])
                HR[rr] = cute.math.fma(gg, ya, HR[rr])
            st4(sacc, Int64(arow + 4 * ch), acc4)
            if cutlass.const_expr(q % 2 == 0):
                for e in cutlass.range_constexpr(4):
                    kA[e] = k4[e]
            else:
                for e in cutlass.range_constexpr(4):
                    exch = cute.arch.shuffle_sync_bfly(kA[e] if podd else k4[e], offset=1)
                    kA[e] = exch if podd else kA[e]
                    k4[e] = k4[e] if podd else exch
                cofs = Int64(4 * (ch - 1))
                if dgka_live:
                    atom4(mDgk, dgka_base + cofs, kA)
                if dgkb_live:
                    atom4(mDgk, dgkb_base + cofs, k4)
        if act:
            rx = ld(mG32, Int64(10) * GS + gslot)
            ry = ld(mG32, Int64(17) * GS + gslot)
            rz = ld(mG32, Int64(18) * GS + gslot)
            d = ld(mG32, gslot)
            tp = ld(mG32, Int64(5) * GS + gslot)
            ed = ld(mG32, Int64(6) * GS + gslot)
            ec = ld(mG32, Int64(7) * GS + gslot)
            ea = ld(mG32, Int64(8) * GS + gslot)
            eb = ld(mG32, Int64(9) * GS + gslot)
            for rr in cutlass.range_constexpr(4):
                SD[rr] = ld(mG32, Int64(11 + rr) * GS + gslot)
            ddsh = dsr * ((SD[0] * HR[0] + SD[1] * HR[1]) + (SD[2] * HR[2] + SD[3] * HR[3]))
            if cutlass.const_expr(WANT_GEOM):
                if d > Float32(0.0):
                    dd = denv * ed + dt * tp + ddsh
                    gux, guy, guz = sh_grad(G, ux, uy, uz)
                    gdu = gux * ux + guy * uy + guz * uz
                    rd = Float32(1.0) / d
                    fx, fy, fz = mono_grad_neg(sgd, -rx, -ry, -rz, cubic)
                    ox = dd * rx * rd - (gux - gdu * ux) * rd + us * fx
                    oy = dd * ry * rd - (guy - gdu * uy) * rd + us * fy
                    oz = dd * rz * rd - (guz - gdu * uz) * rd + us * fz
                    woff = geo_base + Int64(lv)
                    cute.arch.atomic_add(mGnd.iterator + woff, Float64(ox), scope="gpu")
                    cute.arch.atomic_add(mGnd.iterator + (GS + woff), Float64(oy), scope="gpu")
                    cute.arch.atomic_add(
                        mGnd.iterator + (Int64(2) * GS + woff), Float64(oz), scope="gpu"
                    )
            if cutlass.const_expr(WANT_PARAMS):
                if d > Float32(0.0):
                    dpc = dpc + denv * ec - dt * tp
                    dpa = dpa + denv * ea
                    dpb = dpb + denv * eb
        if first and not act:
            acc4.fill(Float32(0.0))
            for b4 in cutlass.range_constexpr(NB // 4):
                st4(sacc, Int64(arow + 4 * b4), acc4)
    if cutlass.const_expr(WANT_PARAMS):
        dpc = wsum(dpc)
        dpa = wsum(dpa)
        dpb = wsum(dpb)
        if cutlass.const_expr(HPC == 1):
            if lane == 0 and live_rh:
                atom1(mDpar, p64 * Int64(6), dpc)
                atom1(mDpar, p64 * Int64(6) + Int64(1), dpa)
                atom1(mDpar, p64 * Int64(6) + Int64(2), dpb)
        else:
            if lane == 0:
                sparam[hw * Int32(3)] = dpc
                sparam[hw * Int32(3) + Int32(1)] = dpa
                sparam[hw * Int32(3) + Int32(2)] = dpb
            cute.arch.barrier()
            if hw == 0 and lane == 0:
                pc = sparam[0]
                pa = sparam[1]
                pb = sparam[2]
                for wh in cutlass.range_constexpr(1, HPC):
                    pc = pc + sparam[3 * wh]
                    pa = pa + sparam[3 * wh + 1]
                    pb = pb + sparam[3 * wh + 2]
                atom1(mDpar, p64 * Int64(6), pc)
                atom1(mDpar, p64 * Int64(6) + Int64(1), pa)
                atom1(mDpar, p64 * Int64(6) + Int64(2), pb)
    cta_sync(LW)
    if cutlass.const_expr(LW == 1):
        for e in cutlass.range_constexpr(2):
            b = lane + 32 * e
            acc = Float32(0.0)
            if nlive > Int32(0):
                acc = lane_col_sum(sacc, b)
            if rvalid:
                st(mDgq, dgqoff + Int64(b), acc)
    else:
        for e in cutlass.range_constexpr(2):
            b = lane + 32 * e
            acc = Float32(0.0)
            if nlive > wid * Int32(32):
                acc = lane_col_sum(sacc, wid * 32 * LACC + b)
            sdg[wid * NB + b] = acc
        cute.arch.barrier()
        if wid == 0:
            for e in cutlass.range_constexpr(2):
                b = lane + 32 * e
                acc = sdg[b]
                for w_ in cutlass.range_constexpr(1, LW):
                    acc = acc + sdg[w_ * NB + b]
                st(mDgq, dgqoff + Int64(b), acc)
            for e in cutlass.range_constexpr(4):
                v_ = sdq[4 * lane + e]
                for w_ in cutlass.range_constexpr(1, LW):
                    v_ = v_ + sdq[w_ * DH + 4 * lane + e]
                f4[e] = v_
            st4(mDq, dqoff + Int64(4 * lane), f4)
    if cutlass.const_expr(WAIT_DENSE):
        if cutlass.const_expr(WANT_GEOM):
            threads = Int64(LW * 32 * HPC)
            total = Int64(P) * N * Int64(3)
            final_ctas = (total + threads - Int64(1)) // threads
            list_ctas = Int64(WS) * Int64(NGRP)
            if final_ctas > list_ctas:
                final_ctas = list_ctas
            if Int64(bf) < final_ctas:
                cute.arch.griddepcontrol_wait()
                t = Int64(bf) * threads + Int64(tid)
                stride = final_ctas * threads
                while t < total:
                    g = ld(mDpos, t)
                    a = ld(mDposA, t)
                    st(mDposOut, t, a + g if g != Float32(0.0) else a)
                    t = t + stride
        else:
            if bf == 0:
                cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(LATE_WAIT):
        if bf == 0:
            cute.arch.griddepcontrol_wait()


@cute.jit
def dense_head(xd, dpv, lse_v, mom, t, tp, ed, ec, ea, eb, m1, scale):
    cx64, cg = cap_fn64(xd)
    cx = Float32(cx64)
    pv = Float32(cute.math.exp(Float64(t) * cx64 + mom - Float64(lse_v)))
    dz = pv * dpv
    dx = dz * t * cg * scale
    dt = dz * cx
    denv = -m1 * dz
    dd = denv * ed + dt * tp
    pc = denv * ec - dt * tp
    pa = denv * ea
    pb = denv * eb
    return pv, dx, dd, pc, pa, pb


RG = 4
HSPLIT = 2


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
    mCols: cute.Tensor,
    mO32: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mDD: cute.Tensor,
    mDnbrA: cute.Tensor,
    mDposA: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDnbr: cute.Tensor,
    mDpos: cute.Tensor,
    mRst: cute.Tensor,
    mRec: cute.Tensor,
    mRecI: cute.Tensor,
    mG32: cute.Tensor,
    mG64: cute.Tensor,
    mS32: cute.Tensor,
    mS64: cute.Tensor,
    mTcStats: cute.Tensor,
    mTcPart: cute.Tensor,
    mGnd: cute.Tensor,
    mCp: cute.Tensor,
    mTrow: cute.Tensor,
    mTre: cute.Tensor,
    mMsk: cute.Tensor,
    mRf: cute.Tensor,
    P: Int32,
    N: Int64,
    NR: Int32,
    C: Int32,
    H: Int32,
    HL: Int32,
    row0: Int32,
    TR: Int32,
    W: Int64,
    NB0: Int32,
    NB1: Int32,
    NB2: Int32,
    NB3: Int32,
    NB4: Int32,
    NB5: Int32,
    WS: Int32,
    T: Int32,
    NSPL: Int32,
    NRB: Int32,
    NMB: Int32,
    scale: Float32,
    scale64: Float64,
    list_cutoff: Float32,
    cubic: Float32,
    far: Float32,
    sq_p: Int64,
    sq_h: Int64,
    sq_n: Int64,
    sk_p: Int64,
    sk_h: Int64,
    sk_n: Int64,
    sv_p: Int64,
    sv_h: Int64,
    sv_n: Int64,
    sgo_p: Int64,
    sgo_n: Int64,
    sgo_h: Int64,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    sdq_p: Int64,
    sdq_h: Int64,
    sdq_n: Int64,
    sdk_p: Int64,
    sdk_h: Int64,
    sdk_n: Int64,
    sdv_p: Int64,
    sdv_h: Int64,
    sdv_n: Int64,
    stream: cuda.CUstream,
    HDC: cutlass.Constexpr[int],
    RGC: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    LWC: cutlass.Constexpr[int],
    HPCC: cutlass.Constexpr[int],
    LMBC: cutlass.Constexpr[int],
):
    k_init(
        mDq,
        mDk,
        mDv,
        mDgk,
        mDnbr,
        mDnbrA,
        mTcStats,
        mDposA,
        mDpar,
        mDisp,
        mDist,
        mCol,
        mPar,
        mHm,
        mRst,
        mG32,
        mG64,
        mGnd,
        mGo,
        mO32,
        mAmask,
        mSid,
        mTcStats,
        mTcPart,
        list_cutoff,
        far,
        P,
        N,
        NR,
        C,
        H,
        HL,
        row0,
        WS,
        sdq_p,
        sdq_h,
        sdq_n,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        sgo_p,
        sgo_n,
        sgo_h,
        NB0,
        NB1,
        NB2,
        NB3,
        Int32(0),
        NB5,
        WANT_GEOM,
        0,
    ).launch(grid=(NB5 + NB0 + NB1 + NB2 + NB3, 1, 1), block=(128, 1, 1), stream=stream)
    k_init(
        mDq,
        mDk,
        mDv,
        mDgk,
        mDnbr,
        mDnbrA,
        mTcStats,
        mDposA,
        mDpar,
        mDisp,
        mDist,
        mCol,
        mPar,
        mHm,
        mRst,
        mG32,
        mG64,
        mGnd,
        mGo,
        mO32,
        mAmask,
        mSid,
        mTcStats,
        mTcPart,
        list_cutoff,
        far,
        P,
        N,
        NR,
        C,
        H,
        HL,
        row0,
        WS,
        sdq_p,
        sdq_h,
        sdq_n,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        sgo_p,
        sgo_n,
        sgo_h,
        NB0,
        NB1,
        NB2,
        NB3,
        NB4,
        NB5,
        WANT_GEOM,
        1,
    ).launch(grid=(NB4, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)
    k_scan_prep(
        mTcPart,
        P,
        N,
        mRowptr,
        mCols,
        mCp,
        mTrow,
        mTre,
        mMsk,
        mPar,
        mPos,
        mAmask,
        mSid,
        mHm,
        mLse,
        mGo,
        mO32,
        mRf,
        NR,
        row0,
        H,
        HL,
        TR,
        T,
        W,
        NRB,
        sgo_p,
        sgo_n,
        sgo_h,
    ).launch(grid=(1 + P + NRB + NMB, 1, 1), block=(SCAN_T, 1, 1), stream=stream, use_pdl=True)
    k_dmma(
        mQ,
        mK,
        mV,
        mPos,
        mAmask,
        mSid,
        mPar,
        mHm,
        mLse,
        mGo,
        mO32,
        mCp,
        mTrow,
        mTre,
        mMsk,
        mRf,
        mDq,
        mDk,
        mDv,
        mDpar,
        mTcStats,
        N,
        NR,
        row0,
        H,
        HL,
        T,
        TR,
        W,
        NSPL,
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
        WANT_GEOM,
        WANT_PARAMS,
    ).launch(
        grid=(Int32((N + Int64(63)) // Int64(64)) * NSPL * (H - HL), 1, P),
        block=(DM_T, 1, 1),
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=1,
    )
    k_list(
        mQ,
        mK,
        mV,
        mDisp,
        mDist,
        mCol,
        mGq,
        mGk,
        mPar,
        mHm,
        mO32,
        mLse,
        mGo,
        mDD,
        mDq,
        mDk,
        mDv,
        mDgq,
        mDgk,
        mDpar,
        mDnbr,
        mDnbrA,
        mTcStats,
        mDposA,
        mDpos,
        mRst,
        mRec,
        mRecI,
        mG32,
        mG64,
        mS32,
        mS64,
        mGnd,
        mTcPart,
        P,
        N,
        NR,
        C,
        H,
        HL,
        WS,
        Int64(0),
        scale,
        scale64,
        list_cutoff,
        cubic,
        far,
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
        WANT_GEOM,
        WANT_PARAMS,
        False,
        LWC,
        HPCC,
        True,
    ).launch(
        grid=(WS * (HL // HPCC), 1, 1),
        block=(32 * LWC * HPCC, 1, 1),
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=LMBC,
        preferred_smem_carveout=100,
    )
    ncb = (Int64(P) * N + Int64(COL_W - 1)) // Int64(COL_W)
    k_col(
        mQ,
        mGo,
        mHm,
        mRec,
        mTcPart,
        mDk,
        mDq,
        mDv,
        P,
        N,
        NR,
        C,
        H,
        HL,
        WS,
        Int64(0),
        Int32(0),
        sq_p,
        sq_h,
        sq_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        sdq_p,
        sdq_h,
        sdq_n,
    ).launch(
        grid=(Int32(ncb), HL // COL_HPW, 1), block=(32 * COL_W, 1, 1), stream=stream, use_pdl=False
    )
    slab_base = Int64(WS)
    slab_end = Int64(P) * Int64(NR)
    while slab_base < slab_end:
        row_base = slab_base
        k_geo_slab(
            mDisp,
            mDist,
            mCol,
            mPar,
            mG32,
            mG64,
            mGnd,
            mDnbrA,
            mDnbr,
            mHm,
            mRst,
            mTcStats,
            mDposA,
            mDpos,
            mTcPart,
            P,
            N,
            NR,
            C,
            H,
            HL,
            WS,
            row_base,
            NB4,
            NB5,
            Int32(0),
            list_cutoff,
            far,
            True,
            WANT_GEOM,
            False,
        ).launch(grid=(NB4 + NB5, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=False)
        k_scan(mTcPart, P, N).launch(
            grid=(1, 1, 1), block=(SCAN_T, 1, 1), stream=stream, use_pdl=False
        )
        slab_rows = WS
        remaining = Int64(P) * Int64(NR) - row_base
        if remaining < Int64(WS):
            slab_rows = Int32(remaining)
        k_list(
            mQ,
            mK,
            mV,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mPar,
            mHm,
            mO32,
            mLse,
            mGo,
            mDD,
            mDq,
            mDk,
            mDv,
            mDgq,
            mDgk,
            mDpar,
            mDnbr,
            mDnbrA,
            mTcStats,
            mDposA,
            mDpos,
            mRst,
            mRec,
            mRecI,
            mG32,
            mG64,
            mS32,
            mS64,
            mGnd,
            mTcPart,
            P,
            N,
            NR,
            C,
            H,
            HL,
            WS,
            row_base,
            scale,
            scale64,
            list_cutoff,
            cubic,
            far,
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
            WANT_GEOM,
            WANT_PARAMS,
            False,
            LWC,
            HPCC,
            False,
        ).launch(
            grid=(slab_rows * (HL // HPCC), 1, 1),
            block=(32 * LWC * HPCC, 1, 1),
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=LMBC,
            preferred_smem_carveout=100,
        )
        k_col(
            mQ,
            mGo,
            mHm,
            mRec,
            mTcPart,
            mDk,
            mDq,
            mDv,
            P,
            N,
            NR,
            C,
            H,
            HL,
            WS,
            row_base,
            Int32(1),
            sq_p,
            sq_h,
            sq_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            sdq_p,
            sdq_h,
            sdq_n,
        ).launch(
            grid=(Int32(ncb), HL // COL_HPW, 1),
            block=(32 * COL_W, 1, 1),
            stream=stream,
            use_pdl=False,
        )
        slab_base = slab_base + Int64(WS)
    if cutlass.const_expr(WANT_GEOM):
        last_base = ((Int64(P) * Int64(NR) - Int64(1)) // Int64(WS)) * Int64(WS)
        k_geo_slab(
            mDisp,
            mDist,
            mCol,
            mPar,
            mG32,
            mG64,
            mGnd,
            mDnbrA,
            mDnbr,
            mHm,
            mRst,
            mTcStats,
            mDposA,
            mDpos,
            mTcPart,
            P,
            N,
            NR,
            C,
            H,
            HL,
            WS,
            last_base,
            NB4,
            NB5,
            NB3,
            list_cutoff,
            far,
            False,
            True,
            True,
        ).launch(grid=(NB4 + NB3, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)


_COMPILED = {}
_MAXF = (1 << 31) - 1
_TARGS = (
    [(Float32, 16)] * 3
    + [(Float32, 4), (Float32, 4), (Int32, 4)]
    + [(Float32, 16)] * 2
    + [
        (Float32, 4),
        (Int32, 4),
        (Int32, 4),
        (Float32, 4),
        (Float32, 4),
        (Int32, 4),
        (Int32, 4),
        (Float32, 16),
        (Float32, 4),
        (Float32, 16),
        (Float32, 4),
        (Float32, 16),
        (Float32, 4),
    ]
    + [(Float32, 16)] * 3
    + [(Float32, 4), (Float32, 16), (Float32, 4), (Float32, 16), (Float32, 4)]
    + [
        (Int32, 4),
        (Float32, 16),
        (Int32, 16),
        (Float32, 16),
        (Float64, 16),
        (Float32, 16),
        (Float64, 16),
    ]
    + [(Float32, 16), (Int32, 16), (Float64, 16)]
    + [(Int32, 16), (Int32, 16), (Int32, 16), (Int32, 16), (Float32, 16)]
)


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _get_compiled(hd, rg, want_geom, want_params, lw, hpc):
    key = (int(hd), int(rg), bool(want_geom), bool(want_params), int(lw), int(hpc))
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, a) for d, a in _TARGS]
        args = (
            *fakes,
            Int32(1),
            Int64(1),
            *[Int32(1)] * 6,
            Int64(1),
            *[Int32(1)] * 11,
            Float32(1.0),
            Float64(1.0),
            Float32(6.0),
            Float32(1.0 / 36.0),
            Float32(12.0),
            *[Int64(8)] * 27,
            make_fake_stream(),
            int(hd),
            int(rg),
            bool(want_geom),
            bool(want_params),
            int(lw),
            int(hpc),
            int(LIST_MINB // lw if hpc == 1 else max(1, 16 // hpc)),
        )
        fn = cute.compile(host, *args, options="--enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


_SMS = {}


def _sm_count(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SMS.get(key)
    if n is None:
        n = int(torch.cuda.get_device_properties(key).multi_processor_count)
        _SMS[key] = n
    return n


def _flat(t):
    return t.as_strided((max(1, min(t.numel(), _MAXF)),), (1,))


def _contig(name, t, dtype):
    if t.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return _flat(t)


def _strided(name, t):
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be float32")
    st_ = t.stride()
    if st_[-1] != 1:
        raise ValueError(f"{name}: the last dim must be unit-stride")
    if any(s % 4 != 0 or s < 0 for s in st_[:-1]):
        raise ValueError(f"{name}: strides must be non-negative multiples of 4 elements")
    if t.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")
    span = 1 + sum((sz - 1) * s for sz, s in zip(t.shape, st_)) if t.numel() else 1
    sts = []
    for sz, s in zip(t.shape[:-1], st_[:-1]):
        sts.append(int(s))
    return t.as_strided((max(1, min(span, _MAXF)),), (1,)), sts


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
    if Dh != DH or int(gq.shape[3]) != NB or H != 2 * HL or HL % 4 != 0 or not 4 <= HL <= 24:
        raise ValueError(f"geometry outside the envelope: H={H} HL={HL} DH={Dh}")
    if C % 32 != 0 or C < 32:
        raise ValueError(f"slot capacity must be a multiple of 32, got {C}")
    if int(params.numel()) != 16:
        raise ValueError(
            "params: expected the 16-float tailed buffer [params (2, 4), delta, 0 x 7]"
        )
    if P == 0 or NR == 0 or N == 0:
        return
    r0 = int(row0)
    TR = int(tile_rowptr.shape[1]) - 1
    W = int(tile_cols.shape[-1])
    dev = q.device
    fq, (sq_p, sq_h, sq_n) = _strided("q", q)
    fk, (sk_p, sk_h, sk_n) = _strided("k", k)
    fv, (sv_p, sv_h, sv_n) = _strided("v", v)
    fgo, (sgo_p, sgo_n, sgo_h) = _strided("go", go)
    fgq, (sgq_p, sgq_n, sgq_h) = _strided("gq", gq)
    fgk, (sgk_p, sgk_n, sgk_h) = _strided("gk", gk)
    fdq, (sdq_p, sdq_h, sdq_n) = _strided("dq", dq)
    fdk, (sdk_p, sdk_h, sdk_n) = _strided("dk", dk)
    fdv, (sdv_p, sdv_h, sdv_n) = _strided("dv", dv)
    f32, i32 = torch.float32, torch.int32
    scratch_bytes_per_row = (
        (5 * C + 3) * 4 + C * 4 + HL * C * (RECW * 4 + SLW * 4 + 8) + C * (NG32 * 4 + 8 + 3 * 8)
    )
    workspace_rows = min(P * NR, max(1, WS_BUDGET // scratch_bytes_per_row))
    rst = torch.empty(max(1, workspace_rows * (5 * C + 3)), dtype=i32, device=dev)
    rec = torch.empty(max(1, HL * workspace_rows * C * RECW), dtype=f32, device=dev)
    s32w = torch.empty(max(1, HL * workspace_rows * C * SLW), dtype=f32, device=dev)
    geo32 = torch.empty(max(1, workspace_rows * C * NG32), dtype=f32, device=dev)
    geo64 = torch.empty(max(1, workspace_rows * C), dtype=torch.float64, device=dev)
    swk = torch.empty(max(1, HL * workspace_rows * C), dtype=torch.float64, device=dev)
    gnd = torch.empty(max(1, 3 * workspace_rows * C), dtype=torch.float64, device=dev)
    tcstats = torch.empty(max(1, P * N * 3), dtype=f32, device=dev) if int(want_geom) != 0 else dpos
    tcpart = torch.empty(2 * P * N + 1 + workspace_rows * C, dtype=i32, device=dev)
    T = (N + 127) // 128
    tcp = torch.empty(max(1, P * (2 * T + 1) + P * 2 * T), dtype=i32, device=dev)
    trow = torch.empty(max(1, P * W), dtype=i32, device=dev)
    tre = torch.empty(max(1, P * W), dtype=i32, device=dev)
    msk = torch.empty(max(1, 2 * P * W), dtype=i32, device=dev)
    nmb = (2 * P * W + TC_T // 32 - 1) // (TC_T // 32)
    rrf = torch.empty(max(1, P * (H - HL) * TR * 128 * 8), dtype=f32, device=dev)
    nrb = (P * (H - HL) * TR * 128 + TC_T // 32 - 1) // (TC_T // 32)
    dense_units = ((N + 63) // 64) * (H - HL) * P
    sms_ = _sm_count(dev)
    if T <= 32 and 2 * dense_units >= 3 * sms_:
        nspl = 1
    elif dense_units >= 4 * sms_:
        nspl = max(1, min(16, (4 * sms_ + dense_units - 1) // dense_units))
    elif dense_units >= sms_:
        nspl = 2
    else:
        nspl = max(1, min(16, sms_ // dense_units))

    def _nblocks(units):
        return max(1, min((units + 127) // 128, 1024))

    sms = _sm_count(dev)
    nb0 = _nblocks(P * N * (H - HL) * 32)
    nb1 = max(1, min(_nblocks(P * N * HL * 16), max(1, sms // 2)))
    nb2 = 0
    nb3 = max(1, min(_nblocks(P * N * 3), 8))
    nb4 = _nblocks(workspace_rows * 32)
    nb5 = 0
    far = struct.unpack("f", struct.pack("f", 2.0 * float(list_cutoff)))[0]
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    rowheads = workspace_rows * HL
    resident = _sm_count(dev) * LIST_WARPS_PER_SM
    lw = 4 if rowheads * 4 <= resident else (2 if rowheads <= 16 * _sm_count(dev) else 1)
    hpc = LIST_HPC if lw == 1 else 1
    fn = _get_compiled((H - HL) // HSPLIT, RG, int(want_geom) != 0, int(want_params) != 0, lw, hpc)
    fn(
        fq,
        fk,
        fv,
        _contig("nbr_disp", nbr_disp, f32),
        _contig("nbr_dist", nbr_dist, f32),
        _contig("nbr_col", nbr_col, i32),
        fgq,
        fgk,
        _contig("pos", pos, f32),
        _contig("amask", amask, i32),
        _contig("sid", sid, i32),
        _contig("params", params, f32),
        _contig("head_mask", head_mask, f32),
        _contig("tile_rowptr", tile_rowptr, i32),
        _contig("tile_cols", tile_cols, i32),
        _contig("o32", o32, f32),
        _contig("lse", lse, f32),
        fgo,
        _contig("dD", dD, f32),
        _contig("d_nbr_disp_acc", d_nbr_disp_acc, f32),
        _contig("dpos_acc", dpos_acc, f32),
        fdq,
        fdk,
        fdv,
        _contig("dgq", dgq, f32),
        _contig("dgk", dgk, f32),
        _contig("dparams", dparams, f32),
        _contig("d_nbr_disp", d_nbr_disp, f32),
        _contig("dpos", dpos, f32),
        _flat(rst),
        _flat(rec),
        _flat(rec.view(i32)),
        _flat(geo32),
        _flat(geo64),
        _flat(s32w),
        _flat(swk),
        _flat(tcstats),
        _flat(tcpart),
        _flat(gnd),
        _flat(tcp),
        _flat(trow),
        _flat(tre),
        _flat(msk),
        _flat(rrf),
        P,
        N,
        NR,
        C,
        H,
        HL,
        r0,
        TR,
        W,
        nb0,
        nb1,
        nb2,
        nb3,
        nb4,
        nb5,
        workspace_rows,
        T,
        nspl,
        nrb,
        nmb,
        float(scale),
        float(scale),
        float(list_cutoff),
        float(dv_cubic_scale),
        far,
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
