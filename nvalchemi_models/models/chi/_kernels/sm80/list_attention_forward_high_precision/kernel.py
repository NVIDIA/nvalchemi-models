# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import struct

import cutlass
import cutlass.cute as cute
import list_fwd_six_term_dense as _dense_m64  # noqa: E402
from cutlass import Float32, Int32, Int64

DH = 128
NB = 64
CD = 24
NCH = 19
NEG = -1.0e30
GATE_CLAMP = 10.0
RAD_CLAMP_SOFT_KNEE = 9.0
CAP_KNEE = 8.0
FIXREF_SPAN = 70.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
SCAN_TOP_MASKS = (-2147483648, -1073741824, -268435456, -16777216, -65536)


@cute.jit
def gate_soft(x):
    """soft(x): x for |x| <= a, else sign(x) (a + (c - a) tanh((|x| - a) / (c - a))), tanh(u) = (1 - e) / (1 + e), e = exp(-2 u) by exp2 / reciprocal (the installed Blackwell kernel's form; branch-free, finite inside the knee)."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2(
        (ax - Float32(RAD_CLAMP_SOFT_KNEE))
        * Float32(-2.0 * LOG2E / (GATE_CLAMP - RAD_CLAMP_SOFT_KNEE)),
        fastmath=True,
    )
    y = Float32(RAD_CLAMP_SOFT_KNEE) + Float32(GATE_CLAMP - RAD_CLAMP_SOFT_KNEE) * (
        (Float32(1.0) - e) * cute.math.rcp(Float32(1.0) + e, approx=True)
    )
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(RAD_CLAMP_SOFT_KNEE) else ys


@cute.jit
def logit_cap(x):
    """x for |x| <= 8, else sign(x) (8 + 2 tanh((|x| - 8) / 2)), tanh by MUFU exp2 / rcp (branch-free)."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(CAP_KNEE)) * Float32(-2.0 * LOG2E / CAP_W), fastmath=True)
    y = Float32(CAP_KNEE) + Float32(CAP_W) * (
        (Float32(1.0) - e) * cute.math.rcp(Float32(1.0) + e, approx=True)
    )
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(CAP_KNEE) else ys


@cute.jit
def logit_cap2(x2):
    """logit_cap in log2 units: x2 = x log2(e) -> log2(e) cap(x); the identity region keeps x2 exactly."""
    ax = cute.arch.fmax(x2, -x2)
    e = cute.math.exp2((ax - Float32(CAP_KNEE * LOG2E)) * Float32(-2.0 / CAP_W), fastmath=True)
    y = Float32(CAP_KNEE * LOG2E) + Float32(CAP_W * LOG2E) * (
        (Float32(1.0) - e) * cute.math.rcp(Float32(1.0) + e, approx=True)
    )
    ys = y if x2 >= Float32(0.0) else -y
    return x2 if ax <= Float32(CAP_KNEE * LOG2E) else ys


@cute.jit
def pow_nonneg(v, e):
    """v^e for v >= 0, e > 0 as exp2(e log2 v) (the installed Blackwell kernel's form); 0 at v = 0."""
    return cute.math.exp2(e * cute.math.log2(v, fastmath=True), fastmath=True)


@cute.jit
def pow_nonneg_acc(v, e):
    """v^e for v >= 0, e > 0 as exp2(e log2 v) with the correctly rounded log2 (MUFU lg2's 2^-22 absolute error would be scaled by e and by |m| in m (1 - env)); 0 at v = 0."""
    return cute.math.exp2(e * cute.math.log2(v), fastmath=True)


@cute.jit
def envelope_acc(d, c, rc, alpha, beta):
    """envelope() with pow_nonneg_acc (the list images: once per image, scaled by |m| in the pair weight)."""
    q0 = d * rc
    x = cute.math.fma(cute.math.fma(-q0, c, d), rc, q0)
    env = Float32(0.0)
    if x < Float32(1.0):
        pw = pow_nonneg(x, alpha)
        vv = cute.arch.fmax(Float32(1.0) - pw, Float32(0.0))
        env = pow_nonneg_acc(vv, beta)
    return env


@cute.jit
def envelope(d, c, rc, alpha, beta):
    """(1 - x^alpha)^beta for x = d / c < 1, else 0."""
    q0 = d * rc
    x = cute.math.fma(cute.math.fma(-q0, c, d), rc, q0)
    env = Float32(0.0)
    if x < Float32(1.0):
        pw = pow_nonneg(x, alpha)
        vv = cute.arch.fmax(Float32(1.0) - pw, Float32(0.0))
        env = pow_nonneg(vv, beta)
    return env


@cute.jit
def fexp(x):
    return cute.math.exp2(x * Float32(LOG2E), fastmath=True)


@cute.jit
def flog(x):
    return cute.math.log2(x, fastmath=True) * Float32(LN2)


@cute.jit
def taper(d, c, rdl):
    u = (d - c) * rdl + Float32(1.0)
    u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
    return Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)


@cute.jit
def warp_sum(v):
    for i in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << i)
    return v


@cute.jit
def warp_max(v):
    for i in cutlass.range_constexpr(5):
        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, offset=1 << i))
    return v


@cute.jit
def _d_mul_rn(a: Float32, b: Float32):
    return cute.math.fma(a, b, Float32(0.0), rounding=cute.RoundingMode.NEAREST_EVEN)


@cute.jit
def _d_add_rn(a: Float32, b: Float32):
    return cute.math.fma(Float32(1.0), a, b, rounding=cute.RoundingMode.NEAREST_EVEN)


@cute.jit
def _d_weighted_scaled(
    v: cute.Tensor,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    cubic: Float32,
    weight: Float32,
    live,
    s: Float32,
):
    mx = -dx
    my = -dy
    mz = -dz
    mono = [
        mx,
        my,
        mz,
        mx * mx,
        my * my,
        mz * mz,
        mx * my,
        mx * mz,
        my * mz,
        mx * mx * mx * cubic,
        my * my * my * cubic,
        mz * mz * mz * cubic,
        mx * mx * my * cubic,
        mx * mx * mz * cubic,
        my * my * mx * cubic,
        my * my * mz * cubic,
        mz * mz * mx * cubic,
        mz * mz * my * cubic,
        mx * my * mz * cubic,
    ]
    for f in cutlass.range_constexpr(NCH):
        wmf = Float32(0.0)
        if live:
            wmf = _d_mul_rn(weight, mono[f])
        v[f] = _d_mul_rn(s, wmf)


@cute.jit
def _d_scatter19(v: cute.Tensor, lane: Int32):
    odd0 = (lane & Int32(1)) != 0
    d0_0s = v[0] if odd0 else v[1]
    d0_0k = v[1] if odd0 else v[0]
    d0_0 = _d_add_rn(d0_0k, cute.arch.shuffle_sync_bfly(d0_0s, offset=1))
    d0_1s = v[2] if odd0 else v[3]
    d0_1k = v[3] if odd0 else v[2]
    d0_1 = _d_add_rn(d0_1k, cute.arch.shuffle_sync_bfly(d0_1s, offset=1))
    d0_2s = v[4] if odd0 else v[5]
    d0_2k = v[5] if odd0 else v[4]
    d0_2 = _d_add_rn(d0_2k, cute.arch.shuffle_sync_bfly(d0_2s, offset=1))
    d0_3s = v[6] if odd0 else v[7]
    d0_3k = v[7] if odd0 else v[6]
    d0_3 = _d_add_rn(d0_3k, cute.arch.shuffle_sync_bfly(d0_3s, offset=1))
    d0_4s = v[8] if odd0 else v[9]
    d0_4k = v[9] if odd0 else v[8]
    d0_4 = _d_add_rn(d0_4k, cute.arch.shuffle_sync_bfly(d0_4s, offset=1))
    d0_5s = v[10] if odd0 else v[11]
    d0_5k = v[11] if odd0 else v[10]
    d0_5 = _d_add_rn(d0_5k, cute.arch.shuffle_sync_bfly(d0_5s, offset=1))
    d0_6s = v[12] if odd0 else v[13]
    d0_6k = v[13] if odd0 else v[12]
    d0_6 = _d_add_rn(d0_6k, cute.arch.shuffle_sync_bfly(d0_6s, offset=1))
    d0_7s = v[14] if odd0 else v[15]
    d0_7k = v[15] if odd0 else v[14]
    d0_7 = _d_add_rn(d0_7k, cute.arch.shuffle_sync_bfly(d0_7s, offset=1))
    d0_8s = v[16] if odd0 else v[17]
    d0_8k = v[17] if odd0 else v[16]
    d0_8 = _d_add_rn(d0_8k, cute.arch.shuffle_sync_bfly(d0_8s, offset=1))
    d0_9s = v[18] if odd0 else Float32(0.0)
    d0_9k = Float32(0.0) if odd0 else v[18]
    d0_9 = _d_add_rn(d0_9k, cute.arch.shuffle_sync_bfly(d0_9s, offset=1))
    odd1 = (lane & Int32(2)) != 0
    d1_0s = d0_0 if odd1 else d0_1
    d1_0k = d0_1 if odd1 else d0_0
    d1_0 = _d_add_rn(d1_0k, cute.arch.shuffle_sync_bfly(d1_0s, offset=2))
    d1_1s = d0_2 if odd1 else d0_3
    d1_1k = d0_3 if odd1 else d0_2
    d1_1 = _d_add_rn(d1_1k, cute.arch.shuffle_sync_bfly(d1_1s, offset=2))
    d1_2s = d0_4 if odd1 else d0_5
    d1_2k = d0_5 if odd1 else d0_4
    d1_2 = _d_add_rn(d1_2k, cute.arch.shuffle_sync_bfly(d1_2s, offset=2))
    d1_3s = d0_6 if odd1 else d0_7
    d1_3k = d0_7 if odd1 else d0_6
    d1_3 = _d_add_rn(d1_3k, cute.arch.shuffle_sync_bfly(d1_3s, offset=2))
    d1_4s = d0_8 if odd1 else d0_9
    d1_4k = d0_9 if odd1 else d0_8
    d1_4 = _d_add_rn(d1_4k, cute.arch.shuffle_sync_bfly(d1_4s, offset=2))
    odd2 = (lane & Int32(4)) != 0
    d2_0s = d1_0 if odd2 else d1_1
    d2_0k = d1_1 if odd2 else d1_0
    d2_0 = _d_add_rn(d2_0k, cute.arch.shuffle_sync_bfly(d2_0s, offset=4))
    d2_1s = d1_2 if odd2 else d1_3
    d2_1k = d1_3 if odd2 else d1_2
    d2_1 = _d_add_rn(d2_1k, cute.arch.shuffle_sync_bfly(d2_1s, offset=4))
    d2_2s = d1_4 if odd2 else Float32(0.0)
    d2_2k = Float32(0.0) if odd2 else d1_4
    d2_2 = _d_add_rn(d2_2k, cute.arch.shuffle_sync_bfly(d2_2s, offset=4))
    odd3 = (lane & Int32(8)) != 0
    d3_0s = d2_0 if odd3 else d2_1
    d3_0k = d2_1 if odd3 else d2_0
    d3_0 = _d_add_rn(d3_0k, cute.arch.shuffle_sync_bfly(d3_0s, offset=8))
    d3_1s = d2_2 if odd3 else Float32(0.0)
    d3_1k = Float32(0.0) if odd3 else d2_2
    d3_1 = _d_add_rn(d3_1k, cute.arch.shuffle_sync_bfly(d3_1s, offset=8))
    odd4 = (lane & Int32(16)) != 0
    d4_0s = d3_0 if odd4 else d3_1
    d4_0k = d3_1 if odd4 else d3_0
    d4_0 = _d_add_rn(d4_0k, cute.arch.shuffle_sync_bfly(d4_0s, offset=16))
    return d4_0


@cute.jit
def _list_head(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mPrm: cute.Tensor,
    mHm: cute.Tensor,
    mO: cute.Tensor,
    mD: cute.Tensor,
    mL: cute.Tensor,
    sQ: cute.Tensor,
    sGq: cute.Tensor,
    sW: cute.Tensor,
    sCf: cute.Tensor,
    sRing: cute.Tensor,
    sRingCol: cute.Tensor,
    sB: cute.Tensor,
    qoff: Int64,
    kbase: Int64,
    ksN,
    vbase: Int64,
    vsN,
    gqoff: Int64,
    gkbase: Int64,
    gksN,
    rowg: Int64,
    C: Int32,
    lseoff: Int64,
    h: Int32,
    lane: Int32,
    scale: Float32,
    far: Float32,
    cubic: Float32,
    rhw: Float32,
    scale2: Float32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    GQR: cutlass.Constexpr[bool],
    GW: cutlass.Constexpr[int],
):
    slot0 = rowg * Int64(C)
    hmv = mHm[rowg * Int64(H) + Int64(h)]
    pd0 = far
    pd1 = far
    if lane < C:
        pd0 = mDist[slot0 + Int64(lane)]
    if lane + Int32(32) < C:
        pd1 = mDist[slot0 + Int64(lane + 32)]
    c0 = mPrm[0]
    a0 = mPrm[1]
    b0 = mPrm[2]
    m0 = mPrm[3]
    dl = mPrm[8]
    qreg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    qreg.store(
        cute.make_tensor(
            mQ.iterator + cute.assume(qoff + Int64(4 * lane), divby=4), cute.make_layout(4)
        ).load()
    )
    if lane < NB // 4:
        sG4 = cute.make_tensor(sGq.iterator + cute.assume(4 * lane, divby=4), cute.make_layout(4))
        sG4.store(
            cute.make_tensor(
                mGq.iterator + cute.assume(gqoff + Int64(4 * lane), divby=4), cute.make_layout(4)
            ).load()
        )
    rc0 = Float32(1.0) / c0
    rdl = Float32(1.0) / dl
    m0l2 = m0 * Float32(LOG2E)

    oacc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    kf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    gf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.make_rmem_tensor(cute.make_layout(4), Float32)
    meta2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    oacc.fill(0.0)
    cute.arch.sync_warp()
    qd = lane & 3
    kq = lane >> 2
    gqr = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _ in range(4)]
    if cutlass.const_expr(GQR):
        for tt in cutlass.range_constexpr(4):
            gqr[tt].store(
                cute.make_tensor(
                    sGq.iterator + cute.assume(16 * tt + 4 * qd, divby=4), cute.make_layout(4)
                ).load()
            )
    dch = Float32(0.0)
    pch = Float32(0.0)

    fixref = Int32(1) if cute.arch.fmax(m0, -m0) < Float32(45.0) else Int32(0)
    M = Float32(NEG)
    if fixref != 0:
        M = Float32(20.0 * LOG2E + 13.0) + cute.arch.fmax(m0 * Float32(LOG2E), Float32(0.0))
    S = Float32(0.0)
    cden = Float32(0.0)
    cT = Float32(-1.0)
    ccol = Int32(-3)
    copen = Int32(0)
    qhead = Int32(0)
    queued = Int32(0)
    raw0 = Int32(0)
    rawdone = Int32(0)
    go = Int32(1) if hmv != Float32(0.0) else Int32(0)
    while go != 0:
        while (queued <= Int32(32)) & (rawdone == 0):
            two = queued == Int32(0)
            rdists = [pd0, pd1 if two else far]
            rlives = [None, None]
            rcols = [Int32(0)] * 2
            rdxs = [Float32(0.0)] * 2
            rdys = [Float32(0.0)] * 2
            rdzs = [Float32(0.0)] * 2
            for sub in cutlass.range_constexpr(2):
                rs = raw0 + Int32(32 * sub) + lane
                rlv = rdists[sub] < far
                rlives[sub] = rlv
                rcl = Int32(0)
                rx = Float32(0.0)
                ry = Float32(0.0)
                rz = Float32(0.0)
                if rlv:
                    rcl = mCol[slot0 + Int64(rs)]
                    rsi = (slot0 + Int64(rs)) * Int64(3)
                    rx = mDisp[rsi]
                    ry = mDisp[rsi + Int64(1)]
                    rz = mDisp[rsi + Int64(2)]
                rcols[sub] = rcl
                rdxs[sub] = rx
                rdys[sub] = ry
                rdzs[sub] = rz
            rawfull = cute.arch.vote_all_sync(rlives[1] if two else rlives[0])
            for sub in cutlass.range_constexpr(2):
                rlive = rlives[sub]
                rd = rdists[sub]
                rkeep = Int32(0)
                renv = Float32(0.0)
                rt = Float32(0.0)
                if rlive:
                    renv = envelope_acc(rd, c0, rc0, a0, b0)
                    if renv > Float32(0.0):
                        rt = taper(rd, c0, rdl)
                        rkeep = Int32(1)
                kmask = cute.arch.vote_ballot_sync(rkeep != 0)
                rank = cute.arch.popc(kmask & ((Int32(1) << lane) - Int32(1)))
                if rkeep != 0:
                    qi = (qhead + queued + rank) & Int32(63)
                    sRing[qi] = rdxs[sub]
                    sRing[Int32(64) + qi] = rdys[sub]
                    sRing[Int32(128) + qi] = rdzs[sub]
                    sRing[Int32(192) + qi] = renv
                    sRing[Int32(256) + qi] = rt
                    sRing[Int32(320) + qi] = rd
                    sRingCol[qi] = rcols[sub]
                queued = queued + cute.arch.popc(kmask)
            cute.arch.sync_warp()
            raw0 = raw0 + (Int32(64) if two else Int32(32))
            if (not rawfull) | (raw0 >= C):
                rawdone = Int32(1)
            pd0 = far
            pd1 = far
            if rawdone == 0:
                if raw0 + lane < C:
                    pd0 = mDist[slot0 + Int64(raw0 + lane)]
                if raw0 + lane + Int32(32) < C:
                    pd1 = mDist[slot0 + Int64(raw0 + lane + 32)]
        take = Int32(32) if queued >= Int32(32) else queued
        live = lane < take
        col = Int32(-2)
        dx = Float32(0.0)
        dy = Float32(0.0)
        dz = Float32(0.0)
        env = Float32(0.0)
        t = Float32(0.0)
        d = Float32(0.0)
        if live:
            qi = (qhead + lane) & Int32(63)
            col = sRingCol[qi]
            dx = sRing[qi]
            dy = sRing[Int32(64) + qi]
            dz = sRing[Int32(128) + qi]
            env = sRing[Int32(192) + qi]
            t = sRing[Int32(256) + qi]
            d = sRing[Int32(320) + qi]
        ncol = Int32(-2)
        if lane == 31:
            if queued > Int32(32):
                ncol = sRingCol[(qhead + Int32(32)) & Int32(63)]
        cdn = cute.arch.shuffle_sync_down(col, 1)
        nextc = ncol if lane == 31 else cdn
        cup = cute.arch.shuffle_sync_up(col, 1)
        prevc0 = ccol if copen != 0 else Int32(-3)
        prevc = prevc0 if lane == 0 else cup
        run_end = live & (nextc != col)
        head = live & (prevc != col)

        term = run_end
        tm = cute.arch.vote_ballot_sync(term)
        colv = col if col > Int32(0) else Int32(0)
        nterm = cute.arch.popc(tm)
        crank = cute.arch.popc(tm & ((Int32(1) << lane) - Int32(1)))
        if nterm != 0:
            if term:
                sCf[crank] = colv.bitcast(Float32)
            if lane >= nterm:
                sCf[lane] = Float32(0.0)
            cute.arch.sync_warp()

        wv = Float32(0.0)
        tv = Float32(-1.0)
        ellv = Float32(0.0)
        wz = Float32(0.0)
        kfa0 = []
        if cutlass.const_expr(not GQR):
            colz0 = col if live else Int32(0)
            for sub0 in cutlass.range_constexpr(GW):
                src0 = 8 * sub0 + kq
                cs0 = cute.arch.shuffle_sync(colz0, src0)
                grow0 = gkbase + Int64(cs0) * Int64(gksN) + Int64(4 * qd)
                kfs0 = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _ in range(4)]
                for tt0 in cutlass.range_constexpr(4):
                    kfs0[tt0].store(
                        cute.make_tensor(
                            mGk.iterator + cute.assume(grow0 + Int64(16 * tt0), divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
                kfa0.append(kfs0)
        bas = cute.make_rmem_tensor(cute.make_layout(20), Float32)
        bas.fill(0.0)
        if live:
            dm = cute.arch.fmax(d, Float32(1e-6))
            rdm = -cute.math.rcp(dm, approx=True)
            x = dx * rdm
            y = dy * rdm
            z = dz * rdm
            x2 = x * x
            y2 = y * y
            z2 = z * z
            sh = [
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
            ]
            for a in cutlass.range_constexpr(16):
                bas[a] = sh[a]
            for rr in cutlass.range_constexpr(4):
                center = far * Float32((2 * rr + 1) * 0.0625)
                zz = (d - center) * rhw
                bas[16 + rr] = cute.math.exp2(Float32(-0.5 * LOG2E) * (zz * zz), fastmath=True)
        for a5 in cutlass.range_constexpr(4):
            cute.make_tensor(
                sB.iterator + cute.assume(lane * 16 + 4 * (a5 ^ ((lane >> 1) & 3)), divby=4),
                cute.make_layout(4),
            ).store(cute.make_tensor(bas.iterator + 4 * a5, cute.make_layout(4)).load())
        cute.make_tensor(
            sB.iterator + cute.assume(512 + lane * 4, divby=4), cute.make_layout(4)
        ).store(cute.make_tensor(bas.iterator + 16, cute.make_layout(4)).load())
        cute.arch.sync_warp()
        colz = col if live else Int32(0)
        sacc = Float32(0.0)
        if cutlass.const_expr(GW == 1):
            for gi in cutlass.range_constexpr(4):
                if take > Int32(8 * gi):
                    src = 8 * gi + kq
                    if cutlass.const_expr((gi == 0) and (not GQR)):
                        kfs = kfa0[0]
                    else:
                        cs = cute.arch.shuffle_sync(colz, src)
                        grow = gkbase + Int64(cs) * Int64(gksN) + Int64(4 * qd)
                        kfs = [
                            cute.make_rmem_tensor(cute.make_layout(4), Float32) for _ in range(4)
                        ]
                        for tt in cutlass.range_constexpr(4):
                            kfs[tt].store(
                                cute.make_tensor(
                                    mGk.iterator + cute.assume(grow + Int64(16 * tt), divby=4),
                                    cute.make_layout(4),
                                ).load()
                            )
                    gf.store(
                        cute.make_tensor(
                            sB.iterator
                            + cute.assume(src * 16 + 4 * (qd ^ ((src >> 1) & 3)), divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
                    kf.store(
                        cute.make_tensor(
                            sB.iterator + cute.assume(512 + src * 4, divby=4), cute.make_layout(4)
                        ).load()
                    )
                    part = Float32(0.0)
                    for tt in cutlass.range_constexpr(4):
                        if cutlass.const_expr(GQR):
                            gq4 = gqr[tt].load()
                        else:
                            gq4 = cute.make_tensor(
                                sGq.iterator + (16 * tt + 4 * qd), cute.make_layout(4)
                            ).load()
                        pt = Float32(0.0)
                        for e in cutlass.range_constexpr(4):
                            pt = pt + (gq4[e] * kfs[tt][e]) * gf[e]
                        part = part + kf[tt] * pt
                    part = part + cute.arch.shuffle_sync_bfly(part, offset=1)
                    part = part + cute.arch.shuffle_sync_bfly(part, offset=2)
                    vg = cute.arch.shuffle_sync(part, 4 * (lane & 7))
                    if (lane >> 3) == gi:
                        sacc = vg
        else:
            for gp in cutlass.range_constexpr(4 // GW):
                if take > Int32(8 * GW * gp):
                    if cutlass.const_expr((gp == 0) and (not GQR)):
                        kfa = kfa0
                    else:
                        kfa = []
                        for sub in cutlass.range_constexpr(GW):
                            src = 8 * (GW * gp + sub) + kq
                            cs = cute.arch.shuffle_sync(colz, src)
                            grow = gkbase + Int64(cs) * Int64(gksN) + Int64(4 * qd)
                            kfs = [
                                cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for _ in range(4)
                            ]
                            for tt in cutlass.range_constexpr(4):
                                kfs[tt].store(
                                    cute.make_tensor(
                                        mGk.iterator + cute.assume(grow + Int64(16 * tt), divby=4),
                                        cute.make_layout(4),
                                    ).load()
                                )
                            kfa.append(kfs)
                    for sub in cutlass.range_constexpr(GW):
                        gi = GW * gp + sub
                        src = 8 * gi + kq
                        kfs = kfa[sub]
                        gf.store(
                            cute.make_tensor(
                                sB.iterator
                                + cute.assume(src * 16 + 4 * (qd ^ ((src >> 1) & 3)), divby=4),
                                cute.make_layout(4),
                            ).load()
                        )
                        kf.store(
                            cute.make_tensor(
                                sB.iterator + cute.assume(512 + src * 4, divby=4),
                                cute.make_layout(4),
                            ).load()
                        )
                        part = Float32(0.0)
                        for tt in cutlass.range_constexpr(4):
                            if cutlass.const_expr(GQR):
                                gq4 = gqr[tt].load()
                            else:
                                gq4 = cute.make_tensor(
                                    sGq.iterator + (16 * tt + 4 * qd), cute.make_layout(4)
                                ).load()
                            pt = Float32(0.0)
                            for e in cutlass.range_constexpr(4):
                                pt = pt + (gq4[e] * kfs[tt][e]) * gf[e]
                            part = part + kf[tt] * pt
                        part = part + cute.arch.shuffle_sync_bfly(part, offset=1)
                        part = part + cute.arch.shuffle_sync_bfly(part, offset=2)
                        vg = cute.arch.shuffle_sync(part, 4 * (lane & 7))
                        if (lane >> 3) == gi:
                            sacc = vg
        cute.arch.sync_warp()
        if live:
            sg = gate_soft(sacc)
            ell = m0 * (Float32(1.0) - env) + t * sg
            ellv = ell
            wgt = fexp(ell)
            wv = wgt
            tv = t
            wz = wgt

        hb = cute.arch.vote_ballot_sync(head)
        if hb != cute.arch.vote_ballot_sync(live):
            ha = hb << (Int32(31) - lane)
            for oo in cutlass.range_constexpr(5):
                wu = cute.arch.shuffle_sync_up(wv, 1 << oo)
                tu = cute.arch.shuffle_sync_up(tv, 1 << oo)
                if lane >= (1 << oo):
                    if (ha & Int32(SCAN_TOP_MASKS[oo])) == 0:
                        wv = wu + wv
                        tv = cute.arch.fmax(tu, tv)
            if (ha == 0) & (copen != 0):
                wv = cden + wv
                tv = cute.arch.fmax(cT, tv)

        xq = Float32(0.0)
        b16 = (lane & 16) != 0
        b8 = (lane & 8) != 0
        b4 = (lane & 4) != 0
        uu = crank & 7
        srcx = ((uu >> 2) & 1) * 16 + ((uu >> 1) & 1) * 8 + (uu & 1) * 4
        for g in cutlass.range_constexpr(4):
            if nterm > Int32(8 * g):
                part = [Float32(0.0)] * 8
                for u in cutlass.range_constexpr(8):
                    cb = sCf[8 * g + u].bitcast(Int32)
                    kf.store(
                        cute.make_tensor(
                            mK.iterator
                            + cute.assume(
                                kbase + Int64(cb) * Int64(ksN) + Int64(lane * 4), divby=4
                            ),
                            cute.make_layout(4),
                        ).load()
                    )
                    pp = qreg[0] * kf[0]
                    for i in cutlass.range_constexpr(3):
                        pp = pp + qreg[i + 1] * kf[i + 1]
                    part[u] = pp
                w1 = [Float32(0.0)] * 4
                for i in cutlass.range_constexpr(4):
                    snd = part[i] if b16 else part[i + 4]
                    kp = part[i + 4] if b16 else part[i]
                    w1[i] = kp + cute.arch.shuffle_sync_bfly(snd, offset=16)
                w2 = [Float32(0.0)] * 2
                for i in cutlass.range_constexpr(2):
                    snd = w1[i] if b8 else w1[i + 2]
                    kp = w1[i + 2] if b8 else w1[i]
                    w2[i] = kp + cute.arch.shuffle_sync_bfly(snd, offset=8)
                snd3 = w2[0] if b4 else w2[1]
                kp3 = w2[1] if b4 else w2[0]
                w3 = kp3 + cute.arch.shuffle_sync_bfly(snd3, offset=4)
                w3 = w3 + cute.arch.shuffle_sync_bfly(w3, offset=2)
                w3 = w3 + cute.arch.shuffle_sync_bfly(w3, offset=1)
                xg = cute.arch.shuffle_sync(w3, srcx)
                if term & ((crank >> 3) == g):
                    xq = xg
        if nterm != 0:
            cute.arch.sync_warp()
        zl = Float32(NEG)
        lb2 = Float32(0.0)
        if term:
            lb2 = cute.math.log2(wv, fastmath=True)
            if head:
                lb2 = ellv * Float32(LOG2E)
            zl = tv * logit_cap2(scale2 * xq) + cute.arch.fmax(lb2, m0l2)
        Mn = M
        alpha = Float32(1.0)
        if fixref == 0:
            mzc = warp_max(zl)
            Mn = cute.arch.fmax(M, mzc)
            alpha = cute.math.exp2(M - Mn, fastmath=True)
        pe = Float32(0.0)
        if term:
            pe = cute.math.exp2(zl - Mn, fastmath=True)
        S = S * alpha + pe
        M = Mn
        for i in cutlass.range_constexpr(4):
            oacc[i] = _d_mul_rn(oacc[i], alpha)
        dch = _d_mul_rn(dch, alpha)
        ce = Float32(0.0)
        if term & (wv > Float32(0.0)):
            ce = pe * cute.math.rcp(wv, approx=True)

        endmask = cute.arch.vote_ballot_sync(run_end)
        if copen != 0:
            if endmask != 0:
                lb0 = endmask & (-endmask)
                e0 = cute.arch.popc(lb0 - Int32(1))
                cfirst = cute.arch.shuffle_sync(ce, e0)
                dch = _d_add_rn(dch, _d_mul_rn(cfirst, pch))
                pch = Float32(0.0)
        shm = endmask >> lane
        has_end = shm != 0
        lowb = shm & (-shm)
        el = lane + cute.arch.popc(lowb - Int32(1))
        src = el if has_end else lane
        cl = cute.arch.shuffle_sync(ce, src)
        coeff = cl if (live & has_end) else Float32(0.0)
        anyopen = (take == Int32(32)) & ((endmask & Int32(-2147483648)) == 0)
        cv = cute.make_rmem_tensor(cute.make_layout(NCH), Float32)
        _d_weighted_scaled(cv, dx, dy, dz, cubic, wz, live, coeff)
        ds = _d_scatter19(cv, lane)
        dch = _d_add_rn(dch, ds)
        if anyopen:
            ov = cute.make_rmem_tensor(cute.make_layout(NCH), Float32)
            oc = Float32(1.0) if (live & (shm == 0)) else Float32(0.0)
            _d_weighted_scaled(ov, dx, dy, dz, cubic, wz, live, oc)
            os = _d_scatter19(ov, lane)
            pch = _d_add_rn(pch, os)

        if nterm != 0:
            if term:
                sCf[2 * crank] = colv.bitcast(Float32)
                sCf[2 * crank + 1] = pe
            if lane >= nterm:
                sCf[2 * lane] = Float32(0.0)
                sCf[2 * lane + 1] = Float32(0.0)
            cute.arch.sync_warp()
        if cutlass.const_expr(GQR):
            for g in cutlass.range_constexpr(4):
                if nterm > Int32(8 * g):
                    vts = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _ in range(8)]
                    pvs = [Float32(0.0)] * 8
                    for u in cutlass.range_constexpr(8):
                        meta2.store(
                            cute.make_tensor(
                                sCf.iterator + cute.assume(2 * (8 * g + u), divby=2),
                                cute.make_layout(2),
                            ).load()
                        )
                        cb = meta2[0].bitcast(Int32)
                        pvs[u] = meta2[1]
                        vts[u].store(
                            cute.make_tensor(
                                mV.iterator
                                + cute.assume(
                                    vbase + Int64(cb) * Int64(vsN) + Int64(lane * 4), divby=4
                                ),
                                cute.make_layout(4),
                            ).load()
                        )
                    for u in cutlass.range_constexpr(8):
                        for i in cutlass.range_constexpr(4):
                            oacc[i] = cute.math.fma(
                                pvs[u], vts[u][i], oacc[i], rounding=cute.RoundingMode.NEAREST_EVEN
                            )
        else:
            for g in cutlass.range_constexpr(8):
                if nterm > Int32(4 * g):
                    vts = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _ in range(4)]
                    pvs = [Float32(0.0)] * 4
                    for u in cutlass.range_constexpr(4):
                        meta2.store(
                            cute.make_tensor(
                                sCf.iterator + cute.assume(2 * (4 * g + u), divby=2),
                                cute.make_layout(2),
                            ).load()
                        )
                        cb = meta2[0].bitcast(Int32)
                        pvs[u] = meta2[1]
                        vts[u].store(
                            cute.make_tensor(
                                mV.iterator
                                + cute.assume(
                                    vbase + Int64(cb) * Int64(vsN) + Int64(lane * 4), divby=4
                                ),
                                cute.make_layout(4),
                            ).load()
                        )
                    for u in cutlass.range_constexpr(4):
                        for i in cutlass.range_constexpr(4):
                            oacc[i] = cute.math.fma(
                                pvs[u], vts[u][i], oacc[i], rounding=cute.RoundingMode.NEAREST_EVEN
                            )
        if nterm != 0:
            cute.arch.sync_warp()

        copen = Int32(1) if anyopen else Int32(0)
        if anyopen:
            cden = cute.arch.shuffle_sync(wv, 31)
            cT = cute.arch.shuffle_sync(tv, 31)
            ccol = cute.arch.shuffle_sync(col, 31)
        qhead = (qhead + take) & Int32(63)
        queued = queued - take
        go = Int32(1) if ((queued != 0) | (rawdone == 0)) else Int32(0)

    lsev = Float32(0.0)
    inv = Float32(0.0)
    S = warp_sum(S)
    if S > Float32(0.0):
        lsev = (M + cute.math.log2(S)) * Float32(LN2)
        inv = Float32(1.0) / S
    sc = inv * hmv
    for i in cutlass.range_constexpr(4):
        kf[i] = oacc[i] * sc
    ooff = (rowg * Int64(H) + Int64(h)) * Int64(DH) + Int64(lane * 4)
    cute.make_tensor(mO.iterator + cute.assume(ooff, divby=4), cute.make_layout(4)).store(kf.load())
    dsel = dch if lane < NCH else Float32(0.0)
    if lane < CD:
        mD[(rowg * Int64(HL) + Int64(h)) * Int64(CD) + Int64(lane)] = dsel * sc
    if lane == 0:
        mL[lseoff] = lsev * hmv


@cute.kernel
def _attn_kernel(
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
    mPrm: cute.Tensor,
    mHm: cute.Tensor,
    mRp: cute.Tensor,
    mTc: cute.Tensor,
    mO: cute.Tensor,
    mD: cute.Tensor,
    mL: cute.Tensor,
    qsP,
    qsH,
    qsN,
    ksP,
    ksH,
    ksN,
    vsP,
    vsH,
    vsN,
    gqsP,
    gqsN,
    gqsH,
    gksP,
    gksN,
    gksH,
    N: Int64,
    NR: Int32,
    C: Int32,
    TR1: Int32,
    W: Int64,
    row0: Int64,
    scale: Float32,
    far: Float32,
    cubic: Float32,
    rhw: Float32,
    scale2: Float32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
):
    """One CTA = WPC consecutive rows x one list head (warp w = row: the rows share columns, so their gk / k / v gathers hit L1)."""
    bidx, pz, _ = cute.arch.block_idx()
    w = cute.arch.warp_idx()
    lane = cute.arch.lane_idx()
    bl = bidx
    h = bl % HL
    rl = (bl // HL) * WPC + w
    smem = cutlass.utils.SmemAllocator()
    sGall = smem.allocate_tensor(Float32, cute.make_layout(WPC * NB), byte_alignment=16)
    sWall = smem.allocate_tensor(Float32, cute.make_layout(WPC * 32 * 21), byte_alignment=16)
    sCall = smem.allocate_tensor(Float32, cute.make_layout(WPC * 64), byte_alignment=16)
    sRingAll = smem.allocate_tensor(Float32, cute.make_layout(WPC * 6 * 64), byte_alignment=16)
    sRingColAll = smem.allocate_tensor(Int32, cute.make_layout(WPC * 64), byte_alignment=16)
    if rl < NR:
        p = pz
        r = rl
        rowg = Int64(p) * Int64(NR) + Int64(r)
        qoff = Int64(p) * Int64(qsP) + Int64(h) * Int64(qsH) + Int64(r) * Int64(qsN)
        kbase = Int64(p) * Int64(ksP) + Int64(h) * Int64(ksH)
        vbase = Int64(p) * Int64(vsP) + Int64(h) * Int64(vsH)
        gqoff = Int64(p) * Int64(gqsP) + Int64(r) * Int64(gqsN) + Int64(h) * Int64(gqsH)
        gkbase = Int64(p) * Int64(gksP) + Int64(h) * Int64(gksH)
        lseoff = (Int64(p) * Int64(H) + Int64(h)) * Int64(NR) + Int64(r)
        sG = cute.make_tensor(sGall.iterator + cute.assume(w * NB, divby=NB), cute.make_layout(NB))
        sW = cute.make_tensor(
            sWall.iterator + cute.assume(w * (32 * 21), divby=32), cute.make_layout(32 * 21)
        )
        sC = cute.make_tensor(sCall.iterator + cute.assume(w * 64, divby=64), cute.make_layout(64))
        sQ = sC
        sR = cute.make_tensor(
            sRingAll.iterator + cute.assume(w * (6 * 64), divby=64), cute.make_layout(6 * 64)
        )
        sRc = cute.make_tensor(
            sRingColAll.iterator + cute.assume(w * 64, divby=64), cute.make_layout(64)
        )
        sBw = cute.make_tensor(
            sWall.iterator + cute.assume(w * (32 * 21), divby=32), cute.make_layout(640)
        )
        _list_head(
            mQ,
            mK,
            mV,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mPrm,
            mHm,
            mO,
            mD,
            mL,
            sQ,
            sG,
            sW,
            sC,
            sR,
            sRc,
            sBw,
            qoff,
            kbase,
            ksN,
            vbase,
            vsN,
            gqoff,
            gkbase,
            gksN,
            rowg,
            C,
            lseoff,
            h,
            lane,
            scale,
            far,
            cubic,
            rhw,
            scale2,
            H,
            HL,
            True,
            2,
        )


@cute.jit
def _attn_host(
    mQ,
    mK,
    mV,
    mDisp,
    mDist,
    mCol,
    mGq,
    mGk,
    mPos,
    mAmask,
    mSid,
    mPrm,
    mHm,
    mRp,
    mTc,
    mO,
    mD,
    mL,
    qsP,
    qsH,
    qsN,
    ksP,
    ksH,
    ksN,
    vsP,
    vsH,
    vsN,
    gqsP,
    gqsN,
    gqsH,
    gksP,
    gksN,
    gksH,
    N: Int64,
    NR: Int32,
    C: Int32,
    TR1: Int32,
    W: Int64,
    row0: Int64,
    nrows: Int32,
    nlist: Int32,
    scale: Float32,
    far: Float32,
    cubic: Float32,
    rhw: Float32,
    scale2: Float32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    stream,
):
    gx = nlist
    gy = nrows
    _attn_kernel(
        mQ,
        mK,
        mV,
        mDisp,
        mDist,
        mCol,
        mGq,
        mGk,
        mPos,
        mAmask,
        mSid,
        mPrm,
        mHm,
        mRp,
        mTc,
        mO,
        mD,
        mL,
        qsP,
        qsH,
        qsN,
        ksP,
        ksH,
        ksN,
        vsP,
        vsH,
        vsN,
        gqsP,
        gqsN,
        gqsH,
        gksP,
        gksN,
        gksH,
        N,
        NR,
        C,
        TR1,
        W,
        row0,
        scale,
        far,
        cubic,
        rhw,
        scale2,
        H,
        HL,
    ).launch(
        grid=[gx, gy, 1],
        block=[32 * WPC, 1, 1],
        stream=stream,
        smem_merge_branch_allocs=True,
        min_blocks_per_mp=2,
    )


_cache = {}


def _fake1d(dtype):
    return cute.runtime.make_fake_tensor(dtype, (cute.sym_int64(),), stride=(1,), assumed_align=16)


def _compiled(H, HL, stride_mask):
    key = (H, HL, stride_mask)
    fn = _cache.get(key)
    if fn is None:
        f32, i32 = Float32, Int32
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        tens = [
            _fake1d(t)
            for t in (
                f32,
                f32,
                f32,
                f32,
                f32,
                i32,
                f32,
                f32,
                f32,
                i32,
                i32,
                f32,
                f32,
                i32,
                i32,
                f32,
                f32,
                f32,
            )
        ]
        strides = [(Int64 if wide else Int32)(1) for wide in stride_mask]
        extents = [Int64(1), Int32(1), Int32(1), Int32(1), Int64(1), Int64(1)] + [Int32(1)] * 2
        fn = cute.compile(
            _attn_host,
            *tens,
            *strides,
            *extents,
            *([Float32(1.0)] * 5),
            H,
            HL,
            stream,
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


def _span(t):
    st = t.stride()
    span = 1 + sum((n - 1) * s for n, s in zip(t.shape, st))
    return t.as_strided((span,), (1,))


WPC = 8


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
    gen_code,
    o32,
    D,
    lse,
):
    P, H, NR, _ = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = int(gq.shape[2])
    C = int(nbr_dist.shape[2])
    TR1 = int(tile_rowptr.shape[1])
    W = int(tile_cols.shape[1])
    qs, ks, vs, gqs, gks = q.stride(), k.stride(), v.stride(), gq.stride(), gk.stride()
    descriptors = qs[:3] + ks[:3] + vs[:3] + gqs[:3] + gks[:3]
    stride_mask = tuple(
        (i in (0, 3, 6)) or not (-(2**31) <= x < 2**31) for i, x in enumerate(descriptors)
    )
    lc = float(list_cutoff)

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    sw = f32(lc / 4.0)
    hw = f32(sw * 0.5)
    nlist = ((NR + WPC - 1) // WPC) * HL
    fn = _compiled(H, HL, stride_mask)
    fn(
        _span(q),
        _span(k),
        _span(v),
        nbr_disp.view(-1),
        nbr_dist.view(-1),
        nbr_col.view(-1),
        _span(gq),
        _span(gk),
        pos.view(-1),
        amask.view(-1),
        sid.view(-1),
        params.reshape(-1),
        head_mask.view(-1),
        tile_rowptr.view(-1),
        tile_cols.view(-1),
        o32.view(-1),
        D.view(-1),
        lse.view(-1),
        qs[0],
        qs[1],
        qs[2],
        ks[0],
        ks[1],
        ks[2],
        vs[0],
        vs[1],
        vs[2],
        gqs[0],
        gqs[1],
        gqs[2],
        gks[0],
        gks[1],
        gks[2],
        N,
        NR,
        C,
        TR1,
        W,
        int(row0),
        P,
        nlist,
        float(scale),
        2.0 * lc,
        float(dv_cubic_scale),
        1.0 / hw,
        float(scale) * LOG2E,
    )
    if H > HL:
        _dense_m64.run(
            q,
            k,
            v,
            pos,
            amask,
            sid,
            params,
            head_mask,
            tile_rowptr,
            tile_cols,
            gen_code,
            scale,
            row0,
            o32,
            lse,
        )
