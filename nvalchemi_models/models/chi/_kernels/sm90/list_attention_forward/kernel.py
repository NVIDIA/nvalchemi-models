# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Int64, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warp, warpgroup

DH = 128
NB = 64
NCH = 19
CD = 24
TM = 32
T16 = 16
NW = 16
NT = 32 * NW
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
HARD2 = -1.0e4 * LOG2E
GKL = 72
GKF = 68
DPF = 2
KHI_LATE = True
WEIGH_BF = False


@cute.jit
def _cap2(x2):
    """Exact branch-free cap in log2 units: sign(x) min(|x|, 10 - 4 / (1 + exp(|x|-8)))."""
    e = cute.math.exp2(cute.math.absf(x2) - Float32(8.0 * LOG2E), fastmath=True)
    f = Float32(10.0 * LOG2E) - Float32(4.0 * LOG2E) * cute.arch.rcp_approx(Float32(1.0) + e)
    return cute.arch.fmin(x2, f, abs=True)


@cute.jit
def _cap(x):
    """Exact branch-free smooth cap in natural units."""
    e = cute.math.exp2(cute.math.absf(x) * Float32(LOG2E) - Float32(8.0 * LOG2E), fastmath=True)
    f = Float32(10.0) - Float32(4.0) * cute.arch.rcp_approx(Float32(1.0) + e)
    return cute.arch.fmin(x, f, abs=True)


@cute.jit
def _gate_soft(x):
    """Exact branch-free soft radial-gate clamp."""
    e = cute.math.exp2(
        cute.math.absf(x) * Float32(2.0 * LOG2E) - Float32(18.0 * LOG2E), fastmath=True
    )
    g = Float32(10.0) - Float32(2.0) * cute.arch.rcp_approx(Float32(1.0) + e)
    return cute.arch.fmin(x, g, abs=True)


@cute.jit
def _taper(d, rdl, tb):
    """t = 1 - u^2 (3 - 2 u), u = clamp(d / delta + (1 - c / delta), 0, 1)."""
    u = cute.arch.fmin(cute.arch.fmax(d * rdl + tb, Float32(0.0)), Float32(1.0))
    return Float32(1.0) - (u * u) * (Float32(3.0) - Float32(2.0) * u)


@cute.jit
def _taper_c(d, c, rdl):
    """List taper in the contract's fp32 operation order from the cutoff itself (no per-slot reciprocal)."""
    u = (d - c) * rdl + Float32(1.0)
    u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
    return Float32(1.0) - (u * u) * (Float32(3.0) - Float32(2.0) * u)


@cute.jit
def _powf(v, e):
    """v^e for v >= 0, e > 0 (0 at v = 0)."""
    r = Float32(0.0)
    if v > Float32(0.0):
        r = cute.math.exp2(e * cute.math.log2(v, fastmath=True), fastmath=True)
    return r


@cute.jit
def _dense_bz(
    x2, rx, ry, rz, rs, cx, cy, cz, cs, ha1, be1, m2, ta, tb, thr2, BF: cutlass.Constexpr = False
):
    """Dense score (log2 units) of one pair from positions scaled by 1 / c1 and the sample ids (-2 / -1 = dead): -inf across samples / padding (tested first: the envelope and the cap run only on valid pairs)."""
    z = Float32(float("-inf"))
    if cs == rs:
        dx = rx - cx
        dy = ry - cy
        dz = rz - cz
        d2 = dx * dx + dy * dy + dz * dz
        x2c = cute.arch.fmin(d2, Float32(1.0))
        p = cute.math.exp2(ha1 * cute.math.log2(x2c, fastmath=True), fastmath=True)
        v = Float32(1.0) - p
        env = cute.math.exp2(be1 * cute.math.log2(v, fastmath=True), fastmath=True)
        if const_expr(BF):
            t = Float32(1.0)
            if d2 > thr2:
                t = _taper(cute.math.sqrt(d2, fastmath=True), ta, tb)
            zin = t * _cap2(x2) + m2 * (Float32(1.0) - env)
            z = zin if env > Float32(0.0) else Float32(HARD2)
        else:
            z = Float32(HARD2)
            if env > Float32(0.0):
                t = Float32(1.0)
                if d2 > thr2:
                    t = _taper(cute.math.sqrt(d2, fastmath=True), ta, tb)
                z = t * _cap2(x2) + m2 * (Float32(1.0) - env)
    return z


@cute.jit
def _dacc_add(dacc, u: Float32, cb: Float32, vx: Float32, vy: Float32, vz: Float32):
    """dacc += u f(v): the cubic scale rides on the slot factor (one multiply instead of ten)."""
    fv = (
        vx, vy, vz, vx * vx, vy * vy, vz * vz, vx * vy, vx * vz, vy * vz,
        vx * vx * vx, vy * vy * vy, vz * vz * vz,
        vx * vx * vy, vx * vx * vz, vy * vy * vx,
        vy * vy * vz, vz * vz * vx, vz * vz * vy,
        vx * vy * vz,
    )  # fmt: skip
    for e in cutlass.range_constexpr(NCH):
        if const_expr(e < 9):
            dacc[e] = dacc[e] + u * fv[e]
        else:
            dacc[e] = dacc[e] + u * (fv[e] * cb)


@cute.jit
def _weigh_pre(
    dv: Float32,
    cj: Int32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    far: Float32,
    N: Int32,
    c0: Float32,
    a0: Float32,
    be0: Float32,
    mm: Float32,
    rdl: Float32,
    tb0: Float32,
    sw: Float32,
    sinv: Float32,
    rl: Int32,
    sGq,
    sGk,
    GKSW: cutlass.Constexpr = 0,
    NOPIPE: cutlass.Constexpr = False,
    STORE_LOG: cutlass.Constexpr = False,
    WEIGHT64: cutlass.Constexpr = False,
):
    """One preloaded image slot of a list head: (pair key, weight, pre-exp log weight, taper, stored weight); (-1, 0, ... ) when not live, (j, 0, -1, -1) when live but outside the envelope window."""
    key = Int32(-1)
    w = Float64(0.0) if const_expr(WEIGHT64) else Float32(0.0)
    logwv = Float32(0.0)
    tv = Float32(-1.0)
    wst = Float32(float("-inf")) if const_expr(STORE_LOG) else Float32(-1.0)
    if const_expr(WEIGH_BF):
        live = dv < far
        jj = cute.math.max(cute.math.min(cj, N - 1), Int32(0))
        rxd = rx.to(Float64)
        ryd = ry.to(Float64)
        rzd = rz.to(Float64)
        d2 = rxd * rxd + ryd * ryd + rzd * rzd
        pos = live & (dv > Float32(0.0))
        dd = cute.math.sqrt(d2) if pos else Float64(0.0)
        envd = Float64(0.0)
        if const_expr(WEIGHT64):
            xenvd = dd * c0.to(Float64)
            if xenvd < Float64(1.0):
                xm = cute.arch.fmax(xenvd, Float64(1.0e-30))
                p_ = cute.math.exp(a0.to(Float64) * cute.math.log(xm))
                v_ = cute.arch.fmax(Float64(1.0) - p_, Float64(0.0))
                if v_ > Float64(0.0):
                    envd = cute.math.exp(be0.to(Float64) * cute.math.log(v_))
            env = envd.to(Float32)
        else:
            xenv = (dd * c0.to(Float64)).to(Float32)
            if xenv < Float32(1.0):
                p_ = _powf(xenv, a0)
                vd = cute.arch.fmax(Float64(1.0) - p_.to(Float64), Float64(0.0))
                if vd > Float64(0.0):
                    envd = cute.math.exp(be0.to(Float64) * cute.math.log(vd))
            env = envd.to(Float32)
        inwin = live & (env > Float32(0.0))
        key = jj if live else Int32(-1)
        if live:
            if const_expr(NOPIPE and GKSW == 1):
                knext = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            elif const_expr(GKSW == 2):
                knext = cute.make_tensor(
                    sGk.iterator + cute.assume(jj * GKF, divby=4), cute.make_layout(8)
                ).load()
            else:
                kfirst = jj * GKL
                if const_expr(GKSW == 1):
                    kfirst = jj * NB + ((jj & Int32(7)) << 3)
                knext = (
                    cute.make_tensor(
                        sGk.iterator + cute.assume(kfirst, divby=8), cute.make_layout(8)
                    )
                    .load()
                    .bitcast(Int32)
                )
            cd = (Float32(1.0) / c0).to(Float64)
            ud = (dd - cd) * rdl.to(Float64) + Float64(1.0)
            ud = cute.arch.fmin(cute.arch.fmax(ud, Float64(0.0)), Float64(1.0))
            ttd = Float64(1.0) - (ud * ud) * (Float64(3.0) - Float64(2.0) * ud)
            tt = ttd.to(Float32)
            rddd = Float64(1.0) / cute.arch.fmax(dd, Float64(1.0e-6))
            ux = -rxd * rddd
            uy = -ryd * rddd
            uz = -rzd * rddd
            x2_ = ux * ux
            y2_ = uy * uy
            z2_ = uz * uz
            sh = (Float64(1.0), ux, uy, uz, ux * uy, uy * uz, Float64(2.0) * z2_ - x2_ - y2_, ux * uz,
                  x2_ - y2_, uy * (Float64(3.0) * x2_ - y2_), ux * uy * uz,
                  uy * (Float64(4.0) * z2_ - x2_ - y2_),
                  uz * (Float64(2.0) * z2_ - Float64(3.0) * x2_ - Float64(3.0) * y2_),
                  ux * (Float64(4.0) * z2_ - x2_ - y2_), uz * (x2_ - y2_),
                  ux * (x2_ - Float64(3.0) * y2_))  # fmt: skip
            acc = Float64(0.0)
            for ms in cutlass.range_constexpr(4):
                zrf = (dd.to(Float32) - sw * Float32(0.5 + ms)) * sinv
                shl = cute.math.exp2(Float32(-0.5 * LOG2E) * zrf * zrf, fastmath=True).to(Float64)
                shell_acc = Float64(0.0)
                for a8 in cutlass.range_constexpr(2):
                    kcur = knext
                    if const_expr(NOPIPE and GKSW == 1):
                        kcur = (
                            cute.make_tensor(
                                sGk.iterator
                                + cute.assume(
                                    jj * NB + (((2 * ms + a8) ^ (jj & Int32(7))) << 3), divby=8
                                ),
                                cute.make_layout(8),
                            )
                            .load()
                            .bitcast(Int32)
                        )
                    elif const_expr(2 * ms + a8 < 7):
                        if const_expr(GKSW == 2):
                            knext = cute.make_tensor(
                                sGk.iterator
                                + cute.assume(jj * GKF + 8 * (2 * ms + a8 + 1), divby=4),
                                cute.make_layout(8),
                            ).load()
                        else:
                            knofs = jj * GKL + 8 * (2 * ms + a8 + 1)
                            if const_expr(GKSW == 1):
                                knofs = jj * NB + (((2 * ms + a8 + 1) ^ (jj & Int32(7))) << 3)
                            knext = (
                                cute.make_tensor(
                                    sGk.iterator + cute.assume(knofs, divby=8), cute.make_layout(8)
                                )
                                .load()
                                .bitcast(Int32)
                            )
                    qv = cute.make_tensor(
                        sGq.iterator + cute.assume(rl * NB + 16 * ms + 8 * a8, divby=8),
                        cute.make_layout(8),
                    ).load()
                    for a4 in cutlass.range_constexpr(2):
                        part = Float64(0.0)
                        for u2 in cutlass.range_constexpr(2):
                            u = 2 * a4 + u2
                            if const_expr(GKSW == 2):
                                k0 = kcur[2 * u]
                                k1 = kcur[2 * u + 1]
                            else:
                                k0 = (kcur[u] << Int32(16)).bitcast(Float32)
                                k1 = (kcur[u] & Int32(-65536)).bitcast(Float32)
                            qk0 = qv[2 * u] * k0
                            qk1 = qv[2 * u + 1] * k1
                            part = part + qk0.to(Float64) * sh[8 * a8 + 2 * u]
                            part = part + qk1.to(Float64) * sh[8 * a8 + 2 * u + 1]
                        shell_acc = shell_acc + part
                acc = acc + shl * shell_acc
            sg = _gate_soft(acc.to(Float32))
            if const_expr(WEIGHT64):
                logw64 = mm.to(Float64) * (Float64(1.0) - envd) + ttd * sg.to(Float64)
                if const_expr(STORE_LOG):
                    logwv = logw64.to(Float32)
                wv = cute.math.exp(logw64)
            else:
                logwv = mm * (Float32(1.0) - env) + tt * sg
                wv = cute.math.exp(logwv)
            w = wv if inwin else (Float64(0.0) if const_expr(WEIGHT64) else Float32(0.0))
            tv = tt if inwin else Float32(-1.0)
            if const_expr(STORE_LOG):
                wst = logwv if inwin else Float32(float("-inf"))
            else:
                wst = wv.to(Float32) if inwin else Float32(-1.0)
    elif dv < far:
        jj = cute.math.max(cute.math.min(cj, N - 1), Int32(0))
        d = dv if dv > Float32(0.0) else Float32(0.0)
        rdd = Float32(0.0)
        if dv > Float32(0.0):
            rdd = cute.arch.rcp_approx(cute.arch.fmax(d, Float32(1.0e-6)))
        xenv = d * c0
        env = Float32(0.0)
        if xenv < Float32(1.0):
            p_ = _powf(xenv, a0)
            vd = cute.arch.fmax(Float32(1.0) - p_, Float32(0.0))
            if vd > Float32(0.0):
                env = cute.math.exp(be0 * cute.math.log(vd))
        key = jj
        if env > Float32(0.0):
            if const_expr(GKSW == 2):
                knext = cute.make_tensor(
                    sGk.iterator + cute.assume(jj * GKF, divby=4), cute.make_layout(8)
                ).load()
            else:
                kfirst = jj * GKL
                if const_expr(GKSW == 1):
                    kfirst = jj * NB + ((jj & Int32(7)) << 3)
                knext = (
                    cute.make_tensor(
                        sGk.iterator + cute.assume(kfirst, divby=8), cute.make_layout(8)
                    )
                    .load()
                    .bitcast(Int32)
                )
            tt = _taper_c(d, tb0, rdl)
            ux = -rx * rdd
            uy = -ry * rdd
            uz = -rz * rdd
            x2_ = ux * ux
            y2_ = uy * uy
            z2_ = uz * uz
            sh = (Float32(1.0), ux, uy, uz, ux * uy, uy * uz, Float32(2.0) * z2_ - x2_ - y2_, ux * uz,
                  x2_ - y2_, uy * (Float32(3.0) * x2_ - y2_), ux * uy * uz,
                  uy * (Float32(4.0) * z2_ - x2_ - y2_),
                  uz * (Float32(2.0) * z2_ - Float32(3.0) * x2_ - Float32(3.0) * y2_),
                  ux * (Float32(4.0) * z2_ - x2_ - y2_), uz * (x2_ - y2_),
                  ux * (x2_ - Float32(3.0) * y2_))  # fmt: skip
            acc = Float32(0.0)
            for ms in cutlass.range_constexpr(4):
                zr = (d - sw * Float32(0.5 + ms)) * sinv
                shl = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, fastmath=True)
                pa = Float32(0.0)
                pb = Float32(0.0)
                for a8 in cutlass.range_constexpr(2):
                    kcur = knext
                    if const_expr(2 * ms + a8 < 7):
                        if const_expr(GKSW == 2):
                            knext = cute.make_tensor(
                                sGk.iterator
                                + cute.assume(jj * GKF + 8 * (2 * ms + a8 + 1), divby=4),
                                cute.make_layout(8),
                            ).load()
                        else:
                            knofs = jj * GKL + 8 * (2 * ms + a8 + 1)
                            if const_expr(GKSW == 1):
                                knofs = jj * NB + (((2 * ms + a8 + 1) ^ (jj & Int32(7))) << 3)
                            knext = (
                                cute.make_tensor(
                                    sGk.iterator + cute.assume(knofs, divby=8), cute.make_layout(8)
                                )
                                .load()
                                .bitcast(Int32)
                            )
                    qv = cute.make_tensor(
                        sGq.iterator + cute.assume(rl * NB + 16 * ms + 8 * a8, divby=8),
                        cute.make_layout(8),
                    ).load()
                    for u in cutlass.range_constexpr(4):
                        if const_expr(GKSW == 2):
                            k0 = kcur[2 * u]
                            k1 = kcur[2 * u + 1]
                        else:
                            k0 = (kcur[u] << Int32(16)).bitcast(Float32)
                            k1 = (kcur[u] & Int32(-65536)).bitcast(Float32)
                        pa = pa + (qv[2 * u] * k0) * sh[8 * a8 + 2 * u]
                        pb = pb + (qv[2 * u + 1] * k1) * sh[8 * a8 + 2 * u + 1]
                acc = acc + shl * (pa + pb)
            sg = _gate_soft(acc)
            logwv = mm * (Float32(1.0) - env) + tt * sg
            wv = cute.math.exp2(logwv * Float32(LOG2E), fastmath=True)
            w = wv.to(Float64) if const_expr(WEIGHT64) else wv
            tv = tt
            wst = logwv if const_expr(STORE_LOG) else wv
    return key, w, logwv, tv, wst


@cute.jit
def _ld_rest_t(tCol, tDisp, si: Int32, dv: Float32, far: Float32, ok):
    """Column and displacement of a tile-local slot, read only on a live slot (dead slots are opaque)."""
    cj = Int32(0)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    if ok & (dv < far):
        cj = tCol[si]
        rx = tDisp[si * 3]
        ry = tDisp[si * 3 + 1]
        rz = tDisp[si * 3 + 2]
    return cj, rx, ry, rz


@cute.jit
def _logw(w):
    """log2 of a pair weight sum; 0 for a pair without an in-window image (W = 0, masked by its T < 0)."""
    lw = cute.math.log2(w, fastmath=True)
    return lw if w > Float32(0.0) else Float32(0.0)


@cute.jit
def _pair_log(w, n: Int32, lws: Float32):
    """Natural log of a pair sum, preserving the pre-exp value for a singleton."""
    out = Float32(0.0)
    if n == Int32(1):
        out = lws
    elif n > Int32(1):
        out = cute.math.log2(w.to(Float32), fastmath=True) * Float32(LN2)
    return out


@cute.jit
def _fold_row_chunk(
    key: Int32,
    w: Float32,
    lw: Float32,
    tv: Float32,
    lane: Int32,
    rl: Int32,
    sW,
    sT,
    prev_key: Int32,
    prev_w,
    prev_t: Float32,
    prev_n: Int32,
    prev_lws: Float32,
    LOGW: cutlass.Constexpr = False,
    NATLOG: cutlass.Constexpr = False,
    SUM64: cutlass.Constexpr = False,
):
    """Fixed-order segmented fold with a register carry for the previous chunk's last pair."""
    if const_expr(NATLOG or SUM64):
        w = w.to(Float64)
    kp = cute.arch.shuffle_sync_up(key, offset=1)
    head = Int32(1)
    if (lane > 0) & (kp == key) & (key >= Int32(0)):
        head = Int32(0)
    n = Int32(0)
    lws = Float32(0.0)
    if const_expr(NATLOG):
        n = Int32(1) if w > Float32(0.0) else Int32(0)
        lws = lw if n == Int32(1) else Float32(0.0)
    all_heads = cute.arch.vote_all_sync(head == Int32(1))
    if not all_heads:
        f = head
        for o in cutlass.range_constexpr(5):
            wn_ = cute.arch.shuffle_sync_up(w, offset=1 << o)
            tn_ = cute.arch.shuffle_sync_up(tv, offset=1 << o)
            fn_ = cute.arch.shuffle_sync_up(f, offset=1 << o)
            if const_expr(NATLOG):
                nn_ = cute.arch.shuffle_sync_up(n, offset=1 << o)
                ln_ = cute.arch.shuffle_sync_up(lws, offset=1 << o)
            if (lane >= (1 << o)) & (f == Int32(0)):
                w = w + wn_
                tv = cute.arch.fmax(tv, tn_)
                if const_expr(NATLOG):
                    n = n + nn_
                    lws = lws + ln_
                f = f | fn_
    tail = all_heads
    if not all_heads:
        kn = cute.arch.shuffle_sync_down(key, offset=1)
        tail = (lane == 31) | (kn != key)
    flush = tail & (key >= Int32(0))
    if (lane == 0) & (prev_key >= Int32(0)) & (key != prev_key):
        if const_expr(LOGW):
            sW[rl, prev_key] = _logw(prev_w)
        elif const_expr(NATLOG):
            sW[rl, prev_key] = _pair_log(prev_w, prev_n, prev_lws)
        elif const_expr(SUM64):
            sW[rl, prev_key] = prev_w.to(Float32)
        else:
            sW[rl, prev_key] = prev_w
        sT[rl, prev_key] = prev_t
    if (key >= Int32(0)) & (key == prev_key):
        w = prev_w + w
        tv = cute.arch.fmax(prev_t, tv)
        if const_expr(NATLOG):
            n = prev_n + n
            lws = prev_lws + lws
    if flush & (lane != 31):
        if const_expr(LOGW):
            sW[rl, key] = _logw(w)
        elif const_expr(NATLOG):
            sW[rl, key] = _pair_log(w, n, lws)
        elif const_expr(SUM64):
            sW[rl, key] = w.to(Float32)
        else:
            sW[rl, key] = w
        sT[rl, key] = tv
    next_key = cute.arch.shuffle_sync(key, offset=31)
    next_w = cute.arch.shuffle_sync(w, offset=31)
    next_t = cute.arch.shuffle_sync(tv, offset=31)
    next_n = Int32(0)
    next_lws = Float32(0.0)
    if const_expr(NATLOG):
        next_n = cute.arch.shuffle_sync(n, offset=31)
        next_lws = cute.arch.shuffle_sync(lws, offset=31)
    return next_key, next_w, next_t, next_n, next_lws


@cute.jit
def _fold_row_chunk_logw(
    key: Int32,
    w: Float32,
    tv: Float32,
    lane: Int32,
    rl: Int32,
    sW,
    sT,
    prev_key: Int32,
    prev_w: Float32,
    prev_t: Float32,
):
    """LOGW-only segmented fold with no unused natural-log or FP64 carry state."""
    kp = cute.arch.shuffle_sync_up(key, offset=1)
    head = Int32(1)
    if (lane > 0) & (kp == key) & (key >= Int32(0)):
        head = Int32(0)
    all_heads = cute.arch.vote_all_sync(head == Int32(1))
    if not all_heads:
        f = head
        for o in cutlass.range_constexpr(5):
            wn_ = cute.arch.shuffle_sync_up(w, offset=1 << o)
            tn_ = cute.arch.shuffle_sync_up(tv, offset=1 << o)
            fn_ = cute.arch.shuffle_sync_up(f, offset=1 << o)
            if (lane >= (1 << o)) & (f == Int32(0)):
                w = w + wn_
                tv = cute.arch.fmax(tv, tn_)
                f = f | fn_
    tail = all_heads
    if not all_heads:
        kn = cute.arch.shuffle_sync_down(key, offset=1)
        tail = (lane == 31) | (kn != key)
    flush = tail & (key >= Int32(0))
    if (lane == 0) & (prev_key >= Int32(0)) & (key != prev_key):
        sW[rl, prev_key] = _logw(prev_w)
        sT[rl, prev_key] = prev_t
    if (key >= Int32(0)) & (key == prev_key):
        w = prev_w + w
        tv = cute.arch.fmax(prev_t, tv)
    if flush & (lane != 31):
        sW[rl, key] = _logw(w)
        sT[rl, key] = tv
    next_key = cute.arch.shuffle_sync(key, offset=31)
    next_w = cute.arch.shuffle_sync(w, offset=31)
    next_t = cute.arch.shuffle_sync(tv, offset=31)
    return next_key, next_w, next_t


@cute.jit
def _store_o_rows(
    sOst,
    mO32,
    mO,
    nrow: Int32,
    r0: Int32,
    b: Int32,
    h: Int32,
    bR: Int64,
    H: Int32,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    tidx: Int32,
    TMK: cutlass.Constexpr,
    NTH: cutlass.Constexpr,
):
    """o32 / o rows of a staged (TMK, DH) fp32 tile (4-float chunks XOR-swizzled by row & 7) as 16-byte / 8-byte row-contiguous stores; rows past nrow are not written."""
    for it in cutlass.range_constexpr((TMK * DH // 4 + NTH - 1) // NTH):
        e = it * NTH + tidx
        rl = e // (DH // 4)
        c4 = (e - rl * (DH // 4)) * 4
        if (rl < nrow) & (e < TMK * DH // 4):
            i = r0 + rl
            v4 = cute.make_tensor(
                sOst.iterator + cute.assume(rl * DH + (c4 ^ ((rl & Int32(7)) << 2)), divby=4),
                cute.make_layout(4),
            ).load()
            o32b = ((bR + i) * H + h) * DH + c4
            obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + Int64(c4)
            cute.make_tensor(mO32.iterator + cute.assume(o32b, divby=4), cute.make_layout(4)).store(
                v4
            )
            cute.make_tensor(mO.iterator + cute.assume(obb, divby=4), cute.make_layout(4)).store(
                v4.to(cutlass.BFloat16)
            )


@cute.jit
def _zero_o_rows(
    mO32,
    mO,
    nrow: Int32,
    r0: Int32,
    b: Int32,
    h: Int32,
    bR: Int64,
    H: Int32,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    tidx: Int32,
    TMK: cutlass.Constexpr,
    NTH: cutlass.Constexpr,
):
    """Exact zeros into the o32 / o rows of a tile without a live (row, head): 16-byte / 8-byte stores."""
    zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    zf.fill(0.0)
    for it in cutlass.range_constexpr((TMK * DH // 4 + NTH - 1) // NTH):
        e = it * NTH + tidx
        rl = e // (DH // 4)
        c4 = (e - rl * (DH // 4)) * 4
        if (rl < nrow) & (e < TMK * DH // 4):
            i = r0 + rl
            o32b = ((bR + i) * H + h) * DH + c4
            obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + Int64(c4)
            cute.make_tensor(mO32.iterator + cute.assume(o32b, divby=4), cute.make_layout(4)).store(
                zf.load()
            )
            cute.make_tensor(mO.iterator + cute.assume(obb, divby=4), cute.make_layout(4)).store(
                zf.load().to(cutlass.BFloat16)
            )


@cute.jit
def _stage_o(sOst, acc_O_mn, tOcO, sRow, sHm, NRO: cutlass.Constexpr, NCO: cutlass.Constexpr):
    """O * (1 / rowsum) * head mask into the staging tile (row-major DH floats, chunks XOR-swizzled by row & 7)."""
    for r in cutlass.range_constexpr(NRO):
        rl = tOcO[r, 0][1]
        sc = sRow[rl] * sHm[rl]
        for c in cutlass.range_constexpr(NCO):
            colo = tOcO[r, c][0]
            sOst[rl * DH + (colo ^ ((rl & Int32(7)) << 2))] = acc_O_mn[r, c] * sc


def _wg_transposed_mn_layout(acc_layout):
    lv = cute.make_layout(acc_layout.shape)
    if len(lv.shape[0]) == 2:
        shape = ((lv.shape[0][0], lv.shape[2]), (lv.shape[0][1], lv.shape[1]))
        stride = ((lv.stride[0][0], lv.stride[2]), (lv.stride[0][1], lv.stride[1]))
    else:
        shape = ((lv.shape[0][0], lv.shape[0][2], lv.shape[2]), (lv.shape[0][1], lv.shape[1]))
        stride = ((lv.stride[0][0], lv.stride[0][2], lv.stride[2]), (lv.stride[0][1], lv.stride[1]))
    return cute.composition(acc_layout, cute.make_layout(shape, stride=stride))


def _wg_transposed_mn_view(t):
    return cute.make_tensor(t.iterator, _wg_transposed_mn_layout(t.layout))


@cute.jit
def _wg_gemm_shared(tiled_mma, tidx, sA, sB, acc):
    desc = tiled_mma.get_slice((tidx // 128) * 128)
    fragA = tiled_mma.make_fragment_A(desc.partition_A(sA))
    fragB = tiled_mma.make_fragment_B(desc.partition_B(sB))
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.fence()
    cute.gemm(tiled_mma, acc, fragA, fragB, acc)
    warpgroup.commit_group()
    warpgroup.wait_group(0)


@cute.jit
def _wg_reduce_max(
    sRed,
    sRow,
    tidx: Int32,
    TMK: cutlass.Constexpr,
    QPART: cutlass.Constexpr,
    NTH: cutlass.Constexpr,
):
    for it in cutlass.range_constexpr((TMK * QPART + NTH - 1) // NTH):
        e = it * NTH + tidx
        if e < TMK * QPART:
            mx = sRed[e ^ ((e // (2 * QPART)) & (QPART - 1))]
            for sh in cutlass.range_constexpr(4):
                if (1 << sh) < QPART:
                    mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=1 << sh))
            if e % QPART == 0:
                if mx == Float32(float("-inf")):
                    mx = Float32(0.0)
                sRow[e // QPART] = mx


@cute.jit
def _wg_reduce_sum(
    sRed,
    sRow,
    sHm,
    mLSE,
    tidx: Int32,
    nrow: Int32,
    b: Int32,
    h: Int32,
    H: Int32,
    NR: Int32,
    r0: Int32,
    TMK: cutlass.Constexpr,
    QPART: cutlass.Constexpr,
    NTH: cutlass.Constexpr,
    BASE: cutlass.Constexpr,
    NAT: cutlass.Constexpr = False,
):
    for it in cutlass.range_constexpr((TMK * QPART + NTH - 1) // NTH):
        e = it * NTH + tidx
        if e < TMK * QPART:
            ps = sRed[BASE + (e ^ ((e // (2 * QPART)) & (QPART - 1)))]
            for sh in cutlass.range_constexpr(4):
                if (1 << sh) < QPART:
                    ps = ps + cute.arch.shuffle_sync_bfly(ps, offset=1 << sh)
            if e % QPART == 0:
                row = e // QPART
                mx = sRow[row]
                inv = Float32(0.0)
                lse = Float32(0.0)
                if ps > Float32(0.0):
                    if const_expr(NAT):
                        inv = (Float64(1.0) / ps).to(Float32)
                    else:
                        inv = Float32(1.0) / ps
                    if const_expr(NAT):
                        lse = (mx.to(Float64) + cute.math.log(ps)).to(Float32)
                    else:
                        lse = mx * Float32(LN2) + cute.math.log(ps)
                sRow[row] = inv
                if row < nrow:
                    mLSE[(Int64(b) * H + h) * Int64(NR) + r0 + row] = lse * sHm[row]


def _smem_atom():
    return cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_ordered_layout((8, 64), order=(1, 0))
    )


def _p_mn_layout(TMc, NK):
    bits = 1 if TMc < 32 else 2
    kind = (
        warpgroup.SmemLayoutAtomKind.MN_SW32 if TMc < 32 else warpgroup.SmemLayoutAtomKind.MN_SW64
    )
    atom = warpgroup.make_smem_layout_atom(kind, cutlass.BFloat16)
    tiled = cute.tile_to_shape(atom, (TMc, NK), (1, 0))
    return cute.make_composed_layout(cute.make_swizzle(bits, 3, 3), 0, tiled.outer)


@cute.jit
def _p_mn_store_pair(sP, sP_layout: cute.ComposedLayout, row: Int32, col: Int32, pv):
    poff = cute.crd2idx((row, col), sP_layout)
    cute.make_tensor(sP.iterator + cute.assume(poff, divby=2), cute.make_layout(2)).store(
        pv.load().to(cutlass.BFloat16)
    )


@cute.jit
def _load_rows(
    atom_cp,
    thr_cp,
    sX,
    mX,
    base: Int64,
    rstride: Int64,
    n: Int32,
    tidx: Int32,
    NTH: cutlass.Constexpr = NT,
):
    """cp.async rows [0, rows of sX) of a strided (row, 128) bf16 operand (rows >= n repeat row n - 1)."""
    tXs = thr_cp.partition_D(sX)
    rr = tidx // 16
    tbase = base + Int64(tidx % 16) * Int64(8)
    step = rstride * Int64(NTH // 16)
    first = tbase + Int64(rr) * rstride
    last = tbase + Int64(n - 1) * rstride
    for m in cutlass.range_constexpr(cute.size(tXs.shape[1])):
        off = first + Int64(m) * step
        if rr + (NTH // 16) * m >= n:
            off = last
        src = cute.make_tensor(
            mX.iterator + cute.assume(off, divby=8),
            cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
        )
        cute.copy(atom_cp, src, tXs[None, m, None])


@cute.jit
def _load_key_wg_rows(
    atom_cp,
    sX,
    mX,
    base: Int64,
    rstride: Int64,
    n: Int32,
    tidx: Int32,
    NK: cutlass.Constexpr,
    WGQM: cutlass.Constexpr,
):
    local_tidx = tidx % 128
    key_group = tidx // 128
    tcopy_wg = cute.make_tiled_copy_tv(
        atom_cp, cute.make_ordered_layout((8, 16), order=(1, 0)), cute.make_layout((1, 8))
    )
    thr_copy_wg = tcopy_wg.get_slice(local_tidx)
    for kt in cutlass.range_constexpr(NK // (64 * WGQM)):
        tile = key_group + kt * WGQM
        j0 = tile * 64
        src0 = cute.math.min(j0, n - 1)
        count = cute.math.min(cute.math.max(n - j0, Int32(1)), Int32(64))
        sTile = cute.local_tile(sX, (64, DH), (tile, 0))
        _load_rows(
            atom_cp,
            thr_copy_wg,
            sTile,
            mX,
            base + Int64(src0) * rstride,
            rstride,
            count,
            local_tidx,
            128,
        )


@cute.jit
def _stage_tma_panel(
    atom: cute.CopyAtom,
    operand: cute.Tensor,
    dest: cute.Tensor,
    row_tile: Int32,
    feature_tile: Int32,
    h: Int32,
    pack: Int32,
    bar,
    TILE_ROWS: cutlass.Constexpr,
    TILE_FEATURES: cutlass.Constexpr,
):
    panel = cute.local_tile(
        operand[None, None, h, pack], (TILE_ROWS, TILE_FEATURES), (row_tile, feature_tile)
    )
    dst, src = cpasync.tma_partition(
        atom, 0, cute.make_layout(1), cute.group_modes(dest, 0, 2), cute.group_modes(panel, 0, 2)
    )
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(bar, TILE_ROWS * TILE_FEATURES * 2)
    cute.copy(atom, src, dst, tma_bar_ptr=bar)


@cute.jit
def _walk_row_metadata_prefetched(
    rl: Int32,
    nrow: Int32,
    lane: Int32,
    C: Int32,
    nch: Int32,
    tDist,
    tCol,
    tDisp,
    sWi,
    sW,
    sT,
    sLive,
    far: Float32,
    N: Int32,
    c0: Float32,
    a0: Float32,
    be0: Float32,
    mm: Float32,
    rdl: Float32,
    tb0: Float32,
    sw: Float32,
    sinv: Float32,
    sGq,
    sGk,
    GKSW: cutlass.Constexpr,
    dv0: Float32,
    dv1: Float32,
    cj0: Int32,
    rx0: Float32,
    ry0: Float32,
    rz0: Float32,
    LOGW: cutlass.Constexpr = False,
    NOPIPE: cutlass.Constexpr = False,
    NATLOG: cutlass.Constexpr = False,
    SUM64: cutlass.Constexpr = False,
):
    """Resident walk with its first two distance chunks and guarded first-slot metadata loaded in the prologue."""
    rb = rl * C
    cb = Int32(0)
    carry_key = Int32(-1)
    carry_w = Float64(0.0) if const_expr(NATLOG or SUM64) else Float32(0.0)
    carry_t = Float32(-1.0)
    carry_n = Int32(0)
    carry_lws = Float32(0.0)
    if rl < nrow:
        dvA = dv0
        dvB = dv1
        cjA = cj0
        rxA = rx0
        ryA = ry0
        rzA = rz0
        cjB = Int32(0)
        rxB = Float32(0.0)
        ryB = Float32(0.0)
        rzB = Float32(0.0)
        dvC = far
        while (cb < nch) & cute.arch.vote_any_sync(dvA < far):
            dvC = far
            if cb + 2 < nch:
                dvC = tDist[rb + (cb + 2) * 32 + lane]
            cjB, rxB, ryB, rzB = _ld_rest_t(
                tCol, tDisp, rb + (cb + 1) * 32 + lane, dvB, far, cb + 1 < nch
            )
            key, w, lw, tv, wst = _weigh_pre(
                dvA,
                cjA,
                rxA,
                ryA,
                rzA,
                far,
                N,
                c0,
                a0,
                be0,
                mm,
                rdl,
                tb0,
                sw,
                sinv,
                rl,
                sGq,
                sGk,
                GKSW,
                NOPIPE,
                NATLOG,
                SUM64,
            )
            sWi[rb + cb * 32 + lane] = wst
            carry_key, carry_w, carry_t, carry_n, carry_lws = _fold_row_chunk(
                key,
                w,
                lw,
                tv,
                lane,
                rl,
                sW,
                sT,
                carry_key,
                carry_w,
                carry_t,
                carry_n,
                carry_lws,
                LOGW,
                NATLOG,
                SUM64,
            )
            cb = cb + 1
            dvA = dvB
            dvB = dvC
            cjA = cjB
            rxA = rxB
            ryA = ryB
            rzA = rzB
    if lane == 0:
        if carry_key >= Int32(0):
            if const_expr(LOGW):
                sW[rl, carry_key] = _logw(carry_w)
            elif const_expr(NATLOG):
                sW[rl, carry_key] = _pair_log(carry_w, carry_n, carry_lws)
            elif const_expr(SUM64):
                sW[rl, carry_key] = carry_w.to(Float32)
            else:
                sW[rl, carry_key] = carry_w
            sT[rl, carry_key] = carry_t
        sLive[rl] = cb


@cute.jit
def _walk_row_metadata_prefetched_logw(
    rl: Int32,
    nrow: Int32,
    lane: Int32,
    C: Int32,
    nch: Int32,
    tDist,
    tCol,
    tDisp,
    sWi,
    sW,
    sT,
    sLive,
    far: Float32,
    N: Int32,
    c0: Float32,
    a0: Float32,
    be0: Float32,
    mm: Float32,
    rdl: Float32,
    tb0: Float32,
    sw: Float32,
    sinv: Float32,
    sGq,
    sGk,
    GKSW: cutlass.Constexpr,
    dv0: Float32,
    dv1: Float32,
    cj0: Int32,
    rx0: Float32,
    ry0: Float32,
    rz0: Float32,
    NOPIPE: cutlass.Constexpr = False,
):
    """LOGW resident walk specialized to the three live carry values."""
    rb = rl * C
    cb = Int32(0)
    carry_key = Int32(-1)
    carry_w = Float32(0.0)
    carry_t = Float32(-1.0)
    if rl < nrow:
        dvA = dv0
        dvB = dv1
        cjA = cj0
        rxA = rx0
        ryA = ry0
        rzA = rz0
        cjB = Int32(0)
        rxB = Float32(0.0)
        ryB = Float32(0.0)
        rzB = Float32(0.0)
        dvC = far
        while (cb < nch) & cute.arch.vote_any_sync(dvA < far):
            dvC = far
            if cb + 2 < nch:
                dvC = tDist[rb + (cb + 2) * 32 + lane]
            cjB, rxB, ryB, rzB = _ld_rest_t(
                tCol, tDisp, rb + (cb + 1) * 32 + lane, dvB, far, cb + 1 < nch
            )
            key, w, _lw, tv, wst = _weigh_pre(
                dvA,
                cjA,
                rxA,
                ryA,
                rzA,
                far,
                N,
                c0,
                a0,
                be0,
                mm,
                rdl,
                tb0,
                sw,
                sinv,
                rl,
                sGq,
                sGk,
                GKSW,
                NOPIPE,
            )
            sWi[rb + cb * 32 + lane] = wst
            carry_key, carry_w, carry_t = _fold_row_chunk_logw(
                key, w, tv, lane, rl, sW, sT, carry_key, carry_w, carry_t
            )
            cb = cb + 1
            dvA = dvB
            dvB = dvC
            cjA = cjB
            rxA = rxB
            ryA = ryB
            rzA = rzB
    if lane == 0:
        if carry_key >= Int32(0):
            sW[rl, carry_key] = _logw(carry_w)
            sT[rl, carry_key] = carry_t
        sLive[rl] = cb


@cute.jit
def _walk_batch_logw(
    s: Int32,
    act,
    rb: Int32,
    rl: Int32,
    lane: Int32,
    tDist,
    tCol,
    tDisp,
    sWi,
    sW,
    sT,
    far: Float32,
    N: Int32,
    c0: Float32,
    a0: Float32,
    be0: Float32,
    mm: Float32,
    rdl: Float32,
    tb0: Float32,
    sw: Float32,
    sinv: Float32,
    sGq,
    sGk,
    GKSW: cutlass.Constexpr,
    carry_key: Int32,
    carry_w: Float32,
    carry_t: Float32,
    NOPIPE: cutlass.Constexpr,
    LOGW: cutlass.Constexpr = True,
):
    """Weigh one batch of queued in-window slots (row-local slot s on active lanes, ascending) and fold it."""
    si = rb + s
    dv = far
    cj = Int32(0)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    if act:
        dv = tDist[si]
        cj = tCol[si]
        rx = tDisp[si * 3]
        ry = tDisp[si * 3 + 1]
        rz = tDisp[si * 3 + 2]
    key, w, lw, tv, wst = _weigh_pre(
        dv, cj, rx, ry, rz, far, N, c0, a0, be0, mm, rdl, tb0, sw, sinv, rl, sGq, sGk, GKSW, NOPIPE
    )
    if act:
        sWi[si] = wst
    if const_expr(LOGW):
        return _fold_row_chunk_logw(key, w, tv, lane, rl, sW, sT, carry_key, carry_w, carry_t)
    next_key, next_w, next_t, _next_n, _next_lws = _fold_row_chunk(
        key, w, lw, tv, lane, rl, sW, sT, carry_key, carry_w, carry_t, Int32(0), Float32(0.0)
    )
    return next_key, next_w, next_t


@cute.jit
def _walk_row_compact_logw(
    rl: Int32,
    nrow: Int32,
    lane: Int32,
    C: Int32,
    nch: Int32,
    tDist,
    tCol,
    tDisp,
    sWi,
    sW,
    sT,
    sLive,
    far: Float32,
    N: Int32,
    c0: Float32,
    a0: Float32,
    be0: Float32,
    mm: Float32,
    rdl: Float32,
    tb0: Float32,
    sw: Float32,
    sinv: Float32,
    sGq,
    sGk,
    GKSW: cutlass.Constexpr,
    dv0: Float32,
    dv1: Float32,
    ring,
    NOPIPE: cutlass.Constexpr = False,
    LOGW: cutlass.Constexpr = True,
):
    """Queue in-window slots in order and run the gate math on full warp batches."""
    rb = rl * C
    cb = Int32(0)
    carry_key = Int32(-1)
    carry_w = Float32(0.0)
    carry_t = Float32(-1.0)
    if rl < nrow:
        nq = Int32(0)
        npr = Int32(0)
        ltm = (Int32(1) << lane) - Int32(1)
        dvA = dv0
        dvB = dv1
        dvC = far
        while (cb < nch) & cute.arch.vote_any_sync(dvA < far):
            dvC = far
            if cb + 2 < nch:
                dvC = tDist[rb + (cb + 2) * 32 + lane]
            cand = (dvA < far) & (dvA * c0 < Float32(1.0))
            msk = cute.arch.vote_ballot_sync(cand)
            if cand:
                ring[(nq + cute.arch.popc(msk & ltm)) & Int32(63)] = (cb * 32 + lane).to(
                    cutlass.Int16
                )
            else:
                sWi[rb + cb * 32 + lane] = Float32(-1.0)
            nq = nq + cute.arch.popc(msk)
            cute.arch.sync_warp()
            if nq - npr >= Int32(32):
                s = ring[(npr + lane) & Int32(63)].to(Int32)
                cute.arch.sync_warp()
                carry_key, carry_w, carry_t = _walk_batch_logw(
                    s,
                    True,
                    rb,
                    rl,
                    lane,
                    tDist,
                    tCol,
                    tDisp,
                    sWi,
                    sW,
                    sT,
                    far,
                    N,
                    c0,
                    a0,
                    be0,
                    mm,
                    rdl,
                    tb0,
                    sw,
                    sinv,
                    sGq,
                    sGk,
                    GKSW,
                    carry_key,
                    carry_w,
                    carry_t,
                    NOPIPE,
                    LOGW,
                )
                npr = npr + Int32(32)
            cb = cb + 1
            dvA = dvB
            dvB = dvC
        if nq > npr:
            act = lane < nq - npr
            s = Int32(0)
            if act:
                s = ring[(npr + lane) & Int32(63)].to(Int32)
            carry_key, carry_w, carry_t = _walk_batch_logw(
                s,
                act,
                rb,
                rl,
                lane,
                tDist,
                tCol,
                tDisp,
                sWi,
                sW,
                sT,
                far,
                N,
                c0,
                a0,
                be0,
                mm,
                rdl,
                tb0,
                sw,
                sinv,
                sGq,
                sGk,
                GKSW,
                carry_key,
                carry_w,
                carry_t,
                NOPIPE,
                LOGW,
            )
    if lane == 0:
        if carry_key >= Int32(0):
            if const_expr(LOGW):
                sW[rl, carry_key] = _logw(carry_w)
            else:
                sW[rl, carry_key] = carry_w
            sT[rl, carry_key] = carry_t
        sLive[rl] = cb


@cute.jit
def _reduce_monomials_balanced(dacc, lane: Int32, IS64: cutlass.Constexpr = False):
    """Reduce 19 channels with the original XOR lane tree, without padding the live vector to 32."""
    dvals = []
    for e in cutlass.range_constexpr(NCH):
        dvals.append(dacc[e])  # noqa: PERF401
    for lev in cutlass.range_constexpr(5):
        half = 16 >> lev
        width = (NCH + (1 << lev) - 1) >> lev
        cut = (width + 1) // 2
        up = (lane & half) != 0
        for kq in cutlass.range_constexpr(cut):
            lo = dvals[kq]
            if const_expr(kq + cut < width):
                hi = dvals[kq + cut]
                snd = lo if up else hi
                kp = hi if up else lo
                dvals[kq] = kp + cute.arch.shuffle_sync_bfly(snd, offset=half)
            else:
                dvals[kq] = lo + cute.arch.shuffle_sync_bfly(lo, offset=half)
    group = (lane * Int32(13)) >> Int32(6)
    rem = lane - group * Int32(5)
    src = (group << Int32(3)) + rem
    src = src + Int32(1) if rem >= Int32(3) else src
    gathered = cute.arch.shuffle_sync(dvals[0], src & Int32(31))
    if const_expr(IS64):
        return gathered if lane < NCH else Float64(0.0)
    else:
        return gathered if lane < NCH else Float32(0.0)


@cute.jit
def _reduce_monomials(dacc, lane: Int32):
    return _reduce_monomials_balanced(dacc, lane)


@cute.jit
def _reduce_monomials_lowreg(dacc, lane: Int32):
    return _reduce_monomials_balanced(dacc, lane)


@cute.jit
def _dpass_prefetch0(
    pf,
    pi,
    rl: Int32,
    nrow: Int32,
    lane: Int32,
    sLive,
    sWi,
    tCol,
    tDisp,
    C: Int32,
    NG: cutlass.Constexpr,
    LOGWI: cutlass.Constexpr = False,
):
    """The first D-pass chunk group of row rl (slot weight, displacement; column), loaded ahead of PV."""
    nlc = sLive[rl]
    if rl >= nrow:
        nlc = Int32(0)
    for cq in cutlass.range_constexpr(NG):
        wi = Float32(float("-inf")) if const_expr(LOGWI) else Float32(-1.0)
        if cq < nlc:
            wi = sWi[rl * C + cq * 32 + lane]
        pf[cq, 0] = wi
    for cq in cutlass.range_constexpr(NG):
        si = rl * C + cq * 32 + lane
        cj = Int32(0)
        rx = Float32(0.0)
        ry = Float32(0.0)
        rz = Float32(0.0)
        valid = (
            pf[cq, 0] != Float32(float("-inf")) if const_expr(LOGWI) else pf[cq, 0] >= Float32(0.0)
        )
        if valid:
            cj = tCol[si]
            rx = tDisp[si * 3]
            ry = tDisp[si * 3 + 1]
            rz = tDisp[si * 3 + 2]
        pi[cq] = cj
        pf[cq, 1] = rx
        pf[cq, 2] = ry
        pf[cq, 3] = rz


@cute.jit
def _dpass_row(
    rl: Int32,
    nrow: Int32,
    wid: Int32,
    lane: Int32,
    sRow,
    sLive,
    sWi,
    tCol,
    tDisp,
    sW,
    sT,
    sDs,
    sHm,
    mCol,
    mDisp,
    mD,
    gbase: Int64,
    bR: Int64,
    r0: Int32,
    h: Int32,
    HL: Int32,
    N: Int32,
    C: Int32,
    nchd: Int32,
    cubic: Float32,
    CCAP: cutlass.Constexpr,
    NK: cutlass.Constexpr,
    P_OVER_W: cutlass.Constexpr = False,
    LOGW: cutlass.Constexpr = False,
    NATLOG: cutlass.Constexpr = False,
    pf=None,
    pi=None,
    HAS_PRE: cutlass.Constexpr = False,
    LOWREG: cutlass.Constexpr = False,
):
    """D of one row: sum_L p_ij (w_L / W_ij) f(-r_L) over the row's live chunks (loads issued up front), the lane partials reduced by the fixed register butterfly."""
    dacc = cute.make_rmem_tensor(cute.make_layout(NCH), Float32)
    dacc.fill(0.0)
    inv = sRow[rl]
    nlc = sLive[rl]
    if rl >= nrow:
        nlc = Int32(0)
    if const_expr(CCAP > 0):
        NCHK = CCAP // 32
        for g in cutlass.range_constexpr((NCHK + DPF - 1) // DPF):
            if g * DPF < nlc:
                wis = []
                cjs = []
                rvs = []
                for cq in cutlass.range_constexpr(min(DPF, NCHK - g * DPF)):
                    if const_expr(HAS_PRE and g == 0):
                        wis.append(pf[cq, 0])
                        cjs.append(pi[cq])
                        rvs.append((pf[cq, 1], pf[cq, 2], pf[cq, 3]))
                    else:
                        cc = g * DPF + cq
                        si = rl * C + cc * 32 + lane
                        wi = Float32(float("-inf")) if const_expr(NATLOG) else Float32(-1.0)
                        if cc < nlc:
                            wi = sWi[si]
                        cj = Int32(0)
                        rx = Float32(0.0)
                        ry = Float32(0.0)
                        rz = Float32(0.0)
                        valid = (
                            wi != Float32(float("-inf"))
                            if const_expr(NATLOG)
                            else wi >= Float32(0.0)
                        )
                        if valid:
                            cj = tCol[si]
                            rx = tDisp[si * 3]
                            ry = tDisp[si * 3 + 1]
                            rz = tDisp[si * 3 + 2]
                        wis.append(wi)
                        cjs.append(cj)
                        rvs.append((rx, ry, rz))
                for cq in cutlass.range_constexpr(min(DPF, NCHK - g * DPF)):
                    valid = (
                        wis[cq] != Float32(float("-inf"))
                        if const_expr(NATLOG)
                        else wis[cq] >= Float32(0.0)
                    )
                    if valid:
                        jj = cute.math.max(cute.math.min(cjs[cq], N - 1), Int32(0))
                        u = Float32(0.0)
                        if const_expr(P_OVER_W):
                            u = sW[rl, jj] * wis[cq]
                        elif const_expr(LOGW):
                            u = sT[rl, jj] * wis[cq] * cute.math.exp2(-sW[rl, jj], fastmath=True)
                        elif const_expr(NATLOG):
                            if wis[cq] == sW[rl, jj]:
                                u = sT[rl, jj]
                            else:
                                u = sT[rl, jj] * cute.math.exp2(
                                    (wis[cq] - sW[rl, jj]) * Float32(LOG2E), fastmath=True
                                )
                        else:
                            wsum = sW[rl, jj]
                            if wsum > Float32(0.0):
                                if wis[cq] == wsum:
                                    u = sT[rl, jj]
                                else:
                                    u = (sT[rl, jj] / wsum) * wis[cq]
                        _dacc_add(dacc, u, cubic, -rvs[cq][0], -rvs[cq][1], -rvs[cq][2])
    else:
        ngrp = (nlc + Int32(1)) >> 1
        for g in cutlass.range(ngrp, unroll=1):
            wis = []
            for cq in cutlass.range_constexpr(DPF):
                cc = g * DPF + cq
                wi = Float32(float("-inf")) if const_expr(NATLOG) else Float32(-1.0)
                if cc < nlc:
                    wi = sWi[rl * C + cc * 32 + lane]
                wis.append(wi)
            cjs = []
            rvs = []
            for cq in cutlass.range_constexpr(DPF):
                si = rl * C + (g * DPF + cq) * 32 + lane
                cj = Int32(0)
                rx = Float32(0.0)
                ry = Float32(0.0)
                rz = Float32(0.0)
                valid = (
                    wis[cq] != Float32(float("-inf"))
                    if const_expr(NATLOG)
                    else wis[cq] >= Float32(0.0)
                )
                if valid:
                    cj = tCol[si]
                    rx = tDisp[si * 3]
                    ry = tDisp[si * 3 + 1]
                    rz = tDisp[si * 3 + 2]
                cjs.append(cj)
                rvs.append((rx, ry, rz))
            for cq in cutlass.range_constexpr(DPF):
                valid = (
                    wis[cq] != Float32(float("-inf"))
                    if const_expr(NATLOG)
                    else wis[cq] >= Float32(0.0)
                )
                if valid:
                    jj = cute.math.max(cute.math.min(cjs[cq], N - 1), Int32(0))
                    u = Float32(0.0)
                    if const_expr(P_OVER_W):
                        u = sW[rl, jj] * wis[cq]
                    elif const_expr(LOGW):
                        u = sT[rl, jj] * wis[cq] * cute.math.exp2(-sW[rl, jj], fastmath=True)
                    elif const_expr(NATLOG):
                        if wis[cq] == sW[rl, jj]:
                            u = sT[rl, jj]
                        else:
                            u = sT[rl, jj] * cute.math.exp2(
                                (wis[cq] - sW[rl, jj]) * Float32(LOG2E), fastmath=True
                            )
                    else:
                        wsum = sW[rl, jj]
                        if wsum > Float32(0.0):
                            if wis[cq] == wsum:
                                u = sT[rl, jj]
                            else:
                                u = (sT[rl, jj] / wsum) * wis[cq]
                    _dacc_add(dacc, u, cubic, -rvs[cq][0], -rvs[cq][1], -rvs[cq][2])
    if const_expr(LOWREG):
        dsum = _reduce_monomials_lowreg(dacc, lane)
    else:
        dsum = _reduce_monomials(dacc, lane)
    if (rl < nrow) & (lane < CD):
        mD[((bR + r0 + rl) * HL + h) * CD + lane] = dsum * (inv * sHm[rl])


@cute.jit
def _walk_row2(
    rl: Int32,
    nrow: Int32,
    lane: Int32,
    C: Int32,
    cb0: Int32,
    cb1: Int32,
    tDist,
    tCol,
    tDisp,
    sWi,
    sW,
    sT,
    sLive,
    lidx: Int32,
    far: Float32,
    N: Int32,
    c0: Float32,
    a0: Float32,
    be0: Float32,
    mm: Float32,
    rdl: Float32,
    tb0: Float32,
    sw: Float32,
    sinv: Float32,
    sGq,
    sGk,
    GKSW: cutlass.Constexpr,
):
    """_walk_row over the chunk range [cb0, cb1) of one row (one of two warps sharing the row: each folds into its own (W, T) planes, merged afterwards); sLive[lidx] = live chunks walked in the range."""
    rb = rl * C
    nlc = Int32(0)
    carry_key = Int32(-1)
    carry_w = Float32(0.0)
    carry_t = Float32(-1.0)
    carry_n = Int32(0)
    carry_lws = Float32(0.0)
    if (rl < nrow) & (cb0 < cb1):
        dvA = tDist[rb + cb0 * 32 + lane]
        dvB = far
        if cb0 + 1 < cb1:
            dvB = tDist[rb + (cb0 + 1) * 32 + lane]
        cjA, rxA, ryA, rzA = _ld_rest_t(tCol, tDisp, rb + cb0 * 32 + lane, dvA, far, True)
        cjB = Int32(0)
        rxB = Float32(0.0)
        ryB = Float32(0.0)
        rzB = Float32(0.0)
        dvC = far
        alive = Int32(1)
        for cb in cutlass.range(cb0, cb1, unroll=1):
            if alive != Int32(0):
                if cute.arch.vote_any_sync(dvA < far):
                    dvC = far
                    if cb + 2 < cb1:
                        dvC = tDist[rb + (cb + 2) * 32 + lane]
                    cjB, rxB, ryB, rzB = _ld_rest_t(
                        tCol, tDisp, rb + (cb + 1) * 32 + lane, dvB, far, cb + 1 < cb1
                    )
                    key, w, lw, tv, wst = _weigh_pre(
                        dvA,
                        cjA,
                        rxA,
                        ryA,
                        rzA,
                        far,
                        N,
                        c0,
                        a0,
                        be0,
                        mm,
                        rdl,
                        tb0,
                        sw,
                        sinv,
                        rl,
                        sGq,
                        sGk,
                        GKSW,
                    )
                    sWi[rb + cb * 32 + lane] = wst
                    carry_key, carry_w, carry_t, carry_n, carry_lws = _fold_row_chunk(
                        key,
                        w,
                        lw,
                        tv,
                        lane,
                        rl,
                        sW,
                        sT,
                        carry_key,
                        carry_w,
                        carry_t,
                        carry_n,
                        carry_lws,
                    )
                    nlc = cb + 1 - cb0
                    dvA = dvB
                    dvB = dvC
                    cjA = cjB
                    rxA = rxB
                    ryA = ryB
                    rzA = rzB
                else:
                    alive = Int32(0)
    if lane == 0:
        if carry_key >= Int32(0):
            sW[rl, carry_key] = carry_w
            sT[rl, carry_key] = carry_t
        sLive[lidx] = nlc


@cute.jit
def _dpass_row2(
    rl: Int32,
    nrow: Int32,
    wid: Int32,
    lane: Int32,
    cb0: Int32,
    sRow,
    sLive,
    lidx: Int32,
    sWi,
    tCol,
    tDisp,
    sW,
    sT,
    sDs,
    N: Int32,
    C: Int32,
    cubic: Float32,
    CCAP: cutlass.Constexpr,
):
    """Partial D of one row over the chunks [cb0, cb0 + live) (one of two warps sharing the row); returns channel `lane` of the warp's partial (lanes >= NCH: 0), reduced with a fixed-tree register reduce-scatter."""
    dacc = cute.make_rmem_tensor(cute.make_layout(NCH), Float32)
    dacc.fill(0.0)
    _inv = sRow[rl]
    nlc = sLive[lidx]
    if rl >= nrow:
        nlc = Int32(0)
    NCHK = CCAP // 32
    for g in cutlass.range_constexpr((NCHK + DPF - 1) // DPF):
        wis = []
        cjs = []
        rvs = []
        for cq in cutlass.range_constexpr(min(DPF, NCHK - g * DPF)):
            cc = g * DPF + cq
            si = rl * C + (cb0 + cc) * 32 + lane
            wi = Float32(-1.0)
            if cc < nlc:
                wi = sWi[si]
            cj = Int32(0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            if wi >= Float32(0.0):
                cj = tCol[si]
                rx = tDisp[si * 3]
                ry = tDisp[si * 3 + 1]
                rz = tDisp[si * 3 + 2]
            wis.append(wi)
            cjs.append(cj)
            rvs.append((rx, ry, rz))
        for cq in cutlass.range_constexpr(min(DPF, NCHK - g * DPF)):
            if wis[cq] >= Float32(0.0):
                jj = cute.math.max(cute.math.min(cjs[cq], N - 1), Int32(0))
                wsum = sW[rl, jj]
                u = Float32(0.0)
                if wsum > Float32(0.0):
                    u = (sT[rl, jj] * wis[cq]) / wsum
                _dacc_add(dacc, u, cubic, -rvs[cq][0], -rvs[cq][1], -rvs[cq][2])
    dsum = _reduce_monomials(dacc, lane)
    return dsum


@cute.jit
def _attn_body(
    st,
    tidx: Int32,
    lin: Int32,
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
    mParams: cute.Tensor,
    mHm: cute.Tensor,
    mO: cute.Tensor,
    mO32: cute.Tensor,
    mD: cute.Tensor,
    mLSE: cute.Tensor,
    mWs: cute.Tensor,
    mWsI: cute.Tensor,
    scale: Float32,
    far: Float32,
    sw: Float32,
    sinv: Float32,
    cubic: Float32,
    N: Int32,
    NR: Int32,
    C: Int32,
    P: Int32,
    H: Int32,
    HL: Int32,
    row0: Int32,
    q_sP: Int64,
    q_sH: Int64,
    q_sN: Int64,
    k_sP: Int64,
    k_sH: Int64,
    k_sN: Int64,
    v_sP: Int64,
    v_sH: Int64,
    v_sN: Int64,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    sP_layout: cute.ComposedLayout,
    tiled_mma: cute.TiledMma,
    tcopy: cute.TiledCopy,
    atom_cp: cute.CopyAtom,
    NK: cutlass.Constexpr,
    CCAP: cutlass.Constexpr,
    IS_LIST: cutlass.Constexpr,
    KV_SHARED: cutlass.Constexpr,
    NTH: cutlass.Constexpr,
    TMK: cutlass.Constexpr,
    GKMODE: cutlass.Constexpr,
    RS: cutlass.Constexpr,
    DUAL: cutlass.Constexpr = False,
    DIRECT3D: cutlass.Constexpr = False,
    rowtile_bias: Int32 = 0,
    tma_k=None,
    mK_tma=None,
    tma_v=None,
    mV_tma=None,
    USE_TMA: cutlass.Constexpr = False,
    PADSKIP: cutlass.Constexpr = True,
    OST: cutlass.Constexpr = True,
):
    NWK = NTH // 32
    _NWN = NWK // (TMK // 16)
    RPW = (min(RS, TMK) + NWK - 1) // NWK if const_expr(PADSKIP) else TMK // NWK
    WLD = NK + 4
    wid = tidx // 32
    lane = tidx % 32
    NQT = (NR + RS - 1) // RS
    HG = HL if const_expr(IS_LIST) else H - HL
    FIXED_LIST_REF = IS_LIST and (not DUAL) and NK <= 128 and CCAP > 0
    if const_expr(DIRECT3D):
        h, tq, b = cute.arch.block_idx()
        r0 = (tq - rowtile_bias) * RS
    else:
        t = lin // HG
        h = lin - t * HG
        b = t // NQT
        r0 = (t - b * NQT) * RS
    if const_expr(not IS_LIST):
        h = h + HL
    nrow = cute.math.min(NR - r0, Int32(RS))
    bN = Int64(b) * Int64(N)
    bR = Int64(b) * Int64(NR)

    sQ = st.sQ.get_tensor(sQ_layout)
    sK = st.sK.get_tensor(sK_layout)
    sV = sK
    if const_expr(not KV_SHARED):
        sV = st.sV.get_tensor(sK_layout)
    sRed = st.sRed.get_tensor(cute.make_layout(2 * TMK * 8))
    if const_expr(IS_LIST):
        sSum = cute.make_tensor(
            cute.recast_ptr(sRed.iterator, dtype=Float64), cute.make_layout(TMK * 8)
        )
    else:
        sSum = sRed
    sHm = st.sHm.get_tensor(cute.make_layout(TMK))
    sRow = st.sRow.get_tensor(cute.make_layout(TMK))
    sLive = st.sLive.get_tensor(cute.make_layout(TMK))
    sCnt = st.sCnt.get_tensor(cute.make_layout(4))
    sP = st.sR.get_tensor(sP_layout, dtype=cutlass.BFloat16)

    prm = cute.make_rmem_tensor(cute.make_layout(9), Float32)
    for e9 in cutlass.range_constexpr(9):
        prm[e9] = mParams[e9]

    hmv = Float32(0.0)
    if lane < nrow:
        hmv = mHm[(bR + r0 + lane) * H + h]

    if const_expr(IS_LIST and not DUAL):
        dvEarly = cute.make_rmem_tensor(cute.make_layout((RPW, 2), stride=(2, 1)), Float32)
        dvEarly.fill(far)
        for rr_pre in cutlass.range_constexpr(RPW):
            rl_pre = wid + NWK * rr_pre
            if rl_pre < nrow:
                dist_prebase = (bR + Int64(r0 + rl_pre)) * Int64(C) + lane
                dvEarly[rr_pre, 0] = mDist[dist_prebase]
                if C > 32:
                    dvEarly[rr_pre, 1] = mDist[dist_prebase + 32]

    if const_expr(IS_LIST):
        gqv = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
        gqv.fill(0.0)
        if tidx < TMK * 8:
            rlq = tidx // 8
            if rlq < nrow:
                offq = (
                    Int64(b) * gq_sP
                    + Int64(r0 + rlq) * gq_sN
                    + Int64(h) * gq_sH
                    + Int64((tidx - rlq * 8) * 8)
                )
                gqv.store(
                    cute.make_tensor(
                        mGq.iterator + cute.assume(offq, divby=8), cute.make_layout(8)
                    ).load()
                )
    thr_cp = tcopy.get_slice(tidx)
    GKIT = (NK * 8 + NTH - 1) // NTH
    gkr = cute.make_rmem_tensor(cute.make_layout((8, GKIT), stride=(1, 8)), cutlass.BFloat16)
    if const_expr(IS_LIST and GKMODE == 2):
        sGk = st.sR.get_tensor(cute.make_layout(TMK * NB + NK * GKF))
        sGk = cute.make_tensor(
            sGk.iterator + TMK * NB, cute.make_layout((NK, GKF), stride=(GKF, 1))
        )
        gkr.fill(0.0)
        jl0g = tidx // 8
        q8 = tidx - jl0g * 8
        gkb = Int64(b) * gk_sP + Int64(h) * gk_sH + Int64(jl0g) * gk_sN + Int64(q8 * 8)
        gkst = Int64(NTH // 8) * gk_sN
        for it in cutlass.range_constexpr(GKIT):
            jl = jl0g + it * (NTH // 8)
            if jl < N:
                off = gkb + gkst * it
                gkr[None, it].store(
                    cute.make_tensor(
                        mGk.iterator + cute.assume(off, divby=8), cute.make_layout(8)
                    ).load()
                )
    if const_expr(IS_LIST and GKMODE == 0):
        sGk_all = st.sR.get_tensor(
            cute.make_layout(2 * TMK * NB + NK * GKL), dtype=cutlass.BFloat16
        )
        sGk = cute.make_tensor(
            sGk_all.iterator + 2 * TMK * NB, cute.make_layout((NK, GKL), stride=(GKL, 1))
        )
        jl0g = tidx // 8
        q8 = tidx - jl0g * 8
        gkb = Int64(b) * gk_sP + Int64(h) * gk_sH + Int64(jl0g) * gk_sN + Int64(q8 * 8)
        gkst = Int64(NTH // 8) * gk_sN
        for it in cutlass.range_constexpr((NK * 8 + NTH - 1) // NTH):
            jl = jl0g + it * (NTH // 8)
            if jl < N:
                off = gkb + gkst * it
                srcg = cute.make_tensor(
                    mGk.iterator + cute.assume(off, divby=8),
                    cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                )
                dstg = cute.make_tensor(
                    sGk.iterator + cute.assume(jl * GKL + q8 * 8, divby=8),
                    cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                )
                cute.copy(atom_cp, srcg, dstg)
    if const_expr(IS_LIST):
        cute.arch.cp_async_commit_group()
        _load_rows(
            atom_cp,
            thr_cp,
            sQ,
            mQ,
            Int64(b) * q_sP + Int64(h) * q_sH + Int64(r0) * q_sN,
            q_sN,
            nrow,
            tidx,
            NTH,
        )
        if const_expr(USE_TMA):
            kv_bar = st.sKvBar.data_ptr()
            sw_tma = cute.make_swizzle(3, 4, 3)
            sKtma = cute.make_tensor(cute.recast_ptr(sK.iterator, sw_tma), sK_layout.outer)
            sVtma = cute.make_tensor(cute.recast_ptr(sV.iterator, sw_tma), sK_layout.outer)
            if wid == Int32(0):
                cpasync.prefetch_descriptor(tma_k)
                cpasync.prefetch_descriptor(tma_v)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(kv_bar, 1)
                    cute.arch.mbarrier_init(kv_bar + Int32(1), 1)
                cute.arch.mbarrier_init_fence()
                _stage_tma_panel(tma_k, mK_tma, sKtma, Int32(0), Int32(0), h, b, kv_bar, NK, DH)
                if const_expr(not KV_SHARED):
                    _stage_tma_panel(
                        tma_v, mV_tma, sVtma, Int32(0), Int32(0), h, b, kv_bar + Int32(1), NK, DH
                    )
        else:
            _load_rows(
                atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx, NTH
            )
            if const_expr(not KV_SHARED):
                _load_rows(
                    atom_cp, thr_cp, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx, NTH
                )
        cute.arch.cp_async_commit_group()

    if const_expr(IS_LIST and not DUAL):
        cjEarly = cute.make_rmem_tensor(cute.make_layout(RPW), Int32)
        rEarly = cute.make_rmem_tensor(cute.make_layout((RPW, 3), stride=(3, 1)), Float32)
        meta_base = (bR + Int64(r0)) * Int64(C)
        tColEarly = cute.make_tensor(mCol.iterator + meta_base, cute.make_layout(TMK * C))
        tDispEarly = cute.make_tensor(mDisp.iterator + meta_base * 3, cute.make_layout(TMK * C * 3))
        for rr_meta in cutlass.range_constexpr(RPW):
            rl_meta = wid + NWK * rr_meta
            cj_meta, rx_meta, ry_meta, rz_meta = _ld_rest_t(
                tColEarly, tDispEarly, rl_meta * C + lane, dvEarly[rr_meta, 0], far, rl_meta < nrow
            )
            cjEarly[rr_meta] = cj_meta
            rEarly[rr_meta, 0] = rx_meta
            rEarly[rr_meta, 1] = ry_meta
            rEarly[rr_meta, 2] = rz_meta
    if (wid == 0) & (lane < TMK):
        sHm[lane] = hmv
    tile_live = cute.arch.vote_any_sync(hmv != Float32(0.0))
    if const_expr(USE_TMA and not IS_LIST):
        kv_bar = st.sKvBar.data_ptr()
        sKtma = cute.make_tensor(
            cute.recast_ptr(sK.iterator, cute.make_swizzle(3, 4, 3)), sK_layout.outer
        )
        sVtma = sKtma

    if tile_live:
        if const_expr(not IS_LIST):
            _load_rows(
                atom_cp,
                thr_cp,
                sQ,
                mQ,
                Int64(b) * q_sP + Int64(h) * q_sH + Int64(r0) * q_sN,
                q_sN,
                nrow,
                tidx,
                NTH,
            )
            if const_expr(USE_TMA):
                if wid == Int32(0):
                    cpasync.prefetch_descriptor(tma_k)
                    cpasync.prefetch_descriptor(tma_v)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_init(kv_bar, 1)
                        cute.arch.mbarrier_init(kv_bar + Int32(1), 1)
                    cute.arch.mbarrier_init_fence()
                    _stage_tma_panel(tma_k, mK_tma, sKtma, Int32(0), Int32(0), h, b, kv_bar, NK, DH)
            else:
                _load_rows(
                    atom_cp, thr_cp, sK, mK, Int64(b) * k_sP + Int64(h) * k_sH, k_sN, N, tidx, NTH
                )
                if const_expr(not KV_SHARED):
                    _load_rows(
                        atom_cp,
                        thr_cp,
                        sV,
                        mV,
                        Int64(b) * v_sP + Int64(h) * v_sH,
                        v_sN,
                        N,
                        tidx,
                        NTH,
                    )
            cute.arch.cp_async_commit_group()
        scale2 = scale * Float32(LOG2E)
        rdl = Float32(1.0) / prm[8]
        c0 = prm[0]
        rc0 = Float32(1.0) / c0
        a0 = prm[1]
        be0 = prm[2]
        mm = prm[3]
        tb0 = c0
        _em2 = mm * Float32(LOG2E)
        c1 = prm[4]
        ic1 = Float32(1.0) / c1
        ha1 = prm[5] * Float32(0.5)
        be1 = prm[6]
        m2 = prm[7] * Float32(LOG2E)
        dense_ref2 = Float32(10.0 * LOG2E) + cute.arch.fmax(m2, Float32(0.0))
        ta1 = c1 * rdl
        tb1 = Float32(1.0) - ta1
        thr1 = Float32(1.0) - Float32(1.0) / ta1
        thr2 = Float32(-1.0)
        if thr1 > Float32(0.0):
            thr2 = thr1 * thr1

        if const_expr(IS_LIST):
            sWT = st.sWT.get_tensor(cute.make_layout(2 * TMK * WLD + (8 * WLD if DUAL else 0)))
            sW = cute.make_tensor(sWT.iterator, cute.make_layout((TMK, NK), stride=(WLD, 1)))
            sT = cute.make_tensor(
                sWT.iterator + TMK * WLD, cute.make_layout((TMK, NK), stride=(WLD, 1))
            )
            sGq = st.sR.get_tensor(cute.make_layout((TMK, NB), stride=(NB, 1)))
        else:
            sGR = st.sGR.get_tensor(cute.make_layout(TMK * 4))
            sGC = st.sGC.get_tensor(cute.make_layout(4 * NK))
        if const_expr(IS_LIST):
            if const_expr(CCAP > 0):
                sWi = st.sWi.get_tensor(cute.make_layout(TMK * CCAP))
            else:
                sWi = cute.make_tensor(
                    mWs.iterator + Int64(lin) * Int64(TMK) * Int64(C), cute.make_layout(TMK * C)
                )
        gbase = (bR + Int64(r0)) * Int64(C)
        tDist = cute.make_tensor(mDist.iterator + gbase, cute.make_layout(TMK * C))
        tCol = cute.make_tensor(mCol.iterator + gbase, cute.make_layout(TMK * C))
        tDisp = cute.make_tensor(mDisp.iterator + gbase * 3, cute.make_layout(TMK * C * 3))

        if const_expr(IS_LIST):
            if const_expr(GKMODE == 2):
                for it in cutlass.range_constexpr(GKIT):
                    eg = it * NTH + tidx
                    jl = eg // 8
                    q8 = eg - jl * 8
                    cute.make_tensor(
                        sGk.iterator + cute.assume(jl * GKF + q8 * 8, divby=4), cute.make_layout(8)
                    ).store(gkr[None, it].load().to(Float32))
            if tidx == 0:
                sCnt[0] = Int32(0)
                sCnt[1] = Int32(0)
            zero4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            neg4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zero4.fill(0.0)
            neg4.fill(-1.0)
            for it in cutlass.range_constexpr((TMK * WLD // 4 + NTH - 1) // NTH):
                e = it * NTH + tidx
                if e < TMK * WLD // 4:
                    cute.make_tensor(
                        sWT.iterator + cute.assume(4 * e, divby=4), cute.make_layout(4)
                    ).store(zero4.load())
                    cute.make_tensor(
                        sWT.iterator + cute.assume(TMK * WLD + 4 * e, divby=4), cute.make_layout(4)
                    ).store(neg4.load())
            if const_expr(DUAL):
                for it in cutlass.range_constexpr((4 * WLD + NTH - 1) // NTH):
                    e = it * NTH + tidx
                    if e < 4 * WLD:
                        sWT[2 * TMK * WLD + e] = Float32(0.0)
                        sWT[2 * TMK * WLD + 4 * WLD + e] = Float32(-1.0)
            if tidx < TMK * 8:
                cute.make_tensor(
                    sGq.iterator + cute.assume(tidx * 8, divby=8), cute.make_layout(8)
                ).store(gqv.load().to(Float32))
        if const_expr(IS_LIST):
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()

        if const_expr(IS_LIST):
            nch = C // 32
            if const_expr(DUAL):
                rl = wid % 4
                half = wid // 4
                nch2 = (nch + 1) // 2
                cb0 = half * nch2
                cb1 = cute.math.min(nch, cb0 + nch2)
                woff = half * (2 * TMK * WLD)
                toff = woff + TMK * WLD - half * (TMK - 4) * WLD
                sWh = cute.make_tensor(
                    sWT.iterator + woff, cute.make_layout((TMK, NK), stride=(WLD, 1))
                )
                sTh = cute.make_tensor(
                    sWT.iterator + toff, cute.make_layout((TMK, NK), stride=(WLD, 1))
                )
                _walk_row2(
                    rl,
                    nrow,
                    lane,
                    C,
                    cb0,
                    cb1,
                    tDist,
                    tCol,
                    tDisp,
                    sWi,
                    sWh,
                    sTh,
                    sLive,
                    rl + 4 * half,
                    far,
                    N,
                    rc0,
                    a0,
                    be0,
                    mm,
                    rdl,
                    tb0,
                    sw,
                    sinv,
                    sGq,
                    sGk,
                    GKMODE,
                )
            else:
                for rr in cutlass.range_constexpr(RPW):
                    rl = wid + NWK * rr
                    _walk_row_metadata_prefetched(
                        rl,
                        nrow,
                        lane,
                        C,
                        nch,
                        tDist,
                        tCol,
                        tDisp,
                        sWi,
                        sW,
                        sT,
                        sLive,
                        far,
                        N,
                        rc0,
                        a0,
                        be0,
                        mm,
                        rdl,
                        tb0,
                        sw,
                        sinv,
                        sGq,
                        sGk,
                        GKMODE,
                        dvEarly[rr, 0],
                        dvEarly[rr, 1],
                        cjEarly[rr],
                        rEarly[rr, 0],
                        rEarly[rr, 1],
                        rEarly[rr, 2],
                        False,
                        False,
                        False,
                        True,
                    )

        if const_expr(not IS_LIST):
            if tidx < TMK:
                i = cute.math.min(r0 + tidx, NR - 1)
                gi = row0 + i
                sv = Int32(-2)
                si = mSid[bN + gi]
                if (tidx < nrow) & (mAmask[bN + gi] != 0) & (si >= 0):
                    sv = si
                for e3 in cutlass.range_constexpr(3):
                    sGR[tidx * 4 + e3] = mPos[(bN + gi) * 3 + e3] * ic1
                sGR[tidx * 4 + 3] = sv.bitcast(Float32)
            for it in cutlass.range_constexpr((NK + NTH - 1) // NTH):
                j = it * NTH + tidx
                if j < NK:
                    jc = cute.math.min(j, N - 1)
                    sv = Int32(-1)
                    sj = mSid[bN + jc]
                    if (j < N) & (mAmask[bN + jc] != 0) & (sj >= 0):
                        sv = sj
                    for e3 in cutlass.range_constexpr(3):
                        sGC[e3 * NK + j] = mPos[(bN + jc) * 3 + e3] * ic1
                    sGC[3 * NK + j] = sv.bitcast(Float32)
        cute.arch.cp_async_wait_group(0)
        if const_expr(USE_TMA and IS_LIST):
            cute.arch.mbarrier_wait(kv_bar, Int32(0))
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if const_expr(USE_TMA and not IS_LIST):
            cute.arch.mbarrier_wait(kv_bar, Int32(0))
        if const_expr(IS_LIST and DUAL):
            for it in cutlass.range_constexpr((4 * WLD + NTH - 1) // NTH):
                e = it * NTH + tidx
                if e < 4 * WLD:
                    sWT[e] = sWT[e] + sWT[2 * TMK * WLD + e]
                    sWT[TMK * WLD + e] = cute.arch.fmax(
                        sWT[TMK * WLD + e], sWT[2 * TMK * WLD + 4 * WLD + e]
                    )
            cute.arch.barrier()

        if const_expr(FIXED_LIST_REF):
            if const_expr(RS < TMK):
                if (tidx >= RS) & (tidx < TMK):
                    sRow[tidx] = mm + Float32(10.0)
            for rr in cutlass.range_constexpr(RPW):
                rl = wid + NWK * rr
                wmax = sW[rl, lane]
                for kc in cutlass.range_constexpr(1, NK // 32):
                    wmax = cute.arch.fmax(wmax, sW[rl, kc * 32 + lane])
                wmax = cute.arch.warp_redux_sync(wmax.bitcast(Int32), "max").bitcast(Float32)
                if lane == 0:
                    logw = cute.math.log2(wmax, fastmath=True) * Float32(LN2)
                    sRow[rl] = cute.arch.fmax(logw, mm) + Float32(10.0)

        WGQM = min(NK // 64, NTH // 128)
        WGQN = (NTH // 128) // WGQM
        QKN = TMK // WGQN
        QPART = WGQM * 4
        qk_mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                cutlass.BFloat16,
                Float32,
                (64, QKN, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            ),
            (WGQM, WGQN, 1),
        )
        qk_thr = qk_mma.get_slice(tidx)
        qk_desc = qk_mma.get_slice((tidx // 128) * 128)
        sw_bytes = cute.make_swizzle(3, 4, 3)
        sQwg = cute.make_tensor(cute.recast_ptr(sQ.iterator, sw_bytes), sQ_layout.outer)
        sKwg = cute.make_tensor(cute.recast_ptr(sK.iterator, sw_bytes), sK_layout.outer)
        qk_A = qk_mma.make_fragment_A(qk_desc.partition_A(sKwg))
        qk_B = qk_mma.make_fragment_B(qk_desc.partition_B(sQwg))
        acc_S = cute.make_rmem_tensor(qk_thr.partition_shape_C((NK, TMK)), Float32)
        acc_S.fill(0.0)
        qk_mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.fence()
        cute.gemm(qk_mma, acc_S, qk_A, qk_B, acc_S)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        if const_expr(USE_TMA and not IS_LIST):
            cute.arch.barrier()
            if wid == Int32(0):
                _stage_tma_panel(
                    tma_v, mV_tma, sVtma, Int32(0), Int32(0), h, b, kv_bar + Int32(1), NK, DH
                )
        elif const_expr(KV_SHARED and not IS_LIST and WGQN == 1):
            _load_key_wg_rows(
                atom_cp, sV, mV, Int64(b) * v_sP + Int64(h) * v_sH, v_sN, N, tidx, NK, WGQM
            )
            cute.arch.cp_async_commit_group()

        tScS = _wg_transposed_mn_view(qk_thr.partition_C(cute.make_identity_tensor((NK, TMK))))
        accm = _wg_transposed_mn_view(acc_S)
        NRr = cute.size(accm, mode=[0])
        NCc = cute.size(accm, mode=[1])
        qpart = ((tidx // 128) % WGQM) * 4 + (wid % 4)
        ninf = Float32(float("-inf"))
        rlim = Int32(TMK)
        if const_expr(IS_LIST):
            rlim = nrow
        if const_expr(not IS_LIST):
            gcol = cute.make_rmem_tensor(cute.make_layout((NCc, 4), stride=(4, 1)), Float32)
            for c in cutlass.range_constexpr(NCc):
                colg = tScS[0, c][0]
                for e3 in cutlass.range_constexpr(4):
                    gcol[c, e3] = sGC[e3 * NK + colg]
        for r in cutlass.range_constexpr(NRr):
            row = tScS[r, 0][1]
            if const_expr(IS_LIST and PADSKIP and RS < TMK):
                if row < nrow:
                    for c in cutlass.range_constexpr(NCc):
                        colq = tScS[r, c][0]
                        wvq = sW[row, colq]
                        tvq = sT[row, colq]
                        xq = accm[r, c]
                        if const_expr(DUAL):
                            zq = tvq * _cap(xq * scale) + cute.arch.fmax(
                                cute.math.log2(wvq, fastmath=True) * Float32(LN2), mm
                            )
                        else:
                            zq = tvq * _cap(xq * scale) + cute.arch.fmax(
                                cute.math.log2(wvq, fastmath=True) * Float32(LN2), mm
                            )
                        accm[r, c] = zq if tvq >= Float32(0.0) else ninf
                else:
                    for c in cutlass.range_constexpr(NCc):
                        accm[r, c] = ninf
            elif const_expr(IS_LIST):
                for c in cutlass.range_constexpr(NCc):
                    col = tScS[r, c][0]
                    wv = sW[row, col]
                    tv = sT[row, col]
                    x = accm[r, c]
                    if const_expr(DUAL):
                        z = tv * _cap(x * scale) + cute.arch.fmax(
                            cute.math.log2(wv, fastmath=True) * Float32(LN2), mm
                        )
                    else:
                        z = tv * _cap(x * scale) + cute.arch.fmax(
                            cute.math.log2(wv, fastmath=True) * Float32(LN2), mm
                        )
                    accm[r, c] = z if tv >= Float32(0.0) else ninf
            else:
                rx = sGR[row * 4]
                ry = sGR[row * 4 + 1]
                rz = sGR[row * 4 + 2]
                rs = sGR[row * 4 + 3].bitcast(Int32)
                for c in cutlass.range_constexpr(NCc):
                    col = tScS[r, c][0]
                    z = _dense_bz(
                        accm[r, c] * scale2,
                        rx,
                        ry,
                        rz,
                        rs,
                        gcol[c, 0],
                        gcol[c, 1],
                        gcol[c, 2],
                        gcol[c, 3].bitcast(Int32),
                        ha1,
                        be1,
                        m2,
                        ta1,
                        tb1,
                        thr2,
                        NK >= 256,
                    )
                    if rs < Int32(0):
                        z = ninf
                    accm[r, c] = z
            if const_expr(IS_LIST):
                if const_expr(not FIXED_LIST_REF):
                    mx = accm[r, 0]
                    for c in cutlass.range_constexpr(1, NCc):
                        mx = cute.arch.fmax(mx, accm[r, c])
                    for sh in cutlass.range_constexpr(3):
                        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=4 << sh))
                    if lane < 4:
                        sRed[row * QPART + (qpart ^ ((row >> 1) & (QPART - 1)))] = mx
        if const_expr(not IS_LIST):
            if tidx < TMK:
                sRow[tidx] = dense_ref2
        cute.arch.barrier()
        if const_expr(USE_TMA and KV_SHARED and IS_LIST):
            if wid == Int32(0):
                _stage_tma_panel(
                    tma_v, mV_tma, sVtma, Int32(0), Int32(0), h, b, kv_bar + Int32(1), NK, DH
                )
        elif const_expr(KV_SHARED and (IS_LIST or WGQN != 1) and not USE_TMA):
            _load_rows(
                atom_cp,
                tcopy.get_slice(tidx),
                sV,
                mV,
                Int64(b) * v_sP + Int64(h) * v_sH,
                v_sN,
                N,
                tidx,
                NTH,
            )
            cute.arch.cp_async_commit_group()
        if const_expr(IS_LIST):
            if const_expr(not FIXED_LIST_REF):
                _wg_reduce_max(sRed, sRow, tidx, TMK, QPART, NTH)
        cute.arch.barrier()
        row_m = cute.make_rmem_tensor(cute.make_layout(NRr), Float32)
        for r in cutlass.range_constexpr(NRr):
            row_m[r] = sRow[tScS[r, 0][1]]
        for rp in cutlass.range_constexpr(NRr // 2):
            r = 2 * rp
            row0 = tScS[r, 0][1]
            row1 = tScS[r + 1, 0][1]
            if const_expr(IS_LIST):
                ps0 = Float64(0.0)
                ps1 = Float64(0.0)
            else:
                ps0 = Float32(0.0)
                ps1 = Float32(0.0)
            pv2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            if const_expr(IS_LIST and PADSKIP and RS < TMK):
                if row0 < rlim:
                    for c in cutlass.range_constexpr(NCc):
                        colp = tScS[r, c][0]
                        pv2[0] = cute.math.exp2(
                            (accm[r, c] - row_m[r]) * Float32(LOG2E), fastmath=True
                        )
                        pv2[1] = cute.math.exp2(
                            (accm[r + 1, c] - row_m[r + 1]) * Float32(LOG2E), fastmath=True
                        )
                        ps0 = ps0 + pv2[0]
                        ps1 = ps1 + pv2[1]
                        _p_mn_store_pair(sP, sP_layout, row0, colp, pv2)
                        if const_expr(IS_LIST):
                            sT[row0, colp] = pv2[0]
                            sT[row1, colp] = pv2[1]
            else:
                for c in cutlass.range_constexpr(NCc):
                    colp = tScS[r, c][0]
                    if const_expr(IS_LIST):
                        pv2[0] = cute.math.exp2(
                            (accm[r, c] - row_m[r]) * Float32(LOG2E), fastmath=True
                        )
                        pv2[1] = cute.math.exp2(
                            (accm[r + 1, c] - row_m[r + 1]) * Float32(LOG2E), fastmath=True
                        )
                    else:
                        pv2[0] = cute.math.exp2(accm[r, c] - row_m[r], fastmath=True)
                        pv2[1] = cute.math.exp2(accm[r + 1, c] - row_m[r + 1], fastmath=True)
                    ps0 = ps0 + pv2[0]
                    ps1 = ps1 + pv2[1]
                    _p_mn_store_pair(sP, sP_layout, row0, colp, pv2)
                    if const_expr(IS_LIST):
                        sT[row0, colp] = pv2[0]
                        sT[row1, colp] = pv2[1]
            for sh in cutlass.range_constexpr(3):
                ps0 = ps0 + cute.arch.shuffle_sync_bfly(ps0, offset=4 << sh)
                ps1 = ps1 + cute.arch.shuffle_sync_bfly(ps1, offset=4 << sh)
            if lane < 4:
                sSum[row0 * QPART + (qpart ^ ((row0 >> 1) & (QPART - 1)))] = ps0
                sSum[row1 * QPART + (qpart ^ ((row1 >> 1) & (QPART - 1)))] = ps1
        cute.arch.cp_async_wait_group(0)
        if const_expr(USE_TMA):
            cute.arch.mbarrier_wait(kv_bar + Int32(1), Int32(0))
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        _wg_reduce_sum(
            sSum, sRow, sHm, mLSE, tidx, nrow, b, h, H, NR, r0, TMK, QPART, NTH, 0, IS_LIST
        )
        cute.arch.barrier()

        PRE_D = IS_LIST and (not DUAL) and CCAP > 0
        if const_expr(PRE_D):
            pfD = cute.make_rmem_tensor(cute.make_layout((DPF, 4), stride=(4, 1)), Float32)
            piD = cute.make_rmem_tensor(cute.make_layout(DPF), Int32)
            _dpass_prefetch0(
                pfD, piD, wid, nrow, lane, sLive, sWi, tCol, tDisp, C, min(DPF, CCAP // 32), False
            )
        WGPM = DH // 64
        WGPN = (NTH // 128) // WGPM
        PVN = TMK // WGPN
        pv_mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                cutlass.BFloat16,
                Float32,
                (64, PVN, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            ),
            (WGPM, WGPN, 1),
        )
        pv_thr = pv_mma.get_slice(tidx)
        pv_desc = pv_mma.get_slice((tidx // 128) * 128)
        sVwg = cute.make_tensor(cute.recast_ptr(sV.iterator, sw_bytes), sK_layout.outer)
        sVtwg = cute.composition(sVwg, cute.make_ordered_layout((DH, NK), order=(1, 0)))
        sw_p_bytes = cute.make_swizzle(1 if TMK < 32 else 2, 4, 3)
        sPwg = cute.make_tensor(cute.recast_ptr(sP.iterator, sw_p_bytes), sP_layout.outer)
        pv_A = pv_mma.make_fragment_A(pv_desc.partition_A(sVtwg))
        pv_B = pv_mma.make_fragment_B(pv_desc.partition_B(sPwg))
        acc_O = cute.make_rmem_tensor(pv_thr.partition_shape_C((DH, TMK)), Float32)
        acc_O.fill(0.0)
        pv_mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.fence()
        cute.gemm(pv_mma, acc_O, pv_A, pv_B, acc_O)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        acc_O_mn = _wg_transposed_mn_view(acc_O)
        tOcO = _wg_transposed_mn_view(pv_thr.partition_C(cute.make_identity_tensor((DH, TMK))))
        NRO = cute.size(acc_O_mn, mode=[0])
        NCO = cute.size(acc_O_mn, mode=[1])
        if const_expr(OST):
            cute.arch.barrier()
            sOst = cute.make_tensor(
                cute.recast_ptr(sK.iterator, dtype=Float32), cute.make_layout(TMK * DH)
            )
            _stage_o(sOst, acc_O_mn, tOcO, sRow, sHm, NRO, NCO)
            cute.arch.barrier()
            _store_o_rows(sOst, mO32, mO, nrow, r0, b, h, bR, H, o_sP, o_sN, o_sH, tidx, TMK, NTH)
        else:
            for r in cutlass.range_constexpr(NRO):
                rl = tOcO[r, 0][1]
                if rl < nrow:
                    i = r0 + rl
                    sc = sRow[rl] * sHm[rl]
                    o32b = ((bR + i) * H + h) * DH
                    obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH
                    for c in cutlass.range_constexpr(NCO):
                        colo = tOcO[r, c][0]
                        ov = acc_O_mn[r, c] * sc
                        mO32[o32b + colo] = ov
                        mO[obb + Int64(colo)] = ov.to(cutlass.BFloat16)

        if const_expr(IS_LIST):
            if const_expr(not OST):
                cute.arch.barrier()
            sDs = st.sR.get_tensor(cute.make_layout(NWK * 32 * NCH))
            nchd = C // 32
            if const_expr(DUAL):
                rl = wid % 4
                half = wid // 4
                nch2 = (nchd + 1) // 2
                dsum = _dpass_row2(
                    rl,
                    nrow,
                    wid,
                    lane,
                    half * nch2,
                    sRow,
                    sLive,
                    rl + 4 * half,
                    sWi,
                    tCol,
                    tDisp,
                    sW,
                    sT,
                    sDs,
                    N,
                    C,
                    cubic,
                    CCAP,
                )
                if (half == 1) & (lane < NCH):
                    sRed[rl * NCH + lane] = dsum
                cute.arch.barrier()
                if (half == 0) & (rl < nrow) & (lane < CD):
                    tot = dsum
                    if lane < NCH:
                        tot = dsum + sRed[rl * NCH + lane]
                    mD[((bR + r0 + rl) * HL + h) * CD + lane] = tot * sRow[rl] * sHm[rl]
            else:
                for rr in cutlass.range_constexpr(RPW):
                    if const_expr(PRE_D):
                        if const_expr(rr + 1 < RPW):
                            pfN = cute.make_rmem_tensor(
                                cute.make_layout((DPF, 4), stride=(4, 1)), Float32
                            )
                            piN = cute.make_rmem_tensor(cute.make_layout(DPF), Int32)
                            _dpass_prefetch0(
                                pfN,
                                piN,
                                wid + NWK * (rr + 1),
                                nrow,
                                lane,
                                sLive,
                                sWi,
                                tCol,
                                tDisp,
                                C,
                                min(DPF, CCAP // 32),
                                False,
                            )
                        _dpass_row(
                            wid + NWK * rr,
                            nrow,
                            wid,
                            lane,
                            sRow,
                            sLive,
                            sWi,
                            tCol,
                            tDisp,
                            sW,
                            sT,
                            sDs,
                            sHm,
                            mCol,
                            mDisp,
                            mD,
                            gbase,
                            bR,
                            r0,
                            h,
                            HL,
                            N,
                            C,
                            nchd,
                            cubic,
                            CCAP,
                            NK,
                            False,
                            False,
                            False,
                            pfD,
                            piD,
                            True,
                        )
                        if const_expr(rr + 1 < RPW):
                            pfD = pfN
                            piD = piN
                    else:
                        _dpass_row(
                            wid + NWK * rr,
                            nrow,
                            wid,
                            lane,
                            sRow,
                            sLive,
                            sWi,
                            tCol,
                            tDisp,
                            sW,
                            sT,
                            sDs,
                            sHm,
                            mCol,
                            mDisp,
                            mD,
                            gbase,
                            bR,
                            r0,
                            h,
                            HL,
                            N,
                            C,
                            nchd,
                            cubic,
                            CCAP,
                            NK,
                            False,
                            False,
                            False,
                            None,
                            None,
                            False,
                        )
    else:
        if const_expr(IS_LIST):
            cute.arch.cp_async_wait_group(0)
        if const_expr(USE_TMA and IS_LIST):
            if wid == Int32(0):
                cute.arch.mbarrier_wait(kv_bar, Int32(0))
                if const_expr(not KV_SHARED):
                    cute.arch.mbarrier_wait(kv_bar + Int32(1), Int32(0))
        _zero_o_rows(mO32, mO, nrow, r0, b, h, bR, H, o_sP, o_sN, o_sH, tidx, TMK, NTH)
        if tidx < nrow:
            mLSE[(Int64(b) * H + h) * Int64(NR) + r0 + tidx] = Float32(0.0)
        if const_expr(IS_LIST):
            for it in cutlass.range_constexpr((TMK * CD + NTH - 1) // NTH):
                ez = it * NTH + tidx
                rl = ez // CD
                e = ez - rl * CD
                if rl < nrow:
                    mD[((bR + r0 + rl) * HL + h) * CD + e] = Float32(0.0)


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
    mParams: cute.Tensor,
    mHm: cute.Tensor,
    mO: cute.Tensor,
    mO32: cute.Tensor,
    mD: cute.Tensor,
    mLSE: cute.Tensor,
    mWs: cute.Tensor,
    mWsI: cute.Tensor,
    scale: Float32,
    far: Float32,
    sw: Float32,
    sinv: Float32,
    cubic: Float32,
    N: Int32,
    NR: Int32,
    C: Int32,
    P: Int32,
    H: Int32,
    HL: Int32,
    row0: Int32,
    q_sP: Int64,
    q_sH: Int64,
    q_sN: Int64,
    k_sP: Int64,
    k_sH: Int64,
    k_sN: Int64,
    v_sP: Int64,
    v_sH: Int64,
    v_sN: Int64,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    sP_layout: cute.ComposedLayout,
    tiled_mma: cute.TiledMma,
    tcopy: cute.TiledCopy,
    atom_cp: cute.CopyAtom,
    Smem: cutlass.Constexpr,
    NK: cutlass.Constexpr,
    CCAP: cutlass.Constexpr,
    IS_LIST: cutlass.Constexpr,
    KV_SHARED: cutlass.Constexpr,
    NTH: cutlass.Constexpr,
    TMK: cutlass.Constexpr,
    GKMODE: cutlass.Constexpr,
    RS: cutlass.Constexpr,
    tma_k: cute.CopyAtom,
    mK_tma: cute.Tensor,
    tma_v: cute.CopyAtom,
    mV_tma: cute.Tensor,
    USE_TMA: cutlass.Constexpr,
    DUAL: cutlass.Constexpr = False,
    DIRECT3D: cutlass.Constexpr = True,
    OST: cutlass.Constexpr = True,
):
    tidx, _, _ = cute.arch.thread_idx()
    if const_expr(DIRECT3D):
        hg, tq, bp = cute.arch.block_idx()
        HG = HL if const_expr(IS_LIST) else H - HL
        lin = (bp * ((NR + RS - 1) // RS) + tq) * HG + hg
    else:
        lin, _, _ = cute.arch.block_idx()
    if const_expr(IS_LIST):
        cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Smem)
    _attn_body(
        st,
        tidx,
        lin,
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
        mParams,
        mHm,
        mO,
        mO32,
        mD,
        mLSE,
        mWs,
        mWsI,
        scale,
        far,
        sw,
        sinv,
        cubic,
        N,
        NR,
        C,
        P,
        H,
        HL,
        row0,
        q_sP,
        q_sH,
        q_sN,
        k_sP,
        k_sH,
        k_sN,
        v_sP,
        v_sH,
        v_sN,
        gq_sP,
        gq_sN,
        gq_sH,
        gk_sP,
        gk_sN,
        gk_sH,
        o_sP,
        o_sN,
        o_sH,
        sQ_layout,
        sK_layout,
        sP_layout,
        tiled_mma,
        tcopy,
        atom_cp,
        NK,
        CCAP,
        IS_LIST,
        KV_SHARED,
        NTH,
        TMK,
        GKMODE,
        RS,
        DUAL,
        DIRECT3D,
        Int32(0),
        tma_k,
        mK_tma,
        tma_v,
        mV_tma,
        USE_TMA,
        True,
        OST,
    )
    cute.arch.griddepcontrol_wait()


N16T = 256
NKC = 64


L32T = 32
L32NT = 512
L32KC = 64


NTW = 512
NKW = 128


@cute.kernel
def _list16w_kernel(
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
    mParams: cute.Tensor,
    mHm: cute.Tensor,
    mO: cute.Tensor,
    mO32: cute.Tensor,
    mD: cute.Tensor,
    mLSE: cute.Tensor,
    mWs: cute.Tensor,
    mWsI: cute.Tensor,
    scale: Float32,
    far: Float32,
    sw: Float32,
    sinv: Float32,
    cubic: Float32,
    N: Int32,
    NR: Int32,
    C: Int32,
    P: Int32,
    H: Int32,
    HL: Int32,
    row0: Int32,
    q_sP: Int64,
    q_sH: Int64,
    q_sN: Int64,
    k_sP: Int64,
    k_sH: Int64,
    k_sN: Int64,
    v_sP: Int64,
    v_sH: Int64,
    v_sN: Int64,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    sQ_layout: cute.ComposedLayout,
    sC_layout: cute.ComposedLayout,
    sP_layout: cute.ComposedLayout,
    sH_layout: cute.ComposedLayout,
    tiled_mma: cute.TiledMma,
    tcopy: cute.TiledCopy,
    tcopy_q: cute.TiledCopy,
    tcopy_h: cute.TiledCopy,
    atom_cp: cute.CopyAtom,
    Smem: cutlass.Constexpr,
    NK: cutlass.Constexpr,
    CCAP: cutlass.Constexpr,
    RS: cutlass.Constexpr,
    tma_k: cute.CopyAtom,
    mK_tma: cute.Tensor,
    tma_v: cute.CopyAtom,
    mV_tma: cute.Tensor,
    tma_g: cute.CopyAtom,
    mG_tma: cute.Tensor,
    sG_layout: cute.ComposedLayout,
    DIRECT3D: cutlass.Constexpr = True,
    OST: cutlass.Constexpr = True,
    GKOWN: cutlass.Constexpr = False,
    VOWN: cutlass.Constexpr = False,
    PRED: cutlass.Constexpr = False,
    CMP: cutlass.Constexpr = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    if const_expr(DIRECT3D):
        h, tq, b = cute.arch.block_idx()
    else:
        lin, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    NWK = NTW // 32
    WLD = NK + 4
    wid = tidx // 32
    lane = tidx % 32
    NQT = (NR + RS - 1) // RS
    if const_expr(DIRECT3D):
        lin = (b * NQT + tq) * HL + h
        r0 = tq * RS
    else:
        t = lin // HL
        h = lin - t * HL
        b = t // NQT
        r0 = (t - b * NQT) * RS
    nrow = cute.math.min(NR - r0, Int32(RS))
    bR = Int64(b) * Int64(NR)

    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(Smem)
    sQ = st.sQ.get_tensor(sQ_layout)
    sB = st.sBuf.get_tensor(sC_layout)
    sKlo = cute.local_tile(sB, (NK, DH // 2), (0, 0))
    sKhi = cute.local_tile(sB, (NK, DH // 2), (0, 1))
    if const_expr(GKOWN):
        sGk = st.sGk.get_tensor(cute.make_layout((NK, NB), stride=(NB, 1)), dtype=cutlass.BFloat16)
    else:
        sGk = st.sBuf.get_tensor(cute.make_layout((NK, NB), stride=(NB, 1)), dtype=cutlass.BFloat16)
    sGq = st.sR.get_tensor(cute.make_layout((T16, NB), stride=(NB, 1)))
    sWT = st.sWT.get_tensor(cute.make_layout(2 * T16 * WLD))
    sW = cute.make_tensor(sWT.iterator, cute.make_layout((T16, NK), stride=(WLD, 1)))
    sT = cute.make_tensor(sWT.iterator + T16 * WLD, cute.make_layout((T16, NK), stride=(WLD, 1)))
    PSTART = ((T16 * WLD + 255) // 256) * 256
    sP = cute.make_tensor(cute.recast_ptr(sWT.iterator + PSTART, dtype=cutlass.BFloat16), sP_layout)
    sPf = cute.make_tensor(
        cute.recast_ptr(sWT.iterator + PSTART, dtype=cutlass.BFloat16), cute.make_layout(T16 * NK)
    )
    sRed = st.sR.get_tensor(cute.make_layout(2 * T16 * NWK))
    sHm = st.sHm.get_tensor(cute.make_layout(T16))
    sRow = st.sRow.get_tensor(cute.make_layout(T16))
    sLive = st.sLive.get_tensor(cute.make_layout(T16))
    kv_bar = st.sKvBar.data_ptr()

    prm = cute.make_rmem_tensor(cute.make_layout(9), Float32)
    for e9 in cutlass.range_constexpr(9):
        prm[e9] = mParams[e9]
    hmv = Float32(0.0)
    if lane < nrow:
        hmv = mHm[(bR + r0 + lane) * H + h]
    _thr_cp = tcopy.get_slice(tidx)
    thr_cp_q = tcopy_q.get_slice(tidx % (T16 * 16))
    _thr_cp_h = tcopy_h.get_slice(tidx)
    _kbase = Int64(b) * k_sP + Int64(h) * k_sH
    sw_bytes = cute.make_swizzle(3, 4, 3)
    gk_bar = kv_bar + Int32(2)
    if wid == Int32(0):
        cpasync.prefetch_descriptor(tma_g)
        cpasync.prefetch_descriptor(tma_k)
        cpasync.prefetch_descriptor(tma_v)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(kv_bar, 1)
            cute.arch.mbarrier_init(kv_bar + Int32(1), 1)
            cute.arch.mbarrier_init(gk_bar, 1)
            if const_expr(VOWN):
                cute.arch.mbarrier_init(kv_bar + Int32(3), 1)
        cute.arch.mbarrier_init_fence()
        sGktma = cute.make_tensor(cute.recast_ptr(sGk.iterator, sw_bytes), sG_layout.outer)
        _stage_tma_panel(tma_g, mG_tma, sGktma, Int32(0), Int32(0), h, b, gk_bar, NK, NB)
    if tidx < T16 * 16:
        _load_rows(
            atom_cp,
            thr_cp_q,
            sQ,
            mQ,
            Int64(b) * q_sP + Int64(h) * q_sH + Int64(r0) * q_sN,
            q_sN,
            nrow,
            tidx,
            T16 * 16,
        )
    cute.arch.cp_async_commit_group()
    gqv = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    gqv.fill(0)
    if tidx < T16 * 8:
        rlq = tidx // 8
        if rlq < nrow:
            offq = (
                Int64(b) * gq_sP
                + Int64(r0 + rlq) * gq_sN
                + Int64(h) * gq_sH
                + Int64((tidx - rlq * 8) * 8)
            )
            gqv.store(
                cute.make_tensor(mGq.iterator + cute.assume(offq, divby=8), cute.make_layout(8))
                .load()
                .bitcast(Int32)
            )
    gbase = (bR + Int64(r0)) * Int64(C)
    dvE0 = far
    dvE1 = far
    if wid < nrow:
        dvE0 = mDist[gbase + Int64(wid * C + lane)]
        if C > 32:
            dvE1 = mDist[gbase + Int64(wid * C + 32 + lane)]
    tDist = cute.make_tensor(mDist.iterator + gbase, cute.make_layout(T16 * C))
    tCol = cute.make_tensor(mCol.iterator + gbase, cute.make_layout(T16 * C))
    tDisp = cute.make_tensor(mDisp.iterator + gbase * 3, cute.make_layout(T16 * C * 3))
    cjE = Int32(0)
    rxE = Float32(0.0)
    ryE = Float32(0.0)
    rzE = Float32(0.0)
    if const_expr(not CMP):
        cjE, rxE, ryE, rzE = _ld_rest_t(tCol, tDisp, wid * C + lane, dvE0, far, wid < nrow)
    if (wid == 0) & (lane < T16):
        sHm[lane] = hmv
    tile_live = cute.arch.vote_any_sync(hmv != Float32(0.0))

    if tile_live:
        sKlotma = cute.make_tensor(cute.recast_ptr(sKlo.iterator, sw_bytes), sH_layout.outer)
        sKhitma = cute.make_tensor(cute.recast_ptr(sKhi.iterator, sw_bytes), sH_layout.outer)
        sBtma = cute.make_tensor(cute.recast_ptr(sB.iterator, sw_bytes), sC_layout.outer)
        if wid == Int32(0):
            if const_expr(not KHI_LATE):
                _stage_tma_panel(
                    tma_k, mK_tma, sKhitma, Int32(0), Int32(1), h, b, kv_bar, NK, DH // 2
                )
            if const_expr(GKOWN):
                _stage_tma_panel(
                    tma_k, mK_tma, sKlotma, Int32(0), Int32(0), h, b, kv_bar + Int32(1), NK, DH // 2
                )
            if const_expr(VOWN):
                sVowntma = cute.make_tensor(
                    cute.recast_ptr(st.sV.get_tensor(sC_layout).iterator, sw_bytes), sC_layout.outer
                )
                _stage_tma_panel(
                    tma_v, mV_tma, sVowntma, Int32(0), Int32(0), h, b, kv_bar + Int32(3), NK, DH
                )
        cute.arch.mbarrier_init_fence()
        scale2 = scale * Float32(LOG2E)
        rdl = Float32(1.0) / prm[8]
        c0 = prm[0]
        rc0 = Float32(1.0) / c0
        a0 = prm[1]
        be0 = prm[2]
        mm = prm[3]
        tb0 = c0
        em2 = mm * Float32(LOG2E)
        if const_expr(CCAP > 0):
            sWi = st.sWi.get_tensor(cute.make_layout(T16 * CCAP))
        else:
            sWi = cute.make_tensor(
                mWs.iterator + Int64(lin) * Int64(T16) * Int64(C), cute.make_layout(T16 * C)
            )
        if tidx < T16 * 8:
            gqw = gqv.load()
            gqf = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            for u in cutlass.range_constexpr(4):
                gqf[2 * u] = (gqw[u] << Int32(16)).bitcast(Float32)
                gqf[2 * u + 1] = (gqw[u] & Int32(-65536)).bitcast(Float32)
            cute.make_tensor(
                sGq.iterator + cute.assume(tidx * 8, divby=8), cute.make_layout(8)
            ).store(gqf.load())
        zero4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        neg4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        zero4.fill(0.0)
        neg4.fill(-1.0)
        for it in cutlass.range_constexpr((T16 * WLD // 4 + NTW - 1) // NTW):
            e = it * NTW + tidx
            if e < T16 * WLD // 4:
                cute.make_tensor(
                    sWT.iterator + cute.assume(4 * e, divby=4), cute.make_layout(4)
                ).store(zero4.load())
                cute.make_tensor(
                    sWT.iterator + cute.assume(T16 * WLD + 4 * e, divby=4), cute.make_layout(4)
                ).store(neg4.load())
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        cute.arch.mbarrier_wait(gk_bar, Int32(0))
        if const_expr(KHI_LATE):
            if wid == Int32(0):
                _stage_tma_panel(
                    tma_k, mK_tma, sKhitma, Int32(0), Int32(1), h, b, kv_bar, NK, DH // 2
                )
        nch = C // 32
        if const_expr(CMP):
            sRingW = cute.make_tensor(
                st.sRing.get_tensor(cute.make_layout(NTW // 32 * 64)).iterator + wid * 64,
                cute.make_layout(64),
            )
            _walk_row_compact_logw(
                wid,
                nrow,
                lane,
                C,
                nch,
                tDist,
                tCol,
                tDisp,
                sWi,
                sW,
                sT,
                sLive,
                far,
                N,
                rc0,
                a0,
                be0,
                mm,
                rdl,
                tb0,
                sw,
                sinv,
                sGq,
                sGk,
                1,
                dvE0,
                dvE1,
                sRingW,
                not PRED,
            )
        else:
            _walk_row_metadata_prefetched_logw(
                wid,
                nrow,
                lane,
                C,
                nch,
                tDist,
                tCol,
                tDisp,
                sWi,
                sW,
                sT,
                sLive,
                far,
                N,
                rc0,
                a0,
                be0,
                mm,
                rdl,
                tb0,
                sw,
                sinv,
                sGq,
                sGk,
                1,
                dvE0,
                dvE1,
                cjE,
                rxE,
                ryE,
                rzE,
                not PRED,
            )
        if const_expr(CCAP > 0 and 2 * CCAP <= NK):
            row_bound = em2
            for kc in cutlass.range_constexpr(NK // 32):
                row_bound = cute.arch.fmax(row_bound, sW[wid, kc * 32 + lane])
            for sh in cutlass.range_constexpr(5):
                row_bound = cute.arch.fmax(
                    row_bound, cute.arch.shuffle_sync_bfly(row_bound, offset=1 << sh)
                )
            if lane == 0:
                sRow[wid] = row_bound + Float32(10.0 * LOG2E)
        if const_expr(not GKOWN):
            cute.arch.barrier()
            if wid == Int32(0):
                _stage_tma_panel(
                    tma_k, mK_tma, sKlotma, Int32(0), Int32(0), h, b, kv_bar + Int32(1), NK, DH // 2
                )
        WGQM = min(NK // 64, NTW // 128)
        WGQN = (NTW // 128) // WGQM
        QKN = T16 // WGQN
        QPART = WGQM * 4
        qk_mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                cutlass.BFloat16,
                Float32,
                (64, QKN, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            ),
            (WGQM, WGQN, 1),
        )
        qk_thr = qk_mma.get_slice(tidx)
        sQwg = cute.make_tensor(cute.recast_ptr(sQ.iterator, sw_bytes), sQ_layout.outer)
        sBwg = cute.make_tensor(cute.recast_ptr(sB.iterator, sw_bytes), sC_layout.outer)
        acc_S = cute.make_rmem_tensor(qk_thr.partition_shape_C((NK, T16)), Float32)
        acc_S.fill(0.0)
        cute.arch.mbarrier_wait(kv_bar, Int32(0))
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        qk_desc = qk_mma.get_slice((tidx // 128) * 128)
        qk_fA = qk_mma.make_fragment_A(qk_desc.partition_A(sBwg))
        qk_fB = qk_mma.make_fragment_B(qk_desc.partition_B(sQwg))
        NKB_QK = cute.size(qk_fA, mode=[2])
        qk_mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.fence()
        for kb in cutlass.range_constexpr(NKB_QK // 2, NKB_QK):
            cute.gemm(qk_mma, acc_S, qk_fA[None, None, kb], qk_fB[None, None, kb], acc_S)
        warpgroup.commit_group()
        cute.arch.mbarrier_wait(kv_bar + Int32(1), Int32(0))
        for kb in cutlass.range_constexpr(NKB_QK // 2):
            cute.gemm(qk_mma, acc_S, qk_fA[None, None, kb], qk_fB[None, None, kb], acc_S)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        if const_expr(not VOWN):
            cute.arch.barrier()
            if wid == Int32(0):
                _stage_tma_panel(tma_v, mV_tma, sBtma, Int32(0), Int32(0), h, b, kv_bar, NK, DH)

        tScS = _wg_transposed_mn_view(qk_thr.partition_C(cute.make_identity_tensor((NK, T16))))
        accm = _wg_transposed_mn_view(acc_S)
        NRr = cute.size(accm, mode=[0])
        NCc = cute.size(accm, mode=[1])
        qpart = ((tidx // 128) % WGQM) * 4 + wid % 4
        ninf = Float32(float("-inf"))
        tvs = cute.make_rmem_tensor(cute.make_layout((NRr, NCc), stride=(NCc, 1)), Float32)
        anyp = Int32(0)
        for r in cutlass.range_constexpr(NRr):
            for k in cutlass.range_constexpr(NCc):
                tvs[r, k] = sT[tScS[r, k][1], tScS[r, k][0]]
                if tvs[r, k] >= Float32(0.0):
                    anyp = Int32(1)
        blk = cute.arch.vote_any_sync(anyp != Int32(0))
        row = Int32(0)
        if const_expr(RS < T16):
            for r in cutlass.range_constexpr(NRr):
                row = tScS[r, 0][1]
                mx = ninf
                if blk & (row < Int32(RS)):
                    for k in cutlass.range_constexpr(NCc):
                        col = tScS[r, k][0]
                        wv = sW[row, col]
                        tv = tvs[r, k]
                        z = tv * _cap2(accm[r, k] * scale2) + cute.arch.fmax(wv, em2)
                        z = z if tv >= Float32(0.0) else ninf
                        accm[r, k] = z
                        if const_expr(not (CCAP > 0 and 2 * CCAP <= NK)):
                            mx = cute.arch.fmax(mx, z)
                if const_expr(not (CCAP > 0 and 2 * CCAP <= NK)):
                    for sh in cutlass.range_constexpr(3):
                        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=4 << sh))
                    if lane < 4:
                        sRed[row * QPART + (qpart ^ ((row >> 1) & (QPART - 1)))] = mx
        else:
            if blk:
                for r in cutlass.range_constexpr(NRr):
                    row = tScS[r, 0][1]
                    mx = ninf
                    for k in cutlass.range_constexpr(NCc):
                        col = tScS[r, k][0]
                        wv = sW[row, col]
                        tv = tvs[r, k]
                        z = tv * _cap2(accm[r, k] * scale2) + cute.arch.fmax(wv, em2)
                        z = z if tv >= Float32(0.0) else ninf
                        accm[r, k] = z
                        if const_expr(not (CCAP > 0 and 2 * CCAP <= NK)):
                            mx = cute.arch.fmax(mx, z)
                    if const_expr(not (CCAP > 0 and 2 * CCAP <= NK)):
                        for sh in cutlass.range_constexpr(3):
                            mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=4 << sh))
                        if lane < 4:
                            sRed[row * QPART + (qpart ^ ((row >> 1) & (QPART - 1)))] = mx
            else:
                if const_expr(not (CCAP > 0 and 2 * CCAP <= NK)):
                    for r in cutlass.range_constexpr(NRr):
                        row = tScS[r, 0][1]
                        if lane < 4:
                            sRed[row * QPART + (qpart ^ ((row >> 1) & (QPART - 1)))] = ninf
        cute.arch.barrier()
        if const_expr(not (CCAP > 0 and 2 * CCAP <= NK)):
            _wg_reduce_max(sRed, sRow, tidx, T16, QPART, NTW)
            cute.arch.barrier()
        row_m = cute.make_rmem_tensor(cute.make_layout(NRr), Float32)
        for r in cutlass.range_constexpr(NRr):
            row_m[r] = sRow[tScS[r, 0][1]]
        row = Int32(0)
        for rp in cutlass.range_constexpr(NRr // 2):
            r = 2 * rp
            row0 = tScS[r, 0][1]
            row1 = tScS[r + 1, 0][1]
            ps0 = Float32(0.0)
            ps1 = Float32(0.0)
            pv2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            if const_expr(RS < T16):
                if blk & (row0 < Int32(RS)):
                    for k in cutlass.range_constexpr(NCc):
                        col = tScS[r, k][0]
                        pv2[0] = cute.math.exp2(accm[r, k] - row_m[r], fastmath=True)
                        pv2[1] = cute.math.exp2(accm[r + 1, k] - row_m[r + 1], fastmath=True)
                        ps0 = ps0 + pv2[0]
                        ps1 = ps1 + pv2[1]
                        for e in cutlass.range_constexpr(2):
                            row = tScS[r + e, k][1]
                            pw = pv2[e] * cute.math.exp2(-sW[row, col], fastmath=True)
                            sW[row, col] = pw
                        _p_mn_store_pair(sP, sP_layout, row0, col, pv2)
                else:
                    pv2.fill(0.0)
                    for k in cutlass.range_constexpr(NCc):
                        _p_mn_store_pair(sP, sP_layout, row0, tScS[r, k][0], pv2)
            else:
                if blk:
                    for k in cutlass.range_constexpr(NCc):
                        col = tScS[r, k][0]
                        pv2[0] = cute.math.exp2(accm[r, k] - row_m[r], fastmath=True)
                        pv2[1] = cute.math.exp2(accm[r + 1, k] - row_m[r + 1], fastmath=True)
                        ps0 = ps0 + pv2[0]
                        ps1 = ps1 + pv2[1]
                        for e in cutlass.range_constexpr(2):
                            row = tScS[r + e, k][1]
                            pw = pv2[e] * cute.math.exp2(-sW[row, col], fastmath=True)
                            sW[row, col] = pw
                        _p_mn_store_pair(sP, sP_layout, row0, col, pv2)
                else:
                    pv2.fill(0.0)
                    for k in cutlass.range_constexpr(NCc):
                        _p_mn_store_pair(sP, sP_layout, row0, tScS[r, k][0], pv2)
            for sh in cutlass.range_constexpr(3):
                ps0 = ps0 + cute.arch.shuffle_sync_bfly(ps0, offset=4 << sh)
                ps1 = ps1 + cute.arch.shuffle_sync_bfly(ps1, offset=4 << sh)
            if lane < 4:
                sRed[T16 * QPART + row0 * QPART + (qpart ^ ((row0 >> 1) & (QPART - 1)))] = ps0
                sRed[T16 * QPART + row1 * QPART + (qpart ^ ((row1 >> 1) & (QPART - 1)))] = ps1
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        _wg_reduce_sum(
            sRed, sRow, sHm, mLSE, tidx, nrow, b, h, H, NR, r0, T16, QPART, NTW, T16 * QPART
        )

        WGPM = DH // 64
        PVN = T16
        pv_mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                cutlass.BFloat16,
                Float32,
                (64, PVN, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            ),
            (WGPM, 1, 1),
        )
        sw_p_bytes = cute.make_swizzle(1, 4, 3)
        sPwg = cute.make_tensor(cute.recast_ptr(sP.iterator, sw_p_bytes), sP_layout.outer)
        HAS_PRE = PRED and CCAP > 0 and T16 == NWK
        if const_expr(HAS_PRE):
            pfD = cute.make_rmem_tensor(cute.make_layout((DPF, 4), stride=(4, 1)), Float32)
            piD = cute.make_rmem_tensor(cute.make_layout(DPF), Int32)
            _dpass_prefetch0(
                pfD, piD, wid, nrow, lane, sLive, sWi, tCol, tDisp, C, min(DPF, CCAP // 32)
            )
        if const_expr(VOWN):
            cute.arch.mbarrier_wait(kv_bar + Int32(3), Int32(0))
        else:
            cute.arch.mbarrier_wait(kv_bar, Int32(1))
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        pv_thr = pv_mma.get_slice(tidx % (WGPM * 128))
        acc_O = cute.make_rmem_tensor(pv_thr.partition_shape_C((DH, T16)), Float32)
        acc_O_mn = _wg_transposed_mn_view(acc_O)
        tOcO = _wg_transposed_mn_view(pv_thr.partition_C(cute.make_identity_tensor((DH, T16))))
        NRO = cute.size(acc_O_mn, mode=[0])
        NCO = cute.size(acc_O_mn, mode=[1])
        if tidx < WGPM * 128:
            acc_O.fill(0.0)
            sVsrc = sBwg
            if const_expr(VOWN):
                sVsrc = cute.make_tensor(
                    cute.recast_ptr(st.sV.get_tensor(sC_layout).iterator, sw_bytes), sC_layout.outer
                )
            sVtwg = cute.composition(sVsrc, cute.make_ordered_layout((DH, NK), order=(1, 0)))
            _wg_gemm_shared(pv_mma, tidx, sVtwg, sPwg, acc_O)
        if const_expr(OST):
            cute.arch.barrier()
            OSTG = ((NWK * 32 * NCH + 31) // 32) * 32
            sOb = st.sBuf.get_tensor(cute.make_layout(OSTG + T16 * DH), dtype=Float32)
            sOst = cute.make_tensor(sOb.iterator + OSTG, cute.make_layout(T16 * DH))
            if tidx < WGPM * 128:
                _stage_o(sOst, acc_O_mn, tOcO, sRow, sHm, NRO, NCO)
            cute.arch.barrier()
            _store_o_rows(sOst, mO32, mO, nrow, r0, b, h, bR, H, o_sP, o_sN, o_sH, tidx, T16, NTW)
        else:
            if tidx < WGPM * 128:
                for r in cutlass.range_constexpr(NRO):
                    rl = tOcO[r, 0][1]
                    if rl < nrow:
                        i = r0 + rl
                        sc = sRow[rl] * sHm[rl]
                        o32b = ((bR + i) * H + h) * DH
                        obb = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH
                        for k in cutlass.range_constexpr(NCO):
                            col = tOcO[r, k][0]
                            ov = acc_O_mn[r, k] * sc
                            mO32[o32b + col] = ov
                            mO[obb + Int64(col)] = ov.to(cutlass.BFloat16)
            cute.arch.barrier()
        sDs = st.sBuf.get_tensor(cute.make_layout(NWK * 32 * NCH), dtype=Float32)
        nchd = C // 32
        if const_expr(HAS_PRE):
            _dpass_row(
                wid,
                nrow,
                wid,
                lane,
                sRow,
                sLive,
                sWi,
                tCol,
                tDisp,
                sW,
                sPf,
                sDs,
                sHm,
                mCol,
                mDisp,
                mD,
                gbase,
                bR,
                r0,
                h,
                HL,
                N,
                C,
                nchd,
                cubic,
                CCAP,
                NK,
                True,
                False,
                False,
                pfD,
                piD,
                True,
            )
        else:
            for rr in cutlass.range_constexpr(T16 // NWK):
                _dpass_row(
                    wid + NWK * rr,
                    nrow,
                    wid,
                    lane,
                    sRow,
                    sLive,
                    sWi,
                    tCol,
                    tDisp,
                    sW,
                    sPf,
                    sDs,
                    sHm,
                    mCol,
                    mDisp,
                    mD,
                    gbase,
                    bR,
                    r0,
                    h,
                    HL,
                    N,
                    C,
                    nchd,
                    cubic,
                    CCAP,
                    NK,
                    True,
                )
    else:
        cute.arch.cp_async_wait_group(0)
        if wid == Int32(0):
            cute.arch.mbarrier_wait(gk_bar, Int32(0))
        _zero_o_rows(mO32, mO, nrow, r0, b, h, bR, H, o_sP, o_sN, o_sH, tidx, T16, NTW)
        if tidx < nrow:
            mLSE[(Int64(b) * H + h) * Int64(NR) + r0 + tidx] = Float32(0.0)
        for it in cutlass.range_constexpr((T16 * CD + NTW - 1) // NTW):
            ez = it * NTW + tidx
            rl = ez // CD
            e = ez - rl * CD
            if rl < nrow:
                mD[((bR + r0 + rl) * HL + h) * CD + e] = Float32(0.0)
    cute.arch.griddepcontrol_wait()


_cache = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _cfg(NK, is_list):
    """(rows per CTA, threads) of a small-class launch: list tiles of 16 rows / 8 warps up to 128 key columns (two CTAs per SM), 32 rows / 16 warps at 256; dense tiles of 32 rows / 8 warps."""
    if is_list:
        return (16, 256) if NK <= 128 else (TM, NT)
    return TM, 256


def _smem_bytes(NK, CCAP, is_list, kv_shared, tm=None, nth=None, gkf32=False):
    dtm, dnth = _cfg(NK, is_list)
    tm = tm or dtm
    nth = nth or dnth
    b = 2 * tm * DH + 2 * NK * DH * (1 if kv_shared else 2)
    if is_list:
        gk = 4 * NK * GKF if gkf32 else 2 * NK * GKL
        b += (
            4 * 2 * tm * (NK + 8)
            + 8 * tm * NK
            + max(4 * tm * NB + gk, 2 * tm * NK, 4 * (nth // 32) * 32 * NCH)
            + 4 * tm * CCAP
        )
    else:
        b += 2 * tm * NK + 4 * (tm * 4 + 4 * NK)
    return b + 4 * (2 * tm * 8 + 3 * tm) + 6 * 1024


def _small_cfg(NK, CCAP, is_list, lim, tm_override=None):
    """(rows per tile, threads, K / V share a buffer, gate-key mode, CTAs per SM) of a small-class launch."""
    tm, nth = _cfg(NK, is_list)
    if tm_override is not None:
        tm = tm_override
    if not is_list:
        kv_shared = True
    elif tm == TM:
        kv_shared = _smem_bytes(NK, CCAP, is_list, False) > lim[3]
    else:
        r_sep = _residency(lim, _smem_bytes(NK, CCAP, True, False), nth)
        kv_shared = r_sep == 1 and _residency(lim, _smem_bytes(NK, CCAP, True, True), nth) > r_sep
    gkmode = 0
    if is_list and tm < TM:
        if _residency(lim, _smem_bytes(NK, CCAP, True, kv_shared, gkf32=True), nth) >= _residency(
            lim, _smem_bytes(NK, CCAP, True, kv_shared), nth
        ):
            gkmode = 2
    minb = (
        _residency(lim, _smem_bytes(NK, CCAP, is_list, kv_shared, gkf32=gkmode == 2), nth)
        if (is_list and tm < TM)
        else 1
    )
    return tm, nth, kv_shared, gkmode, minb


def _compile(NK, CCAP, is_list, rs=None, lim=None, dual=False, tm_override=None, ost=True):
    lim = lim or (1, 233472, 2048, 232448)
    tm, nth, kv_shared, gkmode, minb = _small_cfg(NK, CCAP, is_list, lim, tm_override)
    rs = rs or tm
    if is_list and rs < tm:
        gkmode = 0
    key = (NK, CCAP, is_list, kv_shared, nth, tm, gkmode, rs, minb, dual, ost)
    gk_words = NK * GKF if gkmode == 2 else (NK * GKL) // 2
    wt_words = 2 * tm * (NK + 8) + (8 * (NK + 8) if dual else 0)
    fn = _cache.get(key)
    if fn is not None:
        return fn
    f32, i32, bf16 = Float32, Int32, cutlass.BFloat16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    lp = is_list
    use_tma = True

    @cute.struct
    class SmemT:
        sQ: cute.struct.Align[cute.struct.MemRange[bf16, tm * DH], 1024]
        sK: cute.struct.Align[cute.struct.MemRange[bf16, NK * DH], 1024]
        sV: cute.struct.Align[cute.struct.MemRange[bf16, 8 if kv_shared else NK * DH], 1024]
        sR: cute.struct.Align[
            cute.struct.MemRange[
                f32,
                (
                    max(tm * NB + gk_words, tm * NK // 2, (nth // 32) * 32 * NCH)
                    if lp
                    else tm * NK // 2
                ),
            ],
            1024,
        ]
        sWT: cute.struct.Align[cute.struct.MemRange[f32, wt_words if lp else 4], 16]
        sWD: cute.struct.Align[cute.struct.MemRange[Float64, 1], 16]
        sWi: cute.struct.Align[cute.struct.MemRange[f32, tm * CCAP if (lp and CCAP > 0) else 4], 16]
        sRed: cute.struct.Align[cute.struct.MemRange[f32, 2 * tm * 8], 16]
        sGR: cute.struct.Align[cute.struct.MemRange[f32, tm * 4], 16]
        sGC: cute.struct.Align[cute.struct.MemRange[f32, 4 * NK if not lp else 4], 16]
        sHm: cute.struct.Align[cute.struct.MemRange[f32, tm], 16]
        sRow: cute.struct.Align[cute.struct.MemRange[f32, tm], 16]
        sLive: cute.struct.Align[cute.struct.MemRange[i32, tm], 16]
        sCnt: cute.struct.Align[cute.struct.MemRange[i32, 4], 16]
        sKvBar: cute.struct.Align[cute.struct.MemRange[Int64, 2], 16]

    @cute.jit
    def host(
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
        mParams,
        mHm,
        mO,
        mO32,
        mD,
        mLSE,
        mWs,
        mWsI,
        scale: Float32,
        far: Float32,
        sw: Float32,
        sinv: Float32,
        cubic: Float32,
        N: Int32,
        NR: Int32,
        C: Int32,
        P: Int32,
        H: Int32,
        HL: Int32,
        row0: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        stream,
    ):
        atom = _smem_atom()
        sQ_layout = cute.tile_to_shape(atom, (tm, DH), (0, 1))
        sK_layout = cute.tile_to_shape(atom, (NK, DH), (0, 1))
        sP_layout = _p_mn_layout(tm, NK)
        nwn = nth // 32 // (tm // 16)
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(bf16, Float32, (16, 8, 16)),
            (tm // 16, nwn, 1),
            permutation_mnk=(tm, 8 * nwn, 16),
        )
        atom_cp = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), bf16, num_bits_per_copy=128
        )
        tcopy = cute.make_tiled_copy_tv(
            atom_cp,
            cute.make_ordered_layout((nth // 16, 16), order=(1, 0)),
            cute.make_layout((1, 8)),
        )
        gK = cute.make_tensor(
            mK.iterator,
            cute.make_layout(
                (N, DH, H, P),
                stride=(
                    cute.assume(k_sN, divby=8),
                    1,
                    cute.assume(k_sH, divby=8),
                    cute.assume(k_sP, divby=8),
                ),
            ),
        )
        gV = cute.make_tensor(
            mV.iterator,
            cute.make_layout(
                (N, DH, H, P),
                stride=(
                    cute.assume(v_sN, divby=8),
                    1,
                    cute.assume(v_sH, divby=8),
                    cute.assume(v_sP, divby=8),
                ),
            ),
        )
        kv_tma_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, sK_layout.outer)
        tma_k, mK_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gK, kv_tma_layout, (NK, DH)
        )
        tma_v, mV_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gV, kv_tma_layout, (NK, DH)
        )

        NQT = (NR + rs - 1) // rs
        HG = HL if lp else H - HL
        if P <= 65535:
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
                mParams,
                mHm,
                mO,
                mO32,
                mD,
                mLSE,
                mWs,
                mWsI,
                scale,
                far,
                sw,
                sinv,
                cubic,
                N,
                NR,
                C,
                P,
                H,
                HL,
                row0,
                q_sP,
                q_sH,
                q_sN,
                k_sP,
                k_sH,
                k_sN,
                v_sP,
                v_sH,
                v_sN,
                gq_sP,
                gq_sN,
                gq_sH,
                gk_sP,
                gk_sN,
                gk_sH,
                o_sP,
                o_sN,
                o_sH,
                sQ_layout,
                sK_layout,
                sP_layout,
                tiled_mma,
                tcopy,
                atom_cp,
                SmemT,
                NK,
                CCAP,
                lp,
                kv_shared,
                nth,
                tm,
                gkmode,
                rs,
                tma_k,
                mK_tma,
                tma_v,
                mV_tma,
                use_tma,
                dual,
                True,
                ost,
            ).launch(
                grid=[HG, NQT, P],
                block=[nth, 1, 1],
                smem=SmemT.size_in_bytes(),
                min_blocks_per_mp=minb if minb > 1 else 0,
                preferred_smem_carveout=100 if minb > 1 else None,
                stream=stream,
                use_pdl=not lp,
            )
        else:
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
                mParams,
                mHm,
                mO,
                mO32,
                mD,
                mLSE,
                mWs,
                mWsI,
                scale,
                far,
                sw,
                sinv,
                cubic,
                N,
                NR,
                C,
                P,
                H,
                HL,
                row0,
                q_sP,
                q_sH,
                q_sN,
                k_sP,
                k_sH,
                k_sN,
                v_sP,
                v_sH,
                v_sN,
                gq_sP,
                gq_sN,
                gq_sH,
                gk_sP,
                gk_sN,
                gk_sH,
                o_sP,
                o_sN,
                o_sH,
                sQ_layout,
                sK_layout,
                sP_layout,
                tiled_mma,
                tcopy,
                atom_cp,
                SmemT,
                NK,
                CCAP,
                lp,
                kv_shared,
                nth,
                tm,
                gkmode,
                rs,
                tma_k,
                mK_tma,
                tma_v,
                mV_tma,
                use_tma,
                dual,
                False,
                ost,
            ).launch(
                grid=[P * NQT * HG, 1, 1],
                block=[nth, 1, 1],
                smem=SmemT.size_in_bytes(),
                min_blocks_per_mp=minb if minb > 1 else 0,
                preferred_smem_carveout=100 if minb > 1 else None,
                stream=stream,
                use_pdl=not lp,
            )

    I64 = Int64(1)
    fn = cute.compile(
        host,
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(i32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(i32),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Int32(1),
        Int32(1),
        Int32(32),
        Int32(1),
        Int32(8),
        Int32(4),
        Int32(0),
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        stream,
        options="--enable-tvm-ffi",
    )
    _cache[key] = fn
    return fn


def _smem16w(NK, CCAP, cmp=False):
    ring_bytes = 2 * (NTW // 32) * 64 if cmp else 0
    return (
        2 * T16 * DH
        + 2 * 2 * NKW * DH
        + 4 * T16 * NB
        + 4 * 2 * T16 * (NK + 8)
        + 4 * T16 * CCAP
        + 4 * 3 * T16
        + 272
        + ring_bytes
    )


def _compile16w(NK, CCAP, rs, minb, ost=True, gkown=False, vown=False, cmp=False):
    if not (NK <= 2 * NKW):
        raise AssertionError("full key tile must fit the existing shared allocation")
    dpre = minb == 1
    key = ("l16w", NK, CCAP, rs, minb, ost, gkown, vown, dpre, cmp)
    fn = _cache.get(key)
    if fn is not None:
        return fn
    f32, i32, bf16 = Float32, Int32, cutlass.BFloat16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    @cute.jit
    def host(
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
        mParams,
        mHm,
        mO,
        mO32,
        mD,
        mLSE,
        mWs,
        mWsI,
        scale: Float32,
        far: Float32,
        sw: Float32,
        sinv: Float32,
        cubic: Float32,
        N: Int32,
        NR: Int32,
        C: Int32,
        P: Int32,
        H: Int32,
        HL: Int32,
        row0: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        stream,
    ):
        atom = _smem_atom()
        sQ_layout = cute.tile_to_shape(atom, (T16, DH), (0, 1))
        sC_layout = cute.tile_to_shape(atom, (NK, DH), (0, 1))
        sP_layout = _p_mn_layout(T16, NK)
        sH_layout = cute.tile_to_shape(atom, (NK, DH // 2), (0, 1))
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(bf16, Float32, (16, 8, 16)),
            (1, NTW // 32, 1),
            permutation_mnk=(T16, 8 * (NTW // 32), 16),
        )
        atom_cp = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), bf16, num_bits_per_copy=128
        )
        tcopy = cute.make_tiled_copy_tv(
            atom_cp,
            cute.make_ordered_layout((NTW // 16, 16), order=(1, 0)),
            cute.make_layout((1, 8)),
        )
        tcopy_q = cute.make_tiled_copy_tv(
            atom_cp, cute.make_ordered_layout((T16, 16), order=(1, 0)), cute.make_layout((1, 8))
        )
        tcopy_h = cute.make_tiled_copy_tv(
            atom_cp, cute.make_ordered_layout((NTW // 8, 8), order=(1, 0)), cute.make_layout((1, 8))
        )

        gK = cute.make_tensor(
            mK.iterator,
            cute.make_layout(
                (N, DH, H, P),
                stride=(
                    cute.assume(k_sN, divby=8),
                    1,
                    cute.assume(k_sH, divby=8),
                    cute.assume(k_sP, divby=8),
                ),
            ),
        )
        gV = cute.make_tensor(
            mV.iterator,
            cute.make_layout(
                (N, DH, H, P),
                stride=(
                    cute.assume(v_sN, divby=8),
                    1,
                    cute.assume(v_sH, divby=8),
                    cute.assume(v_sP, divby=8),
                ),
            ),
        )
        k_tma_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, sH_layout.outer)
        v_tma_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, sC_layout.outer)
        tma_k, mK_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gK, k_tma_layout, (NK, DH // 2)
        )
        tma_v, mV_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gV, v_tma_layout, (NK, DH)
        )
        sG_layout = cute.tile_to_shape(atom, (NK, NB), (0, 1))
        gG = cute.make_tensor(
            mGk.iterator,
            cute.make_layout(
                (N, NB, HL, P),
                stride=(
                    cute.assume(gk_sN, divby=8),
                    1,
                    cute.assume(gk_sH, divby=8),
                    cute.assume(gk_sP, divby=8),
                ),
            ),
        )
        g_tma_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, sG_layout.outer)
        tma_g, mG_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gG, g_tma_layout, (NK, NB)
        )

        @cute.struct
        class Smem16w:
            sQ: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sQ_layout)], 1024]
            sBuf: cute.struct.Align[cute.struct.MemRange[bf16, 2 * NKW * DH], 1024]
            sGk: cute.struct.Align[cute.struct.MemRange[bf16, NK * NB if gkown else 8], 1024]
            sR: cute.struct.Align[cute.struct.MemRange[f32, T16 * NB], 1024]
            sWT: cute.struct.Align[cute.struct.MemRange[f32, 2 * T16 * (NK + 8)], 1024]
            sWi: cute.struct.Align[cute.struct.MemRange[f32, T16 * CCAP if CCAP > 0 else 4], 16]
            sHm: cute.struct.Align[cute.struct.MemRange[f32, T16], 16]
            sRow: cute.struct.Align[cute.struct.MemRange[f32, T16], 16]
            sLive: cute.struct.Align[cute.struct.MemRange[i32, T16], 16]
            sRing: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int16, NTW // 32 * 64 if cmp else 8], 16
            ]
            sV: cute.struct.Align[cute.struct.MemRange[bf16, NK * DH if vown else 8], 1024]
            sKvBar: cute.struct.Align[cute.struct.MemRange[Int64, 4], 16]

        NQT = (NR + rs - 1) // rs
        if P <= 65535:
            _list16w_kernel(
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
                mParams,
                mHm,
                mO,
                mO32,
                mD,
                mLSE,
                mWs,
                mWsI,
                scale,
                far,
                sw,
                sinv,
                cubic,
                N,
                NR,
                C,
                P,
                H,
                HL,
                row0,
                q_sP,
                q_sH,
                q_sN,
                k_sP,
                k_sH,
                k_sN,
                v_sP,
                v_sH,
                v_sN,
                gq_sP,
                gq_sN,
                gq_sH,
                gk_sP,
                gk_sN,
                gk_sH,
                o_sP,
                o_sN,
                o_sH,
                sQ_layout,
                sC_layout,
                sP_layout,
                sH_layout,
                tiled_mma,
                tcopy,
                tcopy_q,
                tcopy_h,
                atom_cp,
                Smem16w,
                NK,
                CCAP,
                rs,
                tma_k,
                mK_tma,
                tma_v,
                mV_tma,
                tma_g,
                mG_tma,
                sG_layout,
                True,
                ost,
                gkown,
                vown,
                dpre,
                cmp,
            ).launch(
                grid=[HL, NQT, P],
                block=[NTW, 1, 1],
                smem=Smem16w.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=minb,
                preferred_smem_carveout=100,
            )
        else:
            _list16w_kernel(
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
                mParams,
                mHm,
                mO,
                mO32,
                mD,
                mLSE,
                mWs,
                mWsI,
                scale,
                far,
                sw,
                sinv,
                cubic,
                N,
                NR,
                C,
                P,
                H,
                HL,
                row0,
                q_sP,
                q_sH,
                q_sN,
                k_sP,
                k_sH,
                k_sN,
                v_sP,
                v_sH,
                v_sN,
                gq_sP,
                gq_sN,
                gq_sH,
                gk_sP,
                gk_sN,
                gk_sH,
                o_sP,
                o_sN,
                o_sH,
                sQ_layout,
                sC_layout,
                sP_layout,
                sH_layout,
                tiled_mma,
                tcopy,
                tcopy_q,
                tcopy_h,
                atom_cp,
                Smem16w,
                NK,
                CCAP,
                rs,
                tma_k,
                mK_tma,
                tma_v,
                mV_tma,
                tma_g,
                mG_tma,
                sG_layout,
                False,
                ost,
                gkown,
                vown,
                dpre,
                cmp,
            ).launch(
                grid=[P * NQT * HL, 1, 1],
                block=[NTW, 1, 1],
                smem=Smem16w.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=minb,
                preferred_smem_carveout=100,
            )

    I64 = Int64(1)
    fn = cute.compile(
        host,
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(bf16),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(i32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(bf16),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(i32),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Int32(1),
        Int32(1),
        Int32(32),
        Int32(1),
        Int32(8),
        Int32(4),
        Int32(0),
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        I64,
        stream,
        options="--enable-tvm-ffi",
    )
    _cache[key] = fn
    return fn


def _strided_view(t, name):
    st = t.stride()
    if st[-1] != 1 or any(x % 8 != 0 for x in st[:-1]) or min(st) < 0:
        raise ValueError(f"{name}: need a unit last-dim stride and strides % 8 == 0, got {st}")
    span = 1 + sum((n - 1) * x for n, x in zip(t.shape, st))
    return t.as_strided((span,), (1,))


def _flat(t, name, dtype):
    if t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"{name}: expected a contiguous {dtype} tensor, got {t.dtype} stride {t.stride()}"
        )
    return t.view(-1)


_DEV = {}


def _dev_limits(dev):
    """(SMs, shared memory per SM, threads per SM, usable shared memory per CTA) of the device: every co-residency and fit decision is derived from these."""
    lim = _DEV.get(dev)
    if lim is None:
        pr = torch.cuda.get_device_properties(dev)
        smem_sm = int(getattr(pr, "shared_memory_per_multiprocessor", 0) or 233472)
        thr_sm = int(getattr(pr, "max_threads_per_multi_processor", 0) or 2048)
        smem_blk = int(getattr(pr, "shared_memory_per_block_optin", 0) or 232448)
        lim = _DEV[dev] = (int(pr.multi_processor_count), smem_sm, thr_sm, smem_blk)
    return lim


def _residency(lim, smem_bytes, nth):
    """CTAs per SM of a launch from its shared-memory and thread footprint (1 KB reserved per CTA); the compile passes the same figure as the kernel's min-blocks bound, so the register budget holds it."""
    return max(1, min(lim[1] // (smem_bytes + 1024), lim[2] // nth, 8))


def _row_step(P, NR, HL, lim, res):
    """Rows per CTA of the 16-row list classes: 8 (one row per warp: half the serial slot walk) while the doubled grid still fits one wave at the class's residency, else 16."""
    return 8 if P * ((NR + 7) // 8) * HL <= res * lim[0] else T16


def _ccap(C, NK, lim):
    """Slot capacity of the shared-memory slot planes (the call's C when they fit, else 0: global workspace)."""
    return C if _smem_bytes(NK, C, True, True) <= lim[3] else 0


@torch.no_grad()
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
    o,
    o32,
    D,
    lse,
):
    f32, i32, _bf16 = torch.float32, torch.int32, torch.bfloat16
    P, H, NR, dh = (int(x) for x in q.shape)
    N = int(k.shape[2])
    HL = int(gq.shape[2])
    C = int(nbr_dist.shape[2])
    if dh != DH or H != 2 * HL or HL % 4 != 0 or C % 32 != 0:
        raise ValueError(f"unsupported geometry H={H} HL={HL} DH={dh} C={C}")
    if N > 256:
        raise ValueError(
            f"sm90 serves N <= 256 (got {N}); arch_entry routes larger N to the sm80 module"
        )
    lim = _dev_limits(q.device)
    NK = 64 if N <= 64 else (128 if N <= 128 else 256)
    CCAP = _ccap(C, NK, lim)
    if NK == 128:
        r16_128 = _residency(lim, _smem16w(128, 0), NTW)
        if 3 * P * ((NR + T16 - 1) // T16) * HL >= 4 * r16_128 * lim[0]:
            NK = 256 + 128
    qv, kv, vv = _strided_view(q, "q"), _strided_view(k, "k"), _strided_view(v, "v")
    gqv, gkv, ov = _strided_view(gq, "gq"), _strided_view(gk, "gk"), _strided_view(o, "o")
    disp = _flat(nbr_disp, "nbr_disp", f32)
    dist = _flat(nbr_dist, "nbr_dist", f32)
    col = _flat(nbr_col, "nbr_col", i32)
    posf = _flat(pos, "pos", f32)
    am = _flat(amask, "amask", i32)
    sd = _flat(sid, "sid", i32)
    prm = _flat(params, "params", f32)
    hm = _flat(head_mask, "head_mask", f32)
    o32f = _flat(o32, "o32", f32)
    Df = _flat(D, "D", f32)
    lsef = _flat(lse, "lse", f32)
    NQT = (NR + TM - 1) // TM
    if CCAP == 0:
        ws = torch.empty(P * (2 * NR + 2 * TM) * HL * C, dtype=f32, device=q.device)
        wsi = torch.empty(P * NQT * HL * TM * C, dtype=i32, device=q.device)
    else:
        ws = prm
        wsi = col
    lc = float(list_cutoff)
    sw = lc / 4.0
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), o.stride()
    gqs, gks = gq.stride(), gk.stride()
    args = (
        qv,
        kv,
        vv,
        disp,
        dist,
        col,
        gqv,
        gkv,
        posf,
        am,
        sd,
        prm,
        hm,
        ov,
        o32f,
        Df,
        lsef,
        ws,
        wsi,
        float(scale),
        2.0 * lc,
        sw,
        2.0 / sw,
        float(dv_cubic_scale),
        N,
        NR,
        C,
        P,
        H,
        HL,
        int(row0),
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
        os_[0],
        os_[1],
        os_[2],
    )
    if NK <= 128:
        tm_l, nth_l, kvs_l, gkm_l, minb_l = _small_cfg(NK, CCAP, True, lim)
        rs = _row_step(P, NR, HL, lim, minb_l) if tm_l == T16 else tm_l
        if tm_l == T16 and P * ((NR + 7) // 8) * HL * 2 <= 3 * minb_l * lim[0]:
            rs = 8
        _compile(NK, CCAP, True, rs, lim, ost=NK >= 128)(*args)
        NL = P * ((NR + rs - 1) // rs) * HL
        ND16 = P * ((NR + T16 - 1) // T16) * (H - HL)
        r_d16 = _residency(lim, _smem_bytes(NK, 0, False, True, tm=T16), 256)
        if NL * r_d16 + ND16 * minb_l <= lim[0] * minb_l * r_d16:
            _compile(NK, 0, False, T16, lim, tm_override=T16, ost=NK >= 128)(*args)
        else:
            _compile(NK, 0, False, ost=NK >= 128)(*args)
    else:
        if NK == 256 + 128:
            NK = 128
        lim[0]
        c16 = (
            C
            if _residency(lim, _smem16w(NK, C), NTW) >= _residency(lim, _smem16w(NK, 0), NTW)
            else 0
        )
        r16 = _residency(lim, _smem16w(NK, c16), NTW)
        r16_cmp = _residency(lim, _smem16w(NK, c16, True), NTW)
        g16 = P * ((NR + T16 - 1) // T16) * HL
        if c16 == 0:
            ws = torch.empty(g16 * T16 * C, dtype=f32, device=q.device)
            args = args[:17] + (ws,) + args[18:]
        cmp16 = C <= 32768 and r16 >= 2 and r16_cmp >= r16
        _compile16w(
            NK,
            c16,
            T16,
            r16,
            True,
            r16 == 1 and _smem16w(NK, c16) + 2 * NK * NB + 2048 <= lim[3],
            False,
            cmp16,
        )(*args)
        _compile(NK, 0, False)(*args)
