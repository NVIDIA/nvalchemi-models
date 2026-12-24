# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Table backward of the tile-sparse periodic dense tables (contract v3), CuTe DSL."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from arch_gate import NO_PDL, gdc_launch_dependents, gdc_wait
from cutlass import Float32, Int32, Int64, const_expr

LOG2E = 1.4426950408889634
LOG2E_HI = 1.44269502162933349609375
LOG2E_LO = LOG2E - LOG2E_HI
TINY = 1.0e-12
FRAC_EPS = 1.0e-3
RT = 128
CT = 32
GMAX = 32
PROBE_SPAN = 16384
PROBE_CAPE_MIN = 32768
SCAN_U = 2
NPAR = 49
P_A = 0
P_V = 9
P_NB = 18
P_R = 21
P_K = 24
P_C1SQ = 27
P_CDSQ = 28
P_CD = 29
P_IC1SQ = 30
P_HALPHA = 31
P_BETA = 32
P_HM1 = 33
P_BM1 = 34
P_M2HI = 35
P_M2LO = 36
P_LMABC = 37
P_INVD = 38
P_K6 = 39
P_NR = 40
P_W2 = 41
P_NS2 = 42
P_RC = 43
P_INVW2 = 44
P_INVK1 = 45
P_VID = 46
P_NWIN = 47
P_L0 = 48


@cute.jit
def _probe_brackets(
    mEpair, a0, a1, kA0, kA1, b0, b1, kB0, kB1, sCnt, tidx, warp, lane, CAPE1, NW: cutlass.Constexpr
):
    """One CTA-wide round of NT evenly spaced probes per span (ent_pair is sorted inside a tile): returns brackets [lo(kA0), hi(kA1)) inside [a0, a1) and [lo(kB0), hi(kB1)) inside [b0, b1) that contain every entry with kA0 <= pid < kA1 (resp."""
    NT = NW * 32
    stA = (a1 - a0 + NT - 1) // NT
    stB = (b1 - b0 + NT - 1) // NT
    pA = a0 + tidx * stA
    pB = b0 + tidx * stB
    okA = pA < a1
    okB = pB < b1
    pA = pA if pA < CAPE1 else CAPE1
    pB = pB if pB < CAPE1 else CAPE1
    vA = mEpair[pA]
    vB = mEpair[pB]
    n0 = cute.arch.popc(cute.arch.vote_ballot_sync(okA & (vA < kA0))).to(Int32)
    n1 = cute.arch.popc(cute.arch.vote_ballot_sync(okA & (vA < kA1))).to(Int32)
    n2 = cute.arch.popc(cute.arch.vote_ballot_sync(okB & (vB < kB0))).to(Int32)
    n3 = cute.arch.popc(cute.arch.vote_ballot_sync(okB & (vB < kB1))).to(Int32)
    if lane == 0:
        sCnt[warp] = n0
        sCnt[NW + warp] = n1
        sCnt[2 * NW + warp] = n2
        sCnt[3 * NW + warp] = n3
    cute.arch.sync_threads()
    n0 = Int32(0)
    n1 = Int32(0)
    n2 = Int32(0)
    n3 = Int32(0)
    for w in cutlass.range_constexpr(NW):
        n0 = n0 + sCnt[w]
        n1 = n1 + sCnt[NW + w]
        n2 = n2 + sCnt[2 * NW + w]
        n3 = n3 + sCnt[3 * NW + w]
    loA = (a0 + (n0 - 1) * stA + 1) if n0 > 0 else a0
    hiA = a0 + n1 * stA
    hiA = hiA if hiA < a1 else a1
    loB = (b0 + (n2 - 1) * stB + 1) if n2 > 0 else b0
    hiB = b0 + n3 * stB
    hiB = hiB if hiB < b1 else b1
    loA = loA if loA < hiA else hiA
    loB = loB if loB < hiB else hiB
    return loA, hiA, loB, hiB


@cute.jit
def _ebidx(il, lane):
    """Reverse-run slot (the leader layout)."""
    return il * 32 + lane


@cute.jit
def _scan_runs(
    mEpair,
    a0,
    a1,
    rowA0,
    nrA,
    b0,
    b1,
    rowB0,
    colB0,
    sS,
    sE,
    tidx,
    lane,
    CAPE1,
    NT: cutlass.Constexpr,
    U: cutlass.Constexpr,
):
    """Run starts sS[rl * 32 + c] of the pairs (rowA0 + rl, c), rl < nrA, from the entries [a0, a1) and run ends sE[cl * 32 + rl] of the pairs (rowB0 + rl, colB0 + cl), cl < nrA, from [b0, b1)."""
    CH = U * NT
    nA = (a1 - a0 + CH - 1) // CH
    nB = (b1 - b0 + CH - 1) // CH
    nC = nA if nA > nB else nB
    for q in cutlass.range(nC, unroll=1):
        cA = a0 + q * CH + tidx
        cB = b0 + q * CH + tidx
        la = []
        lb = []
        for u in cutlass.range_constexpr(U):
            e = cA + u * NT
            ec = e if e < a1 else a1 - 1
            ec = ec if ec > 0 else Int32(0)
            en = (ec - 1) if lane == 0 else ec
            en = en if en > 0 else Int32(0)
            la.append((mEpair[ec], mEpair[en]))
            f = cB + u * NT
            fc = f if f < b1 else b1 - 1
            fc = fc if fc > 0 else Int32(0)
            fn = (fc + 1) if lane == 31 else fc
            fn = fn if fn < CAPE1 else CAPE1
            lb.append((mEpair[fc], mEpair[fn]))
        for u in cutlass.range_constexpr(U):
            e = cA + u * NT
            act = e < a1
            pid = la[u][0] if act else Int32(-1)
            prev = cute.arch.shuffle_sync_up(pid, offset=1)
            if lane == 0:
                prev = la[u][1] if act & (e > a0) else Int32(-1)
            rl = (pid >> 5) - rowA0
            cl = pid & 31
            if act & (pid >= 0) & (pid < RT * CT) & (rl >= 0) & (rl < nrA) & (pid != prev):
                sS[rl * 32 + cl] = e
            f = cB + u * NT
            actb = f < b1
            pidb = lb[u][0] if actb else Int32(-1)
            nxt = cute.arch.shuffle_sync_down(pidb, offset=1)
            if lane == 31:
                nxt = lb[u][1] if actb & (f + 1 < b1) else Int32(-1)
            rlb = (pidb >> 5) - rowB0
            clb = (pidb & 31) - colB0
            if (
                actb
                & (pidb >= 0)
                & (pidb < RT * CT)
                & (rlb >= 0)
                & (rlb < 32)
                & (clb >= 0)
                & (clb < nrA)
                & (pidb != nxt)
            ):
                sE[_ebidx(clb, rlb)] = f + 1


@cute.jit
def _runs_kary(
    mEpair, e0, e1, row0, col0, ncols, sE, tidx, lane, NT: cutlass.Constexpr, L: cutlass.Constexpr
):
    """Run ends of the pairs (row0 + rl, col0 + cl), rl < 32, cl < ncols, of a sorted ent_pair tile span [e0, e1): sE[cl * 32 + rl] = first e with ent_pair[e] > pid."""
    NGRP = NT // L
    m = lane % L
    gbase = lane - m
    gmask = Int32(-1)
    if const_expr(L < 32):
        gmask = Int32((1 << L) - 1) << gbase
    npair = 32 * ncols
    for qq in cutlass.range(0, npair, NGRP, unroll=1):
        q = qq + tidx // L
        act = q < npair
        cl = q // 32
        rl = q - cl * 32
        key = (row0 + rl) * 32 + col0 + cl + 1
        lo = e0
        hi = e1 if act else e0
        while cute.arch.vote_any_sync(hi > lo):
            live = hi > lo
            step = (hi - lo + L) // (L + 1)
            p = lo + (m + 1) * step - 1
            c = False
            if live & (p < hi):
                c = mEpair[p] < key
            n = cute.arch.popc(cute.arch.vote_ballot_sync(c) & gmask).to(Int32)
            pn = lo + (n + 1) * step - 1
            nhi = pn if (n < L) & (pn < hi) else hi
            nlo = lo + n * step
            lo = nlo if live else lo
            hi = nhi if live else hi
        if act & (m == 0):
            sE[_ebidx(cl, rl)] = lo


@cute.jit
def _runs_kary_probe(
    mEpair,
    e0,
    e1,
    row0,
    col0,
    ncols,
    sE,
    sProbe,
    tidx,
    lane,
    NT: cutlass.Constexpr,
    L: cutlass.Constexpr,
):
    """Run ends for an extreme entry span."""
    step0 = (e1 - e0 + NT) // (NT + 1)
    p0 = e0 + (tidx + 1) * step0 - 1
    pv = Float32(1.0e9)
    if (p0 < e1) & (p0 >= e0):
        pv = mEpair[p0].to(Float32)
    sProbe[tidx] = pv
    cute.arch.sync_threads()
    NGRP = NT // L
    m = lane % L
    gbase = lane - m
    gmask = Int32(-1)
    if const_expr(L < 32):
        gmask = Int32((1 << L) - 1) << gbase
    npair = 32 * ncols
    for qq in cutlass.range(0, npair, NGRP, unroll=1):
        q = qq + tidx // L
        act = q < npair
        cl = q // 32
        rl = q - cl * 32
        key = (row0 + rl) * 32 + col0 + cl + 1
        keyf = key.to(Float32)
        blo = Int32(0)
        bhi = Int32(NT)
        for it in cutlass.range_constexpr(10):
            md = (blo + bhi) // 2
            go = (blo < bhi) & (sProbe[md if md < NT else NT - 1] < keyf)
            blo = (md + 1) if go else blo
            bhi = bhi if go else (md if blo < bhi else bhi)
        n0 = blo
        pn0 = e0 + (n0 + 1) * step0 - 1
        lo = e0 + n0 * step0
        hi = pn0 if (n0 < NT) & (pn0 < e1) else e1
        hi = hi if hi > lo else lo
        hi = hi if act else lo
        while cute.arch.vote_any_sync(hi > lo):
            live = hi > lo
            step = (hi - lo + L) // (L + 1)
            p = lo + (m + 1) * step - 1
            c = False
            if live & (p < hi):
                c = mEpair[p] < key
            n = cute.arch.popc(cute.arch.vote_ballot_sync(c) & gmask).to(Int32)
            pn = lo + (n + 1) * step - 1
            nhi = pn if (n < L) & (pn < hi) else hi
            nlo = lo + n * step
            lo = nlo if live else lo
            hi = nhi if live else hi
        if act & (m == 0):
            sE[_ebidx(cl, rl)] = lo


@cute.jit
def _frame(
    f0,
    f1,
    f2,
    rx,
    ry,
    rz,
    R0,
    R1,
    R2,
    nb0,
    nb1,
    nb2,
    a0x,
    a0y,
    a0z,
    a1x,
    a1y,
    a1z,
    a2x,
    a2y,
    a2z,
    valid,
):
    """Fractional candidate box of a pair (f = f_i - f_j): origin lo, extents cn (count - 1; cn0 < 0: empty), r0 = r - lo ."""
    lo0 = cute.arch.fmax(cute.ceil(f0 - R0), -nb0)
    lo1 = cute.arch.fmax(cute.ceil(f1 - R1), -nb1)
    lo2 = cute.arch.fmax(cute.ceil(f2 - R2), -nb2)
    cn0 = cute.arch.fmin(cute.floor(f0 + R0), nb0) - lo0
    cn1 = cute.arch.fmin(cute.floor(f1 + R1), nb1) - lo1
    cn2 = cute.arch.fmin(cute.floor(f2 + R2), nb2) - lo2
    cn0 = cn0 if valid else Float32(-1.0)
    nonempty = (cn0 >= 0.0) & (cn1 >= 0.0) & (cn2 >= 0.0)
    r0x = rx - lo0 * a0x - lo1 * a1x - lo2 * a2x
    r0y = ry - lo0 * a0y - lo1 * a1y - lo2 * a2y
    r0z = rz - lo0 * a0z - lo1 * a1z - lo2 * a2z
    return lo0, lo1, lo2, cn0, cn1, cn2, nonempty, r0x, r0y, r0z


@cute.jit
def _decode(b, act, rho0f, t2sf, invW2, W2f, invK1, K1f):
    """Box offset t of window bit b: bit = (row - rho0) W2 + (t2 - t2s), row = t0 K1 + t1 (float arithmetic, exact)."""
    bf = (b if act else Int32(0)).to(Float32)
    qr = cute.floor((bf + 0.5) * invW2)
    ft2 = t2sf + (bf - qr * W2f)
    rhof = rho0f + qr
    ft0 = cute.floor((rhof + 0.5) * invK1)
    ft1 = rhof - ft0 * K1f
    return ft0, ft1, ft2


@cute.jit
def _chain(d2, act, lref, ic1sq, half_alpha, beta, hm1, bm1, m2hi, m2lo, cdsq):
    """core / band flags and fv = x^(a-2) (1 - x^a)^(beta-1) [core: * 2^(b2 - lb2)] of an inside image."""
    core = act & (d2 <= cdsq) & (d2 > TINY)
    band = act & (d2 > cdsq)
    lx = cute.log2(d2 * ic1sq, approx=True, ftz=True)
    xa = cute.exp2(half_alpha * lx, approx=True, ftz=True)
    lom = cute.log2(cute.arch.fmax(1.0 - xa, Float32(1.0e-30)), approx=True, ftz=True)
    env = cute.exp2(beta * lom, approx=True, ftz=True)
    ee = hm1 * lx + bm1 * lom
    b2 = m2hi - m2hi * env
    blo = m2lo - m2lo * env
    add = ((b2 - lref) + blo) if core else Float32(0.0)
    fv = cute.exp2(ee + add, approx=True, ftz=True)
    return core, band, fv


@cute.jit
def _chain_lean(d2, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq):
    """core / band flags of a candidate and the core factor fv = x^(a-2) (1 - x^a)^(beta-1) 2^(b2 - lb2), with b2 - lb2 = Cp - m2 env (Cp = m2 - lb2 per pair)."""
    gt = d2 > cdsq
    core = (d2 > TINY) & (gt == False)  # noqa: E712
    band = (d2 < c1sq) & gt
    lx = cute.log2(d2 * ic1sq, approx=True, ftz=True)
    xa = cute.exp2(half_alpha * lx, approx=True, ftz=True)
    lom = cute.log2(1.0 - xa, approx=True, ftz=True)
    env = cute.exp2(beta * lom, approx=True, ftz=True)
    arg = Cp - m2hi * env
    arg = hm1 * lx + arg
    arg = bm1 * lom + arg
    fv = cute.exp2(arg, approx=True, ftz=True)
    return core, band, fv, lx, lom


@cute.jit
def _band_factor(d2, ic1sq, half_alpha, hm1, bm1):
    """Band-only x^(a-2) (1-x^a)^(beta-1), without the unused core envelope correction."""
    lx = cute.log2(d2 * ic1sq, approx=True, ftz=True)
    xa = cute.exp2(half_alpha * lx, approx=True, ftz=True)
    lom = cute.log2(cute.arch.fmax(1.0 - xa, Float32(1.0e-30)), approx=True, ftz=True)
    return cute.exp2(hm1 * lx + bm1 * lom, approx=True, ftz=True)


@cute.jit
def _bandgeo(d2, cd, cdsq, inv_delta, k6):
    """dt/dd / d of a band image with u = (d - cd) / delta."""
    rsq = cute.rsqrt(d2, approx=True, ftz=True)
    u = (d2 * rsq - cd) * inv_delta
    return (k6 * u) * (1.0 - u) * rsq


@cute.jit
def _bandld(kc, estA, eenB, mDt, mDb, CAPE1):
    """Raw cotangents of band image kc: forward entry start + kc and reverse entry end - 1 - kc (the contract symmetry gives both orientations the same band count)."""
    eA = estA + kc
    eB = eenB - 1 - kc
    eA = eA if eA < CAPE1 else CAPE1
    eB = eB if eB > 0 else Int32(0)
    eB = eB if eB < CAPE1 else CAPE1
    return mDt[eA], mDb[eA], mDt[eB], mDb[eB]


def _acc(acc, c, x):
    """acc + c x for a compile-time c (trace-time helper; None = not yet initialised)."""
    if x is None or c == 0:
        return acc
    if acc is None:
        return x if c == 1 else x * float(c)
    if c == 1:
        return acc + x
    return cute.math.fma(x, Float32(float(c)), acc)


def _z(v):
    return Float32(0.0) if v is None else v


FULL_VARIANTS = ((1, 1, 1), (2, 2, 2), (3, 3, 3), (3, 3, 1))


@cute.jit
def _chain_box(d2, Cp2, half_alpha, hl0, beta, hm1, bm1, m2hi):
    """Core factor for a full-box candidate with log2(1 / c1^2) folded into the pair constants."""
    lx = cute.log2(d2, approx=True, ftz=True)
    xa = cute.exp2(half_alpha * lx + hl0, approx=True, ftz=True)
    lom = cute.log2(1.0 - xa, approx=True, ftz=True)
    env = cute.exp2(beta * lom, approx=True, ftz=True)
    arg = Cp2 - m2hi * env
    arg = hm1 * lx + arg
    arg = bm1 * lom + arg
    return cute.exp2(arg, approx=True, ftz=True)


@cute.jit
def _box_full(
    K0N: cutlass.Constexpr,
    K1N: cutlass.Constexpr,
    K2N: cutlass.Constexpr,
    r0x,
    r0y,
    r0z,
    a0x,
    a0y,
    a0z,
    a1x,
    a1y,
    a1z,
    a2x,
    a2y,
    a2z,
    cc,
    Cp2,
    c1sq,
    cdsq,
    hl0,
    half_alpha,
    beta,
    hm1,
    bm1,
    m2hi,
):
    """Fully unrolled K0N x K1N x K2N box of a lane's pair from its origin (no masks: candidates beyond the pair's fractional box lie outside the sphere; the caller guarantees the box stays inside the shift range)."""
    SCALE_LATE = (K0N * K1N * K2N) > 8
    G0 = None
    T10 = None
    T11 = None
    T12 = None
    Q00 = None
    Q01 = None
    Q02 = None
    Q11 = None
    Q12 = None
    Q22 = None
    leb = Int32(0)
    inb = Int32(0)
    for t0 in cutlass.range_constexpr(K0N):
        for t1 in cutlass.range_constexpr(K1N):
            bx = r0x
            by = r0y
            bz = r0z
            if const_expr(t0 > 0):
                bx = bx - float(t0) * a0x
                by = by - float(t0) * a0y
                bz = bz - float(t0) * a0z
            if const_expr(t1 > 0):
                bx = bx - float(t1) * a1x
                by = by - float(t1) * a1y
                bz = bz - float(t1) * a1z
            s0 = None
            s1 = None
            s2 = None
            for t2 in cutlass.range_constexpr(K2N):
                vx = bx
                vy = by
                vz = bz
                if const_expr(t2 > 0):
                    vx = bx - float(t2) * a2x
                    vy = by - float(t2) * a2y
                    vz = bz - float(t2) * a2z
                d2 = vx * vx + (vy * vy + vz * vz)
                fv = _chain_box(d2, Cp2, half_alpha, hl0, beta, hm1, bm1, m2hi)
                le = d2 <= cdsq
                core = le & (d2 > TINY)
                bit = Int32(1 << ((t0 * K1N + t1) * K2N + t2))
                leb = leb | (bit if le else Int32(0))
                inb = inb | (bit if d2 < c1sq else Int32(0))
                if const_expr(SCALE_LATE):
                    w = fv if core else Float32(0.0)
                else:
                    w = (cc * fv) if core else Float32(0.0)
                s0 = _acc(s0, 1, w)
                s1 = _acc(s1, t2, w)
                if const_expr(K2N > 2):
                    s2 = _acc(s2, t2 * t2, w)
            G0 = _acc(G0, 1, s0)
            T10 = _acc(T10, t0, s0)
            T11 = _acc(T11, t1, s0)
            T12 = _acc(T12, 1, s1)
            if const_expr(K0N > 2):
                Q00 = _acc(Q00, t0 * t0, s0)
            Q01 = _acc(Q01, t0 * t1, s0)
            Q02 = _acc(Q02, t0, s1)
            if const_expr(K1N > 2):
                Q11 = _acc(Q11, t1 * t1, s0)
            Q12 = _acc(Q12, t1, s1)
            if const_expr(K2N > 2):
                Q22 = _acc(Q22, 1, s2)
    if const_expr(K0N <= 2):
        Q00 = T10
    if const_expr(K1N <= 2):
        Q11 = T11
    if const_expr(K2N <= 2):
        Q22 = T12
    G0 = _z(G0)
    T10 = _z(T10)
    T11 = _z(T11)
    T12 = _z(T12)
    Q00 = _z(Q00)
    Q01 = _z(Q01)
    Q02 = _z(Q02)
    Q11 = _z(Q11)
    Q12 = _z(Q12)
    Q22 = _z(Q22)
    if const_expr(SCALE_LATE):
        G0 = G0 * cc
        T10 = T10 * cc
        T11 = T11 * cc
        T12 = T12 * cc
        Q01 = Q01 * cc
        Q02 = Q02 * cc
        Q12 = Q12 * cc
        if const_expr(K0N <= 2):
            Q00 = T10
        else:
            Q00 = Q00 * cc
        if const_expr(K1N <= 2):
            Q11 = T11
        else:
            Q11 = Q11 * cc
        if const_expr(K2N <= 2):
            Q22 = T12
        else:
            Q22 = Q22 * cc
    return (G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22, inb & (leb ^ Int32(-1)))


@cute.jit
def _box_compact_t(
    K0N: cutlass.Constexpr,
    K1N: cutlass.Constexpr,
    K2N: cutlass.Constexpr,
    sD2,
    dbase,
    lane,
    r0x,
    r0y,
    r0z,
    a0x,
    a0y,
    a0z,
    a1x,
    a1y,
    a1z,
    a2x,
    a2y,
    a2z,
    cc,
    Cp,
    c1sq,
    cdsq,
    ic1sq,
    half_alpha,
    beta,
    hm1,
    bm1,
    m2hi,
    cd,
    inv_delta,
    k6,
    lmabc,
    kc,
    estA,
    eenB,
    useB,
    pAt,
    pAb,
    pBt,
    pBb,
    mDt,
    mDb,
    CAPE1,
    FUSE_BAND: cutlass.Constexpr,
):
    """Compact the inside images of a full 2^3 or 3^3 box through this warp's existing sD2 slots."""
    insb = Int32(0)
    for t0 in cutlass.range_constexpr(K0N):
        for t1 in cutlass.range_constexpr(K1N):
            bx = r0x
            by = r0y
            bz = r0z
            if const_expr(t0 > 0):
                bx = bx - float(t0) * a0x
                by = by - float(t0) * a0y
                bz = bz - float(t0) * a0z
            if const_expr(t1 > 0):
                bx = bx - float(t1) * a1x
                by = by - float(t1) * a1y
                bz = bz - float(t1) * a1z
            for t2 in cutlass.range_constexpr(K2N):
                vx = bx
                vy = by
                vz = bz
                if const_expr(t2 > 0):
                    vx = bx - float(t2) * a2x
                    vy = by - float(t2) * a2y
                    vz = bz - float(t2) * a2z
                d2 = vx * vx + (vy * vy + vz * vz)
                ins = d2 < c1sq
                b = (t0 * K1N + t1) * K2N + t2
                sD2[dbase + b * 32 + lane] = d2 if ins else Float32(0.0)
                insb = insb | (Int32(1 << b) if ins else Int32(0))

    bits = insb
    bandb = Int32(0)
    while cute.arch.vote_any_sync(bits != 0):
        actA = bits != 0
        lowA = bits & (0 - bits)
        bits = bits ^ lowA
        actB = bits != 0
        lowB = bits & (0 - bits)
        bits = bits ^ lowB
        bA = cute.arch.bfind(lowA).to(Int32)
        bB = cute.arch.bfind(lowB).to(Int32)
        bA = bA if actA else Int32(0)
        bB = bB if actB else Int32(0)
        d2A = c1sq
        d2B = c1sq
        if actA:
            d2A = sD2[dbase + bA * 32 + lane]
        if actB:
            d2B = sD2[dbase + bB * 32 + lane]
        coreA, bandA, fvA, lxA, lomA = _chain_lean(
            d2A, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
        )
        coreB, bandB, fvB, lxB, lomB = _chain_lean(
            d2B, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
        )
        if actA:
            if const_expr(FUSE_BAND):
                wA = (cc * fvA) if coreA else Float32(0.0)
                if bandA:
                    bfvA = cute.exp2(hm1 * lxA + bm1 * lomA, approx=True, ftz=True)
                    gt = (pAt + pBt) if useB else pAt
                    gb = (pAb + pBb) if useB else pAb
                    wA = gt * _bandgeo(d2A, cd, cdsq, inv_delta, k6) + gb * (lmabc * bfvA)
                    kc = kc + 1
                    pAt, pAb, pBt, pBb = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)
                sD2[dbase + bA * 32 + lane] = wA
            else:
                sD2[dbase + bA * 32 + lane] = (
                    (cc * fvA) if coreA else (d2A if bandA else Float32(0.0))
                )
        if actB:
            if const_expr(FUSE_BAND):
                wB = (cc * fvB) if coreB else Float32(0.0)
                if bandB:
                    bfvB = cute.exp2(hm1 * lxB + bm1 * lomB, approx=True, ftz=True)
                    gt = (pAt + pBt) if useB else pAt
                    gb = (pAb + pBb) if useB else pAb
                    wB = gt * _bandgeo(d2B, cd, cdsq, inv_delta, k6) + gb * (lmabc * bfvB)
                    kc = kc + 1
                    pAt, pAb, pBt, pBb = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)
                sD2[dbase + bB * 32 + lane] = wB
            else:
                sD2[dbase + bB * 32 + lane] = (
                    (cc * fvB) if coreB else (d2B if bandB else Float32(0.0))
                )
        if const_expr(FUSE_BAND == False):  # noqa: E712
            bandb = bandb | (lowA if bandA else Int32(0)) | (lowB if bandB else Int32(0))

    if const_expr(FUSE_BAND == False):  # noqa: E712
        while cute.arch.vote_any_sync(bandb != 0):
            act = bandb != 0
            lowb = bandb & (0 - bandb)
            bandb = bandb ^ lowb
            bp = cute.arch.bfind(lowb).to(Int32)
            bp = bp if act else Int32(0)
            if act:
                d2 = sD2[dbase + bp * 32 + lane]
                fv = _band_factor(d2, ic1sq, half_alpha, hm1, bm1)
                gt = (pAt + pBt) if useB else pAt
                gb = (pAb + pBb) if useB else pAb
                sD2[dbase + bp * 32 + lane] = gt * _bandgeo(d2, cd, cdsq, inv_delta, k6) + gb * (
                    lmabc * fv
                )
                kc = kc + 1
                if bandb != 0:
                    pAt, pAb, pBt, pBb = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)

    G0 = None
    T10 = None
    T11 = None
    T12 = None
    Q00 = None
    Q01 = None
    Q02 = None
    Q11 = None
    Q12 = None
    Q22 = None
    for t0 in cutlass.range_constexpr(K0N):
        for t1 in cutlass.range_constexpr(K1N):
            s0 = None
            s1 = None
            s2 = None
            for t2 in cutlass.range_constexpr(K2N):
                b = (t0 * K1N + t1) * K2N + t2
                w = sD2[dbase + b * 32 + lane]
                s0 = _acc(s0, 1, w)
                s1 = _acc(s1, t2, w)
                if const_expr(K2N > 2):
                    s2 = _acc(s2, t2 * t2, w)
            G0 = _acc(G0, 1, s0)
            T10 = _acc(T10, t0, s0)
            T11 = _acc(T11, t1, s0)
            T12 = _acc(T12, 1, s1)
            if const_expr(K0N > 2):
                Q00 = _acc(Q00, t0 * t0, s0)
            Q01 = _acc(Q01, t0 * t1, s0)
            Q02 = _acc(Q02, t0, s1)
            if const_expr(K1N > 2):
                Q11 = _acc(Q11, t1 * t1, s0)
            Q12 = _acc(Q12, t1, s1)
            if const_expr(K2N > 2):
                Q22 = _acc(Q22, 1, s2)
    if const_expr(K0N <= 2):
        Q00 = T10
    if const_expr(K1N <= 2):
        Q11 = T11
    if const_expr(K2N <= 2):
        Q22 = T12
    return (_z(G0), _z(T10), _z(T11), _z(T12), _z(Q00), _z(Q01), _z(Q02), _z(Q11), _z(Q12), _z(Q22))


@cute.jit
def _sample_params(
    mCell,
    mInv,
    mPbc,
    mAmask,
    mSid,
    c1,
    alpha,
    beta,
    mm,
    delta,
    N,
    sPar,
    lane,
    lv0,
    v00,
    v01,
    v02,
    v10,
    v11,
    v12,
    v20,
    v21,
    v22,
    pb0,
    pb1,
    pb2,
    cv,
):
    """One warp: the sample cell (first live atom, as the oracle), the shift box and the chain constants, written to the CTA's shared parameter block."""
    a0 = Int32(-1)
    bal = cute.arch.vote_ballot_sync(lv0)
    if bal != 0:
        a0 = cute.arch.bfind(bal & (0 - bal)).to(Int32)
    base = Int32(32)
    while (a0 < 0) & (base < N):
        k = base + lane
        ks = k if k < N else Int32(0)
        lv = (k < N) & (mAmask[ks] != 0) & (mSid[ks] >= 0)
        bal = cute.arch.vote_ballot_sync(lv)
        if bal != 0:
            lowb = bal & (0 - bal)
            a0 = base + cute.arch.bfind(lowb).to(Int32)
        base = base + 32
    a0 = a0 if a0 >= 0 else Int32(0)
    if a0 != 0:
        l9 = lane if lane < 9 else Int32(0)
        v00 = mInv[a0 * 9 + 0]
        v01 = mInv[a0 * 9 + 1]
        v02 = mInv[a0 * 9 + 2]
        v10 = mInv[a0 * 9 + 3]
        v11 = mInv[a0 * 9 + 4]
        v12 = mInv[a0 * 9 + 5]
        v20 = mInv[a0 * 9 + 6]
        v21 = mInv[a0 * 9 + 7]
        v22 = mInv[a0 * 9 + 8]
        pb0 = mPbc[a0 * 3 + 0]
        pb1 = mPbc[a0 * 3 + 1]
        pb2 = mPbc[a0 * 3 + 2]
        cv = mCell[a0 * 9 + l9]
    cd = c1 - delta
    half_alpha = alpha * 0.5
    inv_delta = 1.0 / delta
    m2hi = mm * LOG2E_HI
    m2lo = cute.math.fma(mm, Float32(LOG2E_HI), -m2hi) + mm * LOG2E_LO
    ic1sq = 1.0 / (c1 * c1)
    q0 = c1 * cute.sqrt(v00 * v00 + v10 * v10 + v20 * v20)
    q1 = c1 * cute.sqrt(v01 * v01 + v11 * v11 + v21 * v21)
    q2 = c1 * cute.sqrt(v02 * v02 + v12 * v12 + v22 * v22)
    nb0 = (cute.ceil(q0) + 1.0) if pb0 > 0.5 else Float32(0.0)
    nb1 = (cute.ceil(q1) + 1.0) if pb1 > 0.5 else Float32(0.0)
    nb2 = (cute.ceil(q2) + 1.0) if pb2 > 0.5 else Float32(0.0)
    R0 = q0 + FRAC_EPS
    R1 = q1 + FRAC_EPS
    R2 = q2 + FRAC_EPS
    K0 = cute.arch.fmin(cute.floor(2.0 * R0) + 1.0, 2.0 * nb0 + 1.0).to(Int32)
    K1 = cute.arch.fmin(cute.floor(2.0 * R1) + 1.0, 2.0 * nb1 + 1.0).to(Int32)
    K2 = cute.arch.fmin(cute.floor(2.0 * R2) + 1.0, 2.0 * nb2 + 1.0).to(Int32)
    NR = K0 * K1
    W2 = K2 if K2 < 32 else Int32(32)
    NS2 = (K2 + 31) // 32
    RC = 32 // W2
    RC = RC if NS2 == 1 else Int32(1)
    NWIN = ((NR + RC - 1) // RC) * NS2
    vid = Int32(-1)
    for kv in cutlass.range_constexpr(len(FULL_VARIANTS)):
        vid = (
            Int32(kv)
            if (K0 == FULL_VARIANTS[kv][0])
            & (K1 == FULL_VARIANTS[kv][1])
            & (K2 == FULL_VARIANTS[kv][2])
            else vid
        )
    if lane < 9:
        sPar[P_A + lane] = cv
    if lane == 0:
        sPar[P_V + 0] = v00
        sPar[P_V + 1] = v01
        sPar[P_V + 2] = v02
        sPar[P_V + 3] = v10
        sPar[P_V + 4] = v11
        sPar[P_V + 5] = v12
        sPar[P_V + 6] = v20
        sPar[P_V + 7] = v21
        sPar[P_V + 8] = v22
        sPar[P_NB + 0] = nb0
        sPar[P_NB + 1] = nb1
        sPar[P_NB + 2] = nb2
        sPar[P_R + 0] = R0
        sPar[P_R + 1] = R1
        sPar[P_R + 2] = R2
        sPar[P_K + 0] = K0.to(Float32)
        sPar[P_K + 1] = K1.to(Float32)
        sPar[P_K + 2] = K2.to(Float32)
        sPar[P_C1SQ] = c1 * c1
        sPar[P_CDSQ] = cd * cd
        sPar[P_CD] = cd
        sPar[P_IC1SQ] = ic1sq
        sPar[P_HALPHA] = half_alpha
        sPar[P_BETA] = beta
        sPar[P_HM1] = half_alpha - 1.0
        sPar[P_BM1] = beta - 1.0
        sPar[P_M2HI] = m2hi
        sPar[P_M2LO] = m2lo
        sPar[P_LMABC] = ((m2hi * alpha) * beta) * ic1sq
        sPar[P_INVD] = inv_delta
        sPar[P_K6] = -6.0 * inv_delta
        sPar[P_NR] = NR.to(Float32)
        sPar[P_W2] = W2.to(Float32)
        sPar[P_NS2] = NS2.to(Float32)
        sPar[P_RC] = RC.to(Float32)
        sPar[P_INVW2] = 1.0 / W2.to(Float32)
        sPar[P_INVK1] = 1.0 / K1.to(Float32)
        sPar[P_VID] = vid.to(Float32)
        sPar[P_NWIN] = NWIN.to(Float32)
        sPar[P_L0] = cute.math.log2(ic1sq)


@cute.jit
def _mom_img(w, ft0, ft1, ft2, G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22):
    """t-space moments of one image with runtime offsets t."""
    h0 = w * ft0
    h1 = w * ft1
    h2 = w * ft2
    return (
        G0 + w,
        T10 + h0,
        T11 + h1,
        T12 + h2,
        Q00 + h0 * ft0,
        Q01 + h0 * ft1,
        Q02 + h0 * ft2,
        Q11 + h1 * ft1,
        Q12 + h1 * ft2,
        Q22 + h2 * ft2,
    )


@cute.jit
def _count_band(
    il,
    w0,
    w1,
    sRowX,
    sRowS,
    cpx,
    cpy,
    cpz,
    cfx,
    cfy,
    cfz,
    col_live,
    csid,
    diag,
    lane,
    rbase,
    R0,
    R1,
    R2,
    nb0,
    nb1,
    nb2,
    a0x,
    a0y,
    a0z,
    a1x,
    a1y,
    a1z,
    a2x,
    a2y,
    a2z,
    NS2,
    RC,
    K1,
    K2,
    NR,
    c1sq,
    cdsq,
):
    """Band images of the pair (row il, this lane's column) in the shift windows [w0, w1) (warp-uniform loop)."""
    sid_i = sRowS[il]
    valid = (sid_i >= 0) & col_live & (csid == sid_i) & ((diag == False) | (lane >= rbase + il))  # noqa: E712
    rx = sRowX[il * 8 + 0] - cpx
    ry = sRowX[il * 8 + 1] - cpy
    rz = sRowX[il * 8 + 2] - cpz
    lo0, lo1, lo2, cn0, cn1, cn2, nonempty, r0x, r0y, r0z = _frame(
        sRowX[il * 8 + 3] - cfx,
        sRowX[il * 8 + 4] - cfy,
        sRowX[il * 8 + 5] - cfz,
        rx,
        ry,
        rz,
        R0,
        R1,
        R2,
        nb0,
        nb1,
        nb2,
        a0x,
        a0y,
        a0z,
        a1x,
        a1y,
        a1z,
        a2x,
        a2y,
        a2z,
        valid,
    )
    cnt = Int32(0)
    if cute.arch.vote_any_sync(nonempty):
        for wi in cutlass.range(w0, w1, unroll=1):
            rq = wi // NS2
            seg = wi - rq * NS2
            rho0 = rq * RC
            t0r = rho0 // K1
            t1r = rho0 - t0r * K1
            t2s = seg * 32
            t2sf = t2s.to(Float32)
            wl = K2 - t2s
            wl = wl if wl < 32 else Int32(32)
            nrr = NR - rho0
            nrr = nrr if nrr < RC else RC
            for rr in cutlass.range(nrr, unroll=1):
                ft0 = t0r.to(Float32)
                ft1 = t1r.to(Float32)
                t1r = t1r + 1
                if t1r == K1:
                    t1r = Int32(0)
                    t0r = t0r + 1
                rowok = nonempty & (ft0 <= cn0) & (ft1 <= cn1)
                if cute.arch.vote_any_sync(rowok):
                    vx = r0x - ft0 * a0x - ft1 * a1x - t2sf * a2x
                    vy = r0y - ft0 * a0y - ft1 * a1y - t2sf * a2y
                    vz = r0z - ft0 * a0z - ft1 * a1z - t2sf * a2z
                    ft2 = t2sf
                    for u in cutlass.range(wl, unroll=1):
                        d2 = vx * vx + (vy * vy + vz * vz)
                        bnd = rowok & (ft2 <= cn2) & (d2 < c1sq) & (d2 > cdsq)
                        cnt = cnt + (Int32(1) if bnd else Int32(0))
                        vx = vx - a2x
                        vy = vy - a2y
                        vz = vz - a2z
                        ft2 = ft2 + 1.0
    return cnt


@cute.jit
def _stage_window_quad(
    wi,
    active,
    count_band: cutlass.Constexpr,
    sD2,
    dbase,
    lane,
    nonempty,
    cn0,
    cn1,
    cn2,
    r0x,
    r0y,
    r0z,
    a0x,
    a0y,
    a0z,
    a1x,
    a1y,
    a1z,
    a2x,
    a2y,
    a2z,
    a2sq,
    NS2,
    RC,
    K1,
    K2,
    NR,
    W2,
    c1sq,
    cdsq,
):
    """Stage one <=32-candidate window once and return its inside mask and band count."""
    rq = wi // NS2
    seg = wi - rq * NS2
    rho0 = rq * RC
    t0r = rho0 // K1
    t1r = rho0 - t0r * K1
    t2s = seg * 32
    t2sf = t2s.to(Float32)
    wl = K2 - t2s
    wl = wl if wl < 32 else Int32(32)
    msk = Int32(0)
    bcnt = Int32(0)
    nrr = NR - rho0
    nrr = nrr if nrr < RC else RC
    live = nonempty & active
    for rr in cutlass.range(nrr, unroll=1):
        ft0 = t0r.to(Float32)
        ft1 = t1r.to(Float32)
        t1r = t1r + 1
        if t1r == K1:
            t1r = Int32(0)
            t0r = t0r + 1
        rowok = live & (ft0 <= cn0) & (ft1 <= cn1)
        if cute.arch.vote_any_sync(rowok):
            qx = r0x - ft0 * a0x - ft1 * a1x
            qy = r0y - ft0 * a0y - ft1 * a1y
            qz = r0z - ft0 * a0z - ft1 * a1z
            q2 = qx * qx + (qy * qy + qz * qz)
            qa2 = qx * a2x + (qy * a2y + qz * a2z)
            qa2x2 = qa2 + qa2
            ft2 = t2sf
            bb = rr * W2
            for u in cutlass.range(wl, unroll=1):
                d2 = q2 - ft2 * qa2x2 + (ft2 * ft2) * a2sq
                ins = rowok & (ft2 <= cn2) & (d2 < c1sq)
                if ins:
                    sD2[dbase + (bb + u) * 32 + lane] = d2
                    msk = msk | (Int32(1) << (bb + u))
                if const_expr(count_band):
                    bcnt = bcnt + (Int32(1) if ins & (d2 > cdsq) else Int32(0))
                ft2 = ft2 + 1.0
    return msk, bcnt, rho0.to(Float32), t2sf


@cute.jit
def _eval_staged_window(
    msk,
    rho0f,
    t2sf,
    sD2,
    dbase,
    lane,
    invW2,
    W2f,
    invK1,
    K1f,
    Cp,
    ic1sq,
    half_alpha,
    beta,
    hm1,
    bm1,
    m2hi,
    cdsq,
    c1sq,
    cc,
    useB,
    cd,
    inv_delta,
    k6,
    lmabc,
    kc,
    estA,
    eenB,
    qtA,
    qbA,
    qtB,
    qbB,
    mDt,
    mDb,
    CAPE1,
    G0,
    T10,
    T11,
    T12,
    Q00,
    Q01,
    Q02,
    Q11,
    Q12,
    Q22,
):
    """Evaluate a window already staged by _stage_window_quad, consuming band entries from ``kc`` in bit order."""
    while cute.arch.vote_any_sync(msk != 0):
        actA = msk != 0
        lowA = msk & (0 - msk)
        msk = msk ^ lowA
        actB = msk != 0
        lowB = msk & (0 - msk)
        msk = msk ^ lowB
        bA = cute.arch.bfind(lowA).to(Int32)
        bB = cute.arch.bfind(lowB).to(Int32)
        d2A = c1sq
        d2B = c1sq
        if actA:
            d2A = sD2[dbase + bA * 32 + lane]
        if actB:
            d2B = sD2[dbase + bB * 32 + lane]
        t0A, t1A, t2A = _decode(bA, actA, rho0f, t2sf, invW2, W2f, invK1, K1f)
        t0B, t1B, t2B = _decode(bB, actB, rho0f, t2sf, invW2, W2f, invK1, K1f)
        coreA, bandA, fvA, lxA, lomA = _chain_lean(
            d2A, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
        )
        coreB, bandB, fvB, lxB, lomB = _chain_lean(
            d2B, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
        )
        wA = (cc * fvA) if coreA else Float32(0.0)
        wB = (cc * fvB) if coreB else Float32(0.0)
        if cute.arch.vote_any_sync(bandA | bandB):
            if bandA:
                fvA = cute.exp2(hm1 * lxA + bm1 * lomA, approx=True, ftz=True)
                gt = (qtA + qtB) if useB else qtA
                gb = (qbA + qbB) if useB else qbA
                wA = gt * _bandgeo(d2A, cd, cdsq, inv_delta, k6) + gb * (lmabc * fvA)
                kc = kc + 1
                qtA, qbA, qtB, qbB = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)
            if bandB:
                fvB = cute.exp2(hm1 * lxB + bm1 * lomB, approx=True, ftz=True)
                gt = (qtA + qtB) if useB else qtA
                gb = (qbA + qbB) if useB else qbA
                wB = gt * _bandgeo(d2B, cd, cdsq, inv_delta, k6) + gb * (lmabc * fvB)
                kc = kc + 1
                qtA, qbA, qtB, qbB = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)
        h0 = wA * t0A
        h1 = wA * t1A
        h2 = wA * t2A
        k0 = wB * t0B
        k1 = wB * t1B
        k2 = wB * t2B
        G0 = G0 + (wA + wB)
        T10 = T10 + (h0 + k0)
        T11 = T11 + (h1 + k1)
        T12 = T12 + (h2 + k2)
        Q00 = Q00 + (h0 * t0A + k0 * t0B)
        Q01 = Q01 + (h0 * t1A + k0 * t1B)
        Q02 = Q02 + (h0 * t2A + k0 * t2B)
        Q11 = Q11 + (h1 * t1A + k1 * t1B)
        Q12 = Q12 + (h1 * t2A + k1 * t2B)
        Q22 = Q22 + (h2 * t2A + k2 * t2B)
    return (G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22, kc, qtA, qbA, qtB, qbB)


@cute.kernel
def _blk_kernel(
    mPos: cute.Tensor,
    mCell: cute.Tensor,
    mInv: cute.Tensor,
    mPbc: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPrm: cute.Tensor,
    mRowptr: cute.Tensor,
    mTcols: cute.Tensor,
    mLb: cute.Tensor,
    mEoff: cute.Tensor,
    mEpair: cute.Tensor,
    mCnt: cute.Tensor,
    mDlb: cute.Tensor,
    mDt: cute.Tensor,
    mDb: cute.Tensor,
    mPI: cute.Tensor,
    mPJ: cute.Tensor,
    mPC: cute.Tensor,
    N: Int32,
    CAPT: Int32,
    CAPE: Int32,
    delta: Float32,
    G: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    S: cutlass.Constexpr,
):
    NT = NW * 32
    tidx, _, _ = cute.arch.thread_idx()
    bx, g, sz = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    gdc_launch_dependents()

    smem = cutlass.utils.SmemAllocator()
    RPC = 32 // G
    RPW = RPC if RPC > NW else NW
    LK = NT // (RPC * 32)
    LK = 1 if LK < 1 else (32 if LK > 32 else LK)
    OLA = RPC * 33
    OB = 2 * RPC * 33
    OLB = 3 * RPC * 33
    sSA = smem.allocate_tensor(Int32, cute.make_layout((RPC * 32,)), byte_alignment=16)
    sEB = smem.allocate_tensor(Int32, cute.make_layout((32 * RPC,)), byte_alignment=16)
    sF = smem.allocate_tensor(Float32, cute.make_layout((RPC * 132,)), byte_alignment=16)
    sRowX = smem.allocate_tensor(Float32, cute.make_layout((RPC * 8,)), byte_alignment=16)
    sRowS = smem.allocate_tensor(Int32, cute.make_layout((RPC,)), byte_alignment=16)
    sD2 = smem.allocate_tensor(Float32, cute.make_layout((NW * 1024,)), byte_alignment=16)
    sCol = smem.allocate_tensor(Float32, cute.make_layout((NW * 96,)), byte_alignment=16)
    sCell = smem.allocate_tensor(Float32, cute.make_layout((NW * 9,)), byte_alignment=16)
    sTile = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout((8 * NW,)), byte_alignment=16)
    sBC = smem.allocate_tensor(Int32, cute.make_layout((NW * 32,)), byte_alignment=16)
    sRowP = smem.allocate_tensor(Float32, cute.make_layout((RPW * 3,)), byte_alignment=16)
    sPar = smem.allocate_tensor(Float32, cute.make_layout((NPAR,)), byte_alignment=16)

    Jf = cute.floor((cute.sqrt(8.0 * bx.to(Float32) + 1.0) - 1.0) * 0.5)
    J = Jf.to(Int32)
    J = J - 1 if J * (J + 1) // 2 > bx else J
    J = J + 1 if (J + 1) * (J + 2) // 2 <= bx else J
    ii = bx - J * (J + 1) // 2
    diag = ii == J
    rbase = g * RPC

    nnz = mCnt[0]
    aA = ii // 4
    aB = J // 4
    T = (N + CT - 1) // CT
    TRt = (N + RT - 1) // RT
    CAPE1 = CAPE - 1
    tA = aA * T + J
    tB = aB * T + ii
    tA = tA if tA < CAPT else CAPT - 1
    tB = tB if tB < CAPT else CAPT - 1
    eA0 = mEoff[tA].to(Int32)
    eA1 = mEoff[tA + 1].to(Int32)
    eB0 = mEoff[tB].to(Int32)
    eB1 = mEoff[tB + 1].to(Int32)
    rowA0 = (ii % 4) * 32 + rbase
    rowB0 = (J % 4) * 32
    NPT = (32 * RPC + NT - 1) // NT
    nst = 32 * RPC
    vA = []
    vB = []
    for k in cutlass.range_constexpr(NPT):
        x = tidx + k * NT
        xs = x if x < nst else Int32(0)
        qa = (tA * RT + rowA0) * CT + xs
        jl = xs // RPC
        ilr = xs - jl * RPC
        qb = (tB * RT + rowB0 + jl) * CT + rbase + ilr
        vA.append((mDlb[qa], mLb[qa]))
        vB.append((mDlb[qb], mLb[qb]))
    ia = ii * CT + rbase + tidx
    ias = ia if (tidx < RPC) & (ia < N) else Int32(0)
    rpx = mPos[ias * 3 + 0]
    rpy = mPos[ias * 3 + 1]
    rpz = mPos[ias * 3 + 2]
    rsid = mSid[ias]
    rlive = (tidx < RPC) & (ia < N) & (mAmask[ias] != 0) & (rsid >= 0)
    j = J * CT + lane
    cin = j < N
    js = j if cin else Int32(0)
    cpx = mPos[js * 3 + 0]
    cpy = mPos[js * 3 + 1]
    cpz = mPos[js * 3 + 2]
    csid = mSid[js]
    col_live = cin & (mAmask[js] != 0) & (csid >= 0)
    c1 = mPrm[0]
    alpha = mPrm[1]
    beta = mPrm[2]
    mm = mPrm[3]
    ks0 = lane if lane < N else Int32(0)
    lv0 = (lane < N) & (mAmask[ks0] != 0) & (mSid[ks0] >= 0)
    l9 = lane if lane < 9 else Int32(0)
    i00 = mInv[0]
    i01 = mInv[1]
    i02 = mInv[2]
    i10 = mInv[3]
    i11 = mInv[4]
    i12 = mInv[5]
    i20 = mInv[6]
    i21 = mInv[7]
    i22 = mInv[8]
    pc0 = mPbc[0]
    pc1 = mPbc[1]
    pc2 = mPbc[2]
    cv0 = mCell[l9]
    for k in cutlass.range(tidx, RPC * 32, NT, unroll=1):
        sSA[k] = Int32(0)
    for k in cutlass.range(tidx, 32 * RPC, NT, unroll=1):
        sEB[k] = Int32(0)

    dense = nnz == TRt * T
    if dense == False:  # noqa: E712
        lim = nnz if nnz < CAPT else CAPT
        rpA0 = mRowptr[aA]
        rpA1 = mRowptr[aA + 1]
        rpA1 = rpA1 if rpA1 < lim else lim
        rpB0 = mRowptr[aB]
        rpB1 = mRowptr[aB + 1]
        rpB1 = rpB1 if rpB1 < lim else lim
        if tidx == 0:
            sTile[0] = Int32(-1)
            sTile[1] = Int32(-1)
        cute.arch.sync_threads()
        for k in cutlass.range(rpA0 + tidx, rpA1, NT, unroll=1):
            if mTcols[k] == J:
                sTile[0] = k
        for k in cutlass.range(rpB0 + tidx, rpB1, NT, unroll=1):
            if mTcols[k] == ii:
                sTile[1] = k
        cute.arch.sync_threads()
        tA = sTile[0]
        tB = sTile[1]
        tAc = tA if tA >= 0 else Int32(0)
        tBc = tB if tB >= 0 else Int32(0)
        eA0 = mEoff[tAc].to(Int32)
        eA1 = mEoff[tAc + 1].to(Int32)
        eB0 = mEoff[tBc].to(Int32)
        eB1 = mEoff[tBc + 1].to(Int32)

    if (tA < 0) | (tB < 0):
        for k in cutlass.range(tidx, RPC * 3, NT, unroll=1):
            mPI[((bx * S + sz) * 32 + rbase) * 3 + k] = Float32(0.0)
        for k in cutlass.range(tidx, 96, NT, unroll=1):
            mPJ[((bx * G + g) * S + sz) * 96 + k] = Float32(0.0)
        if tidx < 9:
            mPC[((bx * G + g) * S + sz) * 9 + tidx] = Float32(0.0)
    else:
        if dense:
            for k in cutlass.range_constexpr(NPT):
                x = tidx + k * NT
                if x < nst:
                    jl = x // RPC
                    ilr = x - jl * RPC
                    xa33 = x + (x >> 5)
                    sF[xa33] = vA[k][0]
                    sF[OLA + xa33] = vA[k][1]
                    sF[OB + ilr * 33 + jl] = vB[k][0]
                    sF[OLB + ilr * 33 + jl] = vB[k][1]
        else:
            for k in cutlass.range_constexpr(NPT):
                x = tidx + k * NT
                if x < nst:
                    qa = (tA * RT + rowA0) * CT + x
                    jl = x // RPC
                    ilr = x - jl * RPC
                    qb = (tB * RT + rowB0 + jl) * CT + rbase + ilr
                    xa33 = x + (x >> 5)
                    sF[xa33] = mDlb[qa]
                    sF[OLA + xa33] = mLb[qa]
                    sF[OB + ilr * 33 + jl] = mDlb[qb]
                    sF[OLB + ilr * 33 + jl] = mLb[qb]
        eA1 = eA1 if eA1 < CAPE else CAPE
        eA0 = eA0 if eA0 < eA1 else eA1
        eB1 = eB1 if eB1 < CAPE else CAPE
        eB0 = eB0 if eB0 < eB1 else eB1
        bBinary = (eB1 - eB0) > (RPC * 32 * 32)
        sA0 = eA0
        sA1 = eA1
        sB0 = eB0
        sB1 = eB0 if bBinary else eB1
        spanA = sA1 - sA0
        spanB = sB1 - sB0
        spanM = spanA if spanA > spanB else spanB
        if spanM > SCAN_U * NT:
            sA0, sA1, sB0, sB1 = _probe_brackets(
                mEpair,
                sA0,
                sA1,
                rowA0 * 32,
                (rowA0 + RPC) * 32,
                sB0,
                sB1,
                rowB0 * 32,
                (rowB0 + 32) * 32,
                sCnt,
                tidx,
                warp,
                lane,
                CAPE1,
                NW,
            )
        else:
            cute.arch.sync_threads()
        _scan_runs(
            mEpair,
            sA0,
            sA1,
            rowA0,
            RPC,
            sB0,
            sB1,
            rowB0,
            rbase,
            sSA,
            sEB,
            tidx,
            lane,
            CAPE1,
            NT,
            SCAN_U,
        )
        if bBinary:
            if (CAPE > PROBE_CAPE_MIN) & ((eB1 - eB0) > PROBE_SPAN):
                _runs_kary_probe(mEpair, eB0, eB1, rowB0, rbase, RPC, sEB, sD2, tidx, lane, NT, LK)
            else:
                _runs_kary(mEpair, eB0, eB1, rowB0, rbase, RPC, sEB, tidx, lane, NT, LK)

        if warp == 0:
            _sample_params(
                mCell,
                mInv,
                mPbc,
                mAmask,
                mSid,
                c1,
                alpha,
                beta,
                mm,
                delta,
                N,
                sPar,
                lane,
                lv0,
                i00,
                i01,
                i02,
                i10,
                i11,
                i12,
                i20,
                i21,
                i22,
                pc0,
                pc1,
                pc2,
                cv0,
            )
        cute.arch.sync_threads()
        if tidx < RPC:
            pv00 = sPar[P_V + 0]
            pv01 = sPar[P_V + 1]
            pv02 = sPar[P_V + 2]
            pv10 = sPar[P_V + 3]
            pv11 = sPar[P_V + 4]
            pv12 = sPar[P_V + 5]
            pv20 = sPar[P_V + 6]
            pv21 = sPar[P_V + 7]
            pv22 = sPar[P_V + 8]
            sRowX[tidx * 8 + 0] = rpx
            sRowX[tidx * 8 + 1] = rpy
            sRowX[tidx * 8 + 2] = rpz
            sRowX[tidx * 8 + 3] = rpx * pv00 + rpy * pv10 + rpz * pv20
            sRowX[tidx * 8 + 4] = rpx * pv01 + rpy * pv11 + rpz * pv21
            sRowX[tidx * 8 + 5] = rpx * pv02 + rpy * pv12 + rpz * pv22
            sRowS[tidx] = rsid if rlive else Int32(-2)
        cute.arch.sync_threads()
        a0x = sPar[P_A + 0]
        a0y = sPar[P_A + 1]
        a0z = sPar[P_A + 2]
        a1x = sPar[P_A + 3]
        a1y = sPar[P_A + 4]
        a1z = sPar[P_A + 5]
        a2x = sPar[P_A + 6]
        a2y = sPar[P_A + 7]
        a2z = sPar[P_A + 8]
        v00 = sPar[P_V + 0]
        v01 = sPar[P_V + 1]
        v02 = sPar[P_V + 2]
        v10 = sPar[P_V + 3]
        v11 = sPar[P_V + 4]
        v12 = sPar[P_V + 5]
        v20 = sPar[P_V + 6]
        v21 = sPar[P_V + 7]
        v22 = sPar[P_V + 8]
        nb0 = sPar[P_NB + 0]
        nb1 = sPar[P_NB + 1]
        nb2 = sPar[P_NB + 2]
        R0 = sPar[P_R + 0]
        R1 = sPar[P_R + 1]
        R2 = sPar[P_R + 2]
        K0f = sPar[P_K + 0]
        K1f = sPar[P_K + 1]
        K2f = sPar[P_K + 2]
        c1sq = sPar[P_C1SQ]
        cdsq = sPar[P_CDSQ]
        cd = sPar[P_CD]
        ic1sq = sPar[P_IC1SQ]
        half_alpha = sPar[P_HALPHA]
        beta = sPar[P_BETA]
        hm1 = sPar[P_HM1]
        bm1 = sPar[P_BM1]
        m2hi = sPar[P_M2HI]
        m2lo = sPar[P_M2LO]
        lmabc = sPar[P_LMABC]
        inv_delta = sPar[P_INVD]
        k6 = sPar[P_K6]
        NR = sPar[P_NR].to(Int32)
        W2f = sPar[P_W2]
        NS2 = sPar[P_NS2].to(Int32)
        RC = sPar[P_RC].to(Int32)
        invW2 = sPar[P_INVW2]
        invK1 = sPar[P_INVK1]
        vid = sPar[P_VID].to(Int32)
        NWIN = sPar[P_NWIN].to(Int32)
        L0 = sPar[P_L0]
        hl0 = half_alpha * L0
        hmL0 = hm1 * L0
        compact23 = ((vid == 1) & (R0 < 0.8) & (R1 < 0.8) & (R2 < 0.8)) | (
            (vid == 2) & (R0 < 1.2) & (R1 < 1.2) & (R2 < 1.2)
        )
        K1 = K1f.to(Int32)
        K2 = K2f.to(Int32)
        W2 = W2f.to(Int32)
        cfx = cpx * v00 + cpy * v10 + cpz * v20
        cfy = cpx * v01 + cpy * v11 + cpz * v21
        cfz = cpx * v02 + cpy * v12 + cpz * v22

        cg0 = Float32(0.0)
        cg1 = Float32(0.0)
        cg2 = Float32(0.0)
        D00 = Float32(0.0)
        D01 = Float32(0.0)
        D02 = Float32(0.0)
        D10 = Float32(0.0)
        D11 = Float32(0.0)
        D12 = Float32(0.0)
        D20 = Float32(0.0)
        D21 = Float32(0.0)
        D22 = Float32(0.0)
        S00 = Float32(0.0)
        S01 = Float32(0.0)
        S02 = Float32(0.0)
        S11 = Float32(0.0)
        S12 = Float32(0.0)
        S22 = Float32(0.0)
        dbase = warp * 1024
        Se = S if vid < 0 else 1
        dead = sz >= Se
        W0 = (sz * NWIN) // Se
        W1 = ((sz + 1) * NWIN) // Se
        W0 = Int32(0) if dead else W0
        W1 = Int32(0) if dead else W1
        if W0 > 0:
            for il in cutlass.range(0, RPC, unroll=1):
                cnt = _count_band(
                    il,
                    (warp * W0) // NW,
                    ((warp + 1) * W0) // NW,
                    sRowX,
                    sRowS,
                    cpx,
                    cpy,
                    cpz,
                    cfx,
                    cfy,
                    cfz,
                    col_live,
                    csid,
                    diag,
                    lane,
                    rbase,
                    R0,
                    R1,
                    R2,
                    nb0,
                    nb1,
                    nb2,
                    a0x,
                    a0y,
                    a0z,
                    a1x,
                    a1y,
                    a1z,
                    a2x,
                    a2y,
                    a2z,
                    NS2,
                    RC,
                    K1,
                    K2,
                    NR,
                    c1sq,
                    cdsq,
                )
                sD2[(il * NW + warp) * 32 + lane] = cnt.to(Float32)
            cute.arch.sync_threads()
            for x in cutlass.range(tidx, RPC * 32, NT, unroll=1):
                ilx = x // 32
                lx_ = x - ilx * 32
                cb = Float32(0.0)
                for w in cutlass.range_constexpr(NW):
                    cb = cb + sD2[(ilx * NW + w) * 32 + lx_]
                cbi = cb.to(Int32)
                sSA[x] = sSA[x] + cbi
                eo = _ebidx(ilx, lx_)
                sEB[eo] = sEB[eo] - cbi
            cute.arch.sync_threads()
        NWc = W1 - W0
        Sd = Int32(1)
        if RPC < NW:
            Sd = NW // RPC
            Sd = Sd if Sd < NWc else NWc
            Sd = Sd if Sd > 1 else Int32(1)
        sc = warp % Sd
        qw = warp // Sd
        NWq = NW // Sd
        qs = qw if qw < NWq else RPC
        qs = RPC if dead else qs
        wlo = W0 + (sc * NWc) // Sd
        whi = W0 + ((sc + 1) * NWc) // Sd

        if vid == 0:
            qtA = Float32(0.0)
            qbA = Float32(0.0)
            qtB = Float32(0.0)
            qbB = Float32(0.0)
            if qs < RPC:
                qtA, qbA, qtB, qbB = _bandld(
                    Int32(0), sSA[qs * 32 + lane], sEB[_ebidx(qs, lane)], mDt, mDb, CAPE1
                )
            for il in cutlass.range(qs, RPC, NWq, unroll=2):
                i = ii * CT + rbase + il
                sid_i = sRowS[il]
                selfp = i == j
                valid = (
                    (sid_i >= 0)
                    & col_live
                    & (csid == sid_i)
                    & ((diag == False) | (lane >= rbase + il))  # noqa: E712
                )  # noqa: E712
                useB = valid & (selfp == False)  # noqa: E712
                loc = il * 32 + lane
                lob = il * 33 + lane
                dlA = sF[lob]
                lbA = sF[OLA + lob]
                dlB = sF[OB + lob]
                lbB = sF[OLB + lob]
                hasA = valid & (lbA > -5.0e29)
                hasB = useB & (lbB > -5.0e29)
                lref = lbA if hasA else (lbB if hasB else Float32(0.0))
                ccA = (lmabc * dlA) if hasA else Float32(0.0)
                ccB = Float32(0.0)
                if hasB:
                    ccB = lmabc * dlB * cute.exp2(lref - lbB, approx=True, ftz=True)
                cc = ccA + ccB
                Cp = (m2hi - lref) + m2lo
                rx = sRowX[il * 8 + 0] - cpx
                ry = sRowX[il * 8 + 1] - cpy
                rz = sRowX[il * 8 + 2] - cpz
                f0 = sRowX[il * 8 + 3] - cfx
                f1 = sRowX[il * 8 + 4] - cfy
                f2 = sRowX[il * 8 + 5] - cfz
                lo0 = cute.arch.fmin(cute.arch.fmax(cute.floor(f0 + 0.5), -nb0), nb0)
                lo1 = cute.arch.fmin(cute.arch.fmax(cute.floor(f1 + 0.5), -nb1), nb1)
                lo2 = cute.arch.fmin(cute.arch.fmax(cute.floor(f2 + 0.5), -nb2), nb2)
                r0x = rx - lo0 * a0x - lo1 * a1x - lo2 * a2x
                r0y = ry - lo0 * a0y - lo1 * a1y - lo2 * a2y
                r0z = rz - lo0 * a0z - lo1 * a1z - lo2 * a2z
                ptA = qtA
                pbA = qbA
                ptB = qtB
                pbB = qbB
                iln = il + NWq
                if iln < RPC:
                    qtA, qbA, qtB, qbB = _bandld(
                        Int32(0), sSA[iln * 32 + lane], sEB[_ebidx(iln, lane)], mDt, mDb, CAPE1
                    )
                d2 = r0x * r0x + (r0y * r0y + r0z * r0z)
                d2 = d2 if valid else Float32(1.0e36)
                core, band, fv, lx, lom = _chain_lean(
                    d2, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
                )
                w = (cc * fv) if core else Float32(0.0)
                if band:
                    gt = (ptA + ptB) if useB else ptA
                    gb = (pbA + pbB) if useB else pbA
                    fvb = cute.exp2(hm1 * lx + bm1 * lom, approx=True, ftz=True)
                    w = gt * _bandgeo(d2, cd, cdsq, inv_delta, k6) + gb * (lmabc * fvb)
                gx = w * r0x
                gy = w * r0y
                gz = w * r0z
                D00 = D00 - lo0 * gx
                D01 = D01 - lo0 * gy
                D02 = D02 - lo0 * gz
                D10 = D10 - lo1 * gx
                D11 = D11 - lo1 * gy
                D12 = D12 - lo1 * gz
                D20 = D20 - lo2 * gx
                D21 = D21 - lo2 * gy
                D22 = D22 - lo2 * gz
                gx = Float32(0.0) if selfp else gx
                gy = Float32(0.0) if selfp else gy
                gz = Float32(0.0) if selfp else gz
                cg0 = cg0 - gx
                cg1 = cg1 - gy
                cg2 = cg2 - gz
                sF[lob] = gx
                sF[OLA + lob] = gy
                sF[OB + lob] = gz
        else:
            if const_expr(RPC < NW):
                nqi = (RPC + NWq - 1) // NWq
                for qi in cutlass.range(nqi, unroll=1):
                    il0 = qw + qi * NWq
                    row_active = (qw < NWq) & (il0 < RPC) & (dead == False)  # noqa: E712
                    il = il0 if row_active else Int32(0)
                    i = ii * CT + rbase + il
                    sid_i = sRowS[il]
                    selfp = i == j
                    valid = (
                        row_active
                        & (sid_i >= 0)
                        & col_live
                        & (csid == sid_i)
                        & ((diag == False) | (lane >= rbase + il))  # noqa: E712
                    )  # noqa: E712
                    useB = valid & (selfp == False)  # noqa: E712
                    loc = il * 32 + lane
                    lob = il * 33 + lane
                    dlA = Float32(0.0)
                    lbA = Float32(-1.0e30)
                    dlB = Float32(0.0)
                    lbB = Float32(-1.0e30)
                    if row_active:
                        dlA = sF[lob]
                        lbA = sF[OLA + lob]
                        dlB = sF[OB + lob]
                        lbB = sF[OLB + lob]
                    hasA = valid & (lbA > -5.0e29)
                    hasB = useB & (lbB > -5.0e29)
                    lref = lbA if hasA else (lbB if hasB else Float32(0.0))
                    ccA = (lmabc * dlA) if hasA else Float32(0.0)
                    ccB = Float32(0.0)
                    if hasB:
                        ccB = lmabc * dlB * cute.exp2(lref - lbB, approx=True, ftz=True)
                    cc = ccA + ccB
                    Cp = (m2hi - lref) + m2lo
                    rx = sRowX[il * 8 + 0] - cpx
                    ry = sRowX[il * 8 + 1] - cpy
                    rz = sRowX[il * 8 + 2] - cpz
                    lo0, lo1, lo2, cn0, cn1, cn2, nonempty, r0x, r0y, r0z = _frame(
                        sRowX[il * 8 + 3] - cfx,
                        sRowX[il * 8 + 4] - cfy,
                        sRowX[il * 8 + 5] - cfz,
                        rx,
                        ry,
                        rz,
                        R0,
                        R1,
                        R2,
                        nb0,
                        nb1,
                        nb2,
                        a0x,
                        a0y,
                        a0z,
                        a1x,
                        a1y,
                        a1z,
                        a2x,
                        a2y,
                        a2z,
                        valid,
                    )
                    estA = sSA[loc]
                    eenB = sEB[_ebidx(il, lane)]
                    kc = Int32(0)
                    needm = nonempty & (
                        (lo0 + (K0f - 1.0) > nb0)
                        | (lo1 + (K1f - 1.0) > nb1)
                        | (lo2 + (K2f - 1.0) > nb2)
                    )
                    full = (vid >= 0) & (cute.arch.vote_any_sync(needm) == False)  # noqa: E712
                    any_nonempty = cute.arch.vote_any_sync(nonempty)
                    qtA = Float32(0.0)
                    qbA = Float32(0.0)
                    qtB = Float32(0.0)
                    qbB = Float32(0.0)
                    if Sd == 1:
                        qtA, qbA, qtB, qbB = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)
                    useBox = full & any_nonempty
                    useWin = (full == False) & any_nonempty  # noqa: E712
                    G0 = Float32(0.0)
                    T10 = Float32(0.0)
                    T11 = Float32(0.0)
                    T12 = Float32(0.0)
                    Q00 = Float32(0.0)
                    Q01 = Float32(0.0)
                    Q02 = Float32(0.0)
                    Q11 = Float32(0.0)
                    Q12 = Float32(0.0)
                    Q22 = Float32(0.0)
                    if useBox:
                        fx = r0x if nonempty else Float32(1.0e18)
                        for kvm in cutlass.range_constexpr(len(FULL_VARIANTS) - 1):
                            kv = kvm + 1
                            if vid == kv:
                                KA = FULL_VARIANTS[kv][0]
                                KB = FULL_VARIANTS[kv][1]
                                KC = FULL_VARIANTS[kv][2]
                                bits = Int32(0)
                                if const_expr(KC > 1):
                                    if compact23:
                                        G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22 = (
                                            _box_compact_t(
                                                KA,
                                                KB,
                                                KC,
                                                sD2,
                                                dbase,
                                                lane,
                                                fx,
                                                r0y,
                                                r0z,
                                                a0x,
                                                a0y,
                                                a0z,
                                                a1x,
                                                a1y,
                                                a1z,
                                                a2x,
                                                a2y,
                                                a2z,
                                                cc,
                                                Cp,
                                                c1sq,
                                                cdsq,
                                                ic1sq,
                                                half_alpha,
                                                beta,
                                                hm1,
                                                bm1,
                                                m2hi,
                                                cd,
                                                inv_delta,
                                                k6,
                                                lmabc,
                                                kc,
                                                estA,
                                                eenB,
                                                useB,
                                                qtA,
                                                qbA,
                                                qtB,
                                                qbB,
                                                mDt,
                                                mDb,
                                                CAPE1,
                                                G != 8,
                                            )
                                        )
                                        bits = Int32(0)
                                    else:
                                        G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22, bits = (
                                            _box_full(
                                                KA,
                                                KB,
                                                KC,
                                                fx,
                                                r0y,
                                                r0z,
                                                a0x,
                                                a0y,
                                                a0z,
                                                a1x,
                                                a1y,
                                                a1z,
                                                a2x,
                                                a2y,
                                                a2z,
                                                cc,
                                                Cp + hmL0,
                                                c1sq,
                                                cdsq,
                                                hl0,
                                                half_alpha,
                                                beta,
                                                hm1,
                                                bm1,
                                                m2hi,
                                            )
                                        )
                                else:
                                    G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22, bits = (
                                        _box_full(
                                            KA,
                                            KB,
                                            KC,
                                            fx,
                                            r0y,
                                            r0z,
                                            a0x,
                                            a0y,
                                            a0z,
                                            a1x,
                                            a1y,
                                            a1z,
                                            a2x,
                                            a2y,
                                            a2z,
                                            cc,
                                            Cp + hmL0,
                                            c1sq,
                                            cdsq,
                                            hl0,
                                            half_alpha,
                                            beta,
                                            hm1,
                                            bm1,
                                            m2hi,
                                        )
                                    )
                                while cute.arch.vote_any_sync(bits != 0):
                                    act = bits != 0
                                    lowb = bits & (0 - bits)
                                    bits = bits ^ lowb
                                    bp = cute.arch.bfind(lowb).to(Int32)
                                    bp = bp if act else Int32(0)
                                    bq0 = (bp * ((4096 + KB * KC - 1) // (KB * KC))) >> 12
                                    brm = bp - bq0 * (KB * KC)
                                    bq1 = (brm * ((4096 + KC - 1) // KC)) >> 12
                                    bq2 = brm - bq1 * KC
                                    ft0 = bq0.to(Float32)
                                    ft1 = bq1.to(Float32)
                                    ft2 = bq2.to(Float32)
                                    vx = r0x - ft0 * a0x - ft1 * a1x - ft2 * a2x
                                    vy = r0y - ft0 * a0y - ft1 * a1y - ft2 * a2y
                                    vz = r0z - ft0 * a0z - ft1 * a1z - ft2 * a2z
                                    d2 = vx * vx + (vy * vy + vz * vz)
                                    d2 = d2 if act else c1sq
                                    w = Float32(0.0)
                                    if act:
                                        fv = _band_factor(d2, ic1sq, half_alpha, hm1, bm1)
                                        gt = (qtA + qtB) if useB else qtA
                                        gb = (qbA + qbB) if useB else qbA
                                        w = gt * _bandgeo(d2, cd, cdsq, inv_delta, k6) + gb * (
                                            lmabc * fv
                                        )
                                        kc = kc + 1
                                        if bits != 0:
                                            qtA, qbA, qtB, qbB = _bandld(
                                                kc, estA, eenB, mDt, mDb, CAPE1
                                            )
                                    G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22 = _mom_img(
                                        w,
                                        ft0,
                                        ft1,
                                        ft2,
                                        G0,
                                        T10,
                                        T11,
                                        T12,
                                        Q00,
                                        Q01,
                                        Q02,
                                        Q11,
                                        Q12,
                                        Q22,
                                    )
                    if Sd == 1:
                        if useWin:
                            a2sq = Float32(0.0)
                            if const_expr(G != 8):
                                a2sq = a2x * a2x + (a2y * a2y + a2z * a2z)
                            for wi in cutlass.range(wlo, whi, unroll=1):
                                rq = wi // NS2
                                seg = wi - rq * NS2
                                rho0 = rq * RC
                                t0r = rho0 // K1
                                t1r = rho0 - t0r * K1
                                t2s = seg * 32
                                t2sf = t2s.to(Float32)
                                wl = K2 - t2s
                                wl = wl if wl < 32 else Int32(32)
                                msk = Int32(0)
                                nrr = NR - rho0
                                nrr = nrr if nrr < RC else RC
                                for rr in cutlass.range(nrr, unroll=1):
                                    ft0 = t0r.to(Float32)
                                    ft1 = t1r.to(Float32)
                                    t1r = t1r + 1
                                    if t1r == K1:
                                        t1r = Int32(0)
                                        t0r = t0r + 1
                                    rowok = nonempty & (ft0 <= cn0) & (ft1 <= cn1)
                                    if cute.arch.vote_any_sync(rowok):
                                        if const_expr(G == 8):
                                            vx = r0x - ft0 * a0x - ft1 * a1x - t2sf * a2x
                                            vy = r0y - ft0 * a0y - ft1 * a1y - t2sf * a2y
                                            vz = r0z - ft0 * a0z - ft1 * a1z - t2sf * a2z
                                        else:
                                            qx = r0x - ft0 * a0x - ft1 * a1x
                                            qy = r0y - ft0 * a0y - ft1 * a1y
                                            qz = r0z - ft0 * a0z - ft1 * a1z
                                            q2 = qx * qx + (qy * qy + qz * qz)
                                            qa2 = qx * a2x + (qy * a2y + qz * a2z)
                                            qa2x2 = qa2 + qa2
                                        ft2 = t2sf
                                        bb = rr * W2
                                        for u in cutlass.range(wl, unroll=1):
                                            if const_expr(G == 8):
                                                d2 = vx * vx + (vy * vy + vz * vz)
                                            else:
                                                d2 = q2 - ft2 * qa2x2 + (ft2 * ft2) * a2sq
                                            ins = rowok & (ft2 <= cn2) & (d2 < c1sq)
                                            if ins:
                                                sD2[dbase + (bb + u) * 32 + lane] = d2
                                                msk = msk | (Int32(1) << (bb + u))
                                            if const_expr(G == 8):
                                                vx = vx - a2x
                                                vy = vy - a2y
                                                vz = vz - a2z
                                            ft2 = ft2 + 1.0
                                rho0f = rho0.to(Float32)
                                while cute.arch.vote_any_sync(msk != 0):
                                    actA = msk != 0
                                    lowA = msk & (0 - msk)
                                    msk = msk ^ lowA
                                    actB = msk != 0
                                    lowB = msk & (0 - msk)
                                    msk = msk ^ lowB
                                    bA = cute.arch.bfind(lowA).to(Int32)
                                    bB = cute.arch.bfind(lowB).to(Int32)
                                    d2A = c1sq
                                    d2B = c1sq
                                    if actA:
                                        d2A = sD2[dbase + bA * 32 + lane]
                                    if actB:
                                        d2B = sD2[dbase + bB * 32 + lane]
                                    t0A, t1A, t2A = _decode(
                                        bA, actA, rho0f, t2sf, invW2, W2f, invK1, K1f
                                    )
                                    t0B, t1B, t2B = _decode(
                                        bB, actB, rho0f, t2sf, invW2, W2f, invK1, K1f
                                    )
                                    coreA, bandA, fvA, lxA, lomA = _chain_lean(
                                        d2A, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
                                    )
                                    coreB, bandB, fvB, lxB, lomB = _chain_lean(
                                        d2B, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
                                    )
                                    wA = (cc * fvA) if coreA else Float32(0.0)
                                    wB = (cc * fvB) if coreB else Float32(0.0)
                                    if cute.arch.vote_any_sync(bandA | bandB):
                                        if bandA:
                                            fvA = cute.exp2(
                                                hm1 * lxA + bm1 * lomA, approx=True, ftz=True
                                            )
                                            gt = (qtA + qtB) if useB else qtA
                                            gb = (qbA + qbB) if useB else qbA
                                            wA = gt * _bandgeo(
                                                d2A, cd, cdsq, inv_delta, k6
                                            ) + gb * (lmabc * fvA)
                                            kc = kc + 1
                                            qtA, qbA, qtB, qbB = _bandld(
                                                kc, estA, eenB, mDt, mDb, CAPE1
                                            )
                                        if bandB:
                                            fvB = cute.exp2(
                                                hm1 * lxB + bm1 * lomB, approx=True, ftz=True
                                            )
                                            gt = (qtA + qtB) if useB else qtA
                                            gb = (qbA + qbB) if useB else qbA
                                            wB = gt * _bandgeo(
                                                d2B, cd, cdsq, inv_delta, k6
                                            ) + gb * (lmabc * fvB)
                                            kc = kc + 1
                                            qtA, qbA, qtB, qbB = _bandld(
                                                kc, estA, eenB, mDt, mDb, CAPE1
                                            )
                                    h0 = wA * t0A
                                    h1 = wA * t1A
                                    h2 = wA * t2A
                                    k0 = wB * t0B
                                    k1 = wB * t1B
                                    k2 = wB * t2B
                                    G0 = G0 + (wA + wB)
                                    T10 = T10 + (h0 + k0)
                                    T11 = T11 + (h1 + k1)
                                    T12 = T12 + (h2 + k2)
                                    Q00 = Q00 + (h0 * t0A + k0 * t0B)
                                    Q01 = Q01 + (h0 * t1A + k0 * t1B)
                                    Q02 = Q02 + (h0 * t2A + k0 * t2B)
                                    Q11 = Q11 + (h1 * t1A + k1 * t1B)
                                    Q12 = Q12 + (h1 * t2A + k1 * t2B)
                                    Q22 = Q22 + (h2 * t2A + k2 * t2B)
                    else:
                        a2sq = a2x * a2x + (a2y * a2y + a2z * a2z)
                        kbase = Int32(0)
                        ngroup = (NWc + Sd - 1) // Sd
                        for wg in cutlass.range(ngroup, unroll=1):
                            wi0 = W0 + wg * Sd + sc
                            wi_live = row_active & useWin & (wi0 < W1)
                            wi = wi0 if wi0 < W1 else W0
                            msk, bcnt, rho0f, t2sf = _stage_window_quad(
                                wi,
                                wi_live,
                                True,
                                sD2,
                                dbase,
                                lane,
                                nonempty,
                                cn0,
                                cn1,
                                cn2,
                                r0x,
                                r0y,
                                r0z,
                                a0x,
                                a0y,
                                a0z,
                                a1x,
                                a1y,
                                a1z,
                                a2x,
                                a2y,
                                a2z,
                                a2sq,
                                NS2,
                                RC,
                                K1,
                                K2,
                                NR,
                                W2,
                                c1sq,
                                cdsq,
                            )
                            sBC[warp * 32 + lane] = bcnt
                            cute.arch.sync_threads()
                            prefix = Int32(0)
                            gtotal = Int32(0)
                            wbase = warp - sc
                            for s2 in cutlass.range(Sd, unroll=1):
                                wr = wbase + s2
                                wrs = wr if wr < NW else warp
                                bc = sBC[wrs * 32 + lane]
                                bc = bc if wr < NW else Int32(0)
                                prefix = prefix + (bc if s2 < sc else Int32(0))
                                gtotal = gtotal + bc
                            kc = kbase + prefix
                            qtA, qbA, qtB, qbB = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)
                            (
                                G0,
                                T10,
                                T11,
                                T12,
                                Q00,
                                Q01,
                                Q02,
                                Q11,
                                Q12,
                                Q22,
                                kc,
                                qtA,
                                qbA,
                                qtB,
                                qbB,
                            ) = _eval_staged_window(
                                msk,
                                rho0f,
                                t2sf,
                                sD2,
                                dbase,
                                lane,
                                invW2,
                                W2f,
                                invK1,
                                K1f,
                                Cp,
                                ic1sq,
                                half_alpha,
                                beta,
                                hm1,
                                bm1,
                                m2hi,
                                cdsq,
                                c1sq,
                                cc,
                                useB,
                                cd,
                                inv_delta,
                                k6,
                                lmabc,
                                kc,
                                estA,
                                eenB,
                                qtA,
                                qbA,
                                qtB,
                                qbB,
                                mDt,
                                mDb,
                                CAPE1,
                                G0,
                                T10,
                                T11,
                                T12,
                                Q00,
                                Q01,
                                Q02,
                                Q11,
                                Q12,
                                Q22,
                            )
                            kbase = kbase + gtotal
                            cute.arch.sync_threads()
                    gx = G0 * r0x - (T10 * a0x + T11 * a1x + T12 * a2x)
                    gy = G0 * r0y - (T10 * a0y + T11 * a1y + T12 * a2y)
                    gz = G0 * r0z - (T10 * a0z + T11 * a1z + T12 * a2z)
                    D00 = D00 - (lo0 * gx + T10 * r0x)
                    D01 = D01 - (lo0 * gy + T10 * r0y)
                    D02 = D02 - (lo0 * gz + T10 * r0z)
                    D10 = D10 - (lo1 * gx + T11 * r0x)
                    D11 = D11 - (lo1 * gy + T11 * r0y)
                    D12 = D12 - (lo1 * gz + T11 * r0z)
                    D20 = D20 - (lo2 * gx + T12 * r0x)
                    D21 = D21 - (lo2 * gy + T12 * r0y)
                    D22 = D22 - (lo2 * gz + T12 * r0z)
                    S00 = S00 + Q00
                    S01 = S01 + Q01
                    S02 = S02 + Q02
                    S11 = S11 + Q11
                    S12 = S12 + Q12
                    S22 = S22 + Q22
                    gx = Float32(0.0) if selfp else gx
                    gy = Float32(0.0) if selfp else gy
                    gz = Float32(0.0) if selfp else gz
                    cg0 = cg0 - gx
                    cg1 = cg1 - gy
                    cg2 = cg2 - gz
                    if (Sd == 1) & row_active:
                        sF[lob] = gx
                        sF[OLA + lob] = gy
                        sF[OB + lob] = gz
                    else:
                        for o in cutlass.range_constexpr(5):
                            gx = gx + cute.arch.shuffle_sync_bfly(gx, offset=16 >> o)
                            gy = gy + cute.arch.shuffle_sync_bfly(gy, offset=16 >> o)
                            gz = gz + cute.arch.shuffle_sync_bfly(gz, offset=16 >> o)
                        if (lane == 0) & row_active:
                            sRowP[(il * Sd + sc) * 3 + 0] = gx
                            sRowP[(il * Sd + sc) * 3 + 1] = gy
                            sRowP[(il * Sd + sc) * 3 + 2] = gz

            else:
                for il in cutlass.range(qs, RPC, NWq, unroll=1):
                    i = ii * CT + rbase + il
                    sid_i = sRowS[il]
                    selfp = i == j
                    valid = (
                        (sid_i >= 0)
                        & col_live
                        & (csid == sid_i)
                        & ((diag == False) | (lane >= rbase + il))  # noqa: E712
                    )  # noqa: E712
                    useB = valid & (selfp == False)  # noqa: E712
                    loc = il * 32 + lane
                    lob = il * 33 + lane
                    dlA = sF[lob]
                    lbA = sF[OLA + lob]
                    dlB = sF[OB + lob]
                    lbB = sF[OLB + lob]
                    hasA = valid & (lbA > -5.0e29)
                    hasB = useB & (lbB > -5.0e29)
                    lref = lbA if hasA else (lbB if hasB else Float32(0.0))
                    ccA = (lmabc * dlA) if hasA else Float32(0.0)
                    ccB = Float32(0.0)
                    if hasB:
                        ccB = lmabc * dlB * cute.exp2(lref - lbB, approx=True, ftz=True)
                    cc = ccA + ccB
                    Cp = (m2hi - lref) + m2lo
                    rx = sRowX[il * 8 + 0] - cpx
                    ry = sRowX[il * 8 + 1] - cpy
                    rz = sRowX[il * 8 + 2] - cpz
                    lo0, lo1, lo2, cn0, cn1, cn2, nonempty, r0x, r0y, r0z = _frame(
                        sRowX[il * 8 + 3] - cfx,
                        sRowX[il * 8 + 4] - cfy,
                        sRowX[il * 8 + 5] - cfz,
                        rx,
                        ry,
                        rz,
                        R0,
                        R1,
                        R2,
                        nb0,
                        nb1,
                        nb2,
                        a0x,
                        a0y,
                        a0z,
                        a1x,
                        a1y,
                        a1z,
                        a2x,
                        a2y,
                        a2z,
                        valid,
                    )
                    estA = sSA[loc]
                    eenB = sEB[_ebidx(il, lane)]
                    kc = Int32(0)
                    if Sd > 1:
                        for s2 in cutlass.range(sc, unroll=1):
                            kc = kc + sBC[(il * Sd + s2) * 32 + lane]
                    needm = nonempty & (
                        (lo0 + (K0f - 1.0) > nb0)
                        | (lo1 + (K1f - 1.0) > nb1)
                        | (lo2 + (K2f - 1.0) > nb2)
                    )
                    full = (vid >= 0) & (cute.arch.vote_any_sync(needm) == False)  # noqa: E712
                    any_nonempty = cute.arch.vote_any_sync(nonempty)
                    qtA, qbA, qtB, qbB = _bandld(kc, estA, eenB, mDt, mDb, CAPE1)
                    useBox = full & any_nonempty
                    useWin = (full == False) & any_nonempty  # noqa: E712
                    G0 = Float32(0.0)
                    T10 = Float32(0.0)
                    T11 = Float32(0.0)
                    T12 = Float32(0.0)
                    Q00 = Float32(0.0)
                    Q01 = Float32(0.0)
                    Q02 = Float32(0.0)
                    Q11 = Float32(0.0)
                    Q12 = Float32(0.0)
                    Q22 = Float32(0.0)
                    if useBox:
                        fx = r0x if nonempty else Float32(1.0e18)
                        for kvm in cutlass.range_constexpr(len(FULL_VARIANTS) - 1):
                            kv = kvm + 1
                            if vid == kv:
                                KA = FULL_VARIANTS[kv][0]
                                KB = FULL_VARIANTS[kv][1]
                                KC = FULL_VARIANTS[kv][2]
                                bits = Int32(0)
                                if const_expr(KC > 1):
                                    if compact23:
                                        G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22 = (
                                            _box_compact_t(
                                                KA,
                                                KB,
                                                KC,
                                                sD2,
                                                dbase,
                                                lane,
                                                fx,
                                                r0y,
                                                r0z,
                                                a0x,
                                                a0y,
                                                a0z,
                                                a1x,
                                                a1y,
                                                a1z,
                                                a2x,
                                                a2y,
                                                a2z,
                                                cc,
                                                Cp,
                                                c1sq,
                                                cdsq,
                                                ic1sq,
                                                half_alpha,
                                                beta,
                                                hm1,
                                                bm1,
                                                m2hi,
                                                cd,
                                                inv_delta,
                                                k6,
                                                lmabc,
                                                kc,
                                                estA,
                                                eenB,
                                                useB,
                                                qtA,
                                                qbA,
                                                qtB,
                                                qbB,
                                                mDt,
                                                mDb,
                                                CAPE1,
                                                G != 8,
                                            )
                                        )
                                        bits = Int32(0)
                                    else:
                                        G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22, bits = (
                                            _box_full(
                                                KA,
                                                KB,
                                                KC,
                                                fx,
                                                r0y,
                                                r0z,
                                                a0x,
                                                a0y,
                                                a0z,
                                                a1x,
                                                a1y,
                                                a1z,
                                                a2x,
                                                a2y,
                                                a2z,
                                                cc,
                                                Cp + hmL0,
                                                c1sq,
                                                cdsq,
                                                hl0,
                                                half_alpha,
                                                beta,
                                                hm1,
                                                bm1,
                                                m2hi,
                                            )
                                        )
                                else:
                                    G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22, bits = (
                                        _box_full(
                                            KA,
                                            KB,
                                            KC,
                                            fx,
                                            r0y,
                                            r0z,
                                            a0x,
                                            a0y,
                                            a0z,
                                            a1x,
                                            a1y,
                                            a1z,
                                            a2x,
                                            a2y,
                                            a2z,
                                            cc,
                                            Cp + hmL0,
                                            c1sq,
                                            cdsq,
                                            hl0,
                                            half_alpha,
                                            beta,
                                            hm1,
                                            bm1,
                                            m2hi,
                                        )
                                    )
                                while cute.arch.vote_any_sync(bits != 0):
                                    act = bits != 0
                                    lowb = bits & (0 - bits)
                                    bits = bits ^ lowb
                                    bp = cute.arch.bfind(lowb).to(Int32)
                                    bp = bp if act else Int32(0)
                                    bq0 = (bp * ((4096 + KB * KC - 1) // (KB * KC))) >> 12
                                    brm = bp - bq0 * (KB * KC)
                                    bq1 = (brm * ((4096 + KC - 1) // KC)) >> 12
                                    bq2 = brm - bq1 * KC
                                    ft0 = bq0.to(Float32)
                                    ft1 = bq1.to(Float32)
                                    ft2 = bq2.to(Float32)
                                    vx = r0x - ft0 * a0x - ft1 * a1x - ft2 * a2x
                                    vy = r0y - ft0 * a0y - ft1 * a1y - ft2 * a2y
                                    vz = r0z - ft0 * a0z - ft1 * a1z - ft2 * a2z
                                    d2 = vx * vx + (vy * vy + vz * vz)
                                    d2 = d2 if act else c1sq
                                    w = Float32(0.0)
                                    if act:
                                        fv = _band_factor(d2, ic1sq, half_alpha, hm1, bm1)
                                        gt = (qtA + qtB) if useB else qtA
                                        gb = (qbA + qbB) if useB else qbA
                                        w = gt * _bandgeo(d2, cd, cdsq, inv_delta, k6) + gb * (
                                            lmabc * fv
                                        )
                                        kc = kc + 1
                                        if bits != 0:
                                            qtA, qbA, qtB, qbB = _bandld(
                                                kc, estA, eenB, mDt, mDb, CAPE1
                                            )
                                    G0, T10, T11, T12, Q00, Q01, Q02, Q11, Q12, Q22 = _mom_img(
                                        w,
                                        ft0,
                                        ft1,
                                        ft2,
                                        G0,
                                        T10,
                                        T11,
                                        T12,
                                        Q00,
                                        Q01,
                                        Q02,
                                        Q11,
                                        Q12,
                                        Q22,
                                    )
                    if useWin:
                        a2sq = Float32(0.0)
                        if const_expr(G != 8):
                            a2sq = a2x * a2x + (a2y * a2y + a2z * a2z)
                        for wi in cutlass.range(wlo, whi, unroll=1):
                            rq = wi // NS2
                            seg = wi - rq * NS2
                            rho0 = rq * RC
                            t0r = rho0 // K1
                            t1r = rho0 - t0r * K1
                            t2s = seg * 32
                            t2sf = t2s.to(Float32)
                            wl = K2 - t2s
                            wl = wl if wl < 32 else Int32(32)
                            msk = Int32(0)
                            nrr = NR - rho0
                            nrr = nrr if nrr < RC else RC
                            for rr in cutlass.range(nrr, unroll=1):
                                ft0 = t0r.to(Float32)
                                ft1 = t1r.to(Float32)
                                t1r = t1r + 1
                                if t1r == K1:
                                    t1r = Int32(0)
                                    t0r = t0r + 1
                                rowok = nonempty & (ft0 <= cn0) & (ft1 <= cn1)
                                if cute.arch.vote_any_sync(rowok):
                                    if const_expr(G == 8):
                                        vx = r0x - ft0 * a0x - ft1 * a1x - t2sf * a2x
                                        vy = r0y - ft0 * a0y - ft1 * a1y - t2sf * a2y
                                        vz = r0z - ft0 * a0z - ft1 * a1z - t2sf * a2z
                                    else:
                                        qx = r0x - ft0 * a0x - ft1 * a1x
                                        qy = r0y - ft0 * a0y - ft1 * a1y
                                        qz = r0z - ft0 * a0z - ft1 * a1z
                                        q2 = qx * qx + (qy * qy + qz * qz)
                                        qa2 = qx * a2x + (qy * a2y + qz * a2z)
                                        qa2x2 = qa2 + qa2
                                    ft2 = t2sf
                                    bb = rr * W2
                                    for u in cutlass.range(wl, unroll=1):
                                        if const_expr(G == 8):
                                            d2 = vx * vx + (vy * vy + vz * vz)
                                        else:
                                            d2 = q2 - ft2 * qa2x2 + (ft2 * ft2) * a2sq
                                        ins = rowok & (ft2 <= cn2) & (d2 < c1sq)
                                        if ins:
                                            sD2[dbase + (bb + u) * 32 + lane] = d2
                                            msk = msk | (Int32(1) << (bb + u))
                                        if const_expr(G == 8):
                                            vx = vx - a2x
                                            vy = vy - a2y
                                            vz = vz - a2z
                                        ft2 = ft2 + 1.0
                            rho0f = rho0.to(Float32)
                            while cute.arch.vote_any_sync(msk != 0):
                                actA = msk != 0
                                lowA = msk & (0 - msk)
                                msk = msk ^ lowA
                                actB = msk != 0
                                lowB = msk & (0 - msk)
                                msk = msk ^ lowB
                                bA = cute.arch.bfind(lowA).to(Int32)
                                bB = cute.arch.bfind(lowB).to(Int32)
                                d2A = c1sq
                                d2B = c1sq
                                if actA:
                                    d2A = sD2[dbase + bA * 32 + lane]
                                if actB:
                                    d2B = sD2[dbase + bB * 32 + lane]
                                t0A, t1A, t2A = _decode(
                                    bA, actA, rho0f, t2sf, invW2, W2f, invK1, K1f
                                )
                                t0B, t1B, t2B = _decode(
                                    bB, actB, rho0f, t2sf, invW2, W2f, invK1, K1f
                                )
                                coreA, bandA, fvA, lxA, lomA = _chain_lean(
                                    d2A, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
                                )
                                coreB, bandB, fvB, lxB, lomB = _chain_lean(
                                    d2B, Cp, ic1sq, half_alpha, beta, hm1, bm1, m2hi, cdsq, c1sq
                                )
                                wA = (cc * fvA) if coreA else Float32(0.0)
                                wB = (cc * fvB) if coreB else Float32(0.0)
                                if cute.arch.vote_any_sync(bandA | bandB):
                                    if bandA:
                                        fvA = cute.exp2(
                                            hm1 * lxA + bm1 * lomA, approx=True, ftz=True
                                        )
                                        gt = (qtA + qtB) if useB else qtA
                                        gb = (qbA + qbB) if useB else qbA
                                        wA = gt * _bandgeo(d2A, cd, cdsq, inv_delta, k6) + gb * (
                                            lmabc * fvA
                                        )
                                        kc = kc + 1
                                        qtA, qbA, qtB, qbB = _bandld(
                                            kc, estA, eenB, mDt, mDb, CAPE1
                                        )
                                    if bandB:
                                        fvB = cute.exp2(
                                            hm1 * lxB + bm1 * lomB, approx=True, ftz=True
                                        )
                                        gt = (qtA + qtB) if useB else qtA
                                        gb = (qbA + qbB) if useB else qbA
                                        wB = gt * _bandgeo(d2B, cd, cdsq, inv_delta, k6) + gb * (
                                            lmabc * fvB
                                        )
                                        kc = kc + 1
                                        qtA, qbA, qtB, qbB = _bandld(
                                            kc, estA, eenB, mDt, mDb, CAPE1
                                        )
                                h0 = wA * t0A
                                h1 = wA * t1A
                                h2 = wA * t2A
                                k0 = wB * t0B
                                k1 = wB * t1B
                                k2 = wB * t2B
                                G0 = G0 + (wA + wB)
                                T10 = T10 + (h0 + k0)
                                T11 = T11 + (h1 + k1)
                                T12 = T12 + (h2 + k2)
                                Q00 = Q00 + (h0 * t0A + k0 * t0B)
                                Q01 = Q01 + (h0 * t1A + k0 * t1B)
                                Q02 = Q02 + (h0 * t2A + k0 * t2B)
                                Q11 = Q11 + (h1 * t1A + k1 * t1B)
                                Q12 = Q12 + (h1 * t2A + k1 * t2B)
                                Q22 = Q22 + (h2 * t2A + k2 * t2B)
                    gx = G0 * r0x - (T10 * a0x + T11 * a1x + T12 * a2x)
                    gy = G0 * r0y - (T10 * a0y + T11 * a1y + T12 * a2y)
                    gz = G0 * r0z - (T10 * a0z + T11 * a1z + T12 * a2z)
                    D00 = D00 - (lo0 * gx + T10 * r0x)
                    D01 = D01 - (lo0 * gy + T10 * r0y)
                    D02 = D02 - (lo0 * gz + T10 * r0z)
                    D10 = D10 - (lo1 * gx + T11 * r0x)
                    D11 = D11 - (lo1 * gy + T11 * r0y)
                    D12 = D12 - (lo1 * gz + T11 * r0z)
                    D20 = D20 - (lo2 * gx + T12 * r0x)
                    D21 = D21 - (lo2 * gy + T12 * r0y)
                    D22 = D22 - (lo2 * gz + T12 * r0z)
                    S00 = S00 + Q00
                    S01 = S01 + Q01
                    S02 = S02 + Q02
                    S11 = S11 + Q11
                    S12 = S12 + Q12
                    S22 = S22 + Q22
                    gx = Float32(0.0) if selfp else gx
                    gy = Float32(0.0) if selfp else gy
                    gz = Float32(0.0) if selfp else gz
                    cg0 = cg0 - gx
                    cg1 = cg1 - gy
                    cg2 = cg2 - gz
                    if Sd == 1:
                        sF[lob] = gx
                        sF[OLA + lob] = gy
                        sF[OB + lob] = gz
                    else:
                        for o in cutlass.range_constexpr(5):
                            gx = gx + cute.arch.shuffle_sync_bfly(gx, offset=16 >> o)
                            gy = gy + cute.arch.shuffle_sync_bfly(gy, offset=16 >> o)
                            gz = gz + cute.arch.shuffle_sync_bfly(gz, offset=16 >> o)
                        if lane == 0:
                            sRowP[(il * Sd + sc) * 3 + 0] = gx
                            sRowP[(il * Sd + sc) * 3 + 1] = gy
                            sRowP[(il * Sd + sc) * 3 + 2] = gz

        sCol[(warp * 32 + lane) * 3 + 0] = cg0
        sCol[(warp * 32 + lane) * 3 + 1] = cg1
        sCol[(warp * 32 + lane) * 3 + 2] = cg2
        dv = [
            D00 + (S00 * a0x + S01 * a1x + S02 * a2x),
            D01 + (S00 * a0y + S01 * a1y + S02 * a2y),
            D02 + (S00 * a0z + S01 * a1z + S02 * a2z),
            D10 + (S01 * a0x + S11 * a1x + S12 * a2x),
            D11 + (S01 * a0y + S11 * a1y + S12 * a2y),
            D12 + (S01 * a0z + S11 * a1z + S12 * a2z),
            D20 + (S02 * a0x + S12 * a1x + S22 * a2x),
            D21 + (S02 * a0y + S12 * a1y + S22 * a2y),
            D22 + (S02 * a0z + S12 * a1z + S22 * a2z),
        ]
        for o in cutlass.range_constexpr(5):
            dv = [v + cute.arch.shuffle_sync_bfly(v, offset=16 >> o) for v in dv]
        if lane == 0:
            for qq in cutlass.range_constexpr(9):
                sCell[warp * 9 + qq] = dv[qq]
        cute.arch.sync_threads()
        if Sd == 1:
            for x in cutlass.range(tidx, RPC * 3, NT, unroll=1):
                cx = x // RPC
                ilx = x - cx * RPC
                ob = x * 33
                vals = [sF[ob + ln] for ln in range(32)]
                for lev in cutlass.range_constexpr(5):
                    vals = [vals[2 * q] + vals[2 * q + 1] for q in range(16 >> lev)]
                mPI[((bx * S + sz) * 32 + rbase + ilx) * 3 + cx] = Float32(0.0) if dead else vals[0]
        else:
            for x in cutlass.range(tidx, RPC * 3, NT, unroll=1):
                ilx = x // 3
                cx = x - ilx * 3
                s = Float32(0.0)
                for s2 in cutlass.range(Sd, unroll=1):
                    s = s + sRowP[(ilx * Sd + s2) * 3 + cx]
                mPI[((bx * S + sz) * 32 + rbase) * 3 + x] = Float32(0.0) if dead else s
        if tidx < 96:
            s = Float32(0.0)
            for w in cutlass.range_constexpr(NW):
                s = s + sCol[w * 96 + tidx]
            mPJ[((bx * G + g) * S + sz) * 96 + tidx] = s
        if tidx < 9:
            s = Float32(0.0)
            for w in cutlass.range_constexpr(NW):
                s = s + sCell[w * 9 + tidx]
            mPC[((bx * G + g) * S + sz) * 9 + tidx] = s


@cute.kernel
def _reduce_kernel(
    mPI: cute.Tensor,
    mPJ: cute.Tensor,
    mPC: cute.Tensor,
    mDpos: cute.Tensor,
    mDcell: cute.Tensor,
    N: Int32,
    T: Int32,
    G: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    S: cutlass.Constexpr,
):
    """Block K < T: the 32 atoms of tile K; warp s sums the I-side partials of the blocks (K, J), J = s mod NS, and the J-side partials of the blocks (I, K), I = s mod NS; the NS slices are combined in order."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdc_wait()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(Float32, cute.make_layout((NS * 32 * 3,)), byte_alignment=16)
    if bidx < T:
        K = bidx
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        for x in cutlass.range(warp, (T - K) * S, NS, unroll=4):
            Jb = K + x // S
            o = (((Jb * (Jb + 1) // 2 + K) * S + x % S) * 32 + lane) * 3
            s0 = s0 + mPI[o + 0]
            s1 = s1 + mPI[o + 1]
            s2 = s2 + mPI[o + 2]
        GT = (K + 1) * G * S
        kb = K * (K + 1) // 2
        for x in cutlass.range(warp, GT, NS, unroll=8):
            o = ((kb * G * S + x) * 32 + lane) * 3
            s0 = s0 + mPJ[o + 0]
            s1 = s1 + mPJ[o + 1]
            s2 = s2 + mPJ[o + 2]
        sRed[(warp * 32 + lane) * 3 + 0] = s0
        sRed[(warp * 32 + lane) * 3 + 1] = s1
        sRed[(warp * 32 + lane) * 3 + 2] = s2
        cute.arch.sync_threads()
        if tidx < 96:
            s = Float32(0.0)
            for w in cutlass.range_constexpr(NS):
                s = s + sRed[w * 96 + tidx]
            i = K * 32 + tidx // 3
            if i < N:
                mDpos[K * 96 + tidx] = mDpos[K * 96 + tidx] + s
    else:
        q = bidx - T
        tot = (T * (T + 1) // 2) * G * S
        c = Float32(0.0)
        for x in cutlass.range(tidx, tot, NS * 32, unroll=2):
            c = c + mPC[x * 9 + q]
        for o in cutlass.range_constexpr(5):
            c = c + cute.arch.shuffle_sync_bfly(c, offset=16 >> o)
        if lane == 0:
            sRed[warp] = c
        cute.arch.sync_threads()
        if tidx == 0:
            s = Float32(0.0)
            for w in cutlass.range_constexpr(NS):
                s = s + sRed[w]
            mDcell[q] = s


@cute.jit
def _launch(
    mPos: cute.Tensor,
    mCell: cute.Tensor,
    mInv: cute.Tensor,
    mPbc: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPrm: cute.Tensor,
    mRowptr: cute.Tensor,
    mTcols: cute.Tensor,
    mLb: cute.Tensor,
    mEoff: cute.Tensor,
    mEpair: cute.Tensor,
    mCnt: cute.Tensor,
    mDlb: cute.Tensor,
    mDt: cute.Tensor,
    mDb: cute.Tensor,
    mPI: cute.Tensor,
    mPJ: cute.Tensor,
    mPC: cute.Tensor,
    mDpos: cute.Tensor,
    mDcell: cute.Tensor,
    N: Int32,
    T: Int32,
    CAPT: Int32,
    CAPE: Int32,
    delta: Float32,
    stream: cuda.CUstream,
    G: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    MINB: cutlass.Constexpr,
    S: cutlass.Constexpr,
):
    NB = T * (T + 1) // 2
    _blk_kernel(
        mPos,
        mCell,
        mInv,
        mPbc,
        mAmask,
        mSid,
        mPrm,
        mRowptr,
        mTcols,
        mLb,
        mEoff,
        mEpair,
        mCnt,
        mDlb,
        mDt,
        mDb,
        mPI,
        mPJ,
        mPC,
        N,
        CAPT,
        CAPE,
        delta,
        G,
        NW,
        S,
    ).launch(grid=[NB, G, S], block=[NW * 32, 1, 1], stream=stream, min_blocks_per_mp=MINB)
    _reduce_kernel(mPI, mPJ, mPC, mDpos, mDcell, N, T, G, NS, S).launch(
        grid=[T + 9, 1, 1], block=[NS * 32, 1, 1], stream=stream, use_pdl=not NO_PDL
    )


_cache = {}
NW_DEF = 4
NS_DEF = 32
MINB_DEF = 4


def _fake(dtype, align=4):
    n = cute.sym_int()
    return cute.runtime.make_fake_tensor(dtype, (n,), stride=(1,), assumed_align=align)


def _get(G, NW, NS, MINB, S):
    key = (G, NW, NS, MINB, S)
    if key not in _cache:
        f32, i32, i64 = Float32, Int32, Int64
        _cache[key] = cute.compile(
            _launch,
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(i32),
            _fake(i32),
            _fake(f32),
            _fake(i32),
            _fake(i32),
            _fake(f32),
            _fake(i64, 8),
            _fake(i32),
            _fake(i32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(0.5),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            G,
            NW,
            NS,
            MINB,
            S,
            options="--enable-tvm-ffi",
        )
    return _cache[key]


def _groups(nblk, cape):
    """Row groups per unordered tile pair: enough CTAs to fill the GPU."""
    G = 1
    while G < GMAX and nblk * G < 384:
        G *= 2
    if G == 1 and nblk < 600 and cape >= 750000:
        G = 2
    return G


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
    dlb,
    dent_t,
    dent_b,
    dpos,
    dcell,
):
    N = int(pos.shape[1])
    T = (N + CT - 1) // CT
    NB = T * (T + 1) // 2
    CAPT = int(tile_cols.shape[1])
    CAPE = int(ent_pair.shape[1])
    G = _groups(NB, CAPE)
    if NB > 1 and G > 8 and CAPE < 2048 * NB:
        G = 8
    NW = NW_DEF
    MINB = MINB_DEF
    if NB >= 1024 or (NB >= 512 and G >= 2):
        MINB = 5
    S = 1
    if CAPE > 4 * N * N:
        S = max(1, min(4, 296 // (NB * G)))
    if NB == 1:
        NW = 8 if S > 1 else 16
        MINB = 2 if S > 1 else 1
    NS = 16 if NB == 1 else NS_DEF
    dev = pos.device
    pI = torch.empty(NB * S * 96, device=dev, dtype=torch.float32)
    pJ = torch.empty(NB * G * S * 96, device=dev, dtype=torch.float32)
    pC = torch.empty(NB * G * S * 9, device=dev, dtype=torch.float32)
    _get(G, NW, NS, MINB, S)(
        pos.view(-1),
        cell.view(-1),
        inv.view(-1),
        pbc.view(-1),
        amask.view(-1),
        sid.view(-1),
        prm.view(-1),
        tile_rowptr.view(-1),
        tile_cols.view(-1),
        lb.view(-1),
        ent_off.view(-1),
        ent_pair.view(-1),
        counts.view(-1),
        dlb.view(-1),
        dent_t.view(-1),
        dent_b.view(-1),
        pI,
        pJ,
        pC,
        dpos.view(-1),
        dcell.view(-1),
        N,
        T,
        CAPT,
        CAPE,
        float(delta),
    )
