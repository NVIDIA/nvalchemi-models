# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims
from cutlass.runtime import make_fake_stream

M = 128
G = 2
TILE = 128
WARPS = 4
THREADS = 32 * WARPS
REC = 8


from f32x2 import pk_fma, pk_mul, pk_sub, wfmax, wfmin  # noqa: E402

NO_PDL = False
_FORCED_NO_PDL = None


def _set_arch(dev):
    global NO_PDL
    NO_PDL = (
        bool(_FORCED_NO_PDL)
        if _FORCED_NO_PDL is not None
        else torch.cuda.get_device_capability(dev)[0] < 9
    )


@cute.jit
def _gdc_wait():
    if const_expr(not NO_PDL):
        cute.arch.griddepcontrol_wait()


@cute.jit
def _gdc_launch():
    if const_expr(not NO_PDL):
        cute.arch.griddepcontrol_launch_dependents()


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


KSC = math.sqrt(math.log2(math.e) / 2.0)
KSC_H = _f32(KSC)
KSC_L = _f32(KSC - KSC_H)
Z8SQ = 64.0 * KSC * KSC
LN2 = math.log(2.0)
LOG2E = math.log2(math.e)
LOG2E_H = _f32(LOG2E)
LOG2E_L = _f32(LOG2E - LOG2E_H)
LN2_HI = 6.9313812256e-01
LN2_LO = 9.0580006145e-06
LG1, LG2, LG3, LG4 = 0.66666662693, 0.40000972152, 0.28498786688, 0.24279078841
EXPC = [1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5]
WSUP = 8.001
ZB = 126.0 - Z8SQ
ESCL = _f32(2.0**ZB)
ESCI = _f32(2.0**-ZB)
LT = 128
LK_BIG = 4
LK_SMALL = 2
LMINB = 8
LMINB_FEW = 6
NUM_SMS = 148
LRS = 6
T_G = 3 * M + 8
T_E = G * T_G
T_TOT = T_E + G * 8
SMEM = T_TOT * 4 + WARPS * 64 * 4 * 4 + WARPS * 64 * REC * 4 + 256
SMEM_SPLIT = SMEM + WARPS * 16 * 32 * 4
RUNR = 4
KCAP = 512
SMEM_RUN = SMEM + WARPS * KCAP * 4
MINB = 8
MINB_SPLIT = 7
MINB_TINY = 4
MAXB = 148 * MINB
OVERSUB = 3
BOX_MIN_N = 1024


@cute.jit
def gptr(t: cute.Tensor, off):
    return cute.make_ptr(
        t.element_type,
        t.iterator.toint() + off * Int64(t.element_type.width // 8),
        t.memspace,
        assumed_align=4,
    )


@cute.jit
def gptr16(t: cute.Tensor, off):
    return cute.make_ptr(
        t.element_type,
        t.iterator.toint() + off * Int64(t.element_type.width // 8),
        t.memspace,
        assumed_align=16,
    )


@cute.jit
def ldg(t: cute.Tensor, off):
    return gptr(t, off).load()


@cute.jit
def ldg3(t: cute.Tensor, off):
    """Elements off, off + 1, off + 2 (one base address, immediate offsets)."""
    q = gptr(t, off)
    return q.load(), (q + 1).load(), (q + 2).load()


@cute.jit
def warp_min(v: Float32) -> Float32:
    return wfmin(v)


@cute.jit
def warp_max(v: Float32) -> Float32:
    return wfmax(v)


@cute.jit
def warp_imin(v: Int32) -> Int32:
    for i in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync_bfly(v, 1 << i)
        if o < v:
            v = o
    return v


@cute.jit
def warp_imax(v: Int32) -> Int32:
    for i in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync_bfly(v, 1 << i)
        if o > v:
            v = o
    return v


@cute.jit
def two_sum(a: Float32, b: Float32):
    s = a + b
    bp = s - a
    e = (a - (s - bp)) + (b - bp)
    return s, e


@cute.jit
def dist_df(
    x: Float32,
    y: Float32,
    z: Float32,
    xl: Float32,
    yl: Float32,
    zl: Float32,
    tiny: cutlass.Constexpr,
):
    """|(x + xl, y + yl, z + zl)| as a double-float (dh, dl); the squares are rounded products (packed: no contraction) with their exact fma errors."""
    px, py = pk_mul((x, y), (x, y))
    pz, _u = pk_mul((z, z), (z, z))
    ex = cute.math.fma(x, x, -px)
    ey = cute.math.fma(y, y, -py)
    ez = cute.math.fma(z, z, -pz)
    s1, t1 = two_sum(px, py)
    s, t2 = two_sum(s1, pz)
    lo = (t1 + t2) + (ex + ey + ez)
    lo = lo + Float32(2.0) * (x * xl + y * yl + z * zl)
    sh, sl = two_sum(s, lo)
    if const_expr(tiny):
        if sh < Float32(1.0e-30):
            sh = Float32(1.0e-30)
            sl = Float32(0.0)
    r = cute.math.rsqrt(sh, approx=True, ftz=True)
    dh = sh * r
    hr = r * Float32(0.5)
    dh = cute.math.fma(cute.math.fma(-dh, dh, sh), hr, dh)
    dl = (cute.math.fma(-dh, dh, sh) + sl) * hr
    return dh, dl


@cute.jit
def log_acc(x: Float32) -> Float32:
    """ln(x) for normal positive x, < 1 ulp (range reduction to [sqrt(1/2), sqrt(2)), s = f / (2 + f) series)."""
    ix = x.bitcast(Int32) + Int32(0x3F800000 - 0x3F3504F3)
    k = (ix >> 23) - Int32(0x7F)
    m = ((ix & Int32(0x007FFFFF)) + Int32(0x3F3504F3)).bitcast(Float32)
    f = m - Float32(1.0)
    den = Float32(2.0) + f
    r = cute.arch.rcp_approx(den)
    sq = f * r
    sq = cute.math.fma(cute.math.fma(-sq, den, f), r, sq)
    z = sq * sq
    w = z * z
    t1 = w * cute.math.fma(w, Float32(LG4), Float32(LG2))
    t2 = z * cute.math.fma(w, Float32(LG3), Float32(LG1))
    rr = t2 + t1
    hfsq = Float32(0.5) * (f * f)
    dk = Float32(k)
    return ((cute.math.fma(sq, hfsq + rr, dk * Float32(LN2_LO)) - hfsq) + f) + dk * Float32(LN2_HI)


@cute.jit
def one_minus_exp(a: Float32) -> Float32:
    """1 - e^a for a <= 0, < 1 ulp relative: a = n ln2 + r, expm1(r) by its Taylor polynomial, then (1 - 2^n) - 2^n expm1(r) in one fma."""
    a = cute.arch.fmax(a, Float32(-100.0))
    t = cute.math.fma(a, Float32(LOG2E), Float32(12582912.0))
    nf = cute.arch.fmax(t - Float32(12582912.0), Float32(-125.0))
    r = cute.math.fma(-nf, Float32(LN2_HI), a)
    r = cute.math.fma(-nf, Float32(LN2_LO), r)
    pp = Float32(1.0 / 40320.0)
    for cc in cutlass.range_constexpr(6):
        pp = cute.math.fma(pp, r, Float32(EXPC[cc]))
    q = cute.math.fma(r * r, pp, r)
    p2 = ((Int32(nf) + Int32(127)) << 23).bitcast(Float32)
    return cute.math.fma(-p2, q, Float32(1.0) - p2)


@cute.jit
def envelope(
    dh: Float32, dl: Float32, c: Float32, rc: Float32, alpha: Float32, blh: Float32, bll: Float32
) -> Float32:
    """(1 - (d / c)^alpha)^beta for d < c with ~1 ulp relative accuracy: x = d / c in double-float, a = alpha ln x in double-float, 1 - x^alpha = om(a_h) - (1 - om(a_h)) a_l, then 2^(beta log2e ln(1 - x^alpha)) with the product carried in double-float (bl = beta log2e)."""
    xh = dh * rc
    xr = cute.math.fma(-xh, c, dh) + dl
    xl = xr * rc
    xm = cute.arch.fmax(xh, Float32(1.0e-30))
    lh = log_acc(xm)
    ll = xl * cute.arch.rcp_approx(xm)
    ah = alpha * lh
    al = cute.math.fma(alpha, lh, -ah) + alpha * ll
    omh = one_minus_exp(ah)
    om = cute.math.fma(omh - Float32(1.0), al, omh)
    om = cute.arch.fmax(om, Float32(1.0e-30))
    lv = log_acc(om)
    th = blh * lv
    tl = cute.math.fma(blh, lv, -th) + bll * lv
    e = cute.math.exp2(th, approx=True, ftz=True)
    return cute.math.fma(e * tl, Float32(LN2), e)


@cute.jit
def term2(
    ph: Float32,
    pl: Float32,
    e0: Float32,
    e1: Float32,
    e2: Float32,
    e3: Float32,
    tab: cute.Tensor,
    acc: cute.Tensor,
    k: cutlass.Constexpr,
):
    """Terms of centres 32k + l and 32(k + 1) + l (packed f32x2) for one pair record, added into acc blocks k, k+1."""
    uh0, uh1 = pk_sub((ph, ph), (tab[3 * k + 0], tab[3 * k + 3]))
    kh0 = tab[3 * k + 1]
    kh1 = tab[3 * k + 4]
    zl0, zl1 = pk_mul((pl, pl), (kh0, kh1))
    zh0, zh1 = pk_fma((uh0, uh1), (kh0, kh1), (zl0, zl1))
    sh0, sh1 = pk_mul((zh0, zh1), (zh0, zh1))
    ex0 = cute.math.exp2(-sh0, approx=True, ftz=True)
    ex1 = cute.math.exp2(-sh1, approx=True, ftz=True)
    g0, g1 = pk_mul((ex0, ex1), (Float32(ESCI), Float32(ESCI)), ftz=True)
    a = 4 * k
    b = 4 * k + 4
    acc[a + 0], acc[b + 0] = pk_fma((g0, g1), (e0, e0), (acc[a + 0], acc[b + 0]))
    acc[a + 1], acc[b + 1] = pk_fma((g0, g1), (e1, e1), (acc[a + 1], acc[b + 1]))
    acc[a + 2], acc[b + 2] = pk_fma((g0, g1), (e2, e2), (acc[a + 2], acc[b + 2]))
    acc[a + 3], acc[b + 3] = pk_fma((g0, g1), (e3, e3), (acc[a + 3], acc[b + 3]))


@cute.jit
def phase_b(
    sT: cute.Tensor,
    sC: cute.Tensor,
    sR: cute.Tensor,
    warp: Int32,
    lane: Int32,
    n: Int32,
    gid: cutlass.Constexpr,
    qx: Float32,
    qy: Float32,
    qz: Float32,
    ce: Float32,
    rc: Float32,
    alpha: Float32,
    blh: Float32,
    bll: Float32,
    tab: cute.Tensor,
    acc: cute.Tensor,
):
    """Candidates [0, n) of the warp's buffer (lane = candidate): exact double-float distance, exact cull d < c, envelope, window blocks; the live ones are compacted (candidate order) into the record list and replayed by every lane on its centres."""
    dh = Float32(0.0)
    dl = Float32(0.0)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    vf = Int32(0)
    if lane < n:
        v = sC[warp, lane, None].load()
        if const_expr(gid == 0):
            rx = v[0]
            ry = v[1]
            rz = v[2]
            if v[3] == Float32(0.0):
                dh, dl = dist_df(rx, ry, rz, Float32(0.0), Float32(0.0), Float32(0.0), False)
        else:
            rx, rxl = two_sum(qx, -v[0])
            ry, ryl = two_sum(qy, -v[1])
            rz, rzl = two_sum(qz, -v[2])
            dh, dl = dist_df(rx, ry, rz, rxl, ryl, rzl, True)
        if dh < ce:
            vf = Int32(1)
    valid = vf != 0
    env = Float32(0.0)
    tb = Int32(0)
    if valid:
        env = envelope(dh, dl, ce, rc, alpha, blh, bll)
        sB = cute.make_tensor(
            sT.iterator + (gid * T_G + 3 * M), cute.make_layout((2, 4), stride=(4, 1))
        )
        blo = sB[0, None].load()
        bhi = sB[1, None].load()
        for k in cutlass.range_constexpr(4):
            if dh > blo[k] and dh < bhi[k]:
                tb = tb | Int32(1 << k)
    ina = valid and (tb & Int32(3)) != 0
    inb = valid and (tb & Int32(12)) != 0
    bala = cute.arch.vote_ballot_sync(ina)
    balb = cute.arch.vote_ballot_sync(inb)
    lt = (Int32(1) << lane) - Int32(1)
    env = env * Float32(ESCL)
    erx = env * rx
    ery = env * ry
    erz = env * rz
    if ina:
        ra = cute.arch.popc(bala & lt)
        sR[warp, ra, 0] = dh
        sR[warp, ra, 1] = dl
        sR[warp, ra, 2] = env
        sR[warp, ra, 3] = erx
        sR[warp, ra, 4] = ery
        sR[warp, ra, 5] = erz
    if inb:
        rb = 32 + cute.arch.popc(balb & lt)
        sR[warp, rb, 0] = dh
        sR[warp, rb, 1] = dl
        sR[warp, rb, 2] = env
        sR[warp, rb, 3] = erx
        sR[warp, rb, 4] = ery
        sR[warp, rb, 5] = erz
    cute.arch.sync_warp()
    for q in cutlass.range(cute.arch.popc(bala), unroll=2):
        v = sR[warp, q, None].load()
        term2(v[0], v[1], v[2], v[3], v[4], v[5], tab, acc, 0)
    for q in cutlass.range(cute.arch.popc(balb), unroll=2):
        v = sR[warp, 32 + q, None].load()
        term2(v[0], v[1], v[2], v[3], v[4], v[5], tab, acc, 2)
    cute.arch.sync_warp()


@cute.jit
def append(
    sT: cute.Tensor,
    sC: cute.Tensor,
    sR: cute.Tensor,
    warp: Int32,
    lane: Int32,
    cnt: Int32,
    cand,
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    gid: cutlass.Constexpr,
    qx: Float32,
    qy: Float32,
    qz: Float32,
    ce: Float32,
    rc: Float32,
    alpha: Float32,
    blh: Float32,
    bll: Float32,
    tab: cute.Tensor,
    acc: cute.Tensor,
):
    """Append this round's candidates (lane order) to the warp's buffer; process 32 when it holds >= 32."""
    bal = cute.arch.vote_ballot_sync(cand)
    if cand:
        o = cnt + cute.arch.popc(bal & ((Int32(1) << lane) - Int32(1)))
        sC[warp, o, 0] = a0
        sC[warp, o, 1] = a1
        sC[warp, o, 2] = a2
        sC[warp, o, 3] = a3
    cnt = cnt + cute.arch.popc(bal)
    if cnt >= 32:
        cute.arch.sync_warp()
        phase_b(
            sT, sC, sR, warp, lane, Int32(32), gid, qx, qy, qz, ce, rc, alpha, blh, bll, tab, acc
        )
        rest = cnt - 32
        if lane < rest:
            v = sC[warp, 32 + lane, None].load()
            sC[warp, lane, 0] = v[0]
            sC[warp, lane, 1] = v[1]
            sC[warp, lane, 2] = v[2]
            sC[warp, lane, 3] = v[3]
        cnt = rest
    cute.arch.sync_warp()
    return cnt


@cute.jit
def issue_list(
    gDist: cute.Tensor,
    gDisp: cute.Tensor,
    sL: cute.Tensor,
    warp: Int32,
    lane: Int32,
    rowg,
    C: Int32,
):
    """cp.async of image-list slots 0 .. 127 of row rowg (dist, then disp xyz) into the warp's 512-float staging slice: lane l copies the 16-byte chunks l, l + 32, l + 64, l + 96 (chunks 0-31 dist, 32-127 disp)."""
    ns = C
    if ns > 128:
        ns = Int32(128)
    nd = ns >> 2
    for i in cutlass.range_constexpr(4):
        q = 32 * i + lane
        if q < ns:
            if q < nd:
                src = gptr16(gDist, rowg * Int64(C) + Int64(4 * q))
                prims.cp_async_shared_global(sL.iterator + (warp * 512 + 4 * q), src, 16, _LCM.CG)
            else:
                qd = q - nd
                src = gptr16(gDisp, rowg * Int64(C) * Int64(3) + Int64(4 * qd))
                prims.cp_async_shared_global(
                    sL.iterator + (warp * 512 + 128 + 4 * qd), src, 16, _LCM.CG
                )
    cute.arch.cp_async_commit_group()


@cute.jit
def group0_row(
    gDisp: cute.Tensor,
    gDist: cute.Tensor,
    sT,
    sC,
    sR,
    warp: Int32,
    lane: Int32,
    rowg,
    far: Float32,
    ce: Float32,
    rc: Float32,
    alpha: Float32,
    blh: Float32,
    bll: Float32,
    c2m: Float32,
    tab,
    acc,
    dist: Float32,
    x: Float32,
    y: Float32,
    z: Float32,
    C: Int32,
    sL: cute.Tensor = None,
    STAGED: cutlass.Constexpr = False,
):
    """Group 0 of one row (one warp): the image list's live prefix, 32 slots per round."""
    base = rowg * Int64(C)
    ch = Int32(0)
    cont = Int32(1)
    cnt = Int32(0)
    while cont != 0:
        cd = dist
        cx = x
        cy = y
        cz = z
        bal = cute.arch.vote_ballot_sync(cd < far)
        npre = cute.arch.popc(bal & (~(bal + 1)))
        cont = Int32(0)
        if npre == 32 and (ch + 1) * 32 < C:
            cont = Int32(1)
            if const_expr(STAGED):
                sl = (ch + 1) * 32 + lane
                if ch + 1 < 4:
                    dist = sL[warp * 512 + sl]
                    x = sL[warp * 512 + 128 + 3 * sl + 0]
                    y = sL[warp * 512 + 128 + 3 * sl + 1]
                    z = sL[warp * 512 + 128 + 3 * sl + 2]
                else:
                    so = base + Int64(sl)
                    dist = ldg(gDist, so)
                    x, y, z = ldg3(gDisp, so * Int64(3))
            else:
                so = base + Int64((ch + 1) * 32 + lane)
                dist = ldg(gDist, so)
                x, y, z = ldg3(gDisp, so * Int64(3))
        d2 = cx * cx + cy * cy + cz * cz
        cand = lane < npre and (cd == Float32(0.0) or d2 < c2m)
        fself = Float32(0.0)
        if cd == Float32(0.0):
            fself = Float32(1.0)
        cnt = append(
            sT,
            sC,
            sR,
            warp,
            lane,
            cnt,
            cand,
            cx,
            cy,
            cz,
            fself,
            0,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            ce,
            rc,
            alpha,
            blh,
            bll,
            tab,
            acc,
        )
        ch = ch + 1
    if cnt > 0:
        phase_b(
            sT,
            sC,
            sR,
            warp,
            lane,
            cnt,
            0,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            ce,
            rc,
            alpha,
            blh,
            bll,
            tab,
            acc,
        )


@cute.jit
def box_admits(
    gBox: cute.Tensor, bo, qx: Float32, qy: Float32, qz: Float32, sr: Int32, c2m: Float32
) -> Int32:
    """1 when the box record at float offset bo (lo xyz, hi xyz, sid min, sid max) can hold a live same-sample column within c (1 + 1e-4) of q (exact: an empty record has lo > hi and an empty sid range)."""
    bv0 = cute.make_tensor(gptr16(gBox, bo), cute.make_layout(4)).load()
    bv1 = cute.make_tensor(gptr16(gBox, bo + Int64(4)), cute.make_layout(4)).load()
    gx = cute.arch.fmax(cute.arch.fmax(bv0[0] - qx, qx - bv0[3]), Float32(0.0))
    gy = cute.arch.fmax(cute.arch.fmax(bv0[1] - qy, qy - bv1[0]), Float32(0.0))
    gz = cute.arch.fmax(cute.arch.fmax(bv0[2] - qz, qz - bv1[1]), Float32(0.0))
    ok = Int32(1)
    if gx * gx + gy * gy + gz * gz >= c2m:
        ok = Int32(0)
    if sr < bv1[2].bitcast(Int32) or sr > bv1[3].bitcast(Int32):
        ok = Int32(0)
    return ok


@cute.jit
def nth_bit(m: Int32, k: Int32) -> Int32:
    """Position of the k-th (0-based) set bit of m (k < popc(m)); 0 otherwise (unused)."""
    pos = Int32(0)
    for sh in cutlass.range_constexpr(5):
        st = 16 >> sh
        below = m & ((Int32(1) << (pos + st)) - Int32(1))
        if cute.arch.popc(below) <= k:
            pos = pos + st
    return pos


@cute.jit
def g1_scan(
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gCols: cute.Tensor,
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    sT,
    sC,
    sR,
    warp: Int32,
    lane: Int32,
    p: Int32,
    cb,
    pb,
    e_lo: Int32,
    e_hi: Int32,
    N: Int32,
    NB: Int32,
    sr: Int32,
    qx: Float32,
    qy: Float32,
    qz: Float32,
    ce: Float32,
    rc: Float32,
    alpha: Float32,
    blh: Float32,
    bll: Float32,
    c2m: Float32,
    tab,
    acc,
    USPLIT: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    BOX: cutlass.Constexpr,
    aoff=Int64(0),
    toff=Int64(0),
):
    """Group 1 candidates of one row over the listed column tiles [e_lo, e_hi), 32-column sub-rounds (the tile list is read as a lane vector and broadcast)."""
    cnt = Int32(0)
    nt = e_hi - e_lo
    NT = (N + TILE - 1) // TILE
    if const_expr(BOX):
        _gdc_wait()
    for c0 in cutlass.range(0, nt, 32, unroll=1):
        ctv = Int32(0)
        if c0 + lane < nt:
            ctv = ldg(gCols, cb + Int64(e_lo + c0 + lane))
        ncs = nt - c0
        if ncs > 32:
            ncs = Int32(32)
        tm = Int32(0)
        if const_expr(BOX):
            keep = Int32(0)
            if lane < ncs:
                keep = box_admits(
                    gBox, toff + (Int64(p) * Int64(NT) + Int64(ctv)) * Int64(8), qx, qy, qz, sr, c2m
                )
            tm = cute.arch.vote_ballot_sync(keep != 0)
            ncs = cute.arch.popc(tm)
        nrd = (ncs + 7) >> 3
        for r in cutlass.range(0, nrd, unroll=1):
            ti = r * 8 + (lane >> 2)
            src = ti
            if const_expr(BOX):
                src = nth_bit(tm, ti)
            ctl = cute.arch.shuffle_sync(ctv, src)
            nf = Int32(0)
            if ti < ncs:
                nf = Int32(1)
            if const_expr(BOX):
                if nf != 0:
                    bg = ctl * 4 + (lane & 3)
                    if bg >= NB:
                        nf = Int32(0)
                    else:
                        nf = box_admits(
                            gBox, (Int64(p) * Int64(NB) + Int64(bg)) * Int64(8), qx, qy, qz, sr, c2m
                        )
            mask = cute.arch.vote_ballot_sync(nf != 0)
            if const_expr(USPLIT):
                if const_expr(TWO):
                    mask = mask & (Int32(0x55555555) << (warp & 1))
                else:
                    mask = mask & (Int32(0x11111111) << warp)
            while mask != 0:
                js = []
                ams = []
                sds = []
                ox = []
                oy = []
                oz = []
                for u in cutlass.range_constexpr(4 if const_expr(USPLIT) else 2):
                    mprev = mask
                    bq = cute.arch.popc((mask & (-mask)) - Int32(1)) & Int32(31)
                    mask = mask & (mask - Int32(1))
                    ct = cute.arch.shuffle_sync(ctl, bq)
                    j = ct * TILE + 32 * (bq & 3) + lane
                    if const_expr(USPLIT and not TWO and not BOX):
                        j = ct * TILE + 4 * lane + (bq & 3)
                    if mprev == 0:
                        j = N
                    jq = j if j < N else N - 1
                    jj = pb + Int64(jq)
                    js.append(j)
                    if const_expr(BOX):
                        av = cute.make_tensor(
                            gptr16(gAtom, aoff + jj * Int64(4)), cute.make_layout(4)
                        ).load()
                        sd = av[3].bitcast(Int32)
                        ams.append(Int32(1))
                        sds.append(sd)
                        px_, py_, pz_ = av[0], av[1], av[2]
                    else:
                        ams.append(ldg(gAmask, jj))
                        sds.append(ldg(gSid, jj))
                        px_, py_, pz_ = ldg3(gPos, jj * Int64(3))
                    ox.append(px_)
                    oy.append(py_)
                    oz.append(pz_)
                for u in cutlass.range_constexpr(4 if const_expr(USPLIT) else 2):
                    ddx = qx - ox[u]
                    ddy = qy - oy[u]
                    ddz = qz - oz[u]
                    d2 = ddx * ddx + ddy * ddy + ddz * ddz
                    cand = js[u] < N and ams[u] != 0 and sds[u] == sr and d2 < c2m
                    cnt = append(
                        sT,
                        sC,
                        sR,
                        warp,
                        lane,
                        cnt,
                        cand,
                        ox[u],
                        oy[u],
                        oz[u],
                        Float32(0.0),
                        1,
                        qx,
                        qy,
                        qz,
                        ce,
                        rc,
                        alpha,
                        blh,
                        bll,
                        tab,
                        acc,
                    )
    if cnt > 0:
        phase_b(sT, sC, sR, warp, lane, cnt, 1, qx, qy, qz, ce, rc, alpha, blh, bll, tab, acc)


@cute.jit
def box_box_admits(
    gBox: cute.Tensor,
    bo,
    lx: Float32,
    ly: Float32,
    lz: Float32,
    hx: Float32,
    hy: Float32,
    hz: Float32,
    smn: Int32,
    smx: Int32,
    c2m: Float32,
) -> Int32:
    """1 when the box record at float offset bo can hold a live column within c (1 + 1e-4) of SOME point of the box [l, h] with a sample id in [smn, smx] (the gap between the boxes is a lower bound of every pair distance)."""
    bv0 = cute.make_tensor(gptr16(gBox, bo), cute.make_layout(4)).load()
    bv1 = cute.make_tensor(gptr16(gBox, bo + Int64(4)), cute.make_layout(4)).load()
    gx = cute.arch.fmax(cute.arch.fmax(bv0[0] - hx, lx - bv0[3]), Float32(0.0))
    gy = cute.arch.fmax(cute.arch.fmax(bv0[1] - hy, ly - bv1[0]), Float32(0.0))
    gz = cute.arch.fmax(cute.arch.fmax(bv0[2] - hz, lz - bv1[1]), Float32(0.0))
    ok = Int32(1)
    if gx * gx + gy * gy + gz * gz >= c2m:
        ok = Int32(0)
    if smx < bv1[2].bitcast(Int32) or smn > bv1[3].bitcast(Int32):
        ok = Int32(0)
    return ok


@cute.jit
def g1_list(
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    sT,
    sC,
    sR,
    sK: cute.Tensor,
    kcnt: Int32,
    warp: Int32,
    lane: Int32,
    p: Int32,
    pb,
    N: Int32,
    NB: Int32,
    sr: Int32,
    qx: Float32,
    qy: Float32,
    qz: Float32,
    ce: Float32,
    rc: Float32,
    alpha: Float32,
    blh: Float32,
    bll: Float32,
    c2m: Float32,
    tab,
    acc,
    aoff,
):
    """Group 1 of one row over its run's admitted 32-column groups sK[warp, 0 .. kcnt) (tile-list order): a group is visited when its box admits the row (the same groups, columns and order as the per-row scan of g1_scan)."""
    cnt = Int32(0)
    _lt = (Int32(1) << lane) - Int32(1)
    for k0 in cutlass.range(0, kcnt, 32, unroll=1):
        bgv = Int32(0)
        nf = Int32(0)
        if k0 + lane < kcnt:
            bgv = sK[warp, k0 + lane]
            nf = box_admits(
                gBox, (Int64(p) * Int64(NB) + Int64(bgv)) * Int64(8), qx, qy, qz, sr, c2m
            )
        mask = cute.arch.vote_ballot_sync(nf != 0)
        while mask != 0:
            js = []
            sds = []
            ox = []
            oy = []
            oz = []
            for u in cutlass.range_constexpr(2):
                mprev = mask
                bq = cute.arch.popc((mask & (-mask)) - Int32(1)) & Int32(31)
                mask = mask & (mask - Int32(1))
                bg = cute.arch.shuffle_sync(bgv, bq)
                j = bg * 32 + lane
                if mprev == 0:
                    j = N
                jq = j if j < N else N - 1
                jj = pb + Int64(jq)
                js.append(j)
                av = cute.make_tensor(
                    gptr16(gAtom, aoff + jj * Int64(4)), cute.make_layout(4)
                ).load()
                sds.append(av[3].bitcast(Int32))
                ox.append(av[0])
                oy.append(av[1])
                oz.append(av[2])
            for u in cutlass.range_constexpr(2):
                ddx = qx - ox[u]
                ddy = qy - oy[u]
                ddz = qz - oz[u]
                d2 = ddx * ddx + ddy * ddy + ddz * ddz
                cand = js[u] < N and sds[u] == sr and d2 < c2m
                cnt = append(
                    sT,
                    sC,
                    sR,
                    warp,
                    lane,
                    cnt,
                    cand,
                    ox[u],
                    oy[u],
                    oz[u],
                    Float32(0.0),
                    1,
                    qx,
                    qy,
                    qz,
                    ce,
                    rc,
                    alpha,
                    blh,
                    bll,
                    tab,
                    acc,
                )
    if cnt > 0:
        phase_b(sT, sC, sR, warp, lane, cnt, 1, qx, qy, qz, ce, rc, alpha, blh, bll, tab, acc)


@cute.jit
def g1_run(
    gGm: cute.Tensor,
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gRowptr: cute.Tensor,
    gCols: cute.Tensor,
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    gOcc: cute.Tensor,
    gMom: cute.Tensor,
    sT,
    sC,
    sR,
    sK: cute.Tensor,
    tab,
    acc,
    warp: Int32,
    lane: Int32,
    p: Int32,
    r0: Int32,
    NR: Int32,
    N: Int32,
    NB: Int32,
    TR1: Int32,
    W: Int32,
    ROW0: Int32,
    aoff,
    toff,
):
    """Group 1 of rows r0 .. r0 + RUNR - 1 of pack p (one warp, one row tile)."""
    nrow = NR - r0
    if nrow > RUNR:
        nrow = Int32(RUNR)
    ce = sT[T_E + 8]
    c2m = sT[T_E + 12]
    rowbase = Int64(p) * Int64(NR)
    pb = Int64(p) * Int64(N)
    gml = Float32(0.0)
    aml = Int32(0)
    srl = Int32(-1)
    qxl = Float32(0.0)
    qyl = Float32(0.0)
    qzl = Float32(0.0)
    if lane < nrow:
        gml = ldg(gGm, (rowbase + Int64(r0 + lane)) * Int64(G) + Int64(1))
        jgl = pb + Int64(ROW0 + r0 + lane)
        aml = ldg(gAmask, jgl)
        srl = ldg(gSid, jgl)
        qxl, qyl, qzl = ldg3(gPos, jgl * Int64(3))
    rb = Int64(p) * Int64(TR1) + Int64(r0 >> 7)
    e_lo = ldg(gRowptr, rb)
    e_hi = ldg(gRowptr, rb + Int64(1))
    live = gml != Float32(0.0) and aml != 0 and srl >= 0
    lmask = cute.arch.vote_ballot_sync(live)
    lx = Float32(3.0e38)
    ly = Float32(3.0e38)
    lz = Float32(3.0e38)
    hx = Float32(-3.0e38)
    hy = Float32(-3.0e38)
    hz = Float32(-3.0e38)
    smn = Int32(0x7FFFFFFF)
    smx = Int32(-0x7FFFFFFF)
    if live:
        lx = qxl
        ly = qyl
        lz = qzl
        hx = qxl
        hy = qyl
        hz = qzl
        smn = srl
        smx = srl
    lx = warp_min(lx)
    ly = warp_min(ly)
    lz = warp_min(lz)
    hx = warp_max(hx)
    hy = warp_max(hy)
    hz = warp_max(hz)
    smn = warp_imin(smn)
    smx = warp_imax(smx)
    kcnt = Int32(0)
    lt = (Int32(1) << lane) - Int32(1)
    NT = (N + TILE - 1) // TILE
    cb = Int64(p) * Int64(W)
    if lmask != 0:
        _gdc_wait()
        nt = e_hi - e_lo
        for c0 in cutlass.range(0, nt, 32, unroll=1):
            ctv = Int32(0)
            keep = Int32(0)
            if c0 + lane < nt:
                ctv = ldg(gCols, cb + Int64(e_lo + c0 + lane))
                keep = box_box_admits(
                    gBox,
                    toff + (Int64(p) * Int64(NT) + Int64(ctv)) * Int64(8),
                    lx,
                    ly,
                    lz,
                    hx,
                    hy,
                    hz,
                    smn,
                    smx,
                    c2m,
                )
            tm = cute.arch.vote_ballot_sync(keep != 0)
            ncs = cute.arch.popc(tm)
            for r in cutlass.range(0, (ncs + 7) >> 3, unroll=1):
                ti = r * 8 + (lane >> 2)
                ctl = cute.arch.shuffle_sync(ctv, nth_bit(tm, ti))
                nf = Int32(0)
                bg = ctl * 4 + (lane & 3)
                if ti < ncs and bg < NB:
                    nf = box_box_admits(
                        gBox,
                        (Int64(p) * Int64(NB) + Int64(bg)) * Int64(8),
                        lx,
                        ly,
                        lz,
                        hx,
                        hy,
                        hz,
                        smn,
                        smx,
                        c2m,
                    )
                gmk = cute.arch.vote_ballot_sync(nf != 0)
                if nf != 0:
                    o = kcnt + cute.arch.popc(gmk & lt)
                    if o < KCAP:
                        sK[warp, o] = bg
                kcnt = kcnt + cute.arch.popc(gmk)
    cute.arch.sync_warp()
    for i in cutlass.range(0, nrow, unroll=1):
        rowg = rowbase + Int64(r0 + i)
        gm = cute.arch.shuffle_sync(gml, i)
        am = cute.arch.shuffle_sync(aml, i)
        sr = cute.arch.shuffle_sync(srl, i)
        qx = cute.arch.shuffle_sync(qxl, i)
        qy = cute.arch.shuffle_sync(qyl, i)
        qz = cute.arch.shuffle_sync(qzl, i)
        if gm != Float32(0.0):
            for k in cutlass.range_constexpr(16):
                acc[k] = Float32(0.0)
            if am != 0 and sr >= 0:
                if kcnt <= KCAP:
                    g1_list(
                        gBox,
                        gAtom,
                        sT,
                        sC,
                        sR,
                        sK,
                        kcnt,
                        warp,
                        lane,
                        p,
                        pb,
                        N,
                        NB,
                        sr,
                        qx,
                        qy,
                        qz,
                        ce,
                        sT[T_E + 11],
                        sT[T_E + 9],
                        sT[T_E + 10],
                        sT[T_E + 13],
                        c2m,
                        tab,
                        acc,
                        aoff,
                    )
                else:
                    g1_scan(
                        gPos,
                        gAmask,
                        gSid,
                        gCols,
                        gBox,
                        gAtom,
                        sT,
                        sC,
                        sR,
                        warp,
                        lane,
                        p,
                        cb,
                        pb,
                        e_lo,
                        e_hi,
                        N,
                        NB,
                        sr,
                        qx,
                        qy,
                        qz,
                        ce,
                        sT[T_E + 11],
                        sT[T_E + 9],
                        sT[T_E + 10],
                        sT[T_E + 13],
                        c2m,
                        tab,
                        acc,
                        False,
                        False,
                        True,
                        aoff,
                        toff,
                    )
            write_acc(gOcc, gMom, acc, rowg, 1, gm, lane)
        else:
            write_zero_vec(gOcc, gMom, rowg, 1, lane)


@cute.jit
def divmod_rows(rq: Int32, NR: Int32, rnr: Float32, small):
    """(rq // NR, rq % NR) for rq >= 0: a float-reciprocal quotient (exact to +-1 while rq < 2^24) corrected once; integer division otherwise."""
    p = Int32(0)
    if small:
        p = Int32(Float32(rq) * rnr)
        r = rq - p * NR
        if r < 0:
            p = p - 1
        if r >= NR:
            p = p + 1
    else:
        p = rq // NR
    return p, rq - p * NR


@cute.jit
def divmod_fast(rq: Int32, NR: Int32):
    """(rq // NR, rq % NR) for 0 <= rq: 0 / rq when rq < NR (single systems), else the float-reciprocal quotient corrected once (rq < 2^24), else integer division."""
    p = Int32(0)
    if rq >= NR:
        if rq < Int32(1 << 24):
            p = Int32(Float32(rq) * cute.arch.rcp_approx(Float32(NR)))
            r = rq - p * NR
            if r < 0:
                p = p - 1
            if r >= NR:
                p = p + 1
        else:
            p = rq // NR
    return p, rq - p * NR


@cute.jit
def load_tab(sT, tab, g: Int32, lane: Int32):
    tb = g * T_G
    for k in cutlass.range_constexpr(4):
        tab[3 * k + 0] = sT[tb + 32 * k + lane]
        tab[3 * k + 1] = sT[tb + M + 32 * k + lane]
        tab[3 * k + 2] = sT[tb + 2 * M + 32 * k + lane]


@cute.jit
def main_body(
    gDisp: cute.Tensor,
    gDist: cute.Tensor,
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gCent: cute.Tensor,
    gWid: cute.Tensor,
    gEp: cute.Tensor,
    gGm: cute.Tensor,
    gRowptr: cute.Tensor,
    gCols: cute.Tensor,
    gOcc: cute.Tensor,
    gMom: cute.Tensor,
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    far: Float32,
    C: Int32,
    NR: Int32,
    N: Int32,
    TR1: Int32,
    W: Int32,
    ROW0: Int32,
    nq: Int32,
    nquads: Int32,
    ntask: Int32,
    aoff: Int64,
    toff: Int64,
    SPLIT: cutlass.Constexpr,
    BOX: cutlass.Constexpr,
    RUN: cutlass.Constexpr = False,
    G1Q: cutlass.Constexpr = False,
):
    NB = (N + 31) // 32
    bid, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    smem = utils.SmemAllocator()
    sT = smem.allocate_tensor(Float32, cute.make_layout(T_TOT), byte_alignment=16)
    sC = smem.allocate_tensor(
        Float32, cute.make_layout((WARPS, 64, 4), stride=(256, 4, 1)), byte_alignment=16
    )
    sR = smem.allocate_tensor(
        Float32, cute.make_layout((WARPS, 64, REC), stride=(64 * REC, REC, 1)), byte_alignment=32
    )
    sA = sC
    sL = sC
    if const_expr(SPLIT):
        sA = smem.allocate_tensor(
            Float32, cute.make_layout((WARPS, 16, 32), stride=(512, 32, 1)), byte_alignment=16
        )
        sL = cute.make_tensor(sA.iterator, cute.make_layout(WARPS * 512))
    sK = sA
    if const_expr(RUN):
        sK = smem.allocate_tensor(
            Int32, cute.make_layout((WARPS, KCAP), stride=(KCAP, 1)), byte_alignment=16
        )
    pgm = Float32(0.0)
    _pdist = far
    _px = Float32(0.0)
    _py = Float32(0.0)
    _pz = Float32(0.0)
    pam = Int32(0)
    psr = Int32(-1)
    pqx = Float32(0.0)
    pqy = Float32(0.0)
    pqz = Float32(0.0)
    pelo = Int32(0)
    pehi = Int32(0)
    if const_expr(SPLIT):
        if bid < nquads:
            pp, _r0 = divmod_fast(bid, nq)
            prow = (bid - pp * nq) * 4 + warp
            if prow < NR:
                prg = Int64(pp) * Int64(NR) + Int64(prow)
                pgm = ldg(gGm, prg * Int64(G))
                issue_list(gDist, gDisp, sL, warp, lane, prg, C)
        elif bid < ntask:
            prq = bid - nquads
            pp, _r1 = divmod_fast(prq, NR)
            prow = prq - pp * NR
            pgm = ldg(gGm, Int64(prq) * Int64(G) + Int64(1))
            pjg = Int64(pp) * Int64(N) + Int64(ROW0 + prow)
            pam = ldg(gAmask, pjg)
            psr = ldg(gSid, pjg)
            pqx, pqy, pqz = ldg3(gPos, pjg * Int64(3))
            prb = Int64(pp) * Int64(TR1) + Int64(prow >> 7)
            pelo = ldg(gRowptr, prb)
            pehi = ldg(gRowptr, prb + Int64(1))
    for g in cutlass.range_constexpr(G):
        c = ldg(gCent, Int64(g * M + tid))
        w = ldg(gWid, Int64(g * M + tid))
        rw = cute.arch.rcp_approx(w)
        kh = Float32(KSC_H) * rw
        kr = cute.math.fma(-kh, w, Float32(KSC_H)) + Float32(KSC_L)
        sT[g * T_G + tid] = c
        sT[g * T_G + M + tid] = kh
        sT[g * T_G + 2 * M + tid] = kr * rw
        lo = warp_min(c - Float32(WSUP) * w)
        hi = warp_max(c + Float32(WSUP) * w)
        if lane == 0:
            sT[g * T_G + 3 * M + warp] = lo
            sT[g * T_G + 3 * M + 4 + warp] = hi
        if tid == 0:
            ce0 = ldg(gEp, Int64(g * 3 + 0))
            be0 = ldg(gEp, Int64(g * 3 + 2))
            blh0 = be0 * Float32(LOG2E_H)
            sT[T_E + g * 8 + 0] = ce0
            sT[T_E + g * 8 + 1] = ldg(gEp, Int64(g * 3 + 1))
            sT[T_E + g * 8 + 2] = blh0
            sT[T_E + g * 8 + 3] = cute.arch.rcp_approx(ce0)
            sT[T_E + g * 8 + 4] = ce0 * ce0 * Float32(1.0001)
            sT[T_E + g * 8 + 5] = cute.math.fma(be0, Float32(LOG2E_H), -blh0) + be0 * Float32(
                LOG2E_L
            )
    cute.arch.sync_threads()
    tab = cute.make_rmem_tensor(cute.make_layout(12), Float32)
    acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
    if const_expr(not SPLIT):
        rnr = cute.arch.rcp_approx(Float32(NR))
        small = ntask < Int32(1 << 24)
        for t in cutlass.range(bid * WARPS + warp, ntask, gdim * WARPS, unroll=1):
            g = Int32(0)
            rq = t
            is_run = Int32(0)
            if const_expr(RUN):
                if t >= nquads:
                    is_run = Int32(1)
            else:
                if t >= ntask // 2:
                    g = Int32(1)
                    rq = t - ntask // 2
            if is_run != 0:
                if const_expr(RUN):
                    run_p, run_k = divmod_fast(t - nquads, nq)
                    load_tab(sT, tab, Int32(1), lane)
                    g1_run(
                        gGm,
                        gPos,
                        gAmask,
                        gSid,
                        gRowptr,
                        gCols,
                        gBox,
                        gAtom,
                        gOcc,
                        gMom,
                        sT,
                        sC,
                        sR,
                        sK,
                        tab,
                        acc,
                        warp,
                        lane,
                        run_p,
                        run_k * RUNR,
                        NR,
                        N,
                        NB,
                        TR1,
                        W,
                        ROW0,
                        aoff,
                        toff,
                    )
            else:
                p, row = divmod_rows(rq, NR, rnr, small)
                rowg = Int64(p) * Int64(NR) + Int64(row)
                gm = ldg(gGm, rowg * Int64(G) + Int64(g))
                base = rowg * Int64(C)
                dist = far
                x = Float32(0.0)
                y = Float32(0.0)
                z = Float32(0.0)
                if g == 0:
                    dist = ldg(gDist, base + Int64(lane))
                    x, y, z = ldg3(gDisp, (base + Int64(lane)) * Int64(3))
                if gm != Float32(0.0):
                    for i in cutlass.range_constexpr(16):
                        acc[i] = Float32(0.0)
                    if g == 0:
                        load_tab(sT, tab, Int32(0), lane)
                        group0_row(
                            gDisp,
                            gDist,
                            sT,
                            sC,
                            sR,
                            warp,
                            lane,
                            rowg,
                            far,
                            sT[T_E + 0],
                            sT[T_E + 3],
                            sT[T_E + 1],
                            sT[T_E + 2],
                            sT[T_E + 5],
                            sT[T_E + 4],
                            tab,
                            acc,
                            dist,
                            x,
                            y,
                            z,
                            C,
                        )
                    else:
                        jg = Int64(p) * Int64(N) + Int64(ROW0 + row)
                        am = ldg(gAmask, jg)
                        sr = ldg(gSid, jg)
                        qx, qy, qz = ldg3(gPos, jg * Int64(3))
                        rb = Int64(p) * Int64(TR1) + Int64(row >> 7)
                        e_lo = ldg(gRowptr, rb)
                        e_hi = ldg(gRowptr, rb + Int64(1))
                        if am != 0 and sr >= 0:
                            load_tab(sT, tab, Int32(1), lane)
                            g1_scan(
                                gPos,
                                gAmask,
                                gSid,
                                gCols,
                                gBox,
                                gAtom,
                                sT,
                                sC,
                                sR,
                                warp,
                                lane,
                                p,
                                Int64(p) * Int64(W),
                                Int64(p) * Int64(N),
                                e_lo,
                                e_hi,
                                N,
                                NB,
                                sr,
                                qx,
                                qy,
                                qz,
                                sT[T_E + 8],
                                sT[T_E + 11],
                                sT[T_E + 9],
                                sT[T_E + 10],
                                sT[T_E + 13],
                                sT[T_E + 12],
                                tab,
                                acc,
                                False,
                                False,
                                BOX,
                                aoff,
                                toff,
                            )
                    write_acc(gOcc, gMom, acc, rowg, g, gm, lane)
                else:
                    write_zero_vec(gOcc, gMom, rowg, g, lane)
    for ctask in cutlass.range(bid, ntask, gdim, unroll=1):
        if const_expr(SPLIT) and ctask < nquads:
            p, _r2 = divmod_fast(ctask, nq)
            row = (ctask - p * nq) * 4 + warp
            if row < NR:
                rowg = Int64(p) * Int64(NR) + Int64(row)
                base = rowg * Int64(C)
                gm0 = pgm
                gm1 = Float32(0.0)
                if ctask != bid:
                    gm0 = ldg(gGm, rowg * Int64(G))
                    issue_list(gDist, gDisp, sL, warp, lane, rowg, C)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
                dist = sL[warp * 512 + lane]
                x = sL[warp * 512 + 128 + 3 * lane + 0]
                y = sL[warp * 512 + 128 + 3 * lane + 1]
                z = sL[warp * 512 + 128 + 3 * lane + 2]
                for i in cutlass.range_constexpr(16):
                    acc[i] = Float32(0.0)
                if gm0 != Float32(0.0):
                    load_tab(sT, tab, Int32(0), lane)
                    group0_row(
                        gDisp,
                        gDist,
                        sT,
                        sC,
                        sR,
                        warp,
                        lane,
                        rowg,
                        far,
                        sT[T_E + 0],
                        sT[T_E + 3],
                        sT[T_E + 1],
                        sT[T_E + 2],
                        sT[T_E + 5],
                        sT[T_E + 4],
                        tab,
                        acc,
                        dist,
                        x,
                        y,
                        z,
                        C,
                        sL,
                        True,
                    )
                cute.arch.sync_warp()
                write_acc(gOcc, gMom, acc, rowg, 0, gm0, lane)
                if const_expr(not SPLIT):
                    for i in cutlass.range_constexpr(16):
                        acc[i] = Float32(0.0)
                    jg = Int64(p) * Int64(N) + Int64(ROW0 + row)
                    am = ldg(gAmask, jg)
                    sr = ldg(gSid, jg)
                    qx, qy, qz = ldg3(gPos, jg * Int64(3))
                    rb = Int64(p) * Int64(TR1) + Int64(row >> 7)
                    e_lo = ldg(gRowptr, rb)
                    e_hi = ldg(gRowptr, rb + Int64(1))
                    if gm1 != Float32(0.0) and am != 0 and sr >= 0:
                        load_tab(sT, tab, Int32(1), lane)
                        g1_scan(
                            gPos,
                            gAmask,
                            gSid,
                            gCols,
                            gBox,
                            gAtom,
                            sT,
                            sC,
                            sR,
                            warp,
                            lane,
                            p,
                            Int64(p) * Int64(W),
                            Int64(p) * Int64(N),
                            e_lo,
                            e_hi,
                            N,
                            NB,
                            sr,
                            qx,
                            qy,
                            qz,
                            sT[T_E + 8],
                            sT[T_E + 11],
                            sT[T_E + 9],
                            sT[T_E + 10],
                            sT[T_E + 13],
                            sT[T_E + 12],
                            tab,
                            acc,
                            False,
                            False,
                            BOX,
                            aoff,
                            toff,
                        )
                    write_acc(gOcc, gMom, acc, rowg, 1, gm1, lane)
        if const_expr(SPLIT and G1Q) and ctask >= nquads:
            p, qi = divmod_fast(ctask - nquads, nq)
            row = qi * 4 + warp
            if row < NR:
                rowg = Int64(p) * Int64(NR) + Int64(row)
                jg = Int64(p) * Int64(N) + Int64(ROW0 + row)
                gm = ldg(gGm, rowg * Int64(G) + Int64(1))
                am = ldg(gAmask, jg)
                sr = ldg(gSid, jg)
                qx, qy, qz = ldg3(gPos, jg * Int64(3))
                rb = Int64(p) * Int64(TR1) + Int64(row >> 7)
                e_lo = ldg(gRowptr, rb)
                e_hi = ldg(gRowptr, rb + Int64(1))
                if gm != Float32(0.0):
                    for i in cutlass.range_constexpr(16):
                        acc[i] = Float32(0.0)
                    if am != 0 and sr >= 0:
                        load_tab(sT, tab, Int32(1), lane)
                        g1_scan(
                            gPos,
                            gAmask,
                            gSid,
                            gCols,
                            gBox,
                            gAtom,
                            sT,
                            sC,
                            sR,
                            warp,
                            lane,
                            p,
                            Int64(p) * Int64(W),
                            Int64(p) * Int64(N),
                            e_lo,
                            e_hi,
                            N,
                            NB,
                            sr,
                            qx,
                            qy,
                            qz,
                            sT[T_E + 8],
                            sT[T_E + 11],
                            sT[T_E + 9],
                            sT[T_E + 10],
                            sT[T_E + 13],
                            sT[T_E + 12],
                            tab,
                            acc,
                            False,
                            False,
                            BOX,
                            aoff,
                            toff,
                        )
                    write_acc(gOcc, gMom, acc, rowg, 1, gm, lane)
                else:
                    write_zero_vec(gOcc, gMom, rowg, 1, lane)
        if const_expr(SPLIT and not G1Q) and ctask >= nquads:
            rowg32 = ctask - nquads
            p, _r3 = divmod_fast(rowg32, NR)
            row = rowg32 - p * NR
            rowg = Int64(p) * Int64(NR) + Int64(row)
            jg = Int64(p) * Int64(N) + Int64(ROW0 + row)
            gm = pgm
            am = pam
            sr = psr
            qx = pqx
            qy = pqy
            qz = pqz
            e_lo = pelo
            e_hi = pehi
            if ctask != bid:
                gm = ldg(gGm, rowg * Int64(G) + Int64(1))
                am = ldg(gAmask, jg)
                sr = ldg(gSid, jg)
                qx, qy, qz = ldg3(gPos, jg * Int64(3))
                rb = Int64(p) * Int64(TR1) + Int64(row >> 7)
                e_lo = ldg(gRowptr, rb)
                e_hi = ldg(gRowptr, rb + Int64(1))
            for i in cutlass.range_constexpr(16):
                acc[i] = Float32(0.0)
            ob = (rowg * Int64(G) + Int64(1)) * Int64(M)
            mm = 32 * warp + lane
            po = gptr(gOcc, ob)
            pm = gptr(gMom, ob * Int64(3))
            if gm != Float32(0.0) and am != 0 and sr >= 0:
                load_tab(sT, tab, Int32(1), lane)
                g1_scan(
                    gPos,
                    gAmask,
                    gSid,
                    gCols,
                    gBox,
                    gAtom,
                    sT,
                    sC,
                    sR,
                    warp,
                    lane,
                    p,
                    Int64(p) * Int64(W),
                    Int64(p) * Int64(N),
                    e_lo,
                    e_hi,
                    N,
                    NB,
                    sr,
                    qx,
                    qy,
                    qz,
                    sT[T_E + 8],
                    sT[T_E + 11],
                    sT[T_E + 9],
                    sT[T_E + 10],
                    sT[T_E + 13],
                    sT[T_E + 12],
                    tab,
                    acc,
                    True,
                    False,
                    BOX,
                    aoff,
                    toff,
                )
                for i in cutlass.range_constexpr(16):
                    sA[warp, i, lane] = acc[i]
                cute.arch.sync_threads()
                for cc in cutlass.range_constexpr(4):
                    v = sA[0, 4 * warp + cc, lane]
                    v = v + sA[1, 4 * warp + cc, lane]
                    v = v + sA[2, 4 * warp + cc, lane]
                    v = v + sA[3, 4 * warp + cc, lane]
                    if const_expr(cc == 0):
                        (po + mm).store(v * gm)
                    else:
                        (pm + 3 * mm + (cc - 1)).store(v * gm)
                cute.arch.sync_threads()
            else:
                (po + mm).store(Float32(0.0))
                (pm + 3 * mm + 0).store(Float32(0.0))
                (pm + 3 * mm + 1).store(Float32(0.0))
                (pm + 3 * mm + 2).store(Float32(0.0))


def lat_smem(lk):
    return lk * TILE * LRS * 4 + lk * TILE * 4 * 4 + 32 * 4 + 64 + 384


def _offset_type(i32):
    """Trace-time choice of the element-offset integer type of a shape class."""
    return Int32 if i32 else Int64


@cute.jit
def lat_replay2(
    sRec: cute.Tensor,
    q0: Int32,
    tot: Int32,
    c0: Float32,
    c1: Float32,
    kh0: Float32,
    kh1: Float32,
    acc: cute.Tensor,
    step: cutlass.Constexpr = 2,
):
    """Records q0, q0 + step, ... < tot on this thread's two centres (packed f32x2), with term2's arithmetic (the same Gaussian argument, ex2 and exact FTZ window as the warp-task schedules), branch-free so that consecutive records overlap."""
    for q in cutlass.range(q0, tot, step, unroll=4):
        v = sRec[q, None].load()
        uh0, uh1 = pk_sub((v[0], v[0]), (c0, c1))
        zl0, zl1 = pk_mul((v[1], v[1]), (kh0, kh1))
        zh0, zh1 = pk_fma((uh0, uh1), (kh0, kh1), (zl0, zl1))
        sh0, sh1 = pk_mul((zh0, zh1), (zh0, zh1))
        ex0 = cute.math.exp2(-sh0, approx=True, ftz=True)
        ex1 = cute.math.exp2(-sh1, approx=True, ftz=True)
        g0, g1 = pk_mul((ex0, ex1), (Float32(ESCI), Float32(ESCI)), ftz=True)
        acc[0], acc[4] = pk_fma((g0, g1), (v[2], v[2]), (acc[0], acc[4]))
        acc[1], acc[5] = pk_fma((g0, g1), (v[3], v[3]), (acc[1], acc[5]))
        acc[2], acc[6] = pk_fma((g0, g1), (v[4], v[4]), (acc[2], acc[6]))
        acc[3], acc[7] = pk_fma((g0, g1), (v[5], v[5]), (acc[3], acc[7]))


@cute.jit
def lat_put_rec(
    sRec: cute.Tensor,
    o: Int32,
    dh: Float32,
    dl: Float32,
    env: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
):
    """A pair record as phase_b writes it: (dh, dl, env 2^ZB, env 2^ZB r)."""
    env = env * Float32(ESCL)
    sRec[o, 0] = dh
    sRec[o, 1] = dl
    sRec[o, 2] = env
    sRec[o, 3] = env * rx
    sRec[o, 4] = env * ry
    sRec[o, 5] = env * rz


@cute.jit
def ldo(t: cute.Tensor, off):
    """Element `off` (Int32 or Int64 offset) of a flat tensor."""
    return cute.make_ptr(
        t.element_type,
        t.iterator.toint() + Int64(off) * Int64(t.element_type.width // 8),
        t.memspace,
        assumed_align=4,
    ).load()


@cute.jit
def ldo3(t: cute.Tensor, off):
    q = cute.make_ptr(
        t.element_type,
        t.iterator.toint() + Int64(off) * Int64(t.element_type.width // 8),
        t.memspace,
        assumed_align=4,
    )
    return q.load(), (q + 1).load(), (q + 2).load()


@cute.jit
def ld_slot_i(gDist: cute.Tensor, gDisp: cute.Tensor, base, slot: Int32, CSr: Int32, far: Float32):
    dist = far
    x = Float32(0.0)
    y = Float32(0.0)
    z = Float32(0.0)
    if slot < CSr:
        so = base + slot
        dist = ldo(gDist, so)
        x, y, z = ldo3(gDisp, so * 3)
    return dist, x, y, z


@cute.jit
def lat_g1_load(
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gCols: cute.Tensor,
    cb,
    pb,
    r0: Int32,
    nt: Int32,
    whole,
    N: Int32,
    tid: Int32,
    cI: cute.Tensor,
    cF: cute.Tensor,
    LK: cutlass.Constexpr,
):
    """Columns of round r0 (tiles r0 .. r0 + LK - 1 of the row tile's list, or of the whole pack): thread tid's column of each: (j, amask, sid) / (x, y, z); a missing tile / column (j >= N) is not loaded (amask 0)."""
    for k in cutlass.range_constexpr(LK):
        ct = Int32(-1)
        if r0 + k < nt:
            if whole:
                ct = r0 + k
            else:
                ct = ldo(gCols, cb + (r0 + k))
        j = ct * TILE + tid
        if ct < 0:
            j = N
        cI[k, 0] = j
        cI[k, 1] = Int32(0)
        cI[k, 2] = Int32(-1)
        cF[k, 0] = Float32(0.0)
        cF[k, 1] = Float32(0.0)
        cF[k, 2] = Float32(0.0)
        if j < N:
            jj = pb + j
            cI[k, 1] = ldo(gAmask, jj)
            cI[k, 2] = ldo(gSid, jj)
            x, y, z = ldo3(gPos, jj * 3)
            cF[k, 0] = x
            cF[k, 1] = y
            cF[k, 2] = z


@cute.jit
def lat_body(
    gDisp: cute.Tensor,
    gDist: cute.Tensor,
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gCent: cute.Tensor,
    gWid: cute.Tensor,
    gEp: cute.Tensor,
    gGm: cute.Tensor,
    gRowptr: cute.Tensor,
    gCols: cute.Tensor,
    gOcc: cute.Tensor,
    gMom: cute.Tensor,
    far: Float32,
    NR: Int32,
    N: Int32,
    TR1: Int32,
    W: Int32,
    ROW0: Int32,
    CSr: Int32,
    I32: cutlass.Constexpr,
    EARLY: cutlass.Constexpr,
    LK: cutlass.Constexpr,
):
    IT = _offset_type(I32)
    bx, p, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    smem = utils.SmemAllocator()
    LREC = LK * TILE
    sRec = smem.allocate_tensor(
        Float32, cute.make_layout((LREC, LRS), stride=(LRS, 1)), byte_alignment=16
    )
    sCand = smem.allocate_tensor(
        Float32, cute.make_layout((LREC, 4), stride=(4, 1)), byte_alignment=16
    )
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    sU = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
    sI = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    sAcc = cute.make_tensor(sCand.iterator, cute.make_layout((64, 8), stride=(8, 1)))
    g = Int32(0)
    row = bx
    if bx >= NR:
        g = Int32(1)
        row = bx - NR
    rowg = IT(p) * IT(NR) + IT(row)
    lt = (Int32(1) << lane) - Int32(1)
    hc = warp & Int32(1)
    rp = warp >> 1
    m0 = hc * 64 + lane
    skip = Int32(0)
    if const_expr(EARLY):
        if g == 1:
            gmv = ldo(gGm, rowg * 2 + 1)
            if gmv == Float32(0.0):
                skip = Int32(1)
    if skip != 0:
        obz = (rowg * 2 + 1) * IT(M)
        cute.make_ptr(
            Float32,
            gOcc.iterator.toint() + Int64(obz + tid) * Int64(4),
            gOcc.memspace,
            assumed_align=4,
        ).store(Float32(0.0))
        for cc in cutlass.range_constexpr(3):
            cute.make_ptr(
                Float32,
                gMom.iterator.toint() + Int64(obz * 3 + cc * LT + tid) * Int64(4),
                gMom.memspace,
                assumed_align=4,
            ).store(Float32(0.0))
    else:
        dist = Float32(0.0)
        dx = Float32(0.0)
        dy = Float32(0.0)
        dz = Float32(0.0)
        qx = Float32(0.0)
        qy = Float32(0.0)
        qz = Float32(0.0)
        cb = IT(0)
        pb = IT(p) * IT(N)
        ntile = (N + TILE - 1) // TILE
        whole = ntile <= LK
        cI = cute.make_rmem_tensor(cute.make_layout((LK, 3), stride=(3, 1)), Int32)
        cF = cute.make_rmem_tensor(cute.make_layout((LK, 3), stride=(3, 1)), Float32)
        if g == 0:
            dist, dx, dy, dz = ld_slot_i(gDist, gDisp, rowg * IT(CSr), tid, CSr, far)
        else:
            jg = pb + IT(ROW0 + row)
            qx, qy, qz = ldo3(gPos, jg * 3)
            rb = IT(p) * IT(TR1) + IT(row >> 7)
            e_lo0 = ldo(gRowptr, rb)
            e_hi0 = ldo(gRowptr, rb + 1)
            if tid == 0:
                sI[0] = ldo(gAmask, jg)
                sI[1] = ldo(gSid, jg)
                sI[2] = e_lo0
                sI[3] = e_hi0
            cb = IT(p) * IT(W) + IT(e_lo0)
            nt0 = e_hi0 - e_lo0
            if whole:
                nt0 = ntile
            lat_g1_load(gPos, gAmask, gSid, gCols, cb, pb, Int32(0), nt0, whole, N, tid, cI, cF, LK)
        if tid == 0:
            sU[0] = ldo(gGm, rowg * 2 + IT(g))
        gb = g * M
        c0 = ldo(gCent, gb + m0)
        c1 = ldo(gCent, gb + m0 + 32)
        w0 = ldo(gWid, gb + m0)
        w1 = ldo(gWid, gb + m0 + 32)
        rw0 = cute.arch.rcp_approx(w0)
        rw1 = cute.arch.rcp_approx(w1)
        kh0 = Float32(KSC_H) * rw0
        kh1 = Float32(KSC_H) * rw1
        ce = ldo(gEp, g * 3 + 0)
        alpha = ldo(gEp, g * 3 + 1)
        be = ldo(gEp, g * 3 + 2)
        if g == 1 and warp == 1:
            lo1 = warp_min(cute.arch.fmin(c0 - Float32(WSUP) * w0, c1 - Float32(WSUP) * w1))
            if lane == 0:
                sU[1] = lo1
        rc = cute.arch.rcp_approx(ce)
        blh = be * Float32(LOG2E_H)
        bll = cute.math.fma(be, Float32(LOG2E_H), -blh) + be * Float32(LOG2E_L)
        c2m = ce * ce * Float32(1.0001)
        acc = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        for i in cutlass.range_constexpr(8):
            acc[i] = Float32(0.0)
        cute.arch.sync_threads()
        gm = sU[0]
        one_half = False
        if g == 1 and gm != Float32(0.0):
            one_half = ce <= sU[1]
        if one_half:
            rp = warp
            if hc == 1:
                hc = Int32(0)
                m0 = lane
                c0 = ldo(gCent, gb + lane)
                c1 = ldo(gCent, gb + lane + 32)
                w0 = ldo(gWid, gb + lane)
                w1 = ldo(gWid, gb + lane + 32)
                rw0 = cute.arch.rcp_approx(w0)
                rw1 = cute.arch.rcp_approx(w1)
                kh0 = Float32(KSC_H) * rw0
                kh1 = Float32(KSC_H) * rw1
        if gm != Float32(0.0):
            if g == 0:
                r = Int32(0)
                cont = Int32(1)
                while cont != 0:
                    live = dist < far
                    d2 = dx * dx + dy * dy + dz * dz
                    cand = live and (dist == Float32(0.0) or d2 < c2m)
                    bal = cute.arch.vote_ballot_sync(cand)
                    if lane == 0:
                        sCnt[warp] = cute.arch.popc(bal)
                    if tid == LT - 1:
                        nx = Int32(0)
                        if live and (r + 1) * LT < CSr:
                            nx = Int32(1)
                        sCnt[8] = nx
                    cute.arch.sync_threads()
                    off = Int32(0)
                    tot = Int32(0)
                    for w in cutlass.range_constexpr(WARPS):
                        cw = sCnt[w]
                        if Int32(w) < warp:
                            off = off + cw
                        tot = tot + cw
                    cont = sCnt[8]
                    if cand:
                        o = off + cute.arch.popc(bal & lt)
                        sCand[o, 0] = dx
                        sCand[o, 1] = dy
                        sCand[o, 2] = dz
                        sCand[o, 3] = dist
                    r = r + 1
                    if cont != 0:
                        dist, dx, dy, dz = ld_slot_i(
                            gDist, gDisp, rowg * IT(CSr), r * LT + tid, CSr, far
                        )
                    cute.arch.sync_threads()
                    if tid < tot:
                        v = sCand[tid, None].load()
                        dh = Float32(0.0)
                        dl = Float32(0.0)
                        if v[3] != Float32(0.0):
                            dh, dl = dist_df(
                                v[0], v[1], v[2], Float32(0.0), Float32(0.0), Float32(0.0), False
                            )
                        env = Float32(0.0)
                        if dh < ce:
                            env = envelope(dh, dl, ce, rc, alpha, blh, bll)
                        lat_put_rec(sRec, tid, dh, dl, env, v[0], v[1], v[2])
                    cute.arch.sync_threads()
                    lat_replay2(sRec, rp, tot, c0, c1, kh0, kh1, acc, 2)
                    cute.arch.sync_threads()
            else:
                am = sI[0]
                sr = sI[1]
                nt = sI[3] - sI[2]
                if whole:
                    nt = ntile
                if am != 0 and sr >= 0:
                    for r0 in cutlass.range(0, nt, LK, unroll=1):
                        bals = []
                        for k in cutlass.range_constexpr(LK):
                            ddx = qx - cF[k, 0]
                            ddy = qy - cF[k, 1]
                            ddz = qz - cF[k, 2]
                            d2 = ddx * ddx + ddy * ddy + ddz * ddz
                            cand = cI[k, 0] < N and cI[k, 1] != 0 and cI[k, 2] == sr and d2 < c2m
                            bal = cute.arch.vote_ballot_sync(cand)
                            bals.append(bal)
                            if lane == 0:
                                sCnt[k * WARPS + warp] = cute.arch.popc(bal)
                        cute.arch.sync_threads()
                        base = Int32(0)
                        for k in cutlass.range_constexpr(LK):
                            off = base
                            for w in cutlass.range_constexpr(WARPS):
                                cw = sCnt[k * WARPS + w]
                                if Int32(w) < warp:
                                    off = off + cw
                                base = base + cw
                            if (bals[k] & (Int32(1) << lane)) != 0:
                                o = off + cute.arch.popc(bals[k] & lt)
                                sCand[o, 0] = cF[k, 0]
                                sCand[o, 1] = cF[k, 1]
                                sCand[o, 2] = cF[k, 2]
                        if r0 + LK < nt:
                            lat_g1_load(
                                gPos,
                                gAmask,
                                gSid,
                                gCols,
                                cb,
                                pb,
                                r0 + LK,
                                nt,
                                whole,
                                N,
                                tid,
                                cI,
                                cF,
                                LK,
                            )
                        cute.arch.sync_threads()
                        for c in cutlass.range(tid, base, LT, unroll=1):
                            v = sCand[c, None].load()
                            rx, rxl = two_sum(qx, -v[0])
                            ry, ryl = two_sum(qy, -v[1])
                            rz, rzl = two_sum(qz, -v[2])
                            dh, dl = dist_df(rx, ry, rz, rxl, ryl, rzl, True)
                            env = Float32(0.0)
                            if dh < ce:
                                env = envelope(dh, dl, ce, rc, alpha, blh, bll)
                            lat_put_rec(sRec, c, dh, dl, env, rx, ry, rz)
                        cute.arch.sync_threads()
                        if one_half:
                            lat_replay2(sRec, rp, base, c0, c1, kh0, kh1, acc, 4)
                        else:
                            lat_replay2(sRec, rp, base, c0, c1, kh0, kh1, acc, 2)
                        cute.arch.sync_threads()
        sAcc4 = cute.make_tensor(sRec.iterator, cute.make_layout((3, 8, 32), stride=(256, 32, 1)))
        if one_half:
            if warp != 0:
                for i in cutlass.range_constexpr(8):
                    sAcc4[warp - 1, i, lane] = acc[i]
        else:
            if rp == 1:
                for i in cutlass.range_constexpr(8):
                    sAcc[hc * 32 + lane, i] = acc[i]
        cute.arch.sync_threads()
        if warp < 2:
            if one_half:
                if warp == 0:
                    for i in cutlass.range_constexpr(8):
                        acc[i] = (
                            ((acc[i] + sAcc4[0, i, lane]) + sAcc4[1, i, lane]) + sAcc4[2, i, lane]
                        ) * gm
                else:
                    for i in cutlass.range_constexpr(8):
                        acc[i] = Float32(0.0)
            else:
                for i in cutlass.range_constexpr(8):
                    acc[i] = (acc[i] + sAcc[warp * 32 + lane, i]) * gm
            ob = (rowg * 2 + IT(g)) * IT(M) + IT(warp * 64 + lane)
            po = cute.make_ptr(
                Float32,
                gOcc.iterator.toint() + Int64(ob) * Int64(4),
                gOcc.memspace,
                assumed_align=4,
            )
            po.store(acc[0])
            (po + 32).store(acc[4])
            pm = cute.make_ptr(
                Float32,
                gMom.iterator.toint() + Int64(ob * 3) * Int64(4),
                gMom.memspace,
                assumed_align=4,
            )
            pm.store(acc[1])
            (pm + 1).store(acc[2])
            (pm + 2).store(acc[3])
            (pm + 96).store(acc[5])
            (pm + 97).store(acc[6])
            (pm + 98).store(acc[7])


@cute.kernel
def dm_kernel(
    gDisp: cute.Tensor,
    gDist: cute.Tensor,
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gCent: cute.Tensor,
    gWid: cute.Tensor,
    gEp: cute.Tensor,
    gGm: cute.Tensor,
    gRowptr: cute.Tensor,
    gCols: cute.Tensor,
    gOcc: cute.Tensor,
    gMom: cute.Tensor,
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    far: Float32,
    C: Int32,
    NR: Int32,
    N: Int32,
    TR1: Int32,
    W: Int32,
    ROW0: Int32,
    nq: Int32,
    nquads: Int32,
    ntask: Int32,
    aoff: Int64,
    toff: Int64,
    SPLIT: cutlass.Constexpr,
    BOX: cutlass.Constexpr,
    LAT: cutlass.Constexpr,
    RUN: cutlass.Constexpr = False,
    G1Q: cutlass.Constexpr = False,
    LI32: cutlass.Constexpr = False,
    LEARLY: cutlass.Constexpr = False,
    LLK: cutlass.Constexpr = 2,
):
    """The forward kernel."""
    if const_expr(LAT):
        lat_body(
            gDisp,
            gDist,
            gPos,
            gAmask,
            gSid,
            gCent,
            gWid,
            gEp,
            gGm,
            gRowptr,
            gCols,
            gOcc,
            gMom,
            far,
            NR,
            N,
            TR1,
            W,
            ROW0,
            C,
            LI32,
            LEARLY,
            LLK,
        )
    else:
        main_body(
            gDisp,
            gDist,
            gPos,
            gAmask,
            gSid,
            gCent,
            gWid,
            gEp,
            gGm,
            gRowptr,
            gCols,
            gOcc,
            gMom,
            gBox,
            gAtom,
            far,
            C,
            NR,
            N,
            TR1,
            W,
            ROW0,
            nq,
            nquads,
            ntask,
            aoff,
            toff,
            SPLIT,
            BOX,
            RUN,
            G1Q,
        )


@cute.jit
def write_zero_vec(gOcc: cute.Tensor, gMom: cute.Tensor, rowg, g, lane: Int32):
    """A masked (row, group): its 128 occ and 384 moment floats as exact zeros, 4 coalesced 16-byte stores per lane."""
    ob = (rowg * Int64(G) + Int64(g)) * Int64(M)
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for i in cutlass.range_constexpr(4):
        z4[i] = Float32(0.0)
    zv = z4.load()
    cute.make_tensor(gptr16(gOcc, ob + Int64(4 * lane)), cute.make_layout(4)).store(zv)
    for i in cutlass.range_constexpr(3):
        cute.make_tensor(
            gptr16(gMom, ob * Int64(3) + Int64(4 * (32 * i + lane))), cute.make_layout(4)
        ).store(zv)


@cute.jit
def write_acc(gOcc: cute.Tensor, gMom: cute.Tensor, acc, rowg, g, gm: Float32, lane: Int32):
    ob = (rowg * Int64(G) + Int64(g)) * Int64(M)
    po = gptr(gOcc, ob)
    pm = gptr(gMom, ob * Int64(3))
    po = po + lane
    pm = pm + 3 * lane
    if gm != Float32(1.0) and gm != Float32(0.0):
        for i in cutlass.range_constexpr(16):
            acc[i] = acc[i] * gm
    for k in cutlass.range_constexpr(4):
        (po + 32 * k).store(acc[4 * k + 0])
        (pm + 96 * k + 0).store(acc[4 * k + 1])
        (pm + 96 * k + 1).store(acc[4 * k + 2])
        (pm + 96 * k + 2).store(acc[4 * k + 3])


@cute.kernel
def box_kernel(
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    N: Int32,
    NB: Int32,
    NT: Int32,
    aoff: Int64,
    toff: Int64,
):
    """CTA = one 128-column tile of one pack, warp w = its 32-column group w, lane = column."""
    t, p, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    _gdc_launch()
    smem = utils.SmemAllocator()
    sB = smem.allocate_tensor(
        Float32, cute.make_layout((WARPS, 8), stride=(8, 1)), byte_alignment=16
    )
    g = t * WARPS + warp
    j = g * 32 + lane
    lx = Float32(3.0e38)
    ly = Float32(3.0e38)
    lz = Float32(3.0e38)
    hx = Float32(-3.0e38)
    hy = Float32(-3.0e38)
    hz = Float32(-3.0e38)
    smn = Int32(0x7FFFFFFF)
    smx = Int32(-0x7FFFFFFF)
    if j < N:
        ax = Float32(0.0)
        ay = Float32(0.0)
        az = Float32(0.0)
        asi = Int32(-1)
        jj = Int64(p) * Int64(N) + Int64(j)
        if ldg(gAmask, jj) != 0:
            asi = ldg(gSid, jj)
            smn = asi
            smx = smn
            ax = ldg(gPos, jj * Int64(3) + Int64(0))
            ay = ldg(gPos, jj * Int64(3) + Int64(1))
            az = ldg(gPos, jj * Int64(3) + Int64(2))
            lx = ax
            ly = ay
            lz = az
            hx = lx
            hy = ly
            hz = lz
        av = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        av[0] = ax
        av[1] = ay
        av[2] = az
        av[3] = asi.bitcast(Float32)
        cute.make_tensor(gptr16(gAtom, aoff + jj * Int64(4)), cute.make_layout(4)).store(av.load())
    lx = warp_min(lx)
    ly = warp_min(ly)
    lz = warp_min(lz)
    hx = warp_max(hx)
    hy = warp_max(hy)
    hz = warp_max(hz)
    smn = warp_imin(smn)
    smx = warp_imax(smx)
    v = lx
    if lane == 1:
        v = ly
    if lane == 2:
        v = lz
    if lane == 3:
        v = hx
    if lane == 4:
        v = hy
    if lane == 5:
        v = hz
    if lane == 6:
        v = smn.bitcast(Float32)
    if lane == 7:
        v = smx.bitcast(Float32)
    if lane < 8:
        sB[warp, lane] = v
        if g < NB:
            gptr(gBox, (Int64(p) * Int64(NB) + Int64(g)) * Int64(8) + Int64(lane)).store(v)
    cute.arch.sync_threads()
    if tid < 8:
        r = sB[0, tid]
        ri = r.bitcast(Int32)
        for w in cutlass.range_constexpr(1, WARPS):
            u = sB[w, tid]
            if tid < 3:
                r = cute.arch.fmin(r, u)
            elif tid < 6:
                r = cute.arch.fmax(r, u)
            elif tid == 6:
                ui = u.bitcast(Int32)
                if ui < ri:
                    ri = ui
            else:
                ui = u.bitcast(Int32)
                if ui > ri:
                    ri = ui
        if tid >= 6:
            r = ri.bitcast(Float32)
        gptr(gBox, toff + (Int64(p) * Int64(NT) + Int64(t)) * Int64(8) + Int64(tid)).store(r)


@cute.jit
def box_host(
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    P: Int32,
    N: Int32,
    aoff: Int64,
    toff: Int64,
    stream: cuda.CUstream,
):
    NB = (N + 31) // 32
    NT = (N + TILE - 1) // TILE
    box_kernel(gPos, gAmask, gSid, gBox, gAtom, N, NB, NT, aoff, toff).launch(
        grid=(NT, P, 1), block=(THREADS, 1, 1), smem=WARPS * 8 * 4 + 64, stream=stream
    )


@cute.jit
def dm_host(
    gDisp: cute.Tensor,
    gDist: cute.Tensor,
    gPos: cute.Tensor,
    gAmask: cute.Tensor,
    gSid: cute.Tensor,
    gCent: cute.Tensor,
    gWid: cute.Tensor,
    gEp: cute.Tensor,
    gGm: cute.Tensor,
    gRowptr: cute.Tensor,
    gCols: cute.Tensor,
    gOcc: cute.Tensor,
    gMom: cute.Tensor,
    gBox: cute.Tensor,
    gAtom: cute.Tensor,
    far: Float32,
    C: Int32,
    P: Int32,
    NR: Int32,
    N: Int32,
    TR1: Int32,
    W: Int32,
    ROW0: Int32,
    stream: cuda.CUstream,
    SPLIT: cutlass.Constexpr,
    BOX: cutlass.Constexpr,
    MINBL: cutlass.Constexpr,
    LAT: cutlass.Constexpr,
    LI32: cutlass.Constexpr,
    LMB: cutlass.Constexpr,
    LLK: cutlass.Constexpr,
    LEARLY: cutlass.Constexpr = True,
    RUN: cutlass.Constexpr = False,
    G1Q: cutlass.Constexpr = False,
):
    if const_expr(LAT):
        dm_kernel(
            gDisp,
            gDist,
            gPos,
            gAmask,
            gSid,
            gCent,
            gWid,
            gEp,
            gGm,
            gRowptr,
            gCols,
            gOcc,
            gMom,
            gBox,
            gAtom,
            far,
            C,
            NR,
            N,
            TR1,
            W,
            ROW0,
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            False,
            False,
            True,
            False,
            False,
            LI32,
            LEARLY,
            LLK,
        ).launch(
            grid=(NR * 2, P, 1),
            block=(LT, 1, 1),
            smem=lat_smem(LLK),
            stream=stream,
            min_blocks_per_mp=LMB,
        )
        return
    aoff = Int64(P) * Int64((N + 31) // 32) * Int64(8)
    toff = aoff + Int64(P) * Int64(N) * Int64(4)
    if const_expr(BOX):
        box_host(gPos, gAmask, gSid, gBox, gAtom, P, N, aoff, toff, stream)
    nq = (NR + WARPS - 1) // WARPS
    quads = nq * P
    ntask = NR * P * 2
    if const_expr(RUN):
        nq = (NR + RUNR - 1) // RUNR
        quads = NR * P
        ntask = quads + nq * P
    nb = (ntask + WARPS - 1) // WARPS
    maxb = MAXB * OVERSUB
    if W <= 4:
        maxb = MAXB * 2
    if const_expr(SPLIT):
        if const_expr(G1Q):
            ntask = quads + quads
        else:
            ntask = quads + NR * P
        nb = ntask
        maxb = MAXB
    if nb > maxb:
        nb = maxb
    dm_kernel(
        gDisp,
        gDist,
        gPos,
        gAmask,
        gSid,
        gCent,
        gWid,
        gEp,
        gGm,
        gRowptr,
        gCols,
        gOcc,
        gMom,
        gBox,
        gAtom,
        far,
        C,
        NR,
        N,
        TR1,
        W,
        ROW0,
        nq,
        quads,
        ntask,
        aoff,
        toff,
        SPLIT,
        BOX,
        False,
        RUN,
        G1Q,
    ).launch(
        grid=(nb, 1, 1),
        block=(THREADS, 1, 1),
        smem=SMEM_SPLIT if const_expr(SPLIT) else (SMEM_RUN if const_expr(RUN) else SMEM),
        stream=stream,
        use_pdl=(BOX) and not NO_PDL,
        min_blocks_per_mp=MINBL,
    )


_COMPILED = {}
_I32MAX = (1 << 31) - 1
LAT_ROWS_ANY = 768
LAT_ROWS_WIDE = 1024
LAT_MID_C = 128
LAT_LONG_C = 160
G1Q_MAX_ROWS = 4096
G1Q_MAX_C = 384
LAT_ROWS_BOX = 512
LAT_ROWS_SPARSE = 1024
LAT_SPARSE_TPR = 2
RUN_MIN_ROWS = 32768
LAT_FORCE_MB = 0
LAT_EARLY = False


def _fake_dyn(a):
    """Dynamic-layout fake of a contiguous argument."""
    t = from_dlpack(a, enable_tvm_ffi=True)
    if a.dim() >= 1 and a.stride(-1) == 1:
        return t.mark_layout_dynamic(leading_dim=a.dim() - 1)
    return t.mark_layout_dynamic()


def workspace_floats(P, N):
    """Floats of the caller-provided workspace ``gbox`` (pure Python, from the shapes alone): for N >= BOX_MIN_N, P ceil(N / 32) 8-float column-group box records, P N packed atoms (x, y, z, sid bits) and P ceil(N / 128) 8-float tile box records; 0 below."""
    if N < BOX_MIN_N:
        return 0
    return P * (((N + 31) // 32) * 8 + N * 4 + ((N + TILE - 1) // TILE) * 8)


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
    occ,
    moment,
    gbox=None,
):
    if not _COMPILED:
        _set_arch(pos.device)
    """Destination-passing forward.  ``gbox``: the caller's workspace of ``workspace_floats(P, N)`` fp32 (written by
    the in-file box pre-pass before the main kernel reads it); run() allocates nothing when it is supplied."""
    P, NR, C = nbr_dist.shape
    N = pos.shape[1]
    TR1 = tile_rowptr.shape[1]
    W = tile_cols.shape[1]
    quads = P * ((NR + WARPS - 1) // WARPS)
    split = quads + P * NR <= 2 * MAXB
    box = N >= BOX_MIN_N and W > 4
    rows = P * NR
    tr = max(TR1 - 1, 1)
    g1q = False
    if N < BOX_MIN_N:
        lat_rows = LAT_ROWS_ANY
        if N >= 2 * TILE or C >= LAT_MID_C:
            lat_rows = LAT_ROWS_WIDE
        if C >= LAT_LONG_C:
            lat_rows = LAT_ROWS_ANY
        lat = rows <= lat_rows
        if not lat:
            g1q = LAT_LONG_C <= C <= G1Q_MAX_C and rows <= G1Q_MAX_ROWS
            split = g1q
    else:
        lat = rows <= LAT_ROWS_BOX or (rows <= LAT_ROWS_SPARSE and W <= LAT_SPARSE_TPR * tr)
    li32, lmb, lk = False, 0, 0
    if lat:
        box = False
        split, g1q = False, False
        li32 = max(P * N * 3, P * NR * C * 3, P * NR * G * M * 3, P * W, P * TR1) < _I32MAX
        lmb = LMINB_FEW if P * NR * 2 <= NUM_SMS * LMINB_FEW else LMINB
        if LAT_FORCE_MB:
            lmb = LAT_FORCE_MB
        lk = LK_BIG
        if N <= LK_SMALL * TILE:
            lk = 1 if N <= TILE else LK_SMALL
    early = lat and lmb == LMINB
    ws = occ
    if box:
        need = workspace_floats(P, N)
        if gbox is None or gbox.dtype != torch.float32 or gbox.numel() < need:
            raise ValueError(
                f"dm_fwd: the box pre-pass workspace gbox (>= {need} float32, workspace_floats(P={P}, N={N})) must be passed in: run() does not allocate"
            )
        ws = gbox
    args = [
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
        occ,
        moment,
        ws,
        ws,
    ]
    minbl = MINB
    if split:
        split_tasks = quads + (quads if g1q else P * NR)
        minbl = MINB_TINY if split_tasks <= 148 * MINB_TINY else MINB_SPLIT
    if lat:
        minbl = 0
    run_cls = box and not split and P * NR >= RUN_MIN_ROWS
    key = (split, box, minbl, lat, li32, lmb, lk, early, run_cls, g1q)
    fn = _COMPILED.get(key)
    if fn is None:
        fakes = [_fake_dyn(a) for a in args]
        fn = cute.compile(
            dm_host,
            *fakes,
            Float32(12.0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            split,
            box,
            minbl,
            lat,
            li32,
            lmb,
            lk,
            early,
            run_cls,
            g1q,
            options="--enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    fn(*args, 2.0 * float(list_cutoff), C, P, NR, N, TR1, W, int(row0))
