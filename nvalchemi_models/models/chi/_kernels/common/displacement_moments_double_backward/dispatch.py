# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Displacement-moments double backward, fp32, CuTe DSL.
#
# Launch 1 (dm_prep): per-group basis tables, scaled so the hot loops need one FFMA per Gaussian argument
#   (tA = sqrt(k) / w, tB = c tA, k = log2(e) / 2; y = z / w and 1 / w^2 are rebuilt from tA), a d -> centre-
#   window LUT (NB buckets over [0, dmax), conservative [blo, bhi) from prefix-max(c + 8w) / suffix-min(c - 8w)),
#   and the zero-init of everything accumulated atomically (g2_pos, g2_eparams, the task counter).
# Launch 2 (dm_main, PDL after the prep): persistent CTAs of independent warps pulling (row, group) tasks from
#   one atomic counter (group-1 tasks first: they are the heavy ones; packs interleaved).  Per task the pairs
#   (group 0: live non-self image-list slots; group 1: same-sample atoms) are ballot-compacted into a per-warp
#   smem ring and processed 32 at a time:
#     step 1 (lane = pair): centre window from the LUT, the 12 cotangent-channel x derivative-order Gaussian sums
#       over the window (packed two-wide fma.f32x2), then the envelope derivatives and the per-pair second-order
#       terms (g2_nbr_disp row-owned / g2_pos row term + column atomics, g2_eparams partials) and an 8-float
#       step-2 record A = (d, kap0, kap1, E qx), B = (E qy, E qz, ry, rz) (rx is re-read from the staging ring);
#     step 2 (lane = centre): g2_gocc / g2_gmom accumulate in the warp's shared accumulator rows.  Per batch the
#       cheaper slot set is chosen (warp-uniform cost model): 32-centre slots at 8-aligned starts, one slot per
#       pair whenever its window fits (Morton-ordered columns give d-coherent batches), or fixed 32-aligned slots
#       (spread-out batches).  Only non-empty slots are visited; per slot the accumulators are loaded once,
#       registers accumulate over the slot's pairs (ballot mask walked on the uniform datapath, so each centre
#       evaluation costs only its vector math), and are written back once.
# One unconditional CTA barrier (after the table load) in the main kernel and one in the CTA-uniform table branch
# of the prep; everything else is warp-synchronous (__syncwarp between the per-slot accumulator write-backs).
# Memory overlap (large packs): when the pack has group-1 work (its tile CSR lists a tile pair; only a placement
#   choice -- both tasks of a row read the same flag), every row's group-0 g2_nbr_disp zero tail (slots past the
#   chunks the group-0 task scans) is written by the row's early group-1 task with 32-byte evict-first stores, so
#   the bulk output stores overlap the group-1 compute (disjoint slot ranges, same deterministic live-chunk scan).
# One CTA per SM (the basis tables live once per SM) whose warp count is a kernel constexpr by size class:
#   28 warps for large packs, 12 for small tail-bound ones.
# Latency: the kernel is bound by per-task chains of dependent global loads as much as by issue, so every task
#   issues its independent loads together: the prologue reads group 0's mask, the tile-CSR flag and the first LB
#   list chunks' distances (kept as per-lane liveness bits) in one round trip, the row's cotangents are one unrolled
#   batch of loads, and the group-1 column scan prefetches its next chunk's mask / sample ids.
# Zero stores (the g2_nbr_disp tail past the scanned list chunks, masked groups' g2_gocc / g2_gmom) are bulk async
#   copies (cp.async.bulk shared::cta -> global) of a 16 KB zeroed CTA buffer issued by one lane, so the ~0.5 GB of
#   zeros per large pack costs no per-lane store instructions; each warp waits for its bulk group before exit.
# The double backward is the VJP of the full backward with both flags on: the oracle ignores want_geom /
# want_params, so this kernel computes every output regardless of them.
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from chi_contract import check_dm_dbl_bwd as _contract_check_dm_dbl_bwd
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims

# Per-arch switches, set by run() before the first compile of a shape class (read through cutlass.const_expr: the sm_100 build is
# unchanged).  NO_PK: the packed f32x2 instructions are sm_100-only, so Hopper / Ampere run the two scalar IEEE-RN fmas (same bits).
# NO_PDL: griddepcontrol is sm_90+.  NO_BULK: cp.async.bulk shared -> global and the L1 prefetch hint are sm_90+ (Ampere: 16-byte zero stores, vec off, no prefetch).
NO_PK = False
NO_PDL = False
NO_BULK = False


def _pk_fma(a, b, c):
    if cutlass.const_expr(NO_PK):
        return (
            cute.math.fma(a[0], b[0], c[0], rounding=cute.math.RoundingMode.NEAREST_EVEN),
            cute.math.fma(a[1], b[1], c[1], rounding=cute.math.RoundingMode.NEAREST_EVEN),
        )
    return cute.arch.fma_packed_f32x2(a, b, c)


@cute.jit
def _gdc_wait():
    if cutlass.const_expr(not NO_PDL):
        cute.arch.griddepcontrol_wait()


@cute.jit
def _gdc_launch():
    if cutlass.const_expr(not NO_PDL):
        cute.arch.griddepcontrol_launch_dependents()


WARPS = 4
THREADS = WARPS * 32
STG = 64  # staging slots per warp (< 32 pending + 32 new)
NB = 256  # window LUT buckets per group
KG = 0.7213475204444817  # log2(e) / 2
SKG = 0.8493218002880191  # sqrt(KG)
LN2 = 0.6931471805599453
IKG = 1.0 / KG
ZQ = 64.0 * KG  # |z| < 8  <=>  (sqrt(KG) z)^2 < 64 KG
SLOTC = 24  # step-2 cost model: instructions per non-empty slot / per evaluation
EVALC = 17
WARPS_HUGE = (
    30  # warps of the one CTA per SM by pack size (P N rows): huge task pools fill 30 warps,
)
WARPS_BIG = 30  # large packs: 30 warps fit the 64-register and shared-memory budgets
WARPS_SMALL = 12
WARPS_SM80 = 20  # ~7 KB of shared memory per warp + ~15 KB fixed: 20 warps fit A100's 163 KB opt-in (30 need ~230 KB)
SMALL_ROWS = 6000
HUGE_ROWS = 30000
# (warps per CTA, tile-CSR placement flag, fixed group-0 slots) per size class
_CFG = {
    "huge": (WARPS_HUGE, True, True),
    "big": (WARPS_BIG, True, True),
    "small": (WARPS_SMALL, False, False),
}
LB = 4  # list chunks whose liveness the task prologue reads up front
ZB = 3072  # floats in the CTA's zero buffer (exact 3*C maximum bulk-zero span)
WM = 8.001  # window bound slightly wider than the exact 8-width skip test


def _cdiv(a, b):
    return (a + b - 1) // b


@cute.kernel
def dm_prep_kernel(
    centers: cute.Tensor,
    width: cute.Tensor,
    wsf: cute.Tensor,
    wsi: cute.Tensor,
    g2p: cute.Tensor,
    g2e: cute.Tensor,
    npos: cutlass.Int32,
    neps: cutlass.Int32,
    nseed: cutlass.Int32,
    nG: cutlass.Constexpr,
    nM: cutlass.Constexpr,
):
    # CTA g < G builds group g's tables (scaled basis, window LUT); every CTA takes part in the grid-stride
    # zero-init of the atomically accumulated outputs and the task counter.  The only barrier sits inside the
    # CTA-uniform `bidx < G` branch and is reached by every thread of those CTAs.
    _gdc_launch()
    LOGM = _log2ceil(nM)
    NCH = (nM + 31) // 32
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    gt = bidx * THREADS + tidx
    gsz = gdim * THREADS
    smem = cutlass.utils.SmemAllocator()
    sPm = smem.allocate_tensor(cutlass.Float32, cute.make_layout(nM), byte_alignment=16)
    sSm = smem.allocate_tensor(cutlass.Float32, cute.make_layout(nM), byte_alignment=16)
    if bidx < nG:
        g = bidx
        base = g * nM
        for m in cutlass.range(tidx, nM, THREADS):
            c = centers[base + m]
            iw = cutlass.Float32(1.0) / width[base + m]
            tA = iw * SKG
            wsf[4 * (base + m) + 0] = tA
            wsf[4 * (base + m) + 1] = c * tA
            wsf[4 * (base + m) + 2] = iw * (cutlass.Float32(1.0) / SKG)
            wsf[4 * (base + m) + 3] = iw * iw
        if warp == 0:
            # prefix max of (c + 8w), 32 at a time with a carried value
            carry = cutlass.Float32(-1.0e30)
            for ch in cutlass.range_constexpr(NCH):
                m = ch * 32 + lane
                mc = m if m < nM else nM - 1
                v = centers[base + mc] + WM * width[base + mc]
                v = v if m < nM else cutlass.Float32(-1.0e30)
                for sh in cutlass.range_constexpr(5):
                    o = cute.arch.shuffle_sync_up(v, 1 << sh)
                    v = cute.arch.fmax(v, o) if lane >= (1 << sh) else v
                v = cute.arch.fmax(v, carry)
                if m < nM:
                    sPm[m] = v
                carry = cute.arch.shuffle_sync(v, 31)
        if warp == 1:
            # suffix min of (c - 8w)
            carry = cutlass.Float32(1.0e30)
            for ch in cutlass.range_constexpr(NCH):
                m = nM - 1 - (ch * 32 + lane)
                mc = m if m >= 0 else 0
                v = centers[base + mc] - WM * width[base + mc]
                v = v if m >= 0 else cutlass.Float32(1.0e30)
                for sh in cutlass.range_constexpr(5):
                    o = cute.arch.shuffle_sync_up(v, 1 << sh)
                    v = cute.arch.fmin(v, o) if lane >= (1 << sh) else v
                v = cute.arch.fmin(v, carry)
                if m >= 0:
                    sSm[m] = v
                carry = cute.arch.shuffle_sync(v, 31)
        cute.arch.sync_threads()
        dmax = sPm[nM - 1]
        dlo = sSm[0]
        h = dmax * (cutlass.Float32(1.0) / NB)
        if tidx == 0:
            wsf[4 * nG * nM + 4 * g + 0] = dmax
            wsf[4 * nG * nM + 4 * g + 1] = cutlass.Float32(NB) / dmax
            wsf[4 * nG * nM + 4 * g + 2] = dlo
            wsf[4 * nG * nM + 4 * g + 3] = cutlass.Float32(0.0)
        for b in cutlass.range(tidx, NB, THREADS):
            blo_d = cutlass.Float32(b) * h - cutlass.Float32(0.01) * h
            bhi_d = cutlass.Float32(b + 1) * h + cutlass.Float32(0.01) * h
            # blo = first m with prefix-max > blo_d ; bhi = #m with suffix-min < bhi_d
            blo = cutlass.Int32(0)
            cn = cutlass.Int32(nM)
            bhi = cutlass.Int32(0)
            cn2 = cutlass.Int32(nM)
            for it in cutlass.range_constexpr(LOGM):
                half = cn >> 1
                mid = blo + half
                midc = mid if mid < nM else nM - 1
                pv = sPm[midc]
                right = (cn > 0) & (pv <= blo_d)
                blo = (mid + 1) if right else blo
                cn = (cn - half - 1) if right else half
                half2 = cn2 >> 1
                mid2 = bhi + half2
                midc2 = mid2 if mid2 < nM else nM - 1
                sv = sSm[midc2]
                right2 = (cn2 > 0) & (sv < bhi_d)
                bhi = (mid2 + 1) if right2 else bhi
                cn2 = (cn2 - half2 - 1) if right2 else half2
            bhi = bhi if bhi > blo else blo
            wsi[2 + g * NB + b] = blo + (bhi << 16)
    if gt == 0:
        wsi[0] = nseed
        wsi[1] = nseed
    for e in cutlass.range(gt, npos, gsz):
        g2p[e] = cutlass.Float32(0.0)
    for e in cutlass.range(gt, neps, gsz):
        g2e[e] = cutlass.Float32(0.0)


def _log2ceil(n):
    k = 0
    while (1 << k) < n + 1:
        k += 1
    return k


@cute.jit
def _process_batch(
    n: cutlass.Int32,
    g: cutlass.Int32,
    lane: cutlass.Int32,
    sLut: cute.Tensor,
    sG: cute.Tensor,
    sStg: cute.Tensor,
    sStgI: cute.Tensor,
    sRec: cute.Tensor,
    sTab2: cute.Tensor,
    sAcc: cute.Tensor,
    racc: cute.Tensor,
    f0: cute.Tensor,
    cg: cutlass.Float32,
    ag: cutlass.Float32,
    bg: cutlass.Float32,
    ec: cutlass.Float32,
    ea: cutlass.Float32,
    eb: cutlass.Float32,
    invc: cutlass.Float32,
    hinv: cutlass.Float32,
    pG2N: cute.Pointer,
    pG2P: cute.Pointer,
    nM: cutlass.Constexpr,
    NS8: cutlass.Constexpr,
    fixg0: cutlass.Constexpr,
):
    one = cutlass.Float32(1.0)
    zero = cutlass.Float32(0.0)
    OKALL = (nM % 32 == 0) and (NS8 <= 32)
    # ---------------- step 1: lane = pair.  Partly filled batches split each live pair's centre window over
    # 2 or 4 lanes, then butterfly-reduce the twelve partial sums back to its owning lane.
    act = lane < n
    pwl = cutlass.Int32(5) if n > 16 else (cutlass.Int32(4) if n > 8 else cutlass.Int32(3))
    pl = lane & ((cutlass.Int32(1) << pwl) - 1)
    part = lane >> pwl
    actp = pl < n
    sa = sStg[None, pl].load()
    rx = sa[0]
    ry = sa[1]
    rz = sa[2]
    dsg = sa[3]
    dg = dsg > zero
    d = dsg if dg else -dsg
    d = d if actp else one
    invd = cute.arch.rcp_approx(d)
    invd = invd if dg else zero

    # conservative centre window from the LUT
    bf = d * hinv
    bi = cutlass.Int32(bf)
    bi = bi if bi < NB - 1 else NB - 1
    bi = bi if bi > 0 else 0
    blo = cutlass.Int32(0)
    bhi = cutlass.Int32(0)
    if cutlass.const_expr(nM <= 255):
        # packed 16-bit entries (blo | bhi << 8)
        wv = cutlass.Int32(sLut[g * NB + bi])
        blo = (wv & 0xFF) if actp else cutlass.Int32(0)
        bhi = (wv >> 8) if actp else cutlass.Int32(0)
    else:
        wv = sLut[g * NB + bi]
        blo = (wv & 0xFFFF) if actp else cutlass.Int32(0)
        bhi = (wv >> 16) if actp else cutlass.Int32(0)
    wln = bhi - blo
    wlo = blo + ((wln * part) >> (5 - pwl))
    whi = blo + ((wln * (part + 1)) >> (5 - pwl))

    # cotangent-weighted Gaussian sums over the window, per cotangent channel (go, gmx, gmy, gmz) and
    # derivative order (G, G1 = dG/dd, G2 = d2G/dd2), packed two-wide FMAs; P_k = S_k,o + r . S_k,m
    S0o = zero
    S1o = zero
    S0x = zero
    S1x = zero
    S0y = zero
    S1y = zero
    S0z = zero
    S1z = zero
    S2o = zero
    S2x = zero
    S2y = zero
    S2z = zero
    tb0 = g * nM
    for m in cutlass.range(wlo, whi, unroll=2):
        tv = sTab2[None, tb0 + m].load()
        tA = tv[0]
        zz = d * tA - tv[1]
        zq = zz * zz
        Gv = cute.exp2(-zq, approx=True, ftz=True)
        Gv = Gv if zq < ZQ else zero
        u = tA * Gv
        G1 = zz * u
        G2 = (tA * u) * (zq - KG)
        gv = sG[None, m].load()
        S0o, S1o = _pk_fma((gv[0], gv[0]), (Gv, G1), (S0o, S1o))
        S0x, S1x = _pk_fma((gv[1], gv[1]), (Gv, G1), (S0x, S1x))
        S0y, S1y = _pk_fma((gv[2], gv[2]), (Gv, G1), (S0y, S1y))
        S0z, S1z = _pk_fma((gv[3], gv[3]), (Gv, G1), (S0z, S1z))
        S2o, S2x = _pk_fma((gv[0], gv[1]), (G2, G2), (S2o, S2x))
        S2y, S2z = _pk_fma((gv[2], gv[3]), (G2, G2), (S2y, S2z))
    if pwl < 5:
        for xo in cutlass.range_constexpr(2):
            if (pwl < 4) | (xo == 1):
                msk = 8 << xo
                S0o = S0o + cute.arch.shuffle_sync_bfly(S0o, msk)
                S1o = S1o + cute.arch.shuffle_sync_bfly(S1o, msk)
                S0x = S0x + cute.arch.shuffle_sync_bfly(S0x, msk)
                S1x = S1x + cute.arch.shuffle_sync_bfly(S1x, msk)
                S0y = S0y + cute.arch.shuffle_sync_bfly(S0y, msk)
                S1y = S1y + cute.arch.shuffle_sync_bfly(S1y, msk)
                S0z = S0z + cute.arch.shuffle_sync_bfly(S0z, msk)
                S1z = S1z + cute.arch.shuffle_sync_bfly(S1z, msk)
                S2o = S2o + cute.arch.shuffle_sync_bfly(S2o, msk)
                S2x = S2x + cute.arch.shuffle_sync_bfly(S2x, msk)
                S2y = S2y + cute.arch.shuffle_sync_bfly(S2y, msk)
                S2z = S2z + cute.arch.shuffle_sync_bfly(S2z, msk)
    P0 = S0o + rx * S0x + ry * S0y + rz * S0z
    P1 = (S1o + rx * S1x + ry * S1y + rz * S1z) * (-IKG)
    P2 = (S2o + rx * S2x + ry * S2y + rz * S2z) * (IKG * IKG)
    V0x = S0x
    V0y = S0y
    V0z = S0z
    V1x = S1x * (-IKG)
    V1y = S1y * (-IKG)
    V1z = S1z * (-IKG)

    sq = sStg[None, STG + lane].load()
    qx = sq[0]
    qy = sq[1]
    qz = sq[2]
    pid = cutlass.Int32(0)
    if act:
        pid = cutlass.Int32(sq[3])
    # envelope E = (1 - x^a)^b and its derivatives (0 < x = d / c < 1 by the staging filter)
    x = d * invc
    x = x if act else cutlass.Float32(0.5)
    lx2 = cute.log2(x, approx=True)
    t = cute.exp2(ag * lx2, approx=True, ftz=True)
    s = one - t
    s = s if s > cutlass.Float32(1.0e-30) else cutlass.Float32(1.0e-30)
    ls2 = cute.log2(s, approx=True)
    Sb1 = cute.exp2((bg - one) * ls2, approx=True, ftz=True)
    E = Sb1 * s
    Sb2 = Sb1 * cute.arch.rcp_approx(s)
    L = lx2 * LN2
    lns = ls2 * LN2
    at = ag * t
    bm1 = bg - one
    Ed = -bg * at * Sb1 * invd
    Edd = (at * invd * invd) * bg * Sb2 * (bm1 * at - (ag - one) * s)
    tc = -at * invc
    ta = t * L
    tcc = ag * (ag + one) * t * invc * invc
    tca = -t * (one + ag * L) * invc
    taa = t * L * L
    k1 = bg * Sb1
    k2 = bg * bm1 * Sb2
    Ec = -k1 * tc
    Ea = -k1 * ta
    Eb = E * lns
    Ecc = k2 * tc * tc - k1 * tcc
    Eca = k2 * tc * ta - k1 * tca
    Eaa = k2 * ta * ta - k1 * taa
    Ebb = E * lns * lns
    fb = -Sb1 * (one + bg * lns)
    Ecb = fb * tc
    Eab = fb * ta
    Edc = -(Ed + d * Edd) * invc
    Eda = -(bg * t * invd) * Sb2 * ((one + ag * L) * s - ag * bm1 * t * L)
    Edb = -(at * invd) * Sb1 * (one + bg * lns)
    Et = ec * Ec + ea * Ea + eb * Eb
    Etd = ec * Edc + ea * Eda + eb * Edb
    Hc = Ecc * ec + Eca * ea + Ecb * eb
    Ha = Eca * ec + Eaa * ea + Eab * eb
    Hb = Ecb * ec + Eab * ea + Ebb * eb

    rhx = rx * invd
    rhy = ry * invd
    rhz = rz * invd
    rq = rhx * qx + rhy * qy + rhz * qz
    V0q = V0x * qx + V0y * qy + V0z * qz
    V1q = V1x * qx + V1y * qy + V1z * qz
    a1 = P1 * E + P0 * Ed
    a2 = P2 * E + cutlass.Float32(2.0) * P1 * Ed + P0 * Edd
    Bq = V1q * E + V0q * Ed
    cq = a1 * invd
    cr = a2 * rq - cq * rq + Bq + P1 * Et + P0 * Etd
    kap0 = rq * Ed + Et
    kap1 = rq * E
    grx = cr * rhx + cq * qx + kap1 * V1x + kap0 * V0x
    gry = cr * rhy + cq * qy + kap1 * V1y + kap0 * V0y
    grz = cr * rhz + cq * qz + kap1 * V1z + kap0 * V0z
    w1 = rq * P1 + V0q
    w2 = rq * P0
    gec = w1 * Ec + w2 * Edc + P0 * Hc
    gea = w1 * Ea + w2 * Eda + P0 * Ha
    geb = w1 * Eb + w2 * Edb + P0 * Hb
    racc[3] = racc[3] + (gec if act else zero)
    racc[4] = racc[4] + (gea if act else zero)
    racc[5] = racc[5] + (geb if act else zero)
    if act:
        if g == 0:
            pG2N[3 * pid + 0] = grx
            pG2N[3 * pid + 1] = gry
            pG2N[3 * pid + 2] = grz
        else:
            cute.arch.atomic_add(pG2P + 3 * pid + 0, -grx)
            cute.arch.atomic_add(pG2P + 3 * pid + 1, -gry)
            cute.arch.atomic_add(pG2P + 3 * pid + 2, -grz)
    racc[0] = racc[0] + (grx if act else zero)
    racc[1] = racc[1] + (gry if act else zero)
    racc[2] = racc[2] + (grz if act else zero)

    # step-2 record, 10 floats laid out so the packed accumulations read aligned register pairs:
    # A = (d, kap0, kap1, E qx), B = (E qy, E qz, ry, rz); rx is re-read from the staging ring
    f0[0] = d
    f0[1] = kap0
    f0[2] = kap1 * IKG
    f0[3] = E * qx
    sRec[None, lane].store(f0.load())
    f0[0] = E * qy
    f0[1] = E * qz
    f0[2] = ry
    f0[3] = rz
    sRec[None, 32 + lane].store(f0.load())
    nonempty = act & (blo < bhi)
    cute.arch.sync_warp()

    # ---------------- step 2: lane = centre s + lane of a 32-centre slot [s, s + 32).  Slots are a greedy
    # minimum cover of the batch's windows: s = the smallest window start still uncovered, the slot takes every
    # uncovered pair whose window ends inside it (optimal for fixed-length covers; d-coherent batches need few
    # slots, every pair is evaluated in exactly one slot).  Windows wider than a slot (never with the production
    # grid; a general-grid fallback) send the batch through fixed 32-aligned blocks, where a pair is evaluated
    # once per block its window meets.  Per slot the per-centre accumulators are read from / written back to the
    # warp's shared accumulator rows; registers accumulate over the slot's pairs (ballot mask walked bit by bit
    # on the uniform datapath).
    wide = cute.arch.vote_any_sync(nonempty & ((bhi - blo) > 32))
    if wide:
        s32lo = blo >> 5
        s32hi = (bhi + 31) >> 5
        m32 = ((cutlass.Int32(1) << s32hi) - cutlass.Int32(1)) ^ (
            (cutlass.Int32(1) << s32lo) - cutlass.Int32(1)
        )
        m32 = m32 if nonempty else cutlass.Int32(0)
        smask = cute.arch.warp_redux_sync(m32, "or")
        nsl = cute.arch.popc(smask)
        for q in cutlass.range(nsl, unroll=1):
            k = cutlass.Int32(cute.arch.bfind(cutlass.Uint32(smask)))
            smask = smask ^ (cutlass.Int32(1) << k)
            mk = cute.arch.vote_ballot_sync((m32 & (cutlass.Int32(1) << k)) != 0)
            mm = (k << 5) + lane
            _slot(mm, mk, g, lane, sStg, sRec, sTab2, sAcc, f0, nM, OKALL)
    else:
        uncl = nonempty
        uncm = cute.arch.vote_ballot_sync(uncl)
        while uncm != 0:
            sv = blo if uncl else cutlass.Int32(nM)
            sl = cute.arch.warp_redux_sync(sv, "min")
            if cutlass.const_expr(OKALL):
                sl = sl if sl <= nM - 32 else cutlass.Int32(nM - 32)
            cov = uncl & (bhi <= sl + 32)
            mk = cute.arch.vote_ballot_sync(cov)
            uncl = uncl & (not cov)
            uncm = uncm ^ mk
            mm = sl + lane
            _slot(mm, mk, g, lane, sStg, sRec, sTab2, sAcc, f0, nM, OKALL)
    cute.arch.sync_warp()


@cute.jit
def _slot(
    mm: cutlass.Int32,
    mk: cutlass.Int32,
    g: cutlass.Int32,
    lane: cutlass.Int32,
    sStg: cute.Tensor,
    sRec: cute.Tensor,
    sTab2: cute.Tensor,
    sAcc: cute.Tensor,
    f0: cute.Tensor,
    nM: cutlass.Constexpr,
    OKALL: cutlass.Constexpr,
):
    # one slot: lane = centre mm; the accumulators are loaded once, updated in registers over the slot's pairs
    # (mask mk) and written back once; __syncwarp orders the write-back before the next slot's loads
    zero = cutlass.Float32(0.0)
    nbit = cute.arch.popc(mk)
    okm = cutlass.Boolean(True)
    mmc = mm
    if cutlass.const_expr(not OKALL):
        okm = mm < nM
        mmc = mm if okm else nM - 1
    tv = sTab2[None, g * nM + mmc].load()
    tAv = tv[0]
    tBv = tv[1]
    if cutlass.const_expr(not OKALL):
        tBv = tBv if okm else cutlass.Float32(-1.0e30)
    av = sAcc[None, mmc].load()
    aO = av[0]
    aX = av[1]
    aY = av[2]
    aZ = av[3]
    for it in cutlass.range(nbit, unroll=2):
        kk = cutlass.Int32(cute.arch.bfind(cutlass.Uint32(mk)))
        mk = mk ^ (cutlass.Int32(1) << kk)
        ra = sRec[None, kk].load()
        rb = sRec[None, 32 + kk].load()
        rcx = sStg[0, kk]
        zz2 = ra[0] * tAv - tBv
        zq2 = zz2 * zz2
        Gm = cute.exp2(-zq2, approx=True, ftz=True)
        Gm = Gm if zq2 < ZQ else zero
        yy = zz2 * tAv
        h = ra[1] - ra[2] * yy
        tx = h * rcx + ra[3]
        ty, tz = _pk_fma((h, h), (rb[2], rb[3]), (rb[0], rb[1]))
        aO, aX = _pk_fma((Gm, Gm), (h, tx), (aO, aX))
        aY, aZ = _pk_fma((Gm, Gm), (ty, tz), (aY, aZ))
    if okm:
        f0[0] = aO
        f0[1] = aX
        f0[2] = aY
        f0[3] = aZ
        sAcc[None, mm].store(f0.load())
    cute.arch.sync_warp()


@cute.jit
def _stage(
    valid,
    rx,
    ry,
    rz,
    dsg,
    qx,
    qy,
    qz,
    pid,
    cnt: cutlass.Int32,
    lane: cutlass.Int32,
    sStg: cute.Tensor,
    sStgI: cute.Tensor,
    f: cute.Tensor,
):
    mask = cute.arch.vote_ballot_sync(valid)
    lt = (cutlass.Int32(1) << lane) - cutlass.Int32(1)
    rank = cute.arch.popc(mask & lt)
    if valid:
        p = cnt + rank
        f[0] = rx
        f[1] = ry
        f[2] = rz
        f[3] = dsg
        sStg[None, p].store(f.load())
        f[0] = qx
        f[1] = qy
        f[2] = qz
        f[3] = cutlass.Float32(pid)
        sStg[None, STG + p].store(f.load())
    return cnt + cute.arch.popc(mask)


@cute.jit
def _shift(cnt: cutlass.Int32, lane: cutlass.Int32, sStg: cute.Tensor, sStgI: cute.Tensor):
    rem = cnt - 32
    if lane < rem:
        a = sStg[None, 32 + lane].load()
        sStg[None, lane].store(a)
        b = sStg[None, STG + 32 + lane].load()
        sStg[None, STG + lane].store(b)
    cute.arch.sync_warp()
    return rem


@cute.jit
def _liveness(
    ch: cutlass.Int32,
    lbits: cutlass.Int32,
    inb,
    pDist: cute.Pointer,
    lc: cutlass.Int32,
    two_lc: cutlass.Float32,
    LB: cutlass.Constexpr,
):
    # list slot ch * 32 + lane: live (nbr_dist < 2 list_cutoff) and live non-self; the first LB chunks come from
    # the task's prologue bits, later ones (rows with more than 32 LB slots) are read here
    live = ((lbits >> ch) & 1) != 0
    nself = ((lbits >> (ch + LB)) & 1) != 0
    if ch >= LB:
        dist = pDist[lc]
        live = inb & (dist < two_lc)
        nself = live & (dist > cutlass.Float32(0.0))
    return live, nself


@cute.jit
def _zfill_g2n(
    p: cute.Pointer,
    n: cutlass.Int32,
    lane: cutlass.Int32,
    fz: cute.Tensor,
    sZ: cute.Tensor,
    vec: cutlass.Constexpr,
):
    # zero p[0 .. n) of an output; vec (p 32-byte aligned, n % 8 == 0): bulk async copies of the CTA's zero
    # buffer issued by one lane (the copy engine writes the bytes, no per-lane store instructions)
    if cutlass.const_expr(vec):
        if lane == 0:
            nb = (n + ZB - 1) // ZB
            for k in cutlass.range(nb, unroll=1):
                rem = n - k * ZB
                sz = rem if rem < ZB else cutlass.Int32(ZB)
                prims.cp_async_bulk_global_shared_cta(p + k * ZB, sZ.iterator, sz * 4)
            cute.arch.cp_async_bulk_commit_group()
    else:
        _zfill(p, n, lane, fz, vec)


@cute.jit
def _zfill(
    p: cute.Pointer, n: cutlass.Int32, lane: cutlass.Int32, fz: cute.Tensor, vec: cutlass.Constexpr
):
    # zero p[0 .. n); vec: p is 32-byte aligned and n % 8 == 0 -> 32-byte streaming stores (written once, never
    # re-read by this kernel: .cs keeps them from displacing the inputs in L2)
    if cutlass.const_expr(vec):
        n8 = n >> 3
        zv = fz.load()
        for e in cutlass.range(lane, n8, 32):
            cute.arch.store(p + 8 * e, zv.ir_value() if hasattr(zv, "ir_value") else zv, cop="cs")
    else:
        for e in cutlass.range(lane, n, 32):
            p[e] = cutlass.Float32(0.0)


@cute.jit
def _chunk1(
    cand,
    jc,
    pix,
    piy,
    piz,
    qix,
    qiy,
    qiz,
    pPos: cute.Pointer,
    pDP: cute.Pointer,
    invc,
    dmax,
    dlo,
    cnt: cutlass.Int32,
    lane: cutlass.Int32,
    sStg: cute.Tensor,
    sStgI: cute.Tensor,
    fbuf: cute.Tensor,
):
    # group-1 candidates of one 32-column chunk -> staged pairs (plain distance, d^2 floored at 1e-30)
    rx = pix - pPos[3 * jc + 0]
    ry = piy - pPos[3 * jc + 1]
    rz = piz - pPos[3 * jc + 2]
    d2 = (rx * rx + ry * ry) + rz * rz
    dgr = d2 >= cutlass.Float32(1.0e-30)
    d2c = d2 if dgr else cutlass.Float32(1.0e-30)
    d = d2c * cute.rsqrt(d2c, approx=True)
    valid = cand & (d * invc < cutlass.Float32(1.0)) & (d < dmax) & (d > dlo)
    qx = qix - pDP[3 * jc + 0]
    qy = qiy - pDP[3 * jc + 1]
    qz = qiz - pDP[3 * jc + 2]
    dsg = d if dgr else -d
    return _stage(valid, rx, ry, rz, dsg, qx, qy, qz, jc, cnt, lane, sStg, sStgI, fbuf)


@cute.kernel
def dm_main_kernel(
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    gmask: cute.Tensor,
    wsf: cute.Tensor,
    wsi: cute.Tensor,
    eparams: cute.Tensor,
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    dde: cute.Tensor,
    ddn: cute.Tensor,
    ddp: cute.Tensor,
    g2n: cute.Tensor,
    g2p: cute.Tensor,
    g2e: cute.Tensor,
    g2o: cute.Tensor,
    g2m: cute.Tensor,
    trp: cute.Tensor,
    T1: cutlass.Constexpr,
    P: cutlass.Constexpr,
    N: cutlass.Constexpr,
    C: cutlass.Constexpr,
    two_lc: cutlass.Float32,
    nG: cutlass.Constexpr,
    nM: cutlass.Constexpr,
    vec: cutlass.Constexpr,
    tla: cutlass.Constexpr,
    nW: cutlass.Constexpr,
    fixg0: cutlass.Constexpr,
):
    NS8 = (nM + 7) // 8
    NMC = (nM + 31) // 32
    NT = nW * 32
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp = cute.arch.warp_idx()
    lane = cute.arch.lane_idx()
    one = cutlass.Float32(1.0)
    zero = cutlass.Float32(0.0)

    smem = cutlass.utils.SmemAllocator()
    sGrp = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((4, nG), stride=(1, 4)), byte_alignment=16
    )
    LUTT = cutlass.Uint16 if nM <= 255 else cutlass.Int32
    sLut = smem.allocate_tensor(LUTT, cute.make_layout(nG * NB), byte_alignment=16)
    sGa = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((4, nW * nM), stride=(1, 4)), byte_alignment=16
    )
    sStga = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((4, nW * 2 * STG), stride=(1, 4)), byte_alignment=16
    )
    sReca = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((4, nW * 64), stride=(1, 4)), byte_alignment=16
    )
    sTab2 = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((2, nG * nM), stride=(1, 2)), byte_alignment=16
    )
    sAcca = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((4, nW * nM), stride=(1, 4)), byte_alignment=16
    )
    sZ = smem.allocate_tensor(cutlass.Float32, cute.make_layout(ZB), byte_alignment=128)

    if cutlass.const_expr(vec):
        # Fill the bulk-copy source while the prep launch is still running under PDL.
        for e in cutlass.range(tidx, ZB, NT):
            sZ[e] = zero
        cute.arch.fence_proxy("async.shared", space="cta")
    _gdc_wait()
    for e in cutlass.range(tidx, nG * nM * 2, NT):
        sTab2[e % 2, e // 2] = wsf[(e // 2) * 4 + e % 2]
    for e in cutlass.range(tidx, nG * 4, NT):
        sGrp[e % 4, e // 4] = wsf[nG * nM * 4 + e]
    for e in cutlass.range(tidx, nG * NB, NT):
        if cutlass.const_expr(nM <= 255):
            wl = wsi[2 + e]
            sLut[e] = cutlass.Uint16((wl & 0xFF) | ((wl >> 8) & 0xFF00))
        else:
            sLut[e] = wsi[2 + e]
    cute.arch.sync_threads()

    # per-warp views
    sG = cute.make_tensor(sGa.iterator + warp * nM * 4, cute.make_layout((4, nM), stride=(1, 4)))
    sStg = cute.make_tensor(
        sStga.iterator + warp * 2 * STG * 4, cute.make_layout((4, 2 * STG), stride=(1, 4))
    )
    sStgI = sStg
    sRec = cute.make_tensor(
        sReca.iterator + warp * 64 * 4, cute.make_layout((4, 64), stride=(1, 4))
    )
    sAcc = cute.make_tensor(
        sAcca.iterator + warp * nM * 4, cute.make_layout((4, nM), stride=(1, 4))
    )

    racc = cute.make_rmem_tensor(cute.make_layout(6), cutlass.Float32)
    fbuf = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
    fz = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
    for k in cutlass.range_constexpr(4):
        fz[k] = zero
    fz8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)
    for k in cutlass.range_constexpr(8):
        fz8[k] = zero
    VO = vec and (nM % 8 == 0)

    PN = P * N
    ntask = PN * nG
    pCnt = wsi.iterator
    task = bidx * nW + warp
    while task < ntask:
        # heavy (group-1) tasks first
        tq = task // PN
        g = cutlass.Int32(nG - 1) - tq
        tr = task - tq * PN
        i = tr // P
        b = tr - i * P
        row = b * N + i
        row64 = cutlass.Int64(row)
        gm = gmask[row * nG + g]
        og = (row64 * nG + cutlass.Int64(g)) * nM
        if cutlass.const_expr(VO):
            og = cute.assume(og, divby=8)
        pO = g2o.iterator + og
        pM = g2m.iterator + og * 3
        offn = row64 * C * 3
        if cutlass.const_expr(vec):
            offn = cute.assume(offn, divby=8)
        pG2N = g2n.iterator + offn
        pG2P = g2p.iterator + cutlass.Int64(b) * N * 3
        # independent row loads issued together (one round trip): group 0's mask, the pack's tile-CSR flag and the
        # list distances of the first LB 32-slot chunks; per lane, bit k = slot lane + 32 k is live, bit LB + k =
        # live and not the self image, bit 2 LB = group 0 live, bit 2 LB + 1 = the pack has group-1 work
        pDist = nbr_dist.iterator + row64 * C
        gm0 = gmask[row * nG]
        tfl = cutlass.Int32(0)
        if cutlass.const_expr(nG >= 2 and tla):
            tfl = trp[b * T1 + T1 - 1]
        lbits = cutlass.Int32(0)
        for k in cutlass.range_constexpr(LB):
            lk = lane + 32 * k
            dk = pDist[lk if lk < C else C - 1]
            lv = (lk < C) & (dk < two_lc)
            lbits = lbits | ((cutlass.Int32(1) << k) if lv else cutlass.Int32(0))
            lbits = lbits | (
                (cutlass.Int32(1) << (LB + k)) if (lv & (dk > zero)) else cutlass.Int32(0)
            )
        lbits = lbits | ((cutlass.Int32(1) << (2 * LB)) if gm0 != zero else cutlass.Int32(0))
        lbits = lbits | ((cutlass.Int32(1) << (2 * LB + 1)) if tfl > 0 else cutlass.Int32(0))
        if gm == zero:
            _zfill_g2n(pO, cutlass.Int32(nM), lane, fz8, sZ, VO)
            _zfill_g2n(pM, cutlass.Int32(3 * nM), lane, fz8, sZ, VO)
            if g == 0:
                tailA = cutlass.Int32(0)
                if cutlass.const_expr(nG >= 2 and tla):
                    tailA = (lbits >> (2 * LB + 1)) & 1
                if tailA == 0:
                    _zfill_g2n(pG2N, 3 * C, lane, fz8, sZ, vec)
        else:
            if g == 0:
                pf = lane * 32
                pfp = nbr_disp.iterator + row64 * C * 3 + pf
                if lane >= 12:
                    pf = (lane - 12) * 32
                    pfp = ddn.iterator + row64 * C * 3 + pf
                if lane < 24 and cutlass.const_expr(
                    not NO_BULK
                ):  # a hint: the L1 prefetch is available from sm_90 on
                    cute.arch.prefetch(pfp.llvm_ptr, cache_level="L1")
            pGO = gocc.iterator + og
            pGM = gmom.iterator + og * 3
            # the row's cotangents: all loads in flight together (unrolled, clamped), then the smem fill
            gq = cute.make_rmem_tensor(cute.make_layout(4 * NMC), cutlass.Float32)
            for mi in cutlass.range_constexpr(NMC):
                m = mi * 32 + lane
                mc = m if m < nM else nM - 1
                gq[4 * mi + 0] = pGO[mc]
                gq[4 * mi + 1] = pGM[3 * mc + 0]
                gq[4 * mi + 2] = pGM[3 * mc + 1]
                gq[4 * mi + 3] = pGM[3 * mc + 2]
            for mi in cutlass.range_constexpr(NMC):
                m = mi * 32 + lane
                if m < nM:
                    for k in cutlass.range_constexpr(4):
                        fbuf[k] = gq[4 * mi + k]
                    sG[None, m].store(fbuf.load())
                    sAcc[None, m].store(fz.load())
            for k in cutlass.range_constexpr(6):
                racc[k] = zero
            cute.arch.sync_warp()
            cg = eparams[g * 3 + 0]
            ag = eparams[g * 3 + 1]
            bg = eparams[g * 3 + 2]
            ec = dde[(b * nG + g) * 3 + 0]
            ea = dde[(b * nG + g) * 3 + 1]
            eb = dde[(b * nG + g) * 3 + 2]
            invc = cutlass.Float32(1.0) / cg
            grp = sGrp[None, g].load()
            dmax = grp[0]
            hinv = grp[1]
            dlo = grp[2]
            cnt = cutlass.Int32(0)
            if g == 0:
                pND = nbr_disp.iterator + row64 * C * 3
                pDD = ddn.iterator + row64 * C * 3
                nch = (C + 31) // 32
                ch = cutlass.Int32(0)
                goon = cutlass.Int32(1)
                while goon > 0:
                    l = ch * 32 + lane  # noqa: E741
                    inb = l < C
                    lc = l if inb else C - 1
                    live, nself = _liveness(ch, lbits, inb, pDist, lc, two_lc, LB)
                    anyl = cute.arch.vote_any_sync(live)
                    rx = zero
                    ry = zero
                    rz = zero
                    qx = zero
                    qy = zero
                    qz = zero
                    d = zero
                    if nself:
                        rx = pND[3 * lc + 0]
                        ry = pND[3 * lc + 1]
                        rz = pND[3 * lc + 2]
                        qx = pDD[3 * lc + 0]
                        qy = pDD[3 * lc + 1]
                        qz = pDD[3 * lc + 2]
                        d2 = rx * rx + ry * ry + rz * rz
                        d = d2 * cute.rsqrt(d2, approx=True)
                    valid = nself & (d * invc < one) & (d < dmax) & (d > dlo)
                    if anyl & inb & (not valid):
                        pG2N[3 * lc + 0] = zero
                        pG2N[3 * lc + 1] = zero
                        pG2N[3 * lc + 2] = zero
                    cnt = _stage(valid, rx, ry, rz, d, qx, qy, qz, lc, cnt, lane, sStg, sStgI, fbuf)
                    if cnt >= 32:
                        cute.arch.sync_warp()
                        _process_batch(
                            cutlass.Int32(32),
                            g,
                            lane,
                            sLut,
                            sG,
                            sStg,
                            sStgI,
                            sRec,
                            sTab2,
                            sAcc,
                            racc,
                            fbuf,
                            cg,
                            ag,
                            bg,
                            ec,
                            ea,
                            eb,
                            invc,
                            hinv,
                            pG2N,
                            pG2P,
                            nM,
                            NS8,
                            fixg0,
                        )
                        cnt = _shift(cnt, lane, sStg, sStgI)
                    if anyl:
                        ch = ch + 1
                    goon = cutlass.Int32(1) if (anyl & (ch < nch)) else cutlass.Int32(0)
                tailA = cutlass.Int32(0)
                if cutlass.const_expr(nG >= 2 and tla):
                    tailA = (lbits >> (2 * LB + 1)) & 1
                if tailA == 0:
                    t0 = ch * 96
                    if cutlass.const_expr(vec):
                        t0 = cute.assume(t0, divby=8)
                    _zfill_g2n(pG2N + t0, 3 * C - ch * 96, lane, fz8, sZ, vec)
            else:
                am_i = amask[row]
                sid_i = sid[row]
                ok_i = (am_i == 1) & (sid_i >= 0)
                pPos = pos.iterator + cutlass.Int64(b) * N * 3
                pAm = amask.iterator + cutlass.Int64(b) * N
                pSid = sid.iterator + cutlass.Int64(b) * N
                pDP = ddp.iterator + cutlass.Int64(b) * N * 3
                pix = pPos[3 * i + 0]
                piy = pPos[3 * i + 1]
                piz = pPos[3 * i + 2]
                qix = pDP[3 * i + 0]
                qiy = pDP[3 * i + 1]
                qiz = pDP[3 * i + 2]
                nch = (N + 31) // 32
                nch = nch if ok_i else cutlass.Int32(0)
                ch0 = i - (i // nch) * nch if nch > 0 else cutlass.Int32(0)
                jn = ch0 * 32 + lane
                jn = jn if jn < N else N - 1
                amn = pAm[jn]
                sjn = pSid[jn]
                for chi in cutlass.range(0, nch):
                    ch = ch0 + chi
                    ch = ch - nch if ch >= nch else ch
                    j = ch * 32 + lane
                    inb = j < N
                    jc = j if inb else N - 1
                    amj = amn
                    sj = sjn
                    # the next chunk's mask / sample ids are in flight while this chunk is staged / processed
                    chn = ch + 1
                    chn = chn - nch if chn >= nch else chn
                    jn = chn * 32 + lane
                    jn = jn if jn < N else N - 1
                    amn = pAm[jn]
                    sjn = pSid[jn]
                    cand = inb & (amj == 1) & (sj == sid_i) & (j != i)
                    if cute.arch.vote_any_sync(cand):
                        cnt = _chunk1(
                            cand,
                            jc,
                            pix,
                            piy,
                            piz,
                            qix,
                            qiy,
                            qiz,
                            pPos,
                            pDP,
                            invc,
                            dmax,
                            dlo,
                            cnt,
                            lane,
                            sStg,
                            sStgI,
                            fbuf,
                        )
                        if cnt >= 32:
                            cute.arch.sync_warp()
                            _process_batch(
                                cutlass.Int32(32),
                                g,
                                lane,
                                sLut,
                                sG,
                                sStg,
                                sStgI,
                                sRec,
                                sTab2,
                                sAcc,
                                racc,
                                fbuf,
                                cg,
                                ag,
                                bg,
                                ec,
                                ea,
                                eb,
                                invc,
                                hinv,
                                pG2N,
                                pG2P,
                                nM,
                                NS8,
                                fixg0,
                            )
                            cnt = _shift(cnt, lane, sStg, sStgI)
            if cnt > 0:
                cute.arch.sync_warp()
                _process_batch(
                    cnt,
                    g,
                    lane,
                    sLut,
                    sG,
                    sStg,
                    sStgI,
                    sRec,
                    sTab2,
                    sAcc,
                    racc,
                    fbuf,
                    cg,
                    ag,
                    bg,
                    ec,
                    ea,
                    eb,
                    invc,
                    hinv,
                    pG2N,
                    pG2P,
                    nM,
                    NS8,
                    fixg0,
                )
            # per-centre outputs
            cute.arch.sync_warp()
            for m in cutlass.range(lane, nM, 32):
                av = sAcc[None, m].load()
                pO[m] = av[0]
                pM[3 * m + 0] = av[1]
                pM[3 * m + 1] = av[2]
                pM[3 * m + 2] = av[3]
            # row terms
            ge0 = cute.arch.warp_reduction_sum(racc[3])
            ge1 = cute.arch.warp_reduction_sum(racc[4])
            ge2 = cute.arch.warp_reduction_sum(racc[5])
            gr0 = cute.arch.warp_reduction_sum(racc[0])
            gr1 = cute.arch.warp_reduction_sum(racc[1])
            gr2 = cute.arch.warp_reduction_sum(racc[2])
            if lane == 0:
                pE = g2e.iterator + (cutlass.Int64(b) * nG + cutlass.Int64(g)) * 3
                cute.arch.atomic_add(pE + 0, ge0)
                cute.arch.atomic_add(pE + 1, ge1)
                cute.arch.atomic_add(pE + 2, ge2)
                if g != 0:
                    cute.arch.atomic_add(pG2P + 3 * i + 0, gr0)
                    cute.arch.atomic_add(pG2P + 3 * i + 1, gr1)
                    cute.arch.atomic_add(pG2P + 3 * i + 2, gr2)
            cute.arch.sync_warp()
        if cutlass.const_expr(nG >= 2 and tla):
            # the row's group-0 g2_nbr_disp memory work rides on its (early, compute-heavy) group-1 task when the
            # pack has group-1 work (tile CSR non-empty; both tasks of the row read the same flag): every slot past
            # the chunks the group-0 task will scan (all of them on a masked row) is zeroed here, so these stores
            # overlap the group-1 compute.  The same deterministic live-chunk scan gives the split point.
            if (g == 1) & (((lbits >> (2 * LB + 1)) & 1) != 0):
                if ((lbits >> (2 * LB)) & 1) == 0:
                    _zfill_g2n(pG2N, 3 * C, lane, fz8, sZ, vec)
                else:
                    nch0 = (C + 31) // 32
                    ch = cutlass.Int32(0)
                    goon = cutlass.Int32(1)
                    while goon > 0:
                        l = ch * 32 + lane  # noqa: E741
                        inb = l < C
                        lc = l if inb else C - 1
                        live, nself = _liveness(ch, lbits, inb, pDist, lc, two_lc, LB)
                        anyl = cute.arch.vote_any_sync(live)
                        if anyl:
                            ch = ch + 1
                        goon = cutlass.Int32(1) if (anyl & (ch < nch0)) else cutlass.Int32(0)
                    t0 = ch * 96
                    if cutlass.const_expr(vec):
                        t0 = cute.assume(t0, divby=8)
                    _zfill_g2n(pG2N + t0, 3 * C - ch * 96, lane, fz8, sZ, vec)
        tk = cutlass.Int32(0)
        if lane == 0:
            tk = cute.arch.atomic_add(pCnt, cutlass.Int32(1))
        task = cute.arch.shuffle_sync(tk, 0)
    if cutlass.const_expr(vec):
        # the bulk zero stores read the CTA's zero buffer: complete them before the CTA retires
        if lane == 0:
            cute.arch.cp_async_bulk_wait_group(0)


@cute.jit
def dm_prep(
    centers: cute.Tensor,
    width: cute.Tensor,
    wsf: cute.Tensor,
    wsi: cute.Tensor,
    g2p: cute.Tensor,
    g2e: cute.Tensor,
    npos: cutlass.Int32,
    neps: cutlass.Int32,
    nblk: cutlass.Int32,
    nseed: cutlass.Int32,
    nG: cutlass.Constexpr,
    nM: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    dm_prep_kernel(centers, width, wsf, wsi, g2p, g2e, npos, neps, nseed, nG, nM).launch(
        grid=(nblk, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@cute.jit
def dm_main(
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    gmask: cute.Tensor,
    wsf: cute.Tensor,
    wsi: cute.Tensor,
    eparams: cute.Tensor,
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    dde: cute.Tensor,
    ddn: cute.Tensor,
    ddp: cute.Tensor,
    g2n: cute.Tensor,
    g2p: cute.Tensor,
    g2e: cute.Tensor,
    g2o: cute.Tensor,
    g2m: cute.Tensor,
    trp: cute.Tensor,
    T1: cutlass.Constexpr,
    P: cutlass.Constexpr,
    N: cutlass.Constexpr,
    C: cutlass.Constexpr,
    two_lc: cutlass.Float32,
    nblk: cutlass.Int32,
    nG: cutlass.Constexpr,
    nM: cutlass.Constexpr,
    vec: cutlass.Constexpr,
    minb: cutlass.Constexpr,
    tla: cutlass.Constexpr,
    fixg0: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    # one CTA of nW warps per SM: the basis tables are held once per SM
    dm_main_kernel(
        nbr_disp,
        nbr_dist,
        pos,
        amask,
        sid,
        gmask,
        wsf,
        wsi,
        eparams,
        gocc,
        gmom,
        dde,
        ddn,
        ddp,
        g2n,
        g2p,
        g2e,
        g2o,
        g2m,
        trp,
        T1,
        P,
        N,
        C,
        two_lc,
        nG,
        nM,
        vec,
        tla,
        minb,
        fixg0,
    ).launch(
        grid=(nblk, 1, 1),
        block=(minb * 32, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=not NO_PDL,
    )


_compiled = {}
_sms = {}
_MAIN_ARGS = (
    "nbr_disp",
    "nbr_dist",
    "pos",
    "amask",
    "sid",
    "gmask",
    "wsf",
    "wsi",
    "eparams",
    "gocc",
    "gmom",
    "dde",
    "ddn",
    "ddp",
    "g2n",
    "g2p",
    "g2e",
    "g2o",
    "g2m",
    "trp",
)
_PREP_ARGS = ("centers", "width", "wsf", "wsi", "g2p", "g2e")


def _ct(t, align=4):
    return from_dlpack(t, assumed_align=align, enable_tvm_ffi=True).mark_layout_dynamic()


def _num_sms(dev):
    k = dev.index if dev.index is not None else torch.cuda.current_device()
    if k not in _sms:
        _sms[k] = torch.cuda.get_device_properties(k).multi_processor_count
    return _sms[k]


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
    gocc,
    gmom,
    dd_eparams,
    dd_nbr_disp,
    dd_pos,
    g2_nbr_disp,
    g2_pos,
    g2_eparams,
    g2_gocc,
    g2_gmom,
):
    _contract_check_dm_dbl_bwd(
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
        gocc,
        gmom,
        dd_eparams,
        dd_nbr_disp,
        dd_pos,
        g2_nbr_disp,
        g2_pos,
        g2_eparams,
        g2_gocc,
        g2_gmom,
    )  # host-side contract: metadata always, values after set_value_checks(True)
    # The double backward is the VJP of the full backward with both flags on (the oracle ignores the flags).
    P, N, C = nbr_dist.shape
    G, M = centers.shape
    dev = pos.device
    global NO_PK, NO_PDL, NO_BULK
    _cc = torch.cuda.get_device_capability(dev)[0]
    NO_PK = _cc < 10  # Hopper / Ampere: no packed f32x2
    NO_PDL = NO_BULK = _cc < 9  # Ampere: no griddepcontrol, no bulk copies
    wsf = torch.empty(G * M * 4 + G * 4, dtype=torch.float32, device=dev)
    wsi = torch.empty(2 + G * NB, dtype=torch.int32, device=dev)
    f = dict(
        nbr_disp=nbr_disp.view(-1),
        nbr_dist=nbr_dist.view(-1),
        pos=pos.view(-1),
        amask=amask.view(-1),
        sid=sid.view(-1),
        gmask=group_mask.view(-1),
        wsf=wsf,
        wsi=wsi,
        eparams=eparams.view(-1),
        gocc=gocc.view(-1),
        gmom=gmom.view(-1),
        dde=dd_eparams.view(-1),
        ddn=dd_nbr_disp.view(-1),
        ddp=dd_pos.view(-1),
        g2n=g2_nbr_disp.view(-1),
        g2p=g2_pos.view(-1),
        g2e=g2_eparams.view(-1),
        g2o=g2_gocc.view(-1),
        g2m=g2_gmom.view(-1),
        centers=centers.view(-1),
        width=width.view(-1),
        trp=tile_rowptr.reshape(-1),
    )
    T1 = int(tile_rowptr.shape[-1])
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    sms = _num_sms(dev)
    if M > 512:
        raise ValueError(
            "dm double backward: M > 512 centres per group is not supported by this kernel"
        )
    nprep = max(G, min(sms, _cdiv(P * N * 3, THREADS)))
    nmain = sms
    two_lc = 2.0 * float(list_cutoff)
    # 16-byte zero-fill stores when every output row start is 16-byte aligned
    vec = bool(
        not NO_BULK
        and C % 8 == 0
        and M % 8 == 0
        and all(t.data_ptr() % 32 == 0 for t in (g2_nbr_disp, g2_gocc, g2_gmom))
    )
    cls = "small" if P * N <= SMALL_ROWS else ("huge" if P * N > HUGE_ROWS else "big")
    warps = (
        min(_CFG[cls][0], WARPS_SM80) if NO_BULK else _CFG[cls][0]
    )  # sm_80: 164 KB of shared memory per CTA
    nseed = nmain * warps
    key = (G, M, P, N, C, T1, warps)
    if key not in _compiled:
        # both store variants are compiled on the first call of a shape class: no later recompilation. sm_80 (NO_BULK) never selects the
        # 16-byte-store variant (``vec`` above), which cannot be compiled there: it is not built
        cp = cute.compile(
            dm_prep,
            *[_ct(f[k]) for k in _PREP_ARGS],
            P * N * 3,
            P * G * 3,
            nprep,
            nseed,
            G,
            M,
            stream,
            options="--enable-tvm-ffi",
        )
        cms = {}
        for cfg_cls, (mb, tla, fixg0) in ((cls, (warps, *_CFG[cls][1:])),):
            cms[(False, cfg_cls)] = cute.compile(
                dm_main,
                *[_ct(f[k]) for k in _MAIN_ARGS],
                T1,
                P,
                N,
                C,
                two_lc,
                nmain,
                G,
                M,
                False,
                mb,
                tla,
                fixg0,
                stream,
                options="--enable-tvm-ffi",
            )
            if not NO_BULK:
                aligned = {
                    k: (
                        torch.empty(4, dtype=f[k].dtype, device=dev)
                        if k in ("g2n", "g2o", "g2m")
                        else f[k]
                    )
                    for k in _MAIN_ARGS
                }
                cms[(True, cfg_cls)] = cute.compile(
                    dm_main,
                    *[_ct(aligned[k], 32 if k in ("g2n", "g2o", "g2m") else 4) for k in _MAIN_ARGS],
                    T1,
                    P,
                    N,
                    C,
                    two_lc,
                    nmain,
                    G,
                    M,
                    True,
                    mb,
                    tla,
                    fixg0,
                    stream,
                    options="--enable-tvm-ffi",
                )
        _compiled[key] = (cp, cms)
    cp, cms = _compiled[key]
    cm = cms[(vec, cls)]
    cp(*[f[k] for k in _PREP_ARGS], P * N * 3, P * G * 3, nprep, nseed, stream)
    cm(*[f[k] for k in _MAIN_ARGS], two_lc, nmain, stream)
