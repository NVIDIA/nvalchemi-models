# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import weakref
from collections import OrderedDict

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

SM_COUNT = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

NB = 128
HD = 512
HD2 = 1024
ZMAX = 110
KF = 1024
KSC = math.sqrt(math.log2(math.e) / 2.0)
LOG2E = math.log2(math.e)
Z8SQ = (8.0 * KSC) ** 2
WSUP = 8.001
SPIN_ZERO = -100.0
RN = cute.math.RoundingMode.NEAREST_EVEN


@cute.jit
def _T(dt: cutlass.Constexpr, addr: Int64, align: cutlass.Constexpr[int]):
    return cute.make_tensor(
        cute.make_ptr(dt, addr, cute.AddressSpace.gmem, assumed_align=align),
        cute.make_layout(1 << 30),
    )


@cute.jit
def _silu(v: Float32) -> Float32:
    """v sigmoid(v) = v / (1 + 2^(-v log2 e)) from ex2.approx and rcp.approx (~2 ulp): for v < -88 the exponential overflows to +inf and rcp(+inf) = 0 gives silu's limit (no NaN for finite v)."""
    t = Float32(1.0) + cute.math.exp2(v * Float32(-LOG2E), approx=True, ftz=True)
    return v * cute.math.rcp(t, approx=True, ftz=True)


@cute.jit
def _imin(a: Int32, b: Int32) -> Int32:
    r = a
    if b < a:
        r = b
    return r


ENV_NI = 4096
ENV_TPB = 32
WS_PER = 8


@cute.jit
def _env_hinv(cut: Float32) -> Float32:
    """1 / h of the envelope table: the largest power of two with cut * hinv <= ENV_NI."""
    return cute.math.exp2(cute.math.floor(cute.math.log2(Float32(ENV_NI) / cut)))


@cute.jit
def _envelope(
    dh: Float32, dl: Float32, cut: Float32, fTab: cute.Tensor, gbase: Int32, hinv: Float32
) -> Float32:
    """Cubic Hermite correction using this call's cached, weight-only interval coefficients."""
    h = cute.math.rcp(hinv, approx=True, ftz=True)
    i = Int32(cute.math.floor(dh * hinv))
    if i > ENV_NI - 1:
        i = Int32(ENV_NI - 1)
    if i < 0:
        i = Int32(0)
    dd = _add(_sub(dh, Float32(i) * h), dl)
    pc = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    cute.autovec_copy(cute.local_tile(fTab, (8,), (gbase + i,)), pc)
    corr = dd * (pc[2] + dd * (pc[3] + dd * pc[4]))
    env = _add(pc[0], _add(pc[1], corr))
    if env < Float32(0.0):
        env = Float32(0.0)
    if dh >= cut:
        env = Float32(0.0)
    return env


@cute.jit
def _envtab_body(aEnv: Int64, aTab: Int64, bidx: Int32, tidx: Int32):
    """Envelope table of both groups in fp64: point i (i = 0 .. ENV_NI) at d = i h: (E hi, E lo, E', 0)."""
    fEnv = _T(Float32, aEnv, 16)
    fTab = _T(Float32, aTab, 16)
    idx = bidx * ENV_TPB + tidx
    if tidx < ENV_TPB and idx < 2 * (ENV_NI + 1):
        g = idx // (ENV_NI + 1)
        i = idx - g * (ENV_NI + 1)
        cut = fEnv[g * 3]
        al = Float64(fEnv[g * 3 + 1])
        be = Float64(fEnv[g * 3 + 2])
        hinv = _env_hinv(cut)
        d = Float64(i) / Float64(hinv)
        c64 = Float64(cut)
        e = Float64(0.0)
        de = Float64(0.0)
        if d < c64:
            x = d / c64
            t = Float64(0.0)
            if x > Float64(0.0):
                t = cute.math.exp2(al * cute.math.log2(x))
            om = Float64(1.0) - t
            if om > Float64(0.0):
                e = cute.math.exp2(be * cute.math.log2(om))
                if x > Float64(0.0):
                    de = -be * al * t * e / (om * d)
        ehi = Float32(e)
        o = (g * (ENV_NI + 1) + i) * 4
        fTab[o] = ehi
        fTab[o + 1] = Float32(e - Float64(ehi))
        fTab[o + 2] = Float32(de)
        fTab[o + 3] = Float32(0.0)


@cute.jit
def _add(a: Float32, b: Float32) -> Float32:
    return cute.math.add(a, b, rounding=RN)


@cute.jit
def _sub(a: Float32, b: Float32) -> Float32:
    return cute.math.add(a, -b, rounding=RN)


@cute.jit
def _mul(a: Float32, b: Float32) -> Float32:
    return cute.math.mul(a, b, rounding=RN)


@cute.jit
def _two_sum(a: Float32, b: Float32):
    """s + e = a + b exactly (explicit round-to-nearest ops: no reassociation / contraction)."""
    s = _add(a, b)
    bb = _sub(s, a)
    e = _add(_sub(a, _sub(s, bb)), _sub(b, bb))
    return s, e


@cute.jit
def _fast_two_sum(a: Float32, b: Float32):
    """s + e = a + b exactly for |a| >= |b| (or a = 0)."""
    s = _add(a, b)
    return s, _sub(b, _sub(s, a))


@cute.jit
def _two_prod(a: Float32, b: Float32):
    p = _mul(a, b)
    return p, cute.math.fma(a, b, -p)


@cute.jit
def _df_add(ah: Float32, al: Float32, bh: Float32, bl: Float32):
    s, e = _two_sum(ah, bh)
    return _fast_two_sum(s, _add(e, _add(al, bl)))


@cute.jit
def _df_mulf(ah: Float32, al: Float32, b: Float32):
    p, e = _two_prod(ah, b)
    return _fast_two_sum(p, cute.math.fma(al, b, e))


@cute.jit
def _df_mul(ah: Float32, al: Float32, bh: Float32, bl: Float32):
    p, e = _two_prod(ah, bh)
    e = cute.math.fma(ah, bl, e)
    return _fast_two_sum(p, cute.math.fma(al, bh, e))


@cute.jit
def _df_div(ah: Float32, al: Float32, bh: Float32, bl: Float32):
    """(ah + al) / (bh + bl) with one residual correction of the fp32 quotient."""
    q1 = ah / bh
    ph, pl = _df_mulf(bh, bl, q1)
    rh, rl = _df_add(ah, al, -ph, -pl)
    return _fast_two_sum(q1, rh / bh)


DF_LN2_HI = 0.693145751953125
DF_LN2_LO = 1.428606765330187e-06


@cute.jit
def _df_log(xh: Float32, xl: Float32):
    """ln(xh + xl) for x > 0 as a double-float: x = 2^k m (m in ~[0.7, 1.42], exact scaling), s = (m - 1) / (m + 1), ln m = 2 s + (2/3) s^3 + 2 s^5 P(s^2) (cubic term in double-float, the < 2e-4 relative tail in fp32)."""
    k = cute.math.floor(cute.math.log2(xh) + Float32(0.5))
    sc = cute.math.exp2(-k)
    mh = xh * sc
    ml = xl * sc
    nh, nl = _fast_two_sum(_sub(mh, Float32(1.0)), ml)
    dh, dl = _two_sum(mh, Float32(1.0))
    dh, dl = _fast_two_sum(dh, _add(dl, ml))
    sh, sl = _df_div(nh, nl, dh, dl)
    vh, vl = _two_prod(sh, sh)
    vl = cute.math.fma(_add(sh, sh), sl, vl)
    ch, cl = _df_mul(vh, vl, sh, sl)
    ch, cl = _df_mulf(ch, cl, Float32(2.0 / 3.0))
    p = Float32(1.0 / 15.0)
    for c in (1.0 / 13.0, 1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0):
        p = cute.math.fma(p, vh, Float32(c))
    t5 = _mul(_mul(_add(sh, sh), _mul(vh, vh)), p)
    lh, ll = _df_add(_add(sh, sh), _add(sl, sl), ch, cl)
    lh, ll = _df_add(lh, ll, t5, Float32(0.0))
    return _df_add(_mul(k, Float32(DF_LN2_HI)), _mul(k, Float32(DF_LN2_LO)), lh, ll)


@cute.jit
def _df_expm1(zh: Float32, zl: Float32):
    """z = k ln 2 + r (|r| <= ~ln 2 / 2, Cody-Waite): returns k and e^r - 1 as a double-float (r + r^2/2 + r^3/6 in double-float, the r^4 tail in fp32), so e^z = 2^k (1 + e)."""
    k = cute.math.floor(zh * Float32(1.4426950408889634) + Float32(0.5))
    rh = _sub(zh, _mul(k, Float32(DF_LN2_HI)))
    rh, rl = _two_sum(rh, -_mul(k, Float32(DF_LN2_LO)))
    rh, rl = _fast_two_sum(rh, _add(rl, zl))
    ph, pl = _two_prod(rh, rh)
    pl = cute.math.fma(_add(rh, rh), rl, pl)
    ch, cl = _df_mul(ph, pl, rh, rl)
    ch, cl = _df_mulf(ch, cl, Float32(1.0 / 6.0))
    q = Float32(1.0 / 3628800.0)
    for c in (1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0):
        q = cute.math.fma(q, rh, Float32(c))
    t4 = _mul(_mul(ph, ph), q)
    eh, el = _df_add(rh, rl, _mul(ph, Float32(0.5)), _mul(pl, Float32(0.5)))
    eh, el = _df_add(eh, el, ch, cl)
    eh, el = _df_add(eh, el, t4, Float32(0.0))
    return k, eh, el


@cute.jit
def _envtab_df_body(aEnv: Int64, aTab: Int64, bidx: Int32, tidx: Int32):
    """Envelope table of both groups: point i (i = 0 .. ENV_NI) at d = i h: (E hi, E lo, E', 0), E = (1 - x^alpha)^beta with x = d / c evaluated in double-float fp32 arithmetic (~1e-8 relative, the fp64 table's accuracy class: B300's fp64 pipe made an fp64 evaluation the first launch's critical path)."""
    fEnv = _T(Float32, aEnv, 16)
    fTab = _T(Float32, aTab, 16)
    idx = bidx * ENV_TPB + tidx
    if tidx < ENV_TPB and idx < 2 * (ENV_NI + 1):
        g = idx // (ENV_NI + 1)
        i = idx - g * (ENV_NI + 1)
        cut = fEnv[g * 3]
        al = fEnv[g * 3 + 1]
        be = fEnv[g * 3 + 2]
        hinv = _env_hinv(cut)
        d = Float32(i) * cute.math.rcp(hinv, approx=True, ftz=True)
        ehi = Float32(0.0)
        elo = Float32(0.0)
        de = Float32(0.0)
        if d < cut:
            ehi = Float32(1.0)
            if i > 0:
                xh, xl = _df_div(d, Float32(0.0), cut, Float32(0.0))
                lh, ll = _df_log(xh, xl)
                zh, zl = _df_mulf(lh, ll, al)
                k, eh, el = _df_expm1(zh, zl)
                th, tl = _fast_two_sum(Float32(1.0), eh)
                th, tl = _fast_two_sum(th, _add(tl, el))
                omh = -eh
                oml = -el
                if k != Float32(0.0):
                    sc = cute.math.exp2(k)
                    th = th * sc
                    tl = tl * sc
                    omh, oml = _two_sum(Float32(1.0), -th)
                    omh, oml = _fast_two_sum(omh, _sub(oml, tl))
                ehi = Float32(0.0)
                if omh > Float32(0.0):
                    gh, gl = _df_log(omh, oml)
                    yh, yl = _df_mulf(gh, gl, be)
                    k2, e2h, e2l = _df_expm1(yh, yl)
                    Eh, El = _fast_two_sum(Float32(1.0), e2h)
                    Eh, El = _fast_two_sum(Eh, _add(El, e2l))
                    sc2 = cute.math.exp2(k2)
                    ehi = Eh * sc2
                    elo = El * sc2
                    de = -(be * al) * (th / omh) * (ehi / d)
        o = (g * (ENV_NI + 1) + i) * 4
        fTab[o] = ehi
        fTab[o + 1] = elo
        fTab[o + 2] = de
        fTab[o + 3] = Float32(0.0)


@cute.kernel
def _envcoeff_kernel(aEnv: Int64, aTab: Int64, aCoeff: Int64):
    """Cached weight-only Hermite coefficients, one independent interval per thread."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 128 + tidx
    if idx < 2 * (ENV_NI + 1):
        g = idx // (ENV_NI + 1)
        i = idx - g * (ENV_NI + 1)
        fTab = _T(Float32, aTab, 16)
        hinv = _env_hinv(_T(Float32, aEnv, 16)[g * 3])
        p0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        p1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        pc = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        cute.autovec_copy(cute.local_tile(fTab, (4,), (idx,)), p0)
        a2 = Float32(0.0)
        a3 = Float32(0.0)
        if i < ENV_NI:
            cute.autovec_copy(cute.local_tile(fTab, (4,), (idx + 1,)), p1)
            de = _add(_sub(p1[0], p0[0]), _sub(p1[1], p0[1]))
            s = de * hinv
            a2 = (Float32(3.0) * s - Float32(2.0) * p0[2] - p1[2]) * hinv
            a3 = (p0[2] + p1[2] - Float32(2.0) * s) * (hinv * hinv)
        pc[0] = p0[0]
        pc[1] = p0[1]
        pc[2] = p0[2]
        pc[3] = a2
        pc[4] = a3
        pc[5] = Float32(0.0)
        pc[6] = Float32(0.0)
        pc[7] = Float32(0.0)
        cute.autovec_copy(pc, cute.local_tile(_T(Float32, aCoeff, 32), (8,), (idx,)))


def _make_envcoeff_host():
    @cute.jit
    def _host(anchor: cute.Tensor, aEnv: Int64, aTab: Int64, aCoeff: Int64, stream):
        _envcoeff_kernel(aEnv, aTab, aCoeff).launch(
            grid=[(2 * (ENV_NI + 1) + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream
        )

    return _host


@cute.jit
def _df_dist(
    xh: Float32, xl: Float32, yh: Float32, yl: Float32, zh: Float32, zl: Float32, floor2: Float32
):
    """|r| for r = (xh + xl, yh + yl, zh + zl) as an unevaluated fp32 pair (hi, lo), ~2^-44 relative: exact squares (FMA two-products), two-sum accumulation, one Newton correction of the fp32 square root."""
    px = _mul(xh, xh)
    py = _mul(yh, yh)
    pz = _mul(zh, zh)
    ex = _add(cute.math.fma(xh, xh, -px), _mul(_add(xh, xh), xl))
    ey = _add(cute.math.fma(yh, yh, -py), _mul(_add(yh, yh), yl))
    ez = _add(cute.math.fma(zh, zh, -pz), _mul(_add(zh, zh), zl))
    s1, e1 = _two_sum(px, py)
    s2, e2 = _two_sum(s1, pz)
    lo = _add(_add(_add(ex, ey), ez), _add(e1, e2))
    hi, lo2 = _two_sum(s2, lo)
    hc = cute.arch.fmax(hi, floor2)
    dh = cute.math.sqrt(hc)
    r = cute.math.fma(-dh, dh, hc)
    dl = _add(r, lo2) * cute.math.rcp(_add(dh, dh), approx=True, ftz=True)
    if hi <= floor2:
        dl = Float32(0.0)
    return dh, dl


BF16_RNE_LIMIT = float.fromhex("0x1.ffp127")


@cute.jit
def _bf16_hi(v: Float32):
    """RNE normally; before an overflowing RNE cast, take the exact BF16 truncation instead."""
    h = BFloat16(0.0)
    if cute.math.abs(v) >= Float32(BF16_RNE_LIMIT):
        truncated = (v.bitcast(cutlass.Uint32) & cutlass.Uint32(0xFFFF0000)).bitcast(Float32)
        h = BFloat16(truncated)
    else:
        h = BFloat16(v)
    return h


@cute.jit
def _bf16_hi_vec(xv):
    """Keep the packed RNE conversion when every fragment value is in range."""
    out = cute.make_rmem_tensor(cute.make_layout(xv.shape), BFloat16)
    maxabs = Float32(abs(xv).reduce(cute.ReductionOp.MAX, Float32(0.0), reduction_profile=0))
    if maxabs < Float32(BF16_RNE_LIMIT):
        out.store(xv.to(BFloat16))
    else:
        for j in cutlass.range_constexpr(cute.size(xv.shape)):
            out[j] = _bf16_hi(xv[j])
    return out.load()


@cute.jit
def _split3(v: Float32):
    """v = hi + mid + lo (bf16 pieces, fp32's exponent range; each residual exact in fp32)."""
    h = _bf16_hi(v)
    r1 = v - Float32(h)
    m = BFloat16(r1)
    r2 = r1 - Float32(m)
    lo = BFloat16(r2)
    return h, m, lo


@cute.jit
def _store_split4(x: cute.Tensor, dst: cute.Tensor, base: Int32, plane: Int32):
    """Split the 4 fp32 values of x into bf16 hi / mid / lo and store them at dst[base + p plane + (0..3)]."""
    h4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
    xv = x.load()
    hv = _bf16_hi_vec(xv)
    h4.store(hv)
    cute.autovec_copy(h4, cute.local_tile(dst, (4,), (base // 4,)))
    r1 = xv - hv.to(Float32)
    mv = r1.to(BFloat16)
    h4.store(mv)
    cute.autovec_copy(h4, cute.local_tile(dst, (4,), ((base + plane) // 4,)))
    r2 = r1 - mv.to(Float32)
    h4.store(r2.to(BFloat16))
    cute.autovec_copy(h4, cute.local_tile(dst, (4,), ((base + 2 * plane) // 4,)))


@cute.jit
def _accum_pair(
    d: Float32,
    dlo: Float32,
    env: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    cen: cute.Tensor,
    kiw: cute.Tensor,
    blo: cute.Tensor,
    bhi: cute.Tensor,
    acc: cute.Tensor,
):
    """Pair at distance d + dlo (the fp64 distance as an unevaluated fp32 hi + lo pair): the Gaussian argument (d - c) is formed as (hi - c) + lo, so the fp32 rounding of the distance does not enter the narrow Gaussians."""
    for k in cutlass.range_constexpr(4):
        if d > blo[k] and d < bhi[k]:
            dc = _add(_sub(d, cen[k]), dlo)
            s = (dc * dc) * kiw[k]
            if s < Float32(Z8SQ):
                g = cute.math.exp2(-s) * env
                acc[k] = acc[k] + g
                acc[4 + k] = acc[4 + k] + g * rx
                acc[8 + k] = acc[8 + k] + g * ry
                acc[12 + k] = acc[12 + k] + g * rz


@cute.jit
def _live_pairs(
    env: Float32,
    dh: Float32,
    dlo: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    sBuf: cute.Tensor,
    wbase: Int32,
    lmask: cutlass.Uint32,
    pk: cute.Tensor,
    cen: cute.Tensor,
    kiw: cute.Tensor,
    blo: cute.Tensor,
    bhi: cute.Tensor,
    acc: cute.Tensor,
):
    """The warp's live pairs of this 32-candidate chunk (env > 0), compacted in lane order into the warp's shared buffer (8 floats each) and accumulated by every lane (lane = Gaussian centre) from broadcast reads."""
    live = env > Float32(0.0)
    mask = cutlass.Uint32(cute.arch.vote_ballot_sync(live))
    if mask != cutlass.Uint32(0):
        nl = Int32(cute.arch.popc(mask))
        if live:
            pos = Int32(cute.arch.popc(mask & lmask))
            pk[0] = env
            pk[1] = dh
            pk[2] = dlo
            pk[3] = rx
            pk[4] = ry
            pk[5] = rz
            pk[6] = Float32(0.0)
            pk[7] = Float32(0.0)
            cute.autovec_copy(pk, cute.local_tile(sBuf, (8,), (wbase + pos,)))
        cute.arch.sync_warp()
        pr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        for i in range(nl):
            cute.autovec_copy(cute.local_tile(sBuf, (8,), (wbase + i,)), pr)
            _accum_pair(pr[1], pr[2], pr[0], pr[3], pr[4], pr[5], cen, kiw, blo, bhi, acc)
        cute.arch.sync_warp()


@cute.jit
def _write_group_v(
    acc: cute.Tensor,
    live,
    fOcc: cute.Tensor,
    fFeat: cute.Tensor,
    row: Int32,
    g: cutlass.Constexpr,
    lane: Int32,
    wsav: Int32,
    aFlags: Int64,
    sW: cute.Tensor,
    wb: Int32,
):
    """_write_group through a per-warp shared transpose (lane l: centres l + 32 k -> centres 4 l .. 4 l + 3): one 16 B occupancy store and three 8 B plane stores per family and lane, packed bf16 splits (the same values and pieces); the same per-(group, half) nibbles of nonzero 16-centre chunks (chunk c of half h: lanes 16 h + 4 c .. + 3)."""
    for j in cutlass.range_constexpr(4):
        for k in cutlass.range_constexpr(4):
            sW[wb + j * NB + lane + 32 * k] = acc[4 * j + k]
    cute.arch.sync_warp()
    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    x4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    hl = Int32(0)
    fb = row * (3 * KF) + g * (4 * NB) + 4 * lane
    for j in cutlass.range_constexpr(4):
        cute.autovec_copy(cute.local_tile(sW, (4,), (wb // 4 + j * (NB // 4) + lane,)), v4)
        if const_expr(j == 0):
            for e in cutlass.range_constexpr(4):
                o = Float32(0.0)
                if live:
                    o = v4[e]
                o4[e] = o
                if wsav == 0:
                    o4[e] = Float32(0.0)
                x4[e] = cute.math.log1p(cute.arch.fmax(o, Float32(0.0)))
            cute.autovec_copy(
                o4, cute.local_tile(fOcc, (4,), ((row * (2 * NB) + g * NB) // 4 + lane,))
            )
        else:
            for e in cutlass.range_constexpr(4):
                x4[e] = Float32(0.0)
                if live:
                    x4[e] = -v4[e]
        for e in cutlass.range_constexpr(4):
            if x4[e] != Float32(0.0):
                hl = Int32(1)
        _store_split4(x4, fFeat, fb + j * NB, KF)
    cute.arch.sync_warp()
    lm = cutlass.Uint32(cute.arch.vote_ballot_sync(hl != Int32(0)))
    if lane == 0:
        for hh in cutlass.range_constexpr(2):
            nib = Int32(0)
            for c in cutlass.range_constexpr(4):
                if (
                    (lm >> cutlass.Uint32(16 * hh + 4 * c)) & cutlass.Uint32(0xF)
                ) != cutlass.Uint32(0):
                    nib = nib | Int32(1 << c)
            _T(cutlass.Uint8, aFlags, 16)[row * 4 + g * 2 + hh] = cutlass.Uint8(nib)


@cute.jit
def _mom_bodyg2(
    aDisp: Int64,
    aDist: Int64,
    aPos: Int64,
    aAm: Int64,
    aSid: Int64,
    aGm: Int64,
    aRp: Int64,
    aCols: Int64,
    aCen: Int64,
    aWid: Int64,
    aEnv: Int64,
    aOcc: Int64,
    aFeat: Int64,
    aQ: Int64,
    aTab: Int64,
    N: Int32,
    C: Int32,
    T: Int32,
    lcut: Float32,
    wsav: Int32,
    sAcc: cute.Tensor,
    sBuf: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    WIDE: cutlass.Constexpr = False,
):
    """WIDE (``long_range_from_list``): group 1 sums over the SAME image list as group 0 (its own grid / widths / envelope table / group mask; the tile-CSR sweep below is skipped), the exact periodic wide group."""
    fDisp = _T(Float32, aDisp, 16)
    fDist = _T(Float32, aDist, 16)
    fPos = _T(Float32, aPos, 16)
    fAm = _T(Int32, aAm, 16)
    fSid = _T(Int32, aSid, 16)
    fGm = _T(Float32, aGm, 16)
    fRp = _T(Int32, aRp, 16)
    fCols = _T(Int32, aCols, 16)
    fCen = _T(Float32, aCen, 16)
    fEnv = _T(Float32, aEnv, 16)
    fOcc = _T(Float32, aOcc, 16)
    fFeat = _T(BFloat16, aFeat, 16)
    fQ = _T(Float32, aQ, 16)
    fTab = _T(Float32, aTab, 16)
    lane = tidx % 32
    warp = tidx // 32
    grp = warp // 2
    wsub = warp % 2
    row = bidx
    wbase = warp * 32
    lmask = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
    pk = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    gm = fGm[row * 2 + grp]
    cut = fEnv[grp * 3]
    hinv = fQ[2 * NB + 16 + grp]
    cen = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    kiw = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    blo = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    bhi = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for k in cutlass.range_constexpr(4):
        m = grp * NB + lane + 32 * k
        cen[k] = fCen[m]
        kiw[k] = fQ[m]
        blo[k] = fQ[2 * NB + 2 * (grp * 4 + k)]
        bhi[k] = fQ[2 * NB + 2 * (grp * 4 + k) + 1]
    rowc = row * C
    acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
    for i in cutlass.range_constexpr(16):
        acc[i] = Float32(0.0)
    live = gm != Float32(0.0)
    lst = grp == 0
    gbase = Int32(0)
    if const_expr(WIDE):
        lst = grp >= 0
        gbase = grp * (ENV_NI + 1)
    if lst and live:
        slot0 = 2 * lane + wsub
        s0 = rowc + slot0
        if slot0 >= C:
            s0 = rowc + lane
        gd0 = fDist[s0]
        gx0 = fDisp[s0 * 3]
        gy0 = fDisp[s0 * 3 + 1]
        gz0 = fDisp[s0 * 3 + 2]
        if slot0 >= C:
            gd0 = Float32(2.0) * lcut
        far = Float32(2.0) * lcut
        pre = cut * Float32(1.0001)
        base = Int32(0)
        cont = Int32(1)
        if base >= C:
            cont = Int32(0)
        while cont != 0:
            dl = gd0
            rx = gx0
            ry = gy0
            rz = gz0
            if base != 0:
                slot = base + 2 * lane + wsub
                s = rowc + slot
                if slot >= C:
                    s = rowc + lane
                dl = fDist[s]
                rx = fDisp[s * 3]
                ry = fDisp[s * 3 + 1]
                rz = fDisp[s * 3 + 2]
                if slot >= C:
                    dl = far
            dh = Float32(0.0)
            dlo = Float32(0.0)
            env = Float32(0.0)
            if dl < far and dl < pre:
                dh, dlo = _df_dist(
                    rx, Float32(0.0), ry, Float32(0.0), rz, Float32(0.0), Float32(0.0)
                )
                env = _envelope(dh, dlo, cut, fTab, gbase, hinv)
            _live_pairs(env, dh, dlo, rx, ry, rz, sBuf, wbase, lmask, pk, cen, kiw, blo, bhi, acc)
            cont = Int32(0)
            if (
                cutlass.Uint32(cute.arch.vote_ballot_sync(dl < far)) == cutlass.Uint32(0xFFFFFFFF)
                and base + 64 < C
            ):
                cont = Int32(1)
            base = base + 64
    if const_expr(not WIDE):
        if grp == 1 and live:
            p = row // N
            il = row - p * N
            ti = il // 128
            sid_i = fSid[row]
            am_i = fAm[row]
            pxi = fPos[row * 3]
            pyi = fPos[row * 3 + 1]
            pzi = fPos[row * 3 + 2]
            jcnt0 = _imin(Int32(128), N)
            joff0 = 2 * lane + wsub
            jr0 = p * N + joff0
            if joff0 >= jcnt0:
                jr0 = row
            cs0 = fSid[jr0]
            ca0 = fAm[jr0]
            cx0 = fPos[jr0 * 3]
            cy0 = fPos[jr0 * 3 + 1]
            cz0 = fPos[jr0 * 3 + 2]
            pre = cut * cut * Float32(1.0002)
            ok_i = am_i != 0
            rp0 = Int32(0)
            rp1 = T
            if T > 4:
                rp0 = fRp[p * (T + 1) + ti]
                rp1 = fRp[p * (T + 1) + ti + 1]
            for t in range(rp0, rp1):
                tj = t
                if T > 4:
                    tj = fCols[p * T * T + t]
                jb = tj * 128
                jcnt = _imin(Int32(128), N - jb)
                for kk in range((jcnt + 63) // 64):
                    joff = kk * 64 + 2 * lane + wsub
                    sj = cs0
                    aj = ca0
                    xj = cx0
                    yj = cy0
                    zj = cz0
                    if T > 4 or t != 0 or kk != 0:
                        jr = p * N + jb + joff
                        if joff >= jcnt:
                            jr = row
                        sj = fSid[jr]
                        aj = fAm[jr]
                        xj = fPos[jr * 3]
                        yj = fPos[jr * 3 + 1]
                        zj = fPos[jr * 3 + 2]
                    if kk * 64 < jcnt:
                        env = Float32(0.0)
                        dh = Float32(0.0)
                        dlo = Float32(0.0)
                        rx = Float32(0.0)
                        ry = Float32(0.0)
                        rz = Float32(0.0)
                        if joff < jcnt and aj != 0 and sj >= 0 and sj == sid_i and ok_i:
                            rx, xl = _two_sum(pxi, -xj)
                            ry, yl = _two_sum(pyi, -yj)
                            rz, zl = _two_sum(pzi, -zj)
                            if rx * rx + ry * ry + rz * rz < pre:
                                dh, dlo = _df_dist(rx, xl, ry, yl, rz, zl, Float32(1e-30))
                                env = _envelope(dh, dlo, cut, fTab, ENV_NI + 1, hinv)
                        _live_pairs(
                            env,
                            dh,
                            dlo,
                            rx,
                            ry,
                            rz,
                            sBuf,
                            wbase,
                            lmask,
                            pk,
                            cen,
                            kiw,
                            blo,
                            bhi,
                            acc,
                        )
    for i in cutlass.range_constexpr(16):
        sAcc[(warp * 16 + i) * 32 + lane] = acc[i]
    cute.arch.sync_threads()
    fb0 = row * (3 * KF)
    nib = Int32(0)
    for t in range(2):
        k = wsub * 2 + t
        m = lane + 32 * k
        v = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for q in cutlass.range_constexpr(4):
            i = q * 4 + k
            v[q] = sAcc[(grp * 32 + i) * 32 + lane] + sAcc[(grp * 32 + 16 + i) * 32 + lane]
        o = Float32(0.0)
        mx = Float32(0.0)
        my = Float32(0.0)
        mz = Float32(0.0)
        if live:
            o = v[0]
            mx = -v[1]
            my = -v[2]
            mz = -v[3]
        oz = o
        if wsav == 0:
            oz = Float32(0.0)
        fOcc[row * (2 * NB) + grp * NB + m] = oz
        fb = fb0 + grp * (4 * NB) + m
        vals = (cute.math.log1p(cute.arch.fmax(o, Float32(0.0))), mx, my, mz)
        bl = Int32(0)
        for j in cutlass.range_constexpr(4):
            if vals[j] != Float32(0.0):
                bl = Int32(1)
            h, mm, lo = _split3(vals[j])
            fFeat[fb + j * NB] = h
            fFeat[fb + j * NB + KF] = mm
            fFeat[fb + j * NB + 2 * KF] = lo
        bm = cutlass.Uint32(cute.arch.vote_ballot_sync(bl != Int32(0)))
        if (bm & cutlass.Uint32(0xFFFF)) != cutlass.Uint32(0):
            nib = nib | (Int32(1) << (2 * t))
        if (bm >> cutlass.Uint32(16)) != cutlass.Uint32(0):
            nib = nib | (Int32(2) << (2 * t))

    if lane == 0:
        _T(cutlass.Uint8, aWid, 16)[row * 4 + warp] = cutlass.Uint8(nib)


MOM_WV = True


@cute.jit
def _grid_smem(
    sGrid: cute.Tensor,
    g: cutlass.Constexpr,
    lane: Int32,
    cen: cute.Tensor,
    kiw: cute.Tensor,
    blo: cute.Tensor,
    bhi: cute.Tensor,
):
    """The lane's four centres / coefficients of group g and the per-block window bounds from the staged grids."""
    for k in cutlass.range_constexpr(4):
        m = g * NB + lane + 32 * k
        cen[k] = sGrid[m]
        kiw[k] = sGrid[2 * NB + m]
        blo[k] = sGrid[4 * NB + 2 * (g * 4 + k)]
        bhi[k] = sGrid[4 * NB + 2 * (g * 4 + k) + 1]


@cute.jit
def _mom_body1(
    aDisp: Int64,
    aDist: Int64,
    aPos: Int64,
    aAm: Int64,
    aSid: Int64,
    aGm: Int64,
    aRp: Int64,
    aCols: Int64,
    aCen: Int64,
    aWid: Int64,
    aEnv: Int64,
    aOcc: Int64,
    aFeat: Int64,
    aQ: Int64,
    aTab: Int64,
    N: Int32,
    C: Int32,
    T: Int32,
    lcut: Float32,
    wsav: Int32,
    sBuf: cute.Tensor,
    sPos: cute.Tensor,
    sGrid: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    WPR: cutlass.Constexpr = 1,
    sW: cute.Tensor = None,
):
    """One row per WARP, four rows per CTA (the many-row moments: the grid is a quarter of the one-row-per-CTA grid, so a few thousand rows fit one wave)."""
    fDisp = _T(Float32, aDisp, 16)
    fDist = _T(Float32, aDist, 16)
    fPos = _T(Float32, aPos, 16)
    fAm = _T(Int32, aAm, 16)
    fSid = _T(Int32, aSid, 16)
    fGm = _T(Float32, aGm, 16)
    fRp = _T(Int32, aRp, 16)
    fCols = _T(Int32, aCols, 16)
    fCen = _T(Float32, aCen, 16)
    fEnv = _T(Float32, aEnv, 16)
    fOcc = _T(Float32, aOcc, 16)
    fFeat = _T(BFloat16, aFeat, 16)
    fQ = _T(Float32, aQ, 16)
    fTab = _T(Float32, aTab, 32)
    lane = tidx % 32
    warp = tidx // 32
    row = bidx * 4 + warp
    do0 = Int32(1)
    do1 = Int32(1)
    if const_expr(WPR == 2):
        row = bidx * 2 + warp // 2
        do1 = warp % 2
        do0 = 1 - do1
    wbase = warp * 32
    lmask = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
    pk = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    gm0 = fGm[row * 2]
    gm1 = fGm[row * 2 + 1]
    gv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for h in cutlass.range_constexpr(2):
        gv[h] = fCen[h * 128 + tidx]
        gv[2 + h] = fQ[h * 128 + tidx]
    gt = Float32(0.0)
    if tidx < 18:
        gt = fQ[2 * NB + tidx]
    cut0 = fEnv[0]
    cut1 = fEnv[3]
    far = Float32(2.0) * lcut
    rowc = row * C
    gD = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    gX = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    gY = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    gZ = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    for k in cutlass.range_constexpr(2):
        s = rowc + k * 32 + lane
        if k * 32 >= C:
            s = rowc + lane
        gD[k] = fDist[s]
        gX[k] = fDisp[s * 3]
        gY[k] = fDisp[s * 3 + 1]
        gZ[k] = fDisp[s * 3 + 2]
        if k * 32 >= C:
            gD[k] = far
    p = row // N
    il = row - p * N
    ti = il // 128
    sid_i = fSid[row]
    am_i = fAm[row]
    pxi = fPos[row * 3]
    pyi = fPos[row * 3 + 1]
    pzi = fPos[row * 3 + 2]
    cS = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    cA = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    cX = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cY = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cZ = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for h in cutlass.range_constexpr(2):
        sGrid[h * 128 + tidx] = gv[h]
        sGrid[2 * NB + h * 128 + tidx] = gv[2 + h]
    if tidx < 18:
        sGrid[4 * NB + tidx] = gt
    cute.arch.sync_threads()
    hinv0 = sGrid[4 * NB + 16]
    hinv1 = sGrid[4 * NB + 17]

    cen = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    kiw = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    blo = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    bhi = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)

    live0 = gm0 != Float32(0.0)
    for i in cutlass.range_constexpr(16):
        acc[i] = Float32(0.0)
    if live0 and do0 != 0:
        _grid_smem(sGrid, 0, lane, cen, kiw, blo, bhi)
        pre0 = cut0 * Float32(1.0001)
        hE = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        hD = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        hL = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        base = Int32(0)
        cont = Int32(1)
        while cont != 0:
            if base != 0:
                for k in cutlass.range_constexpr(2):
                    off = base + k * 32
                    s = rowc + off + lane
                    if off >= C:
                        s = rowc + lane
                    gD[k] = fDist[s]
                    gX[k] = fDisp[s * 3]
                    gY[k] = fDisp[s * 3 + 1]
                    gZ[k] = fDisp[s * 3 + 2]
                    if off >= C:
                        gD[k] = far
            full1 = cutlass.Uint32(cute.arch.vote_ballot_sync(gD[1] < far))
            for k in cutlass.range_constexpr(2):
                dl = gD[k]
                dh = Float32(0.0)
                dlo = Float32(0.0)
                env = Float32(0.0)
                if dl < far and dl < pre0:
                    dh, dlo = _df_dist(
                        gX[k], Float32(0.0), gY[k], Float32(0.0), gZ[k], Float32(0.0), Float32(0.0)
                    )
                    env = _envelope(dh, dlo, cut0, fTab, 0, hinv0)
                hE[k] = env
                hD[k] = dh
                hL[k] = dlo
            for k in cutlass.range_constexpr(2):
                _live_pairs2(
                    hE[k],
                    hD[k],
                    hL[k],
                    gX[k],
                    gY[k],
                    gZ[k],
                    sBuf,
                    wbase,
                    lmask,
                    pk,
                    cen,
                    kiw,
                    blo,
                    bhi,
                    acc,
                )
            cont = Int32(0)
            if full1 == cutlass.Uint32(0xFFFFFFFF) and base + 64 < C:
                cont = Int32(1)
            base = base + 64

    live1 = gm1 != Float32(0.0)
    ok_i = am_i != 0
    pre1 = cut1 * cut1 * Float32(1.0002)
    qE = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    qD = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    qL = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    qX = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    qY = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    qZ = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    if do0 != 0:
        _write_group_v(acc, live0, fOcc, fFeat, row, 0, lane, wsav, aWid, sW, warp * (4 * NB))

    for i in cutlass.range_constexpr(16):
        acc[i] = Float32(0.0)
    if live1 and do1 != 0:
        _grid_smem(sGrid, 1, lane, cen, kiw, blo, bhi)
        rp0 = Int32(0)
        rp1 = T
        if T > 4:
            rp0 = fRp[p * (T + 1) + ti]
            rp1 = fRp[p * (T + 1) + ti + 1]
        for t in range(rp0, rp1):
            tj = t
            if T > 4:
                tj = fCols[p * T * T + t]
            jb = tj * 128
            jcnt = _imin(Int32(128), N - jb)
            first = Int32(0)
            for kk in cutlass.range_constexpr(4):
                if kk * 32 < jcnt:
                    rel = Int32(1)
                    if const_expr(kk < 2):
                        rel = 1 - first
                    if rel != 0:
                        jr = p * N + jb + kk * 32 + lane
                        if kk * 32 + lane >= jcnt:
                            jr = row
                        cS[kk] = fSid[jr]
                        cA[kk] = fAm[jr]
                        cX[kk] = fPos[jr * 3]
                        cY[kk] = fPos[jr * 3 + 1]
                        cZ[kk] = fPos[jr * 3 + 2]
            for kk in cutlass.range_constexpr(4):
                if kk * 32 < jcnt:
                    env = Float32(0.0)
                    dh = Float32(0.0)
                    dlo = Float32(0.0)
                    rx = Float32(0.0)
                    ry = Float32(0.0)
                    rz = Float32(0.0)
                    if const_expr(kk < 2):
                        if first != 0:
                            env = qE[kk]
                            dh = qD[kk]
                            dlo = qL[kk]
                            rx = qX[kk]
                            ry = qY[kk]
                            rz = qZ[kk]
                        else:
                            env, dh, dlo, rx, ry, rz = _g1_pair(
                                kk * 32 + lane < jcnt,
                                cS[kk],
                                cA[kk],
                                cX[kk],
                                cY[kk],
                                cZ[kk],
                                sid_i,
                                ok_i,
                                pxi,
                                pyi,
                                pzi,
                                pre1,
                                cut1,
                                fTab,
                                hinv1,
                            )
                    else:
                        env, dh, dlo, rx, ry, rz = _g1_pair(
                            kk * 32 + lane < jcnt,
                            cS[kk],
                            cA[kk],
                            cX[kk],
                            cY[kk],
                            cZ[kk],
                            sid_i,
                            ok_i,
                            pxi,
                            pyi,
                            pzi,
                            pre1,
                            cut1,
                            fTab,
                            hinv1,
                        )
                    _live_pairs2(
                        env, dh, dlo, rx, ry, rz, sBuf, wbase, lmask, pk, cen, kiw, blo, bhi, acc
                    )
    if do1 != 0:
        _write_group_v(acc, live1, fOcc, fFeat, row, 1, lane, wsav, aWid, sW, warp * (4 * NB))


@cute.jit
def _g1_pair(
    valid,
    sj: Int32,
    aj: Int32,
    xj: Float32,
    yj: Float32,
    zj: Float32,
    sid_i: Int32,
    ok_i,
    pxi: Float32,
    pyi: Float32,
    pzi: Float32,
    pre1: Float32,
    cut1: Float32,
    fTab: cute.Tensor,
    hinv1: Float32,
):
    """Group 1 candidate j of row i: (env, d hi, d lo, r) of a live same-sample pair, env 0 otherwise."""
    env = Float32(0.0)
    dh = Float32(0.0)
    dlo = Float32(0.0)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    if valid and aj != 0 and sj >= 0 and sj == sid_i and ok_i:
        rx, xl = _two_sum(pxi, -xj)
        ry, yl = _two_sum(pyi, -yj)
        rz, zl = _two_sum(pzi, -zj)
        if rx * rx + ry * ry + rz * rz < pre1:
            dh, dlo = _df_dist(rx, xl, ry, yl, rz, zl, Float32(1e-30))
            env = _envelope(dh, dlo, cut1, fTab, ENV_NI + 1, hinv1)
    return env, dh, dlo, rx, ry, rz


@cute.jit
def _gauss(inb, d: Float32, dlo: Float32, env: Float32, c: Float32, kw: Float32) -> Float32:
    """g_m(d) env of one centre inside a live window block, 0 past the 8-width skip (the term the reference drops)."""
    dc = _add(_sub(d, c), dlo)
    s = (dc * dc) * kw
    g = Float32(0.0)
    if inb and s < Float32(Z8SQ):
        g = cute.math.exp2(-s, approx=True, ftz=True) * env
    return g


@cute.jit
def _live_pairs2(
    env: Float32,
    dh: Float32,
    dlo: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    sBuf: cute.Tensor,
    wbase: Int32,
    lmask: cutlass.Uint32,
    pk: cute.Tensor,
    cen: cute.Tensor,
    kiw: cute.Tensor,
    blo: cute.Tensor,
    bhi: cute.Tensor,
    acc: cute.Tensor,
):
    """Gaussian-block-major pair walk for a warp-row."""
    live = env > Float32(0.0)
    mask = cutlass.Uint32(cute.arch.vote_ballot_sync(live))
    if mask != cutlass.Uint32(0):
        lane = cute.arch.lane_idx()
        if live:
            pk[0] = env
            pk[1] = dh
            pk[2] = dlo
            pk[3] = rx
            pk[4] = ry
            pk[5] = rz
            pk[6] = Float32(0.0)
            pk[7] = Float32(0.0)
            cute.autovec_copy(pk, cute.local_tile(sBuf, (8,), (wbase + lane,)))
        cute.arch.sync_warp()
        pr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        for k in cutlass.range_constexpr(4):
            in_block = live and dh > blo[k] and dh < bhi[k]
            todo = cutlass.Uint32(cute.arch.vote_ballot_sync(in_block))
            while todo != cutlass.Uint32(0):
                low = todo & (cutlass.Uint32(0) - todo)
                src = Int32(cute.arch.bfind(low))
                cute.autovec_copy(cute.local_tile(sBuf, (8,), (wbase + src,)), pr)
                ga = _gauss(True, pr[1], pr[2], pr[0], cen[k], kiw[k])
                acc[k] = acc[k] + ga
                acc[4 + k] = acc[4 + k] + ga * pr[3]
                acc[8 + k] = acc[8 + k] + ga * pr[4]
                acc[12 + k] = acc[12 + k] + ga * pr[5]
                todo = todo ^ low
        cute.arch.sync_warp()


MOM_NG = 2
WP_NG = 1


def _msplit_blocks(D: int):
    return D * HD2 // (8 * 128 * MOM_NG), (D if TANC else 2 * D) * D // (8 * 128 * MOM_NG)


ZF_PER = 16
FINAL_FULL = False
CST_MOM = True
ZMOM = False


@cute.jit
def _cst_body(
    aCh: Int64,
    aSp: Int64,
    aWc: Int64,
    aBc: Int64,
    aWs: Int64,
    aBs: Int64,
    aRcs: Int64,
    aU: Int64,
    aGcs: Int64,
    aDsid: Int64,
    aWds: Int64,
    aCst: Int64,
    eps: Float32,
    sRed: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    D: cutlass.Constexpr,
    NT: cutlass.Constexpr = 128,
):
    """One RAW sample per CTA (128 threads): r_c / r_s (rcs) and the normalized charge / spin embedding plus the dataset row, cstab[s] = rms(silu(r_c (c u0 + u1) + r_s (s u2 + u3))) g_cs + w_ds[dataset_id[s]] (u: the cached u vectors)."""
    D4 = D // 4
    NCH = (D4 + NT - 1) // NT
    sidr = bidx
    lane = tidx % 32
    warp = tidx // 32
    cq = _T(Float32, aCh, 16)[sidr]
    sp = _T(Float32, aSp, 16)[sidr]
    if sp == Float32(0.0):
        sp = Float32(SPIN_ZERO)
    fWc = _T(Float32, aWc, 16)
    fBc = _T(Float32, aBc, 16)
    fWs = _T(Float32, aWs, 16)
    fBs = _T(Float32, aBs, 16)
    w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    b4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    s_c = Float32(0.0)
    s_s = Float32(0.0)
    for c in cutlass.range_constexpr(NCH):
        q = c * NT + tidx
        if q < D4:
            cute.autovec_copy(cute.local_tile(fWc, (4,), (q,)), w4)
            cute.autovec_copy(cute.local_tile(fBc, (4,), (q,)), b4)
            for e in cutlass.range_constexpr(4):
                t = cq * w4[e] + b4[e]
                s_c = s_c + t * t
            cute.autovec_copy(cute.local_tile(fWs, (4,), (q,)), w4)
            cute.autovec_copy(cute.local_tile(fBs, (4,), (q,)), b4)
            for e in cutlass.range_constexpr(4):
                t = sp * w4[e] + b4[e]
                s_s = s_s + t * t
    s_c = cute.arch.warp_reduction_sum(s_c)
    s_s = cute.arch.warp_reduction_sum(s_s)
    if lane == 0:
        sRed[warp] = s_c
        sRed[32 + warp] = s_s
    cute.arch.sync_threads()
    r_c = cute.math.rsqrt(_rsum(sRed, 0, NT // 32) / Float32(D) + eps)
    r_s = cute.math.rsqrt(_rsum(sRed, 1, NT // 32) / Float32(D) + eps)
    if tidx == 0:
        _T(Float32, aRcs, 8)[sidr * 2] = r_c
        _T(Float32, aRcs, 8)[sidr * 2 + 1] = r_s
    fU = _T(Float32, aU, 16)
    cs = cute.make_rmem_tensor(cute.make_layout(4 * NCH), Float32)
    t0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t3 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    ss = Float32(0.0)
    for c in cutlass.range_constexpr(NCH):
        q = c * NT + tidx
        for e in cutlass.range_constexpr(4):
            cs[4 * c + e] = Float32(0.0)
        if q < D4:
            _cs_pre(fU, q, D4, r_c, cq, r_s, sp, t0, t1, t2, t3)
            for e in cutlass.range_constexpr(4):
                a = _silu(t3[e])
                cs[4 * c + e] = a
                ss = ss + a * a
    ss = cute.arch.warp_reduction_sum(ss)
    if lane == 0:
        sRed[64 + warp] = ss
    cute.arch.sync_threads()
    rn = cute.math.rsqrt(_rsum(sRed, 2, NT // 32) / Float32(D) + eps)
    ds = _T(Int32, aDsid, 16)[sidr]
    fGcs = _T(Float32, aGcs, 16)
    fWds = _T(Float32, aWds, 16)
    fCst = _T(Float32, aCst, 16)
    for c in cutlass.range_constexpr(NCH):
        q = c * NT + tidx
        if q < D4:
            cute.autovec_copy(cute.local_tile(fGcs, (4,), (q,)), t0)
            cute.autovec_copy(cute.local_tile(fWds, (4,), (ds * D4 + q,)), t2)
            for e in cutlass.range_constexpr(4):
                t1[e] = cs[4 * c + e] * rn * t0[e] + t2[e]
            cute.autovec_copy(t1, cute.local_tile(fCst, (4,), (sidr * D4 + q,)))


CST_HEADS = True


@cute.jit
def _zero_body(
    aZ0: Int64,
    aZ1: Int64,
    aZ2: Int64,
    aZ3: Int64,
    aZ4: Int64,
    n0: Int32,
    n1: Int32,
    n2: Int32,
    n3: Int32,
    n4: Int32,
    b: Int32,
    tidx: Int32,
):
    """Zero-fill of the outputs the call's class does not specify (the reference's zeros): the five buffers as one virtual float4 range [buf0 | buf1 | ...] (lengths in float4 units), 16 B stores."""
    zv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(4):
        zv[e] = Float32(0.0)
    for j in cutlass.range_constexpr(ZF_PER):
        i = (b * ZF_PER + j) * 128 + tidx
        addr = aZ0
        k = i
        if k >= n0:
            k = k - n0
            addr = aZ1
            if k >= n1:
                k = k - n1
                addr = aZ2
                if k >= n2:
                    k = k - n2
                    addr = aZ3
                    if k >= n3:
                        k = k - n3
                        addr = aZ4
        if i < n0 + n1 + n2 + n3 + n4:
            cute.autovec_copy(zv, cute.local_tile(_T(Float32, addr, 16), (4,), (k,)))


@cute.jit
def _group_flags_body(aGm: Int64, aFlags: Int64, Mrows: Int32, bidx: Int32, tidx: Int32):
    """Four independent 128-row flags per CTA, one per warp."""
    lane = tidx % 32
    tile = bidx * 4 + tidx // 32
    nflags = 2 * ((Mrows + 255) // 256)
    live = Int32(0)
    fGm = _T(Float32, aGm, 16)
    for r in cutlass.range_constexpr(4):
        row = tile * 128 + lane + 32 * r
        if row < Mrows:
            if fGm[row * 2 + 1] != Float32(0.0):
                live = Int32(1)
    mask = cutlass.Uint32(cute.arch.vote_ballot_sync(live != Int32(0)))
    if lane == 0 and tile < nflags:
        flag = Int32(0)
        if mask != cutlass.Uint32(0):
            flag = Int32(1)
        _T(Int32, aFlags, 16)[tile] = flag


@cute.kernel
def _mom_kernel(
    aDisp: Int64,
    aDist: Int64,
    aPos: Int64,
    aAm: Int64,
    aSid: Int64,
    aGm: Int64,
    aRp: Int64,
    aCols: Int64,
    aCen: Int64,
    aWid: Int64,
    aEnv: Int64,
    aOcc: Int64,
    aFeat: Int64,
    aQ: Int64,
    aTab: Int64,
    aW2: Int64,
    aW2c: Int64,
    aWn: Int64,
    aWnc: Int64,
    aWcs: Int64,
    aWc: Int64,
    aBc: Int64,
    aGc: Int64,
    aWs: Int64,
    aBs: Int64,
    aGs: Int64,
    aU: Int64,
    aWat: Int64,
    aGat: Int64,
    aAnc: Int64,
    aWpf: Int64,
    aWpc: Int64,
    aCh: Int64,
    aSp: Int64,
    aRcs: Int64,
    aGcs: Int64,
    aDsid: Int64,
    aWds: Int64,
    aCst: Int64,
    aZ0: Int64,
    aZ1: Int64,
    aZ2: Int64,
    aZ3: Int64,
    aZ4: Int64,
    n0: Int32,
    n1: Int32,
    n2: Int32,
    n3: Int32,
    n4: Int32,
    nzb: Int32,
    N: Int32,
    C: Int32,
    T: Int32,
    S: Int32,
    lcut: Float32,
    eps: Float32,
    wsav: Int32,
    nmom: Int32,
    D: cutlass.Constexpr,
    SPLIT: cutlass.Constexpr,
    TAN: cutlass.Constexpr,
    WN: cutlass.Constexpr,
    WSUM: cutlass.Constexpr,
    W2: cutlass.Constexpr,
    CST: cutlass.Constexpr,
    PAD: cutlass.Constexpr = 0,
    WPR: cutlass.Constexpr = 1,
    WIDE: cutlass.Constexpr = False,
):
    """CTAs [0, nmom): the two-group moments."""
    tidx, _, _ = cute.arch.thread_idx()
    physical_bidx, _, _ = cute.arch.block_idx()
    Mrows = nmom
    if const_expr(SPLIT == 1):
        Mrows = nmom * (4 // WPR)
    nflags = 2 * ((Mrows + 255) // 256)
    row_flags = aWid + Int64(((nflags + 3) // 4) * 16)
    ngf = (nflags + 3) // 4
    flag_cta = physical_bidx >= nmom and physical_bidx < nmom + ngf
    bidx = physical_bidx
    if physical_bidx >= nmom + ngf:
        bidx = physical_bidx - ngf
    nb2 = _msplit_blocks(D)[0] if W2 else 0
    nbu = D // 4 if (D <= CU_MAX_D and not CST) else 0
    nbr = S
    if const_expr(CST and CST_HEADS):
        nbr = (Mrows + 3) // 4 if S > 0 else 0
    nba = (ZMAX + 3) // 4 if TAN else 0
    HD2 * KF // (8 * 128 * MOM_NG)
    nbn = (D if TANC else 2 * D) * D // (8 * 128 * MOM_NG) if WN else 0
    wpc0 = nmom + nbu + nbr + nba + nb2 + nbn + nzb
    if bidx >= wpc0 and not flag_cta:
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.utils.SmemAllocator()
    if const_expr(SPLIT == 1):
        sAcc = smem.allocate_tensor(Float32, cute.make_layout(128), byte_alignment=16)
        sBuf = smem.allocate_tensor(Float32, cute.make_layout(4 * 32 * 8), byte_alignment=16)
        sPos = smem.allocate_tensor(Float32, cute.make_layout(128), byte_alignment=16)
        sGrid = smem.allocate_tensor(Float32, cute.make_layout(4 * NB + 32), byte_alignment=16)
        sW = smem.allocate_tensor(
            Float32, cute.make_layout(4 * 4 * NB if MOM_WV else 4), byte_alignment=16
        )
    else:
        sAcc = smem.allocate_tensor(Float32, cute.make_layout(4 * 16 * 32), byte_alignment=16)
        sBuf = smem.allocate_tensor(Float32, cute.make_layout(4 * 32 * 8), byte_alignment=16)
    if const_expr(PAD > 0):
        sPad = smem.allocate_tensor(Float32, cute.make_layout(PAD), byte_alignment=16)
        if tidx == 0:
            sPad[0] = Float32(0.0)
    if flag_cta:
        _group_flags_body(aGm, aWid, Mrows, physical_bidx - nmom, tidx)
    elif bidx < nmom:
        if const_expr(SPLIT == 1):
            _mom_body1(
                aDisp,
                aDist,
                aPos,
                aAm,
                aSid,
                aGm,
                aRp,
                aCols,
                aCen,
                row_flags,
                aEnv,
                aOcc,
                aFeat,
                aQ,
                aTab,
                N,
                C,
                T,
                lcut,
                wsav,
                sBuf,
                sPos,
                sGrid,
                bidx,
                tidx,
                WPR,
                sW,
            )
        else:
            _mom_bodyg2(
                aDisp,
                aDist,
                aPos,
                aAm,
                aSid,
                aGm,
                aRp,
                aCols,
                aCen,
                row_flags,
                aEnv,
                aOcc,
                aFeat,
                aQ,
                aTab,
                N,
                C,
                T,
                lcut,
                wsav,
                sAcc,
                sBuf,
                bidx,
                tidx,
                WIDE,
            )
    elif bidx >= wpc0 - nzb and bidx < wpc0:
        _zero_body(aZ0, aZ1, aZ2, aZ3, aZ4, n0, n1, n2, n3, n4, bidx - (wpc0 - nzb), tidx)
    elif bidx >= wpc0:
        _wsplit_body(
            aWpf, aWpc, HD2, KF, bidx - wpc0, tidx, 128, WP_NG if WSUM > 1 else MOM_NG, WSUM
        )
    elif bidx < nmom + nbu:
        _uvec_body(aWcs, aWc, aBc, aGc, aWs, aBs, aGs, aU, bidx - nmom, tidx, D, 4)
    elif bidx < nmom + nbu + nbr:
        fSidH = _T(Int32, aSid, 16)
        fAmH = _T(Int32, aAm, 16)
        rbase = (bidx - nmom - nbu) * 4
        for ri in range(4):
            r = rbase + ri
            sidr = fSidH[r]
            head = fAmH[r] != 0 and sidr >= 0 and sidr < S
            if r > 0:
                head = head and (fSidH[r - 1] != sidr or fAmH[r - 1] == 0)
            if head:
                _cst_body(
                    aCh,
                    aSp,
                    aWc,
                    aBc,
                    aWs,
                    aBs,
                    aRcs,
                    aU,
                    aGcs,
                    aDsid,
                    aWds,
                    aCst,
                    eps,
                    sAcc,
                    sidr,
                    tidx,
                    D,
                    128,
                )
    cute.arch.griddepcontrol_wait()


def _make_mom_host(
    SPLIT, D, TAN, CAP, WN, WSUM, W2, FIRST=False, WP=True, CST=False, PAD=0, WPR=1, WIDE=False
):
    if not (not (WIDE and SPLIT == 1)):
        raise AssertionError(
            "long_range_from_list: the one-row-per-warp moments body has no list-group-1 mode"
        )
    nb2, nbn = _msplit_blocks(D)
    if not WN:
        nbn = 0
    if not W2:
        nb2 = 0
    nex = (
        nb2
        + nbn
        + (D // 4 if (D <= CU_MAX_D and not CST) else 0)
        + ((ZMAX + 3) // 4 if TAN else 0)
        + (HD2 * KF // (8 * 128 * (WP_NG if WSUM > 1 else MOM_NG)) if WP else 0)
    )

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aDisp: Int64,
        aDist: Int64,
        aPos: Int64,
        aAm: Int64,
        aSid: Int64,
        aGm: Int64,
        aRp: Int64,
        aCols: Int64,
        aCen: Int64,
        aWid: Int64,
        aEnv: Int64,
        aOcc: Int64,
        aFeat: Int64,
        aQ: Int64,
        aTab: Int64,
        aW2: Int64,
        aW2c: Int64,
        aWn: Int64,
        aWnc: Int64,
        aWcs: Int64,
        aWc: Int64,
        aBc: Int64,
        aGc: Int64,
        aWs: Int64,
        aBs: Int64,
        aGs: Int64,
        aU: Int64,
        aWat: Int64,
        aGat: Int64,
        aAnc: Int64,
        aWpf: Int64,
        aWpc: Int64,
        aCh: Int64,
        aSp: Int64,
        aRcs: Int64,
        aGcs: Int64,
        aDsid: Int64,
        aWds: Int64,
        aCst: Int64,
        aZ0: Int64,
        aZ1: Int64,
        aZ2: Int64,
        aZ3: Int64,
        aZ4: Int64,
        n0: Int32,
        n1: Int32,
        n2: Int32,
        n3: Int32,
        n4: Int32,
        M: Int32,
        N: Int32,
        C: Int32,
        T: Int32,
        S: Int32,
        lcut: Float32,
        eps: Float32,
        wsav: Int32,
        stream,
    ):
        nmom = M // (4 // WPR)
        if const_expr(SPLIT > 1):
            nmom = M
        nzb = (n0 + n1 + n2 + n3 + n4 + ZF_PER * 128 - 1) // (ZF_PER * 128)
        nflags = 2 * ((M + 255) // 256)
        ngf = (nflags + 3) // 4
        _mom_kernel(
            aDisp,
            aDist,
            aPos,
            aAm,
            aSid,
            aGm,
            aRp,
            aCols,
            aCen,
            aWid,
            aEnv,
            aOcc,
            aFeat,
            aQ,
            aTab,
            aW2,
            aW2c,
            aWn,
            aWnc,
            aWcs,
            aWc,
            aBc,
            aGc,
            aWs,
            aBs,
            aGs,
            aU,
            aWat,
            aGat,
            aAnc,
            aWpf,
            aWpc,
            aCh,
            aSp,
            aRcs,
            aGcs,
            aDsid,
            aWds,
            aCst,
            aZ0,
            aZ1,
            aZ2,
            aZ3,
            aZ4,
            n0,
            n1,
            n2,
            n3,
            n4,
            nzb,
            N,
            C,
            T,
            S,
            lcut,
            eps,
            wsav,
            nmom,
            D,
            SPLIT,
            TAN,
            WN,
            WSUM,
            W2,
            CST,
            PAD,
            WPR,
            WIDE,
        ).launch(
            grid=[
                nmom
                + ngf
                + nex
                + (((M + 3) // 4 if S > 0 else 0) if (CST and CST_HEADS) else S)
                + nzb,
                1,
                1,
            ],
            block=[128, 1, 1],
            stream=stream,
            use_pdl=not FIRST,
            min_blocks_per_mp=(
                MOM_W1_MINB if (CAP and SPLIT == 1) else (MOM_MIN_BLOCKS if CAP else 0)
            ),
        )

    return _host


@cute.kernel
def _tanc_kernel(
    aWat: Int64, aGat: Int64, aWn: Int64, aTc: Int64, eps: Float32, D: cutlass.Constexpr
):
    """Weight-only prep (cached across calls, rule 7b; launched without PDL): the node_linear atomic-half table T_an[z, n] = sum_k an[z, k] w_node[n, k] (k < D), an[z] = rms(w_atom[z]) g_atom, fp32 an and fp64-accumulated products (CTA = element z, thread = output columns n = t, t + 256, ...; no barrier: every thread forms the row norm itself)."""
    tidx, _, _ = cute.arch.thread_idx()
    z, _, _ = cute.arch.block_idx()
    fWat = _T(Float32, aWat, 16)
    fGat = _T(Float32, aGat, 16)
    fWn = _T(Float32, aWn, 16)
    fTc = _T(Float32, aTc, 16)
    s = Float32(0.0)
    for k in range(D):
        u = fWat[z * D + k]
        s = s + u * u
    r = Float32(1.0) / cute.math.sqrt(s / Float32(D) + eps)
    for n in range(tidx, D, 256):
        acc = Float64(0.0)
        for k in range(D):
            a = fWat[z * D + k] * r * fGat[k]
            acc = acc + Float64(a) * Float64(fWn[n * (2 * D) + k])
        fTc[z * D + n] = Float32(acc)


def _make_tanc_host(D):
    @cute.jit
    def _host(
        anchor: cute.Tensor, aWat: Int64, aGat: Int64, aWn: Int64, aTc: Int64, eps: Float32, stream
    ):
        _tanc_kernel(aWat, aGat, aWn, aTc, eps, D).launch(
            grid=[ZMAX, 1, 1], block=[256, 1, 1], stream=stream
        )

    return _host


TANC = True
CU_MAX_D = 0


@cute.kernel
def _uprep_kernel(
    aWcs: Int64,
    aWc: Int64,
    aBc: Int64,
    aGc: Int64,
    aWs: Int64,
    aBs: Int64,
    aGs: Int64,
    aU: Int64,
    D: cutlass.Constexpr,
):
    """Weight-only prep (cached across calls, rule 7b; launched without PDL after the fold): the u vectors of the charge / spin fold."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    _uvec_body(aWcs, aWc, aBc, aGc, aWs, aBs, aGs, aU, bidx, tidx, D, 4)


def _make_uprep_host(D):
    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aWcs: Int64,
        aWc: Int64,
        aBc: Int64,
        aGc: Int64,
        aWs: Int64,
        aBs: Int64,
        aGs: Int64,
        aU: Int64,
        stream,
    ):
        _uprep_kernel(aWcs, aWc, aBc, aGc, aWs, aBs, aGs, aU, D).launch(
            grid=[D // 4, 1, 1], block=[128, 1, 1], stream=stream
        )

    return _host


X6_BM = 128
X6_BN = 128
X6_BK = 32
X6_ST = 4
X6_KP = 2
X6_TILER = (X6_BM, X6_BN, X6_BK)
X6_PAIRS = ((2, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 0))
X6_NT = 128
X6_SUB = 4


@cute.struct
class _X6Storage:
    ab_mbar: cute.struct.MemRange[cutlass.Int64, X6_ST * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32


@cute.jit
def _slab(aC0: Int64, aC: Int64, z: Int32, Mrows: Int32, ldc: Int32) -> Int64:
    """Base of a readout GEMM's partial slab z: slab 0 is the consumer's output buffer (h_pre / p2_pre / node_pre, which the call writes in every class: no zero pass for the classes that do not specify it), slabs z >= 1 follow in the workspace."""
    r = aC0
    if z > 0:
        r = aC + Int64(z - 1) * Int64(Mrows) * Int64(ldc * 4)
    return r


@cute.jit
def _x6_epilogue(
    racc: cute.Tensor,
    rv: cute.Tensor,
    rb: cute.Tensor,
    row: Int32,
    col: Int32,
    c2: Int32,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aPl: Int64,
    Mrows: Int32,
    ldc: Int32,
    ldp: Int32,
    zoff: Int32,
    wsav: Int32,
    EPI: cutlass.Constexpr,
):
    if const_expr(EPI == 0):
        cute.autovec_copy(
            racc, cute.local_tile(_T(Float32, aC, 16), (32,), ((zoff + row * ldc + col) // 32,))
        )
    elif const_expr(EPI == 3):
        cute.autovec_copy(
            racc, cute.local_tile(_T(Float32, aC, 16), (32,), ((row * ldc + c2) // 32,))
        )
    else:
        fPl = _T(BFloat16, aPl, 16)
        xv = racc.load()
        hv = _bf16_hi_vec(xv)
        rb.store(hv)
        cute.autovec_copy(rb, cute.local_tile(fPl, (32,), ((row * ldp + c2) // 32,)))
        r1 = xv - hv.to(Float32)
        mv = r1.to(BFloat16)
        rb.store(mv)
        cute.autovec_copy(rb, cute.local_tile(fPl, (32,), ((row * ldp + KF + c2) // 32,)))
        rb.store((r1 - mv.to(Float32)).to(BFloat16))
        cute.autovec_copy(rb, cute.local_tile(fPl, (32,), ((row * ldp + 2 * KF + c2) // 32,)))


@cute.jit
def _x6_live_ktiles(
    aRf: Int64,
    bidx: Int32,
    bidz: Int32,
    Mrows: Int32,
    ka_t: Int32,
    lane: Int32,
    sKt: cute.Tensor,
    slot: Int32,
    KS: cutlass.Constexpr,
    BM: cutlass.Constexpr = X6_BM,
):
    """(embedding_readout_in, after the dependency wait) the k-tiles of this 128-row tile holding a nonzero feature chunk on some row (the moments' per-row chunk nibbles, ORed over the tile), split evenly over the KS slabs in K order: this slab's count, and (slot >= 0) its list in sKt[slot ..] as k-tile index | chunk bits << 8."""
    fRf = _T(Int32, aRf, 16)
    mask = Int32(0)
    for r in cutlass.range_constexpr(BM // 32):
        row = bidx * BM + lane + r * 32
        if row < Mrows:
            mask = mask | fRf[row]
    for shift in cutlass.range_constexpr(5):
        mask = mask | cute.arch.shuffle_sync_bfly(mask, offset=(1 << shift))
    mask = (
        (mask & Int32(0xF))
        | ((mask >> 4) & Int32(0xF0))
        | ((mask >> 8) & Int32(0xF00))
        | ((mask >> 12) & Int32(0xF000))
    )
    kg = lane // 2
    nib = (mask >> (4 * ((kg // 8) * 2 + kg % 2))) & Int32(15)
    c2 = (nib >> (2 * (lane % 2))) & Int32(3)
    tl = c2 != Int32(0) and lane < ka_t
    bal = cutlass.Uint32(cute.arch.vote_ballot_sync(tl))
    nl = Int32(cute.arch.popc(bal))
    per = (nl + (KS - 1)) // KS
    lo = bidz * per
    hi = lo + per
    if hi > nl:
        hi = nl
    n_my = hi - lo
    if n_my < 0:
        n_my = Int32(0)
    rank = Int32(
        cute.arch.popc(bal & ((cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)))
    )
    if slot >= 0:
        if tl and rank >= lo and rank < hi:
            sKt[slot + rank - lo] = lane | (c2 << 8)
        cute.arch.sync_warp()
    return n_my


@cute.kernel
def _x6_kernel(
    tiled_mma: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mA: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB: cute.Tensor,
    a_sl: cute.ComposedLayout,
    b_sl: cute.ComposedLayout,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aGm: Int64,
    aPl: Int64,
    aSq: Int64,
    Mrows: Int32,
    ka_t: Int32,
    kb_t: Int32,
    nkt: Int32,
    b_koff: Int32,
    ldc: Int32,
    ldp: Int32,
    wsav: Int32,
    tan_tile: Int32,
    eps: Float32,
    EPI: cutlass.Constexpr,
    KS: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
    FOLD: cutlass.Constexpr,
    COMB: cutlass.Constexpr,
    COAL: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BPRE: cutlass.Constexpr,
    NSQ: cutlass.Constexpr,
    UNEV: cutlass.Constexpr = False,
):
    """warps 0-7: TMEM allocation, 64-k partial promotion into the fp32 register accumulator, epilogue (two groups of four virtual row warps, each group owning two 32-column chunks); warp 8: MMA issuer; warp 9: TMA producer."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidy, bidx, bidz = cute.arch.block_idx()
    lane = tidx % 32

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(_X6Storage)
    sA = smem.allocate_tensor(
        element_type=BFloat16, layout=a_sl.outer, byte_alignment=128, swizzle=a_sl.inner
    )
    sB = smem.allocate_tensor(
        element_type=BFloat16, layout=b_sl.outer, byte_alignment=128, swizzle=b_sl.inner
    )
    sEpi = smem.allocate_tensor(
        Float32, cute.make_layout(8 * 32 * 32 if COAL else 4), byte_alignment=16
    )
    sKt = smem.allocate_tensor(
        Int32, cute.make_layout(64 if (KSKIP and COMB) else 4), byte_alignment=16
    )
    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=320)
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar, allocator_warp_id=0
    )

    tx_bytes = 3 * (
        cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2]))
        + cute.size_in_bytes(BFloat16, cute.select(b_sl, mode=[0, 1, 2]))
    )
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=X6_ST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=tx_bytes,
        barrier_storage=storage.ab_mbar.data_ptr(),
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=2,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
        barrier_storage=storage.acc_mbar.data_ptr(),
    ).make_participants()

    kt0 = Int32(0)
    if const_expr(KS > 1):
        kt0 = bidz * nkt
    n_my = nkt
    if const_expr(UNEV and KS > 1):
        ngr = ka_t // X6_KP
        qg = ngr // KS
        rg = ngr - qg * KS
        exg = Int32(0)
        if bidz < rg:
            exg = Int32(1)
        n_my = (qg + exg) * X6_KP
        kt0 = (bidz * qg + _imin(bidz, rg)) * X6_KP
    if const_expr(KSKIP and not COMB):
        fGm = _T(Float32, aGm, 16)
        anyg = Float32(0.0)
        for r in cutlass.range_constexpr(X6_BM // 32):
            rr = bidx * X6_BM + lane + 32 * r
            if rr < Mrows:
                if fGm[rr * 2 + 1] != Float32(0.0):
                    anyg = Float32(1.0)
        anyg = cute.arch.warp_reduction_max(anyg)
        if anyg == Float32(0.0):
            if nkt % (2 * X6_KP) == 0:
                n_my = nkt // 2
                kt0 = bidz * n_my
            else:
                lim = ka_t // 2 - kt0
                if lim < n_my:
                    n_my = lim
                if n_my < 0:
                    n_my = Int32(0)
    a_kt0 = kt0
    b_kt0 = kt0 + b_koff
    if bidx == tan_tile:
        b_kt0 = kt0
    bn = bidy
    if const_expr(FOLD):
        a_kt0 = bidz * (HD // X6_BK)
        b_kt0 = Int32(0)
        bn = (bidz // 4) * 2
        if bidz % 4 != 0:
            bn = bn + 1

    TILER = (X6_BM, BN, X6_BK)
    SUB = BN // 32
    gA = cute.local_tile(mA, TILER, (bidx, bn, None), proj=(1, None, 1))
    gB = cute.local_tile(mB, TILER, (bidx, bn, None), proj=(None, 1, 1))
    thr_mma = tiled_mma.get_slice(0)
    tCgA = thr_mma.partition_A(gA)
    tCgB = thr_mma.partition_B(gB)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(TILER[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 if COMB else 4))
    tAsA, tAgA = cpasync.tma_partition(
        tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
    )

    tmem.allocate(2 * BN if COMB else 4 * BN)
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    acc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

    npre = Int32(0)
    if warp_idx == 9:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        if const_expr(BPRE and not (KSKIP and COMB)):
            npre = n_my
            if npre > X6_ST:
                npre = Int32(X6_ST)
            for kt in cutlass.range(npre):
                bar0 = storage.ab_mbar.data_ptr() + kt
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_b,
                        tBgB[(None, p * kb_t + b_kt0 + kt)],
                        tBsB[(None, kt * 3 + p)],
                        tma_bar_ptr=bar0,
                    )

    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    kslot = Int32(-1)
    if warp_idx >= 8:
        kslot = (warp_idx - 8) * 32
    if const_expr(KSKIP and COMB):
        n_my = _x6_live_ktiles(aSq, bidx, bidz, Mrows, ka_t, lane, sKt, kslot, KS)

    if warp_idx == 9:
        if const_expr(KSKIP and COMB):
            for j in cutlass.range(n_my):
                kt = sKt[kslot + j] & Int32(255)
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_a,
                        tAgA[(None, p * ka_t + kt)],
                        tAsA[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, p * kb_t + b_koff + kt)],
                        tBsB[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
            ab_producer.tail()
        else:
            for kt in cutlass.range(n_my):
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_a,
                        tAgA[(None, p * ka_t + a_kt0 + kt)],
                        tAsA[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
                    if kt >= npre:
                        cute.copy(
                            tma_b,
                            tBgB[(None, p * kb_t + b_kt0 + kt)],
                            tBsB[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
            ab_producer.tail()
    elif warp_idx == 8:
        if const_expr(KSKIP and COMB):
            for kp in cutlass.range((n_my + 1) // X6_KP):
                acc_empty = acc_producer.acquire_and_advance()
                accH = acc_base[(None, None, None, acc_empty.index)]
                for sub in cutlass.range_constexpr(X6_KP):
                    j = kp * X6_KP + sub
                    if j < n_my:
                        c2 = sKt[kslot + j] >> 8
                        kb0 = Int32(1)
                        if c2 & Int32(1) != Int32(0):
                            kb0 = Int32(0)
                        ab_full = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(X6_BK // 16):
                            if (c2 >> kb) & Int32(1) != Int32(0):
                                for pq in cutlass.range_constexpr(6):
                                    pa = X6_PAIRS[pq][0]
                                    pb = X6_PAIRS[pq][1]
                                    if const_expr(sub > 0 or pq > 0):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    else:
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kb0 != Int32(kb))
                                    cute.gemm(
                                        tiled_mma,
                                        accH,
                                        tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                        tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                        accH,
                                    )
                        ab_full.release()
                acc_empty.commit()
            acc_producer.tail()
        else:
            for kp in cutlass.range(n_my // X6_KP):
                acc_empty = acc_producer.acquire_and_advance()
                accH = acc_base[
                    (None, None, None, acc_empty.index if COMB else acc_empty.index * 2)
                ]
                accC = accH if COMB else acc_base[(None, None, None, acc_empty.index * 2 + 1)]
                for sub in cutlass.range_constexpr(X6_KP):
                    ab_full = ab_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(X6_BK // 16):
                        for pq in cutlass.range_constexpr(6):
                            pa = X6_PAIRS[pq][0]
                            pb = X6_PAIRS[pq][1]
                            if const_expr(COMB):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0 or pq > 0)
                                cute.gemm(
                                    tiled_mma,
                                    accH,
                                    tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                    tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                    accH,
                                )
                            elif const_expr(pq == 5):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0)
                                cute.gemm(
                                    tiled_mma,
                                    accH,
                                    tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                    tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                    accH,
                                )
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0 or pq > 0)
                                cute.gemm(
                                    tiled_mma,
                                    accC,
                                    tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                    tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                    accC,
                                )
                    ab_full.release()
                acc_empty.commit()
            acc_producer.tail()
    elif warp_idx < 8:
        acc0 = acc_base[(None, None, None, 0)]
        epi_tiler = ((cute.size(acc0, mode=[0, 0]), cute.size(acc0, mode=[0, 1]) // SUB),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx % 128)
        gCt = cute.make_tensor(
            cute.make_ptr(Float32, aC, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((X6_BM, BN), stride=(BN, 1)),
        )
        tDgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gCt), epi_tiler))
        racc_t = cute.make_rmem_tensor(tDgC[None, None, 0].shape, Float32)
        main = cute.make_rmem_tensor(cute.make_layout(BN // 2), Float32)
        for j in cutlass.range_constexpr(BN // 2):
            main[j] = Float32(0.0)
        half_n = warp_idx // 4
        r_dn3 = Float32(1.0)
        if const_expr(NSQ > 0):
            sq_row = bidx * X6_BM + tidx % 128
            if sq_row < ldp:
                fSq3 = _T(Float32, aSq, 16)
                sq3 = fSq3[sq_row]
                for nt in cutlass.range_constexpr(1, NSQ):
                    sq3 = sq3 + fSq3[nt * ldp + sq_row]
                r_dn3 = cute.math.rsqrt(sq3 / Float32(ldc) + eps)
        for kp in cutlass.range((n_my + 1) // X6_KP):
            acc_full = acc_consumer.wait_and_advance()
            for h in cutlass.range_constexpr(1 if COMB else 2):
                tDt = tmem_thr_copy.partition_S(
                    cute.zipped_divide(
                        acc_base[
                            (
                                None,
                                None,
                                None,
                                acc_full.index + h if COMB else acc_full.index * 2 + h,
                            )
                        ],
                        epi_tiler,
                    )
                )
                for i in cutlass.range_constexpr(SUB // 2):
                    chunk = 2 * i + half_n
                    cute.copy(tmem_tiled_copy, tDt[None, None, chunk], racc_t)
                    for j in cutlass.range_constexpr(32):
                        main[i * 32 + j] = main[i * 32 + j] + racc_t[j]
            cute.arch.fence_view_async_tmem_load()
            acc_full.release()
        if const_expr(NSQ > 0):
            for j in cutlass.range_constexpr(BN // 2):
                main[j] = main[j] * r_dn3
        racc = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        rv = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        rb = cute.make_rmem_tensor(cute.make_layout(32), BFloat16)
        if const_expr(COAL and EPI == 0):
            warp = tidx // 32
            row_warp = warp % 4
            wb = warp * 1024
            v8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            fC8 = _T(Float32, _slab(aBias, aC, bidz, Mrows, ldc), 32)
            rq = lane // 4
            cq = lane % 4
            for i in cutlass.range_constexpr(SUB // 2):
                chunk = 2 * i + half_n
                for c in cutlass.range_constexpr(8):
                    cute.autovec_copy(
                        cute.local_tile(main, (4,), (i * 8 + c,)),
                        cute.local_tile(sEpi, (4,), ((wb + lane * 32) // 4 + (c ^ (lane % 8)),)),
                    )
                cute.arch.sync_warp()
                cbase = bn * BN + chunk * 32
                for st in cutlass.range_constexpr(4):
                    r = st * 8 + rq
                    for h in cutlass.range_constexpr(2):
                        cute.autovec_copy(
                            cute.local_tile(
                                sEpi, (4,), ((wb + r * 32) // 4 + ((2 * cq + h) ^ (r % 8)),)
                            ),
                            cute.local_tile(v8, (4,), (h,)),
                        )
                    grow = bidx * X6_BM + row_warp * 32 + r
                    if grow < Mrows:
                        cute.autovec_copy(
                            v8, cute.local_tile(fC8, (8,), ((grow * ldc + cbase + 8 * cq) // 8,))
                        )
                cute.arch.sync_warp()
        else:
            row = bidx * X6_BM + (tidx % 128)
            if row < Mrows:
                for i in cutlass.range_constexpr(SUB // 2):
                    chunk = 2 * i + half_n
                    for j in cutlass.range_constexpr(32):
                        racc[j] = main[i * 32 + j]
                    zoff = Int32(0)
                    aCz = aC
                    if const_expr(EPI == 0):
                        aCz = _slab(aBias, aC, bidz, Mrows, ldc)
                    elif const_expr(KS > 1):
                        zoff = bidz * Mrows * ldc
                    _x6_epilogue(
                        racc,
                        rv,
                        rb,
                        row,
                        bn * BN + chunk * 32,
                        bidz * NB + chunk * 32,
                        aCz,
                        aBias,
                        aMask,
                        aPl,
                        Mrows,
                        ldc,
                        ldp,
                        zoff,
                        wsav,
                        EPI,
                    )
    tmem.relinquish_alloc_permit()
    pipeline.NamedBarrier(barrier_id=2, num_threads=320).arrive_and_wait()
    tmem.free(tmem_ptr)
    cute.arch.griddepcontrol_wait()


@cute.jit
def _x6p_tile(
    t: Int32,
    ntl: Int32,
    mtl: Int32,
    nkt: Int32,
    ka_t: Int32,
    b_koff: Int32,
    Mrows: Int32,
    aGm: Int64,
    lane: Int32,
    tan_tile: Int32,
    KS: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
):
    """Persistent tile t -> (M tile, B tile, split z, fold block, k-tiles, A / B k-tile offsets)."""
    nn = t % ntl
    rest = t // ntl
    mt = rest % mtl
    z = rest // mtl
    kt0 = Int32(0)
    if const_expr(KS > 1):
        kt0 = z * nkt
    n_my = nkt
    if const_expr(KSKIP):
        fGm = _T(Float32, aGm, 16)
        anyg = Float32(0.0)
        for r in cutlass.range_constexpr(X6_BM // 32):
            rr = mt * X6_BM + lane + 32 * r
            if rr < Mrows:
                if fGm[rr * 2 + 1] != Float32(0.0):
                    anyg = Float32(1.0)
        anyg = cute.arch.warp_reduction_max(anyg)
        if anyg == Float32(0.0):
            lim = ka_t // 2 - kt0
            if lim < n_my:
                n_my = lim
            if n_my < 0:
                n_my = Int32(0)
    a_kt0 = kt0
    b_kt0 = kt0 + b_koff
    if mt == tan_tile:
        b_kt0 = kt0
    bn = nn
    fb = z
    return mt, bn, z, fb, n_my, a_kt0, b_kt0


@cute.kernel
def _x6p_kernel(
    tiled_mma: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mA: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB: cute.Tensor,
    a_sl: cute.ComposedLayout,
    b_sl: cute.ComposedLayout,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aGm: Int64,
    aPl: Int64,
    Mrows: Int32,
    ka_t: Int32,
    kb_t: Int32,
    nkt: Int32,
    b_koff: Int32,
    ldc: Int32,
    ldp: Int32,
    wsav: Int32,
    tan_tile: Int32,
    ntl: Int32,
    mtl: Int32,
    ntiles: Int32,
    KS: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
    COMB: cutlass.Constexpr,
    COAL: cutlass.Constexpr,
):
    """Persistent BN128 x6 GEMM: CTA b walks b, b + grid, ... in N-fastest order."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    nprog, _, _ = cute.arch.grid_dim()
    lane = tidx % 32

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(_X6Storage)
    sA = smem.allocate_tensor(
        element_type=BFloat16, layout=a_sl.outer, byte_alignment=128, swizzle=a_sl.inner
    )
    sB = smem.allocate_tensor(
        element_type=BFloat16, layout=b_sl.outer, byte_alignment=128, swizzle=b_sl.inner
    )
    sEpi = smem.allocate_tensor(
        Float32, cute.make_layout(8 * 32 * 32 if COAL else 4), byte_alignment=16
    )
    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=320)
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar, allocator_warp_id=0
    )

    tx_bytes = 3 * (
        cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2]))
        + cute.size_in_bytes(BFloat16, cute.select(b_sl, mode=[0, 1, 2]))
    )
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=X6_ST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=tx_bytes,
        barrier_storage=storage.ab_mbar.data_ptr(),
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=2,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
        barrier_storage=storage.acc_mbar.data_ptr(),
    ).make_participants()

    gA = cute.local_tile(mA, X6_TILER, (None, None, None), proj=(1, None, 1))
    gB = cute.local_tile(mB, X6_TILER, (None, None, None), proj=(None, 1, 1))
    thr_mma = tiled_mma.get_slice(0)
    tCgA = thr_mma.partition_A(gA)
    tCgB = thr_mma.partition_B(gB)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(X6_TILER[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 if COMB else 4))
    tAsA, tAgA = cpasync.tma_partition(
        tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
    )

    tmem.allocate(256 if COMB else 512)
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    acc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    if warp_idx == 9:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for t in cutlass.range(bid, ntiles, nprog):
            mt, bn, z, fb, n_my, a_kt0, b_kt0 = _x6p_tile(
                t, ntl, mtl, nkt, ka_t, b_koff, Mrows, aGm, lane, tan_tile, KS, KSKIP
            )
            for kt in cutlass.range(n_my):
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_a,
                        tAgA[(None, mt, p * ka_t + a_kt0 + kt)],
                        tAsA[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, bn, p * kb_t + b_kt0 + kt)],
                        tBsB[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
        ab_producer.tail()
    elif warp_idx == 8:
        for t in cutlass.range(bid, ntiles, nprog):
            mt, bn, z, fb, n_my, a_kt0, b_kt0 = _x6p_tile(
                t, ntl, mtl, nkt, ka_t, b_koff, Mrows, aGm, lane, tan_tile, KS, KSKIP
            )
            for kp in cutlass.range(n_my // X6_KP):
                acc_empty = acc_producer.acquire_and_advance()
                accH = acc_base[
                    (None, None, None, acc_empty.index if COMB else acc_empty.index * 2)
                ]
                for sub in cutlass.range_constexpr(X6_KP):
                    ab_full = ab_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(X6_BK // 16):
                        for pq in cutlass.range_constexpr(6):
                            pa = X6_PAIRS[pq][0]
                            pb = X6_PAIRS[pq][1]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0 or pq > 0)
                            cute.gemm(
                                tiled_mma,
                                accH,
                                tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                accH,
                            )
                    ab_full.release()
                acc_empty.commit()
        acc_producer.tail()
    elif warp_idx < 8:
        acc0 = acc_base[(None, None, None, 0)]
        epi_tiler = ((cute.size(acc0, mode=[0, 0]), cute.size(acc0, mode=[0, 1]) // X6_SUB),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx % 128)
        gCt = cute.make_tensor(
            cute.make_ptr(Float32, aC, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((X6_BM, X6_BN), stride=(X6_BN, 1)),
        )
        tDgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gCt), epi_tiler))
        racc_t = cute.make_rmem_tensor(tDgC[None, None, 0].shape, Float32)
        main = cute.make_rmem_tensor(cute.make_layout(X6_BN // 2), Float32)
        for t in cutlass.range(bid, ntiles, nprog):
            mt, bn, z, fb, n_my, a_kt0, b_kt0 = _x6p_tile(
                t, ntl, mtl, nkt, ka_t, b_koff, Mrows, aGm, lane, tan_tile, KS, KSKIP
            )
            for j in cutlass.range_constexpr(X6_BN // 2):
                main[j] = Float32(0.0)
            half_n = warp_idx // 4
            for kp in cutlass.range(n_my // X6_KP):
                acc_full = acc_consumer.wait_and_advance()
                for h in cutlass.range_constexpr(1 if COMB else 2):
                    tDt = tmem_thr_copy.partition_S(
                        cute.zipped_divide(
                            acc_base[
                                (
                                    None,
                                    None,
                                    None,
                                    acc_full.index + h if COMB else acc_full.index * 2 + h,
                                )
                            ],
                            epi_tiler,
                        )
                    )
                    for i in cutlass.range_constexpr(X6_SUB // 2):
                        chunk = 2 * i + half_n
                        cute.copy(tmem_tiled_copy, tDt[None, None, chunk], racc_t)
                        for j in cutlass.range_constexpr(32):
                            main[i * 32 + j] = main[i * 32 + j] + racc_t[j]
                cute.arch.fence_view_async_tmem_load()
                acc_full.release()
            warp = tidx // 32
            row_warp = warp % 4
            wb = warp * 1024
            v8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            fC8 = _T(Float32, _slab(aBias, aC, z, Mrows, ldc), 32)
            rq = lane // 4
            cq = lane % 4
            for i in cutlass.range_constexpr(X6_SUB // 2):
                chunk = 2 * i + half_n
                for c in cutlass.range_constexpr(8):
                    cute.autovec_copy(
                        cute.local_tile(main, (4,), (i * 8 + c,)),
                        cute.local_tile(sEpi, (4,), ((wb + lane * 32) // 4 + (c ^ (lane % 8)),)),
                    )
                cute.arch.sync_warp()
                cbase = bn * X6_BN + chunk * 32
                for st in cutlass.range_constexpr(4):
                    r = st * 8 + rq
                    for h in cutlass.range_constexpr(2):
                        cute.autovec_copy(
                            cute.local_tile(
                                sEpi, (4,), ((wb + r * 32) // 4 + ((2 * cq + h) ^ (r % 8)),)
                            ),
                            cute.local_tile(v8, (4,), (h,)),
                        )
                    grow = mt * X6_BM + row_warp * 32 + r
                    if grow < Mrows:
                        cute.autovec_copy(
                            v8, cute.local_tile(fC8, (8,), ((grow * ldc + cbase + 8 * cq) // 8,))
                        )
                cute.arch.sync_warp()
    tmem.relinquish_alloc_permit()
    pipeline.NamedBarrier(barrier_id=2, num_threads=320).arrive_and_wait()
    tmem.free(tmem_ptr)
    cute.arch.griddepcontrol_wait()


def _make_x6_host(EPI, KS, KSKIP, FOLD, COMB, COAL, BN=128, NSQ=0, UNEV=False):
    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aA: Int64,
        aB: Int64,
        aC: Int64,
        aBias: Int64,
        aMask: Int64,
        aGm: Int64,
        aPl: Int64,
        aSq: Int64,
        rowsA: Int32,
        colsA: Int32,
        rowsB: Int32,
        colsB: Int32,
        Mrows: Int32,
        ka_t: Int32,
        kb_t: Int32,
        nkt: Int32,
        b_koff: Int32,
        ldc: Int32,
        ldp: Int32,
        gx: Int32,
        gy: Int32,
        gz: Int32,
        wsav: Int32,
        tan_tile: Int32,
        eps: Float32,
        stream,
    ):
        mA = cute.make_tensor(
            cute.make_ptr(BFloat16, aA, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsA, colsA), stride=(colsA, 1)),
        )
        mB = cute.make_tensor(
            cute.make_ptr(BFloat16, aB, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsB, colsB), stride=(colsB, 1)),
        )
        TILER = (X6_BM, BN, X6_BK)
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (X6_BM, BN, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, TILER, BFloat16, 3 * X6_ST)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, TILER, BFloat16, 3 * X6_ST)
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mA, cute.select(a_sl, mode=[0, 1, 2]), TILER, tiled_mma
        )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mB, cute.select(b_sl, mode=[0, 1, 2]), TILER, tiled_mma
        )
        _x6_kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b,
            tB,
            a_sl,
            b_sl,
            aC,
            aBias,
            aMask,
            aGm,
            aPl,
            aSq,
            Mrows,
            ka_t,
            kb_t,
            nkt,
            b_koff,
            ldc,
            ldp,
            wsav,
            tan_tile,
            eps,
            EPI,
            KS,
            KSKIP,
            FOLD,
            COMB,
            COAL,
            BN,
            bool(PLANE_CACHE and not FOLD),
            NSQ,
            UNEV,
        ).launch(grid=[gy, gx, gz], block=[320, 1, 1], stream=stream, use_pdl=True)

    return _host


X6K_LATE = (3,)
X6K_ST = 5


def _x6k_stages(bnk, bmk=128, epik=0):
    if bnk <= 64 and bmk == 64 and epik == 1:
        return 4
    return 5 if bnk <= 64 else 3


@cute.struct
class _X6KStorage:
    ab_mbar: cute.struct.MemRange[cutlass.Int64, X6K_ST * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32


@cute.jit
def _x6k_pre(
    pm: cute.Tensor,
    pt: cute.Tensor,
    pr: cute.Tensor,
    bidx: Int32,
    bn: Int32,
    z: Int32,
    tidx: Int32,
    Mrows: Int32,
    aBias: Int64,
    aMask: Int64,
    aX1: Int64,
    aX2: Int64,
    aX3: Int64,
    eps: Float32,
    KS: cutlass.Constexpr,
    EPIK: cutlass.Constexpr,
    D: cutlass.Constexpr,
    BNK: cutlass.Constexpr,
    NSQ: cutlass.Constexpr,
    BMK: cutlass.Constexpr,
):
    """The epilogue's global operands of this thread's rows, loaded right after the grid-dependency wait so their latency hides under the mainloop: the row mask (pm), 4 columns of b_post1 / g_disp / T_an[Z] (pt), (embedding_node_linear) r_dn (pr)."""
    RPC = BMK // KS
    LPR = BNK // 4
    RPP = 256 // LPR
    lane = tidx % LPR
    wr = tidx // LPR
    col = bn * BNK + 4 * lane
    for kk in cutlass.range_constexpr(RPC // RPP):
        g = bidx * BMK + z * RPC + wr + RPP * kk
        pm[kk] = Float32(0.0)
        pr[kk] = Float32(0.0)
        if g < Mrows:
            if _T(Int32, aMask, 16)[g] != 0:
                pm[kk] = Float32(1.0)
            if const_expr(EPIK == 1):
                cute.autovec_copy(
                    cute.local_tile(_T(Float32, aBias, 16), (4,), (col // 4,)),
                    cute.local_tile(pt, (4,), (kk,)),
                )
            elif const_expr(EPIK == 2):
                cute.autovec_copy(
                    cute.local_tile(_T(Float32, aX1, 16), (4,), (col // 4,)),
                    cute.local_tile(pt, (4,), (kk,)),
                )
            else:
                fS = _T(Float32, aX1, 16)
                sq = fS[g]
                for nt in cutlass.range_constexpr(1, NSQ):
                    sq = sq + fS[nt * Mrows + g]
                pr[kk] = Float32(1.0) / cute.math.sqrt(sq / Float32(D) + eps)
                zt = Int32(_T(Int64, aX3, 8)[g])
                if zt < 0 or zt >= ZMAX:
                    zt = Int32(0)
                cute.autovec_copy(
                    cute.local_tile(_T(Float32, aX2, 16), (4,), ((zt * D + col) // 4,)),
                    cute.local_tile(pt, (4,), (kk,)),
                )


@cute.jit
def _x6k_epi(
    sRed: cute.Tensor,
    bidx: Int32,
    bn: Int32,
    z: Int32,
    tidx: Int32,
    Mrows: Int32,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aPl: Int64,
    wsav: Int32,
    aX1: Int64,
    aX2: Int64,
    aX3: Int64,
    aX4: Int64,
    aX5: Int64,
    aX6: Int64,
    eps: Float32,
    pm: cute.Tensor,
    pt: cute.Tensor,
    pr: cute.Tensor,
    vv: cute.Tensor,
    PH: cutlass.Constexpr,
    KS: cutlass.Constexpr,
    EPIK: cutlass.Constexpr,
    D: cutlass.Constexpr,
    BNK: cutlass.Constexpr,
    NSQ: cutlass.Constexpr,
    BMK: cutlass.Constexpr,
):
    """CTA z of the cluster: rows z RPC .. (z + 1) RPC - 1 of the 128 x BNK tile; LPR = BNK / 4 threads per row (4 columns each), RPP = 256 / LPR rows per pass; the KS peers' parked partials are added in rank order."""
    RPC = BMK // KS
    LPR = BNK // 4
    RPP = 256 // LPR
    LD = BNK + 4
    lane = tidx % LPR
    wr = tidx // LPR
    col = bn * BNK + 4 * lane
    v = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    s = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(4):
        z4[e] = Float32(0.0)
    tt = cute.make_rmem_tensor(cute.make_layout(4 * KS), Float32)
    for kk in cutlass.range_constexpr(RPC // RPP):
        rl = z * RPC + wr + RPP * kk
        g = bidx * BMK + rl
        if const_expr(PH == 0):
            if g < Mrows:
                src = cute.local_tile(sRed, (4,), ((rl * LD + 4 * lane) // 4,))
                for pz in cutlass.range_constexpr(KS):
                    rp = cute.arch.map_dsmem_ptr(src.iterator, pz)
                    cute.autovec_copy(
                        cute.make_tensor(rp, cute.make_layout(4)), cute.local_tile(tt, (4,), (pz,))
                    )
                for e in cutlass.range_constexpr(4):
                    vv[4 * kk + e] = tt[e]
                for pz in cutlass.range_constexpr(1, KS):
                    for e in cutlass.range_constexpr(4):
                        vv[4 * kk + e] = vv[4 * kk + e] + tt[4 * pz + e]
        elif g < Mrows:
            for e in cutlass.range_constexpr(4):
                v[e] = vv[4 * kk + e]
            am = pm[kk] != Float32(0.0)
            for e in cutlass.range_constexpr(4):
                t[e] = pt[4 * kk + e]
            if const_expr(EPIK == 1):
                for e in cutlass.range_constexpr(4):
                    if am:
                        v[e] = v[e] + t[e]
                    else:
                        v[e] = Float32(0.0)
                if wsav != 0:
                    cute.autovec_copy(
                        v, cute.local_tile(_T(Float32, aC, 16), (4,), ((g * HD2 + col) // 4,))
                    )
                else:
                    cute.autovec_copy(
                        z4, cute.local_tile(_T(Float32, aC, 16), (4,), ((g * HD2 + col) // 4,))
                    )
                for e in cutlass.range_constexpr(4):
                    s[e] = _silu(v[e])
                _store_split4(s, _T(BFloat16, aPl, 16), g * (3 * HD2) + col, HD2)
            elif const_expr(EPIK == 2):
                if wsav != 0:
                    cute.autovec_copy(
                        v, cute.local_tile(_T(Float32, aC, 16), (4,), ((g * D + col) // 4,))
                    )
                else:
                    cute.autovec_copy(
                        z4, cute.local_tile(_T(Float32, aC, 16), (4,), ((g * D + col) // 4,))
                    )
                q2 = Float32(0.0)
                for e in cutlass.range_constexpr(4):
                    a = _silu(v[e])
                    q2 = q2 + a * a
                    s[e] = Float32(0.0)
                    if am:
                        s[e] = a * t[e]
                _store_split4(s, _T(BFloat16, aPl, 16), g * (3 * D) + col, D)
                for o in cutlass.range_constexpr(5 - (32 // LPR).bit_length() + 1):
                    q2 = q2 + cute.arch.shuffle_sync_bfly(q2, LPR >> (o + 1))
                if lane == 0:
                    _T(Float32, aX2, 16)[bn * Mrows + g] = q2
            else:
                r_dn = pr[kk]
                for e in cutlass.range_constexpr(4):
                    if am:
                        v[e] = t[e] + r_dn * v[e]
                    else:
                        v[e] = Float32(0.0)
                cute.autovec_copy(
                    v, cute.local_tile(_T(Float32, aC, 16), (4,), ((g * D + col) // 4,))
                )


@cute.kernel
def _x6k_kernel(
    tiled_mma: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mA: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB: cute.Tensor,
    a_sl: cute.ComposedLayout,
    b_sl: cute.ComposedLayout,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aGm: Int64,
    aPl: Int64,
    Mrows: Int32,
    ka_t: Int32,
    kb_t: Int32,
    nkt: Int32,
    b_koff: Int32,
    wsav: Int32,
    aX1: Int64,
    aX2: Int64,
    aX3: Int64,
    aX4: Int64,
    aX5: Int64,
    aX6: Int64,
    eps: Float32,
    KS: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
    COMB: cutlass.Constexpr,
    EPIK: cutlass.Constexpr,
    KPK: cutlass.Constexpr,
    PD: cutlass.Constexpr,
    BNK: cutlass.Constexpr,
    NSQ: cutlass.Constexpr,
    BPRE: cutlass.Constexpr,
    LATE: cutlass.Constexpr,
    BMK: cutlass.Constexpr,
):
    """Cluster split-K (cluster = the KS CTAs of one output tile): warps 0-7 promote the <= 64-k TMEM partials into the fp32 register accumulator and park it in shared memory; after a cluster barrier CTA z reduces rows [z 128 / KS, (z + 1) 128 / KS) of the tile over the KS peers through DSMEM (fixed peer order) and runs the fused epilogue EPIK (1: embedding_readout_in + act1, 2: embedding_readout_out + p2_pre / silu g_disp planes / row sum-of-squares, 3: embedding_node_linear + r_dn T_an); warp 8: MMA issuer; warp 9: TMA producer."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidy, bidx, bidz = cute.arch.block_idx()
    lane = tidx % 32
    NST = _x6k_stages(BNK, BMK, EPIK)

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(_X6KStorage)
    if const_expr(EPIK <= 2 and BMK == 64):
        na = cute.cosize(a_sl.outer)
        pool = smem.allocate_array(
            BFloat16, num_elems=na + cute.cosize(b_sl.outer), byte_alignment=1024
        )
        sA = cute.make_tensor(cute.recast_ptr(pool, swizzle_=a_sl.inner), a_sl.outer)
        sB = cute.make_tensor(cute.recast_ptr(pool + na, swizzle_=b_sl.inner), b_sl.outer)
        sRed = cute.make_tensor(
            cute.recast_ptr(pool, dtype=Float32), cute.make_layout(BMK * (BNK + 4))
        )
        if const_expr(EPIK == 1):
            sPadF1 = smem.allocate_array(Float32, num_elems=1024, byte_alignment=16)
            if tidx == 0:
                sPadF1[0] = Float32(0.0)
    else:
        sA = smem.allocate_tensor(
            element_type=BFloat16, layout=a_sl.outer, byte_alignment=128, swizzle=a_sl.inner
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16, layout=b_sl.outer, byte_alignment=128, swizzle=b_sl.inner
        )
        sRed = smem.allocate_tensor(Float32, cute.make_layout(BMK * (BNK + 4)), byte_alignment=16)
    sKt = smem.allocate_tensor(
        Int32, cute.make_layout(64 if (KSKIP and COMB) else 4), byte_alignment=16
    )
    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=320)
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar, allocator_warp_id=0
    )

    tx_bytes = 3 * (
        cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2]))
        + cute.size_in_bytes(BFloat16, cute.select(b_sl, mode=[0, 1, 2]))
    )
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=NST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=tx_bytes,
        barrier_storage=storage.ab_mbar.data_ptr(),
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=2,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * BMK),
        barrier_storage=storage.acc_mbar.data_ptr(),
    ).make_participants()

    kt0 = Int32(0)
    if const_expr(KS > 1):
        kt0 = bidz * nkt
    n_my = nkt
    a_kt0 = kt0
    b_kt0 = kt0 + b_koff
    bn = bidy

    tiler = (BMK, BNK, X6_BK)
    gA = cute.local_tile(mA, tiler, (bidx, bn, None), proj=(1, None, 1))
    gB = cute.local_tile(mB, tiler, (bidx, bn, None), proj=(None, 1, 1))
    thr_mma = tiled_mma.get_slice(0)
    tCgA = thr_mma.partition_A(gA)
    tCgB = thr_mma.partition_B(gB)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(tiler[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 if COMB else 4))
    tAsA, tAgA = cpasync.tma_partition(
        tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
    )

    tmem.allocate((2 if COMB else 4) * BNK)
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    acc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

    npre = Int32(0)
    if warp_idx == 9:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        if const_expr(BPRE and not (KSKIP and COMB)):
            npre = n_my
            if npre > NST:
                npre = Int32(NST)
            for kt in cutlass.range(npre):
                bar0 = storage.ab_mbar.data_ptr() + kt
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_b,
                        tBgB[(None, p * kb_t + b_kt0 + kt)],
                        tBsB[(None, kt * 3 + p)],
                        tma_bar_ptr=bar0,
                    )

    cute.arch.griddepcontrol_wait()
    if const_expr(not LATE):
        cute.arch.griddepcontrol_launch_dependents()
    NPASS = (BMK // KS) // (256 // (BNK // 4))
    pm = cute.make_rmem_tensor(cute.make_layout(NPASS), Float32)
    pt = cute.make_rmem_tensor(cute.make_layout(4 * NPASS), Float32)
    pr = cute.make_rmem_tensor(cute.make_layout(NPASS), Float32)
    if tidx < 256:
        _x6k_pre(
            pm,
            pt,
            pr,
            bidx,
            bn,
            bidz,
            tidx,
            Mrows,
            aBias,
            aMask,
            aX1,
            aX2,
            aX3,
            eps,
            KS,
            EPIK,
            PD,
            BNK,
            NSQ,
            BMK,
        )

    kslot = Int32(-1)
    if warp_idx >= 8:
        kslot = (warp_idx - 8) * 32
    if const_expr(KSKIP and COMB):
        n_my = _x6_live_ktiles(aGm, bidx, bidz, Mrows, ka_t, lane, sKt, kslot, KS, BMK)

    if warp_idx == 9:
        if const_expr(KSKIP and COMB):
            for j in cutlass.range(n_my):
                kt = sKt[kslot + j] & Int32(255)
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_a,
                        tAgA[(None, p * ka_t + kt)],
                        tAsA[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, p * kb_t + b_koff + kt)],
                        tBsB[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
        else:
            for kt in cutlass.range(n_my):
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_a,
                        tAgA[(None, p * ka_t + a_kt0 + kt)],
                        tAsA[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
                    if kt >= npre:
                        cute.copy(
                            tma_b,
                            tBgB[(None, p * kb_t + b_kt0 + kt)],
                            tBsB[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
        ab_producer.tail()
    elif warp_idx == 8:
        if const_expr(KSKIP and COMB):
            for kp in cutlass.range((n_my + (KPK - 1)) // KPK):
                acc_empty = acc_producer.acquire_and_advance()
                accH = acc_base[(None, None, None, acc_empty.index)]
                for sub in cutlass.range_constexpr(KPK):
                    j = kp * KPK + sub
                    if j < n_my:
                        c2 = sKt[kslot + j] >> 8
                        kb0 = Int32(1)
                        if c2 & Int32(1) != Int32(0):
                            kb0 = Int32(0)
                        ab_full = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(X6_BK // 16):
                            if (c2 >> kb) & Int32(1) != Int32(0):
                                for pq in cutlass.range_constexpr(6):
                                    pa = X6_PAIRS[pq][0]
                                    pb = X6_PAIRS[pq][1]
                                    if const_expr(sub > 0 or pq > 0):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    else:
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kb0 != Int32(kb))
                                    cute.gemm(
                                        tiled_mma,
                                        accH,
                                        tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                        tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                        accH,
                                    )
                        ab_full.release()
                acc_empty.commit()
            acc_producer.tail()
        else:
            for kp in cutlass.range(n_my // KPK):
                acc_empty = acc_producer.acquire_and_advance()
                accH = acc_base[
                    (None, None, None, acc_empty.index if COMB else acc_empty.index * 2)
                ]
                for sub in cutlass.range_constexpr(KPK):
                    ab_full = ab_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(X6_BK // 16):
                        for pq in cutlass.range_constexpr(6):
                            pa = X6_PAIRS[pq][0]
                            pb = X6_PAIRS[pq][1]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0 or pq > 0)
                            cute.gemm(
                                tiled_mma,
                                accH,
                                tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                accH,
                            )
                    ab_full.release()
                acc_empty.commit()
            acc_producer.tail()
    elif warp_idx < BMK // 16:
        acc0 = acc_base[(None, None, None, 0)]
        epi_tiler = (
            (
                cute.size(acc0, mode=[0, 0]),
                cute.size(acc0, mode=[0, 1]) // (1 if BMK == 64 else (BNK // 32)),
            ),
        )
        tmem_atom = cute.make_copy_atom(
            tcgen05.Ld16x256bOp(tcgen05.Repetition.x8)
            if BMK == 64
            else tcgen05.Ld32x32bOp(tcgen05.Repetition.x32),
            Float32,
        )
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx if BMK == 64 else tidx % BMK)
        gCt = cute.make_tensor(
            cute.make_ptr(Float32, aC, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((BMK, BNK), stride=(BNK, 1)),
        )
        tDgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gCt), epi_tiler))
        racc_t = cute.make_rmem_tensor(tDgC[None, None, 0].shape, Float32)
        main = cute.make_rmem_tensor(cute.make_layout(BNK // 2), Float32)
        for j in cutlass.range_constexpr(BNK // 2):
            main[j] = Float32(0.0)
        half_n = 0 if BMK == 64 else warp_idx // (BMK // 32)
        for kp in cutlass.range((n_my + (KPK - 1)) // KPK):
            acc_full = acc_consumer.wait_and_advance()
            for h in cutlass.range_constexpr(1 if COMB else 2):
                tDt = tmem_thr_copy.partition_S(
                    cute.zipped_divide(
                        acc_base[
                            (
                                None,
                                None,
                                None,
                                acc_full.index + h if COMB else acc_full.index * 2 + h,
                            )
                        ],
                        epi_tiler,
                    )
                )
                for i in cutlass.range_constexpr(BNK // 64):
                    chunk = 2 * i + half_n
                    cute.copy(tmem_tiled_copy, tDt[None, None, chunk], racc_t)
                    for j in cutlass.range_constexpr(32):
                        main[i * 32 + j] = main[i * 32 + j] + racc_t[j]
            cute.arch.fence_view_async_tmem_load()
            acc_full.release()
        if const_expr(BMK == 64):
            sCt = cute.make_tensor(sRed.iterator, cute.make_layout((BMK, BNK), stride=(BNK + 4, 1)))
            tDsC = tmem_thr_copy.partition_D(
                cute.zipped_divide(thr_mma.partition_C(sCt), epi_tiler)
            )
            cute.autovec_copy(main, tDsC[None, None, 0])
        else:
            for i in cutlass.range_constexpr(BNK // 64):
                chunk = 2 * i + half_n
                for j in cutlass.range_constexpr(8):
                    cute.autovec_copy(
                        cute.local_tile(main, (4,), (i * 8 + j,)),
                        cute.local_tile(
                            sRed, (4,), (((tidx % BMK) * (BNK + 4) + chunk * 32 + 4 * j) // 4,)
                        ),
                    )
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    vv = cute.make_rmem_tensor(cute.make_layout(4 * NPASS), Float32)
    if tidx < 256:
        _x6k_epi(
            sRed,
            bidx,
            bn,
            bidz,
            tidx,
            Mrows,
            aC,
            aBias,
            aMask,
            aPl,
            wsav,
            aX1,
            aX2,
            aX3,
            aX4,
            aX5,
            aX6,
            eps,
            pm,
            pt,
            pr,
            vv,
            0,
            KS,
            EPIK,
            PD,
            BNK,
            NSQ,
            BMK,
        )
    cute.arch.cluster_arrive()
    if tidx < 256:
        _x6k_epi(
            sRed,
            bidx,
            bn,
            bidz,
            tidx,
            Mrows,
            aC,
            aBias,
            aMask,
            aPl,
            wsav,
            aX1,
            aX2,
            aX3,
            aX4,
            aX5,
            aX6,
            eps,
            pm,
            pt,
            pr,
            vv,
            1,
            KS,
            EPIK,
            PD,
            BNK,
            NSQ,
            BMK,
        )
    cute.arch.cluster_wait()
    tmem.relinquish_alloc_permit()
    pipeline.NamedBarrier(barrier_id=2, num_threads=320).arrive_and_wait()
    tmem.free(tmem_ptr)
    cute.arch.griddepcontrol_wait()


def _make_x6k_host(EPIK, KS, KSKIP, COMB, KPK, PD, BNK, NSQ, BMK):
    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aA: Int64,
        aB: Int64,
        aC: Int64,
        aBias: Int64,
        aMask: Int64,
        aGm: Int64,
        aPl: Int64,
        aX1: Int64,
        aX2: Int64,
        aX3: Int64,
        aX4: Int64,
        aX5: Int64,
        aX6: Int64,
        rowsA: Int32,
        colsA: Int32,
        rowsB: Int32,
        colsB: Int32,
        Mrows: Int32,
        ka_t: Int32,
        kb_t: Int32,
        nkt: Int32,
        b_koff: Int32,
        gx: Int32,
        gy: Int32,
        wsav: Int32,
        eps: Float32,
        stream,
    ):
        mA = cute.make_tensor(
            cute.make_ptr(BFloat16, aA, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsA, colsA), stride=(colsA, 1)),
        )
        mB = cute.make_tensor(
            cute.make_ptr(BFloat16, aB, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsB, colsB), stride=(colsB, 1)),
        )
        tiler = (BMK, BNK, X6_BK)
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (BMK, BNK, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_sl = sm100_utils.make_smem_layout_a(
            tiled_mma, tiler, BFloat16, 3 * _x6k_stages(BNK, BMK, EPIK)
        )
        b_sl = sm100_utils.make_smem_layout_b(
            tiled_mma, tiler, BFloat16, 3 * _x6k_stages(BNK, BMK, EPIK)
        )
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mA, cute.select(a_sl, mode=[0, 1, 2]), tiler, tiled_mma
        )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mB, cute.select(b_sl, mode=[0, 1, 2]), tiler, tiled_mma
        )
        _x6k_kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b,
            tB,
            a_sl,
            b_sl,
            aC,
            aBias,
            aMask,
            aGm,
            aPl,
            Mrows,
            ka_t,
            kb_t,
            nkt,
            b_koff,
            wsav,
            aX1,
            aX2,
            aX3,
            aX4,
            aX5,
            aX6,
            eps,
            KS,
            KSKIP,
            COMB,
            EPIK,
            KPK,
            PD,
            BNK,
            NSQ,
            bool(PLANE_CACHE),
            bool(EPIK in X6K_LATE),
            BMK,
        ).launch(
            grid=[gy, gx, KS], block=[320, 1, 1], cluster=[1, 1, KS], stream=stream, use_pdl=True
        )

    return _host


def _make_x6p_host(KS, KSKIP, COMB, COAL):
    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aA: Int64,
        aB: Int64,
        aC: Int64,
        aBias: Int64,
        aMask: Int64,
        aGm: Int64,
        aPl: Int64,
        aSq: Int64,
        rowsA: Int32,
        colsA: Int32,
        rowsB: Int32,
        colsB: Int32,
        Mrows: Int32,
        ka_t: Int32,
        kb_t: Int32,
        nkt: Int32,
        b_koff: Int32,
        ldc: Int32,
        ldp: Int32,
        gx: Int32,
        gy: Int32,
        gz: Int32,
        wsav: Int32,
        tan_tile: Int32,
        eps: Float32,
        stream,
    ):
        mA = cute.make_tensor(
            cute.make_ptr(BFloat16, aA, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsA, colsA), stride=(colsA, 1)),
        )
        mB = cute.make_tensor(
            cute.make_ptr(BFloat16, aB, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsB, colsB), stride=(colsB, 1)),
        )
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (X6_BM, X6_BN, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, X6_TILER, BFloat16, 3 * X6_ST)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, X6_TILER, BFloat16, 3 * X6_ST)
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mA, cute.select(a_sl, mode=[0, 1, 2]), X6_TILER, tiled_mma
        )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mB, cute.select(b_sl, mode=[0, 1, 2]), X6_TILER, tiled_mma
        )
        _x6p_kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b,
            tB,
            a_sl,
            b_sl,
            aC,
            aBias,
            aMask,
            aGm,
            aPl,
            Mrows,
            ka_t,
            kb_t,
            nkt,
            b_koff,
            ldc,
            ldp,
            wsav,
            tan_tile,
            gy,
            gx,
            gx * gy * gz,
            KS,
            KSKIP,
            COMB,
            COAL,
        ).launch(grid=[SM_COUNT, 1, 1], block=[320, 1, 1], stream=stream, use_pdl=True)

    return _host


X6C_BM = 256
X6C_ST = 5
X6C_ACC = 4


def _x6c_st(bn):
    return X6C_ST if bn == X6_BN else 3


def _x6c_nepi(bn):
    return bn // 16


def _x6c_threads(bn):
    return 32 * (_x6c_nepi(bn) + (4 if bn == 256 else 2))


X6C_TILER = (X6C_BM, X6_BN, X6_BK)
NPAIRS = SM_COUNT // 2


@cute.struct
class _X6CStorage:
    ab_mbar: cute.struct.MemRange[cutlass.Int64, X6C_ST * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * X6C_ACC]
    tmem_dealloc_mbar: cutlass.Int64
    tmem_holding_buf: cutlass.Int32


@cute.jit
def _x6c_tile(
    t: Int32,
    ntl: Int32,
    mtl: Int32,
    nkt: Int32,
    ka_t: Int32,
    b_koff: Int32,
    Mrows: Int32,
    aGm: Int64,
    lane: Int32,
    tan_tile: Int32,
    KS: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
):
    """Pair tile t -> (pair M tile, B tile, split z, k-tiles, A / B k-tile offsets); N tile fastest."""
    nn = t % ntl
    rest = t // ntl
    mt = rest % mtl
    z = rest // mtl
    kt0 = Int32(0)
    if const_expr(KS > 1):
        kt0 = z * nkt
    n_my = nkt
    if const_expr(KSKIP):
        fFlags = _T(Int32, aGm, 16)
        anyg = fFlags[mt * 2] | fFlags[mt * 2 + 1]
        if anyg == Int32(0):
            lim = ka_t // 2 - kt0
            if lim < n_my:
                n_my = lim
            if n_my < 0:
                n_my = Int32(0)
    a_kt0 = kt0
    b_kt0 = kt0 + b_koff
    if mt == tan_tile:
        b_kt0 = kt0
    return mt, nn, z, n_my, a_kt0, b_kt0


@cute.jit
def _x6c_job(
    t: Int32,
    ntl: Int32,
    mtl: Int32,
    nkt: Int32,
    ka_t: Int32,
    b_koff: Int32,
    Mrows: Int32,
    aGm: Int64,
    lane: Int32,
    tan_tile: Int32,
    worker_lo: Int32,
    worker_hi: Int32,
    span: Int32,
    pid: Int32,
    KS: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
):
    """Static Stream-K interval, in 64-K promotion groups; at most KS partial slabs per MN tile."""
    mt = Int32(0)
    nn = Int32(0)
    z = Int32(0)
    n_my = Int32(0)
    a_kt0 = Int32(0)
    b_kt0 = Int32(0)
    nparts = Int32(1)
    if const_expr(KS == 1):
        mt, nn, z, n_my, a_kt0, b_kt0 = _x6c_tile(
            t, ntl, mtl, nkt, ka_t, b_koff, Mrows, aGm, lane, tan_tile, KS, KSKIP
        )
    else:
        nn = t % ntl
        mt = t // ntl
        ng = ka_t // X6_KP
        tile_lo = t * ng
        tile_hi = tile_lo + ng
        glo = worker_lo
        if glo < tile_lo:
            glo = tile_lo
        ghi = worker_hi
        if ghi > tile_hi:
            ghi = tile_hi
        first = tile_lo // span
        last = (tile_hi - 1) // span
        z = pid - first
        nparts = last - first + 1
        a_kt0 = (glo - tile_lo) * X6_KP
        n_my = (ghi - glo) * X6_KP
        if const_expr(KSKIP):
            fFlags = _T(Int32, aGm, 16)
            anyg = fFlags[mt * 2] | fFlags[mt * 2 + 1]
            if anyg == Int32(0):
                lim = ka_t // 2 - a_kt0
                if lim < n_my:
                    n_my = lim
                if n_my < 0:
                    n_my = Int32(0)
        b_kt0 = a_kt0 + b_koff
        if mt == tan_tile:
            b_kt0 = a_kt0
    return mt, nn, z, n_my, a_kt0, b_kt0, nparts


@cute.kernel
def _x6c_kernel(
    tiled_mma: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mA: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB: cute.Tensor,
    a_sl: cute.ComposedLayout,
    b_sl: cute.ComposedLayout,
    vmnk: cute.Layout,
    aC0: Int64,
    aC: Int64,
    Mrows: Int32,
    ka_t: Int32,
    kb_t: Int32,
    nkt: Int32,
    b_koff: Int32,
    ldc: Int32,
    tan_tile: Int32,
    ntl: Int32,
    mtl: Int32,
    ntiles: Int32,
    aGm: Int64,
    KS: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
    COMB: cutlass.Constexpr,
    COAL: cutlass.Constexpr,
    BN: cutlass.Constexpr,
):
    """Warps 0-7 (both CTAs): TMEM promotion + epilogue of the CTA's 128 rows; warp 8 (leader CTA): MMA issuer for the pair; warp 9 (both CTAs): TMA producer of the CTA's A rows and B half."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    nprog, _, _ = cute.arch.grid_dim()
    npr = nprog // 2
    pid = bid // 2
    lane = tidx % 32
    cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    vcta = cta_rank % 2
    is_leader = vcta == 0
    cta_coord = vmnk.get_flat_coord(cta_rank)

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(_X6CStorage)
    sA = smem.allocate_tensor(
        element_type=BFloat16, layout=a_sl.outer, byte_alignment=128, swizzle=a_sl.inner
    )
    sB = smem.allocate_tensor(
        element_type=BFloat16, layout=b_sl.outer, byte_alignment=128, swizzle=b_sl.inner
    )
    sEpi = smem.allocate_tensor(
        Float32, cute.make_layout(BN // 16 * 32 * 32 if COAL else 4), byte_alignment=16
    )
    tmem_bar = pipeline.NamedBarrier(
        barrier_id=1, num_threads=32 * (BN // 16 + (4 if BN == 256 else 2))
    )
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf.ptr,
        barrier_for_retrieve=tmem_bar,
        allocator_warp_id=0,
        is_two_cta=True,
        two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
    )

    tx_bytes = (
        2
        * 3
        * (
            cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2]))
            + cute.size_in_bytes(BFloat16, cute.select(b_sl, mode=[0, 1, 2]))
        )
    )
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=_x6c_st(BN),
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
        tx_count=tx_bytes,
        barrier_storage=storage.ab_mbar.data_ptr(),
        cta_layout_vmnk=vmnk,
        enable_multicast_signaling=True,
        defer_sync=True,
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=(X6C_ACC if (COMB and BN == X6_BN) else 2),
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * (BN // 16)),
        barrier_storage=storage.acc_mbar.data_ptr(),
        cta_layout_vmnk=vmnk,
        defer_sync=True,
    ).make_participants()
    pipeline_init_arrive(cluster_shape_mn=vmnk, is_relaxed=True)

    TILER = (X6C_BM, BN, X6_BK)
    SUB = BN // 32
    NEPI = BN // 16
    NG = NEPI // 4
    NT = 32 * (NEPI + (4 if BN == 256 else 2))
    gA = cute.local_tile(mA, TILER, (None, None, None), proj=(1, None, 1))
    gB = cute.local_tile(mB, TILER, (None, None, None), proj=(None, 1, 1))
    thr_mma = tiled_mma.get_slice(vcta)
    tCgA = thr_mma.partition_A(gA)
    tCgB = thr_mma.partition_B(gB)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(TILER[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(
        cute.append(acc_shape, (X6C_ACC if BN == X6_BN else 2) if COMB else 4)
    )
    a_cta_layout = cute.make_layout(cute.slice_(vmnk, (0, 0, None, 0)).shape)
    b_cta_layout = cute.make_layout(cute.slice_(vmnk, (0, None, 0, 0)).shape)
    tAsA, tAgA = cpasync.tma_partition(
        tma_a, cta_coord[2], a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_b, cta_coord[1], b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
    )

    pipeline_init_wait(cluster_shape_mn=vmnk)
    tmem.allocate(((X6C_ACC if BN == X6_BN else 2) if COMB else 4) * BN)
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    acc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
    if warp_idx == NEPI + 1:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    job_begin = pid
    job_end = ntiles
    job_stride = npr
    worker_lo = Int32(0)
    worker_hi = Int32(0)
    span = Int32(1)
    if const_expr(KS > 1):
        ng = ka_t // X6_KP
        total_groups = mtl * ntl * ng
        span = (total_groups + npr - 1) // npr
        worker_lo = pid * span
        if worker_lo > total_groups:
            worker_lo = total_groups
        worker_hi = (pid + 1) * span
        if worker_hi > total_groups:
            worker_hi = total_groups
        job_begin = worker_lo // ng
        job_end = (worker_hi + ng - 1) // ng
        job_stride = Int32(1)

    if warp_idx == NEPI + 1:
        for t in cutlass.range(job_begin, job_end, job_stride):
            mt, bn, z, n_my, a_kt0, b_kt0, nparts = _x6c_job(
                t,
                ntl,
                mtl,
                nkt,
                ka_t,
                b_koff,
                Mrows,
                aGm,
                lane,
                tan_tile,
                worker_lo,
                worker_hi,
                span,
                pid,
                KS,
                KSKIP,
            )
            for kt in cutlass.range(n_my):
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_a,
                        tAgA[(None, mt, p * ka_t + a_kt0 + kt)],
                        tAsA[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, bn, p * kb_t + b_kt0 + kt)],
                        tBsB[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
        ab_producer.tail()
    elif warp_idx == NEPI:
        if is_leader:
            for t in cutlass.range(job_begin, job_end, job_stride):
                mt, bn, z, n_my, a_kt0, b_kt0, nparts = _x6c_job(
                    t,
                    ntl,
                    mtl,
                    nkt,
                    ka_t,
                    b_koff,
                    Mrows,
                    aGm,
                    lane,
                    tan_tile,
                    worker_lo,
                    worker_hi,
                    span,
                    pid,
                    KS,
                    KSKIP,
                )
                for kp in cutlass.range(n_my // X6_KP):
                    acc_empty = acc_producer.acquire_and_advance()
                    accH = acc_base[
                        (None, None, None, acc_empty.index if COMB else acc_empty.index * 2)
                    ]
                    for sub in cutlass.range_constexpr(X6_KP):
                        ab_full = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(X6_BK // 16):
                            for pq in cutlass.range_constexpr(6):
                                pa = X6_PAIRS[pq][0]
                                pb = X6_PAIRS[pq][1]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0 or pq > 0)
                                cute.gemm(
                                    tiled_mma,
                                    accH,
                                    tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                    tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                    accH,
                                )
                        ab_full.release()
                    acc_empty.commit()
            acc_producer.tail()
    elif warp_idx < NEPI:
        acc0 = acc_base[(None, None, None, 0)]
        epi_tiler = ((cute.size(acc0, mode=[0, 0]), cute.size(acc0, mode=[0, 1]) // SUB),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx % 128)
        gCt = cute.make_tensor(
            cute.make_ptr(Float32, aC, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((X6C_BM, BN), stride=(BN, 1)),
        )
        tDgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gCt), epi_tiler))
        racc_t = cute.make_rmem_tensor(tDgC[None, None, 0].shape, Float32)
        main = cute.make_rmem_tensor(cute.make_layout(SUB // NG * 32), Float32)
        half_n = warp_idx // 4
        for t in cutlass.range(job_begin, job_end, job_stride):
            mt, bn, z, n_my, a_kt0, b_kt0, nparts = _x6c_job(
                t,
                ntl,
                mtl,
                nkt,
                ka_t,
                b_koff,
                Mrows,
                aGm,
                lane,
                tan_tile,
                worker_lo,
                worker_hi,
                span,
                pid,
                KS,
                KSKIP,
            )
            for j in cutlass.range_constexpr(SUB // NG * 32):
                main[j] = Float32(0.0)
            for kp in cutlass.range(n_my // X6_KP):
                acc_full = acc_consumer.wait_and_advance()
                for h in cutlass.range_constexpr(1 if COMB else 2):
                    tDt = tmem_thr_copy.partition_S(
                        cute.zipped_divide(
                            acc_base[
                                (
                                    None,
                                    None,
                                    None,
                                    acc_full.index + h if COMB else acc_full.index * 2 + h,
                                )
                            ],
                            epi_tiler,
                        )
                    )
                    for i in cutlass.range_constexpr(SUB // NG):
                        chunk = NG * i + half_n
                        cute.copy(tmem_tiled_copy, tDt[None, None, chunk], racc_t)
                        for j in cutlass.range_constexpr(32):
                            main[i * 32 + j] = main[i * 32 + j] + racc_t[j]
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    acc_full.release()
            row0 = mt * X6C_BM + vcta * X6_BM
            warp = tidx // 32
            row_warp = warp % 4
            wb = warp * 1024
            v8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            fC8 = _T(Float32, _slab(aC0, aC, z, Mrows, ldc), 32)
            rq = lane // 4
            cq = lane % 4
            for i in cutlass.range_constexpr(SUB // NG):
                chunk = NG * i + half_n
                for c in cutlass.range_constexpr(8):
                    cute.autovec_copy(
                        cute.local_tile(main, (4,), (i * 8 + c,)),
                        cute.local_tile(sEpi, (4,), ((wb + lane * 32) // 4 + (c ^ (lane % 8)),)),
                    )
                cute.arch.sync_warp()
                cbase = bn * BN + chunk * 32
                for st in cutlass.range_constexpr(4):
                    r = st * 8 + rq
                    for h in cutlass.range_constexpr(2):
                        cute.autovec_copy(
                            cute.local_tile(
                                sEpi, (4,), ((wb + r * 32) // 4 + ((2 * cq + h) ^ (r % 8)),)
                            ),
                            cute.local_tile(v8, (4,), (h,)),
                        )
                    grow = row0 + row_warp * 32 + r
                    if grow < Mrows:
                        cute.autovec_copy(
                            v8, cute.local_tile(fC8, (8,), ((grow * ldc + cbase + 8 * cq) // 8,))
                        )
                        if const_expr(KS > 1):
                            if z == 0:
                                for j in cutlass.range_constexpr(8):
                                    v8[j] = Float32(0.0)
                                for zs in cutlass.range(nparts, KS):
                                    zero_base = bn * BN + chunk * 32
                                    cute.autovec_copy(
                                        v8,
                                        cute.local_tile(
                                            _T(Float32, _slab(aC0, aC, zs, Mrows, ldc), 32),
                                            (8,),
                                            ((grow * ldc + zero_base + 8 * cq) // 8,),
                                        ),
                                    )
                cute.arch.sync_warp()
    tmem.relinquish_alloc_permit()
    pipeline.NamedBarrier(barrier_id=2, num_threads=NT).arrive_and_wait()
    tmem.free(tmem_ptr)
    cute.arch.griddepcontrol_wait()


def _make_x6c_host(KS, KSKIP, COMB, COAL, BN=X6_BN, CLAMP=True):
    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aA: Int64,
        aB: Int64,
        aC0: Int64,
        aC: Int64,
        aGm: Int64,
        rowsA: Int32,
        colsA: Int32,
        rowsB: Int32,
        colsB: Int32,
        Mrows: Int32,
        ka_t: Int32,
        kb_t: Int32,
        nkt: Int32,
        b_koff: Int32,
        ldc: Int32,
        mtl: Int32,
        ntl: Int32,
        gz: Int32,
        npr: Int32,
        tan_tile: Int32,
        stream,
    ):
        mA = cute.make_tensor(
            cute.make_ptr(BFloat16, aA, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsA, colsA), stride=(colsA, 1)),
        )
        mB = cute.make_tensor(
            cute.make_ptr(BFloat16, aB, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsB, colsB), stride=(colsB, 1)),
        )
        TILER = (X6C_BM, BN, X6_BK)
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (X6C_BM, BN, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, TILER, BFloat16, 3 * _x6c_st(BN))
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, TILER, BFloat16, 3 * _x6c_st(BN))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, cute.select(a_sl, mode=[0, 1, 2]), TILER, tiled_mma, vmnk.shape
        )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, cute.select(b_sl, mode=[0, 1, 2]), TILER, tiled_mma, vmnk.shape
        )
        if const_expr(KS > 1 and CLAMP):
            worker_limit = mtl * ntl * (KS - 1)
            if npr > worker_limit:
                npr = worker_limit
        _x6c_kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b,
            tB,
            a_sl,
            b_sl,
            vmnk,
            aC0,
            aC,
            Mrows,
            ka_t,
            kb_t,
            nkt,
            b_koff,
            ldc,
            tan_tile,
            ntl,
            mtl,
            mtl * ntl * gz,
            aGm,
            KS,
            KSKIP,
            COMB,
            COAL,
            BN,
        ).launch(
            grid=[2 * npr, 1, 1],
            block=[_x6c_threads(BN), 1, 1],
            cluster=[2, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    return _host


X6F_SMEM = 232448
X6F_MAXST = 6
FX = False
FX_BNW = tuple(range(128, 257, 16))


def _x6f_stages(bnw: int) -> int:
    st = 3 * (X6_BM * X6_BK * 2) + 3 * ((bnw // 2) * X6_BK * 2)
    return min(X6F_MAXST, (X6F_SMEM - 8 * 32 * 16 * 4 - 1024) // st)


X6F_23 = True
F1N = True
F1N_BNW = (80, 96, 112, 128)
F1N_RATIO = 0.9
X6_UNEV = True
F1_ANY_KS = True
F1_XZ = False
X6F_SK_RATIO = 1.1


def _fx_ok(mtp: int, n: int, k: int, bnw: int, ntl: int) -> bool:
    """Pair waves x width of the KS = 1 grid vs the Stream-K interval (64-k groups of 128-wide pair tiles)."""
    ng = k // 64
    sk = -(-(mtp * (n // X6_BN) * ng) // NPAIRS) * X6_BN / ng
    fx = -(-(mtp * ntl) // NPAIRS) * bnw
    return fx <= X6F_SK_RATIO * sk


def _pick_fx(mtp: int, n: int):
    """N tile width of the persistent pair grid: least (pair waves x width), i.e."""
    best = None
    for bnw in FX_BNW:
        ntl = -(-n // bnw)
        waves = -(-(mtp * ntl) // NPAIRS)
        cost = waves * bnw
        if best is None or cost < best[0]:
            best = (cost, bnw, ntl)
    return best[1], best[2]


@cute.struct
class _X6FStorage:
    ab_mbar: cute.struct.MemRange[cutlass.Int64, X6F_MAXST * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 8]
    tmem_dealloc_mbar: cutlass.Int64
    tmem_holding_buf: cutlass.Int32


@cute.jit
def _x6f_nk(mt: Int32, nkt: Int32, ka_t: Int32, aGm: Int64, KSKIP: cutlass.Constexpr):
    n_my = nkt
    if const_expr(KSKIP):
        fFlags = _T(Int32, aGm, 16)
        if (fFlags[mt * 2] | fFlags[mt * 2 + 1]) == Int32(0):
            n_my = ka_t // 2
    return n_my


@cute.kernel
def _x6f_kernel(
    tiled_mma: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mA: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB: cute.Tensor,
    a_sl: cute.ComposedLayout,
    b_sl: cute.ComposedLayout,
    vmnk: cute.Layout,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aPl: Int64,
    aSq: Int64,
    aGm: Int64,
    Mrows: Int32,
    Ncols: Int32,
    ka_t: Int32,
    kb_t: Int32,
    nkt: Int32,
    b_koff: Int32,
    ldc: Int32,
    ntl: Int32,
    ntiles: Int32,
    wsav: Int32,
    BNW: cutlass.Constexpr,
    NST: cutlass.Constexpr,
    KSKIP: cutlass.Constexpr,
    NACC: cutlass.Constexpr,
):
    """Warps 0-7 (both CTAs): TMEM promotion + fused epilogue of the CTA's 128 rows; warp 8 (leader CTA): MMA issuer for the pair; warp 9 (both CTAs): TMA producer of the CTA's A rows and B half."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    nprog, _, _ = cute.arch.grid_dim()
    npr = nprog // 2
    pid = bid // 2
    cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    vcta = cta_rank % 2
    is_leader = vcta == 0
    cta_coord = vmnk.get_flat_coord(cta_rank)
    tiler = (X6C_BM, BNW, X6_BK)

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(_X6FStorage)
    sA = smem.allocate_tensor(
        element_type=BFloat16, layout=a_sl.outer, byte_alignment=128, swizzle=a_sl.inner
    )
    sB = smem.allocate_tensor(
        element_type=BFloat16, layout=b_sl.outer, byte_alignment=128, swizzle=b_sl.inner
    )
    sT = smem.allocate_tensor(Float32, cute.make_layout(8 * 32 * 16), byte_alignment=16)
    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=320)
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf.ptr,
        barrier_for_retrieve=tmem_bar,
        allocator_warp_id=0,
        is_two_cta=True,
        two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
    )

    tx_bytes = (
        2
        * 3
        * (
            cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2]))
            + cute.size_in_bytes(BFloat16, cute.select(b_sl, mode=[0, 1, 2]))
        )
    )
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=NST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
        tx_count=tx_bytes,
        barrier_storage=storage.ab_mbar.data_ptr(),
        cta_layout_vmnk=vmnk,
        enable_multicast_signaling=True,
        defer_sync=True,
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=NACC,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 16),
        barrier_storage=storage.acc_mbar.data_ptr(),
        cta_layout_vmnk=vmnk,
        defer_sync=True,
    ).make_participants()
    pipeline_init_arrive(cluster_shape_mn=vmnk, is_relaxed=True)

    gA = cute.local_tile(mA, tiler, (None, None, None), proj=(1, None, 1))
    gB = cute.local_tile(mB, tiler, (None, None, None), proj=(None, 1, 1))
    thr_mma = tiled_mma.get_slice(vcta)
    tCgA = thr_mma.partition_A(gA)
    tCgB = thr_mma.partition_B(gB)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(tiler[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, NACC))
    a_cta_layout = cute.make_layout(cute.slice_(vmnk, (0, 0, None, 0)).shape)
    b_cta_layout = cute.make_layout(cute.slice_(vmnk, (0, None, 0, 0)).shape)
    tAsA, tAgA = cpasync.tma_partition(
        tma_a, cta_coord[2], a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_b, cta_coord[1], b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
    )

    pipeline_init_wait(cluster_shape_mn=vmnk)
    tmem.allocate(256 if NACC * BNW <= 256 else 512)
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    acc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
    if warp_idx == 9:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    if warp_idx == 9:
        for t in cutlass.range(pid, ntiles, npr):
            mt = t // ntl
            bn = t - mt * ntl
            n_my = _x6f_nk(mt, nkt, ka_t, aGm, KSKIP)
            for kt in cutlass.range(n_my):
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_a,
                        tAgA[(None, mt, p * ka_t + kt)],
                        tAsA[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, bn, p * kb_t + b_koff + kt)],
                        tBsB[(None, ab_empty.index * 3 + p)],
                        tma_bar_ptr=ab_empty.barrier,
                    )
        ab_producer.tail()
    elif warp_idx == 8:
        if is_leader:
            for t in cutlass.range(pid, ntiles, npr):
                mt = t // ntl
                n_my = _x6f_nk(mt, nkt, ka_t, aGm, KSKIP)
                for kp in cutlass.range(n_my // X6_KP):
                    acc_empty = acc_producer.acquire_and_advance()
                    accH = acc_base[(None, None, None, acc_empty.index)]
                    for sub in cutlass.range_constexpr(X6_KP):
                        ab_full = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(X6_BK // 16):
                            for pq in cutlass.range_constexpr(6):
                                pa = X6_PAIRS[pq][0]
                                pb = X6_PAIRS[pq][1]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0 or pq > 0)
                                cute.gemm(
                                    tiled_mma,
                                    accH,
                                    tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                    tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                    accH,
                                )
                        ab_full.release()
                    acc_empty.commit()
            acc_producer.tail()
    elif warp_idx < 8:
        NCH = BNW // 16
        NCH0 = (NCH + 1) // 2
        acc0 = acc_base[(None, None, None, 0)]
        epi_tiler = ((cute.size(acc0, mode=[0, 0]), 16),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx % 128)
        gCt = cute.make_tensor(
            cute.make_ptr(Float32, aC, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((X6C_BM, BNW), stride=(BNW, 1)),
        )
        tDgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gCt), epi_tiler))
        racc_t = cute.make_rmem_tensor(tDgC[None, None, 0].shape, Float32)
        main = cute.make_rmem_tensor(cute.make_layout(NCH0 * 16), Float32)
        x4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        amv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        q2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        lane = tidx % 32
        wb = warp_idx * (32 * 16)
        half_n = warp_idx // 4
        c0 = half_n * NCH0
        nmine = NCH0 - half_n * (2 * NCH0 - NCH)
        fC = _T(Float32, aC, 16)
        for t in cutlass.range(pid, ntiles, npr):
            mt = t // ntl
            bn = t - mt * ntl
            n_my = _x6f_nk(mt, nkt, ka_t, aGm, KSKIP)
            for j in cutlass.range_constexpr(NCH0 * 16):
                main[j] = Float32(0.0)
            for kp in cutlass.range(n_my // X6_KP):
                acc_full = acc_consumer.wait_and_advance()
                tDt = tmem_thr_copy.partition_S(
                    cute.zipped_divide(acc_base[(None, None, None, acc_full.index)], epi_tiler)
                )
                for i in cutlass.range_constexpr(NCH0):
                    if i < nmine:
                        cute.copy(tmem_tiled_copy, tDt[None, None, c0 + i], racc_t)
                        for j in cutlass.range_constexpr(16):
                            main[i * 16 + j] = main[i * 16 + j] + racc_t[j]
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    acc_full.release()
            rbase = mt * X6C_BM + vcta * X6_BM + (warp_idx % 4) * 32
            lq = lane // 4
            cq = (lane % 4) * 4
            for st in cutlass.range_constexpr(4):
                g = rbase + st * 8 + lq
                amv[st] = Float32(0.0)
                q2[st] = Float32(0.0)
            for i in cutlass.range_constexpr(NCH0):
                col = bn * BNW + (c0 + i) * 16
                if i < nmine and col < Ncols:
                    for c in cutlass.range_constexpr(4):
                        cute.autovec_copy(
                            cute.local_tile(main, (4,), (i * 4 + c,)),
                            cute.local_tile(
                                sT, (4,), ((wb + lane * 16 + ((4 * c) ^ ((lane & 6) * 2))) // 4,)
                            ),
                        )
                    cute.arch.sync_warp()
                    for st in cutlass.range_constexpr(4):
                        rr = st * 8 + lq
                        g = rbase + rr
                        cute.autovec_copy(
                            cute.local_tile(
                                sT, (4,), ((wb + rr * 16 + (cq ^ ((rr & 6) * 2))) // 4,)
                            ),
                            x4,
                        )
                        if g < Mrows:
                            cute.autovec_copy(
                                x4, cute.local_tile(fC, (4,), ((g * ldc + col + cq) // 4,))
                            )
                    cute.arch.sync_warp()
    tmem.relinquish_alloc_permit()
    pipeline.NamedBarrier(barrier_id=2, num_threads=320).arrive_and_wait()
    tmem.free(tmem_ptr)
    cute.arch.griddepcontrol_wait()


def _make_x6f_host(BNW, KSKIP):
    NST = _x6f_stages(BNW)

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aA: Int64,
        aB: Int64,
        aC: Int64,
        aBias: Int64,
        aMask: Int64,
        aPl: Int64,
        aSq: Int64,
        aGm: Int64,
        rowsA: Int32,
        colsA: Int32,
        rowsB: Int32,
        colsB: Int32,
        Mrows: Int32,
        Ncols: Int32,
        ka_t: Int32,
        kb_t: Int32,
        nkt: Int32,
        b_koff: Int32,
        ldc: Int32,
        mtl: Int32,
        ntl: Int32,
        npr: Int32,
        wsav: Int32,
        stream,
    ):
        mA = cute.make_tensor(
            cute.make_ptr(BFloat16, aA, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsA, colsA), stride=(colsA, 1)),
        )
        mB = cute.make_tensor(
            cute.make_ptr(BFloat16, aB, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsB, colsB), stride=(colsB, 1)),
        )
        tiler = (X6C_BM, BNW, X6_BK)
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (X6C_BM, BNW, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, tiler, BFloat16, 3 * NST)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, tiler, BFloat16, 3 * NST)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, cute.select(a_sl, mode=[0, 1, 2]), tiler, tiled_mma, vmnk.shape
        )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, cute.select(b_sl, mode=[0, 1, 2]), tiler, tiled_mma, vmnk.shape
        )
        _x6f_kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b,
            tB,
            a_sl,
            b_sl,
            vmnk,
            aC,
            aBias,
            aMask,
            aPl,
            aSq,
            aGm,
            Mrows,
            Ncols,
            ka_t,
            kb_t,
            nkt,
            b_koff,
            ldc,
            ntl,
            mtl * ntl,
            wsav,
            BNW,
            NST,
            KSKIP,
            min(4, 512 // BNW),
        ).launch(
            grid=[2 * npr, 1, 1], block=[320, 1, 1], cluster=[2, 1, 1], stream=stream, use_pdl=True
        )

    return _host


def _x6f_fn(BNW, KSKIP):
    return _get(("x6f", BNW, KSKIP), lambda: _make_x6f_host(BNW, KSKIP), 8, [Int32(128)] * 15)


@cute.jit
def _x6c_live_halves(
    aFlags: Int64, mt: Int32, mtl: Int32, Mrows: Int32, lane: Int32, KSKIP: cutlass.Constexpr
):
    """Exact nonzero 16-centre chunks, ORed over the pair's 256 rows after its dependency wait: nibble (2 g + half) holds the half's four chunk bits."""
    mask = Int32(0xFFFF)
    if const_expr(KSKIP):
        fFlags = _T(Int32, aFlags, 16)
        off = ((2 * mtl + 3) // 4) * 4
        mask = Int32(0)
        for r in cutlass.range_constexpr(8):
            row = mt * X6C_BM + lane + r * 32
            if row < Mrows:
                mask = mask | fFlags[off + row]
        for shift in cutlass.range_constexpr(5):
            mask = mask | cute.arch.shuffle_sync_bfly(mask, offset=(1 << shift))
        mask = (
            (mask & Int32(0xF))
            | ((mask >> 4) & Int32(0xF0))
            | ((mask >> 8) & Int32(0xF00))
            | ((mask >> 12) & Int32(0xF000))
        )
    return mask


@cute.jit
def _x6c_group_live(mask: Int32, a_kt0: Int32, kp: Int32, KSKIP: cutlass.Constexpr):
    live = Int32(15)
    if const_expr(KSKIP):
        kg = a_kt0 // X6_KP + kp
        bit = (kg // 8) * 2 + kg % 2
        live = (mask >> (4 * bit)) & Int32(15)
    return live


def _x6f1_stages(bnw: int) -> int:
    st = 3 * (X6_BM * X6_BK * 2) + 3 * ((bnw // 2) * X6_BK * 2)
    return min(X6F_MAXST, (X6F_SMEM - 16 * 32 * 16 * 4 - 1024) // st)


@cute.kernel
def _x6f1_kernel(
    tiled_mma: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mA: cute.Tensor,
    tma_b: cute.CopyAtom,
    mB: cute.Tensor,
    a_sl: cute.ComposedLayout,
    b_sl: cute.ComposedLayout,
    vmnk: cute.Layout,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aPl: Int64,
    aGm: Int64,
    Mrows: Int32,
    Ncols: Int32,
    ka_t: Int32,
    kb_t: Int32,
    nkt: Int32,
    b_koff: Int32,
    ldc: Int32,
    ntl: Int32,
    ntiles: Int32,
    wsav: Int32,
    aZx: Int64,
    nZx: Int32,
    BNW: cutlass.Constexpr,
    NST: cutlass.Constexpr,
    NACC: cutlass.Constexpr,
):
    """Warps 0-15 (both CTAs): TMEM promotion + bias / SiLU / saved-state / plane stores of the CTA's 128 rows; warp 16 (leader CTA): MMA issuer for the pair; warp 17 (both CTAs): TMA producer of the CTA's A rows and B half."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    nprog, _, _ = cute.arch.grid_dim()
    npr = nprog // 2
    pid = bid // 2
    lane = tidx % 32
    mtl = ntiles // ntl
    cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    vcta = cta_rank % 2
    is_leader = vcta == 0
    cta_coord = vmnk.get_flat_coord(cta_rank)
    tiler = (X6C_BM, BNW, X6_BK)

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(_X6FStorage)
    sA = smem.allocate_tensor(
        element_type=BFloat16, layout=a_sl.outer, byte_alignment=128, swizzle=a_sl.inner
    )
    sB = smem.allocate_tensor(
        element_type=BFloat16, layout=b_sl.outer, byte_alignment=128, swizzle=b_sl.inner
    )
    sT = smem.allocate_tensor(Float32, cute.make_layout(16 * 32 * 16), byte_alignment=16)
    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=576)
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf.ptr,
        barrier_for_retrieve=tmem_bar,
        allocator_warp_id=0,
        is_two_cta=True,
        two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
    )

    tx_bytes = (
        2
        * 3
        * (
            cute.size_in_bytes(BFloat16, cute.select(a_sl, mode=[0, 1, 2]))
            + cute.size_in_bytes(BFloat16, cute.select(b_sl, mode=[0, 1, 2]))
        )
    )
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=NST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
        tx_count=tx_bytes,
        barrier_storage=storage.ab_mbar.data_ptr(),
        cta_layout_vmnk=vmnk,
        enable_multicast_signaling=True,
        defer_sync=True,
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=NACC,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
        barrier_storage=storage.acc_mbar.data_ptr(),
        cta_layout_vmnk=vmnk,
        defer_sync=True,
    ).make_participants()
    pipeline_init_arrive(cluster_shape_mn=vmnk, is_relaxed=True)

    gA = cute.local_tile(mA, tiler, (None, None, None), proj=(1, None, 1))
    gB = cute.local_tile(mB, tiler, (None, None, None), proj=(None, 1, 1))
    thr_mma = tiled_mma.get_slice(vcta)
    tCgA = thr_mma.partition_A(gA)
    tCgB = thr_mma.partition_B(gB)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(tiler[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, NACC))
    a_cta_layout = cute.make_layout(cute.slice_(vmnk, (0, 0, None, 0)).shape)
    b_cta_layout = cute.make_layout(cute.slice_(vmnk, (0, None, 0, 0)).shape)
    tAsA, tAgA = cpasync.tma_partition(
        tma_a, cta_coord[2], a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_b, cta_coord[1], b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
    )

    pipeline_init_wait(cluster_shape_mn=vmnk)
    tmem.allocate(256 if NACC * BNW <= 256 else 512)
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    acc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
    if warp_idx == 17:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    if warp_idx == 17:
        for t in cutlass.range(pid, ntiles, npr):
            mt = t // ntl
            bn = t - mt * ntl
            n_my = nkt
            live_halves = _x6c_live_halves(aGm, mt, mtl, Mrows, lane, True)
            for kp in cutlass.range(n_my // X6_KP):
                nib = _x6c_group_live(live_halves, Int32(0), kp, True)
                for sub in cutlass.range_constexpr(X6_KP):
                    if (nib >> (2 * sub)) & Int32(3) != Int32(0):
                        kt = kp * X6_KP + sub
                        ab_empty = ab_producer.acquire_and_advance()
                        for p in cutlass.range_constexpr(3):
                            cute.copy(
                                tma_a,
                                tAgA[(None, mt, p * ka_t + kt)],
                                tAsA[(None, ab_empty.index * 3 + p)],
                                tma_bar_ptr=ab_empty.barrier,
                            )
                            cute.copy(
                                tma_b,
                                tBgB[(None, bn, p * kb_t + b_koff + kt)],
                                tBsB[(None, ab_empty.index * 3 + p)],
                                tma_bar_ptr=ab_empty.barrier,
                            )
        ab_producer.tail()
    elif warp_idx == 16:
        if is_leader:
            for t in cutlass.range(pid, ntiles, npr):
                mt = t // ntl
                n_my = nkt
                live_halves = _x6c_live_halves(aGm, mt, mtl, Mrows, lane, True)
                for kp in cutlass.range(n_my // X6_KP):
                    nib = _x6c_group_live(live_halves, Int32(0), kp, True)
                    if nib != Int32(0):
                        j0 = Int32(3)
                        if nib & Int32(4) != Int32(0):
                            j0 = Int32(2)
                        if nib & Int32(2) != Int32(0):
                            j0 = Int32(1)
                        if nib & Int32(1) != Int32(0):
                            j0 = Int32(0)
                        acc_empty = acc_producer.acquire_and_advance()
                        accH = acc_base[(None, None, None, acc_empty.index)]
                        for sub in cutlass.range_constexpr(X6_KP):
                            if (nib >> (2 * sub)) & Int32(3) != Int32(0):
                                ab_full = ab_consumer.wait_and_advance()
                                for kb in cutlass.range_constexpr(X6_BK // 16):
                                    if (nib >> (2 * sub + kb)) & Int32(1) != Int32(0):
                                        for pq in cutlass.range_constexpr(6):
                                            pa = X6_PAIRS[pq][0]
                                            pb = X6_PAIRS[pq][1]
                                            if const_expr(pq > 0):
                                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                            else:
                                                tiled_mma.set(
                                                    tcgen05.Field.ACCUMULATE,
                                                    j0 != Int32(2 * sub + kb),
                                                )
                                            cute.gemm(
                                                tiled_mma,
                                                accH,
                                                tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                                tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                                accH,
                                            )
                                ab_full.release()
                        acc_empty.commit()
            acc_producer.tail()
    elif warp_idx < 16:
        NCH = BNW // 16
        NCH0 = (NCH + 3) // 4
        acc0 = acc_base[(None, None, None, 0)]
        epi_tiler = ((cute.size(acc0, mode=[0, 0]), 16),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx % 128)
        gCt = cute.make_tensor(
            cute.make_ptr(Float32, aC, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((X6C_BM, BNW), stride=(BNW, 1)),
        )
        tDgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gCt), epi_tiler))
        racc_t = cute.make_rmem_tensor(tDgC[None, None, 0].shape, Float32)
        main = cute.make_rmem_tensor(cute.make_layout(NCH0 * 16), Float32)
        x4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        s4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        b4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        amv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        lane = tidx % 32
        wb = warp_idx * (32 * 16)
        half_n = warp_idx // 4
        c0 = half_n * NCH0
        nmine = _imin(NCH0, NCH - half_n * NCH0)
        fC = _T(Float32, aC, 16)
        fPl = _T(BFloat16, aPl, 16)
        for t in cutlass.range(pid, ntiles, npr):
            mt = t // ntl
            bn = t - mt * ntl
            n_my = nkt
            live_halves = _x6c_live_halves(aGm, mt, mtl, Mrows, lane, True)
            for j in cutlass.range_constexpr(NCH0 * 16):
                main[j] = Float32(0.0)
            for kp in cutlass.range(n_my // X6_KP):
                if _x6c_group_live(live_halves, Int32(0), kp, True) != Int32(0):
                    acc_full = acc_consumer.wait_and_advance()
                    tDt = tmem_thr_copy.partition_S(
                        cute.zipped_divide(acc_base[(None, None, None, acc_full.index)], epi_tiler)
                    )
                    for i in cutlass.range_constexpr(NCH0):
                        if i < nmine:
                            cute.copy(tmem_tiled_copy, tDt[None, None, c0 + i], racc_t)
                            for j in cutlass.range_constexpr(16):
                                main[i * 16 + j] = main[i * 16 + j] + racc_t[j]
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        acc_full.release()
            rbase = mt * X6C_BM + vcta * X6_BM + (warp_idx % 4) * 32
            lq = lane // 4
            cq = (lane % 4) * 4
            for st in cutlass.range_constexpr(4):
                g = rbase + st * 8 + lq
                amv[st] = Float32(0.0)
                if g < Mrows:
                    if _T(Int32, aMask, 16)[g] != 0:
                        amv[st] = Float32(1.0)
            for i in cutlass.range_constexpr(NCH0):
                col = bn * BNW + (c0 + i) * 16
                if i < nmine and col < Ncols:
                    for c in cutlass.range_constexpr(4):
                        cute.autovec_copy(
                            cute.local_tile(main, (4,), (i * 4 + c,)),
                            cute.local_tile(
                                sT, (4,), (wb // 4 + lane * 4 + (c ^ ((lane // 2) % 4)),)
                            ),
                        )
                    cute.arch.sync_warp()
                    cute.autovec_copy(
                        cute.local_tile(_T(Float32, aBias, 16), (4,), ((col + cq) // 4,)), b4
                    )
                    for st in cutlass.range_constexpr(4):
                        rr = st * 8 + lq
                        g = rbase + rr
                        cute.autovec_copy(
                            cute.local_tile(
                                sT, (4,), (wb // 4 + rr * 4 + ((cq // 4) ^ ((rr // 2) % 4)),)
                            ),
                            x4,
                        )
                        if g < Mrows:
                            for e in cutlass.range_constexpr(4):
                                v4[e] = Float32(0.0)
                                if amv[st] != Float32(0.0):
                                    v4[e] = x4[e] + b4[e]
                                s4[e] = _silu(v4[e])
                                if wsav == 0:
                                    v4[e] = Float32(0.0)
                            cute.autovec_copy(
                                v4, cute.local_tile(fC, (4,), ((g * ldc + col + cq) // 4,))
                            )
                            _store_split4(s4, fPl, g * (3 * Ncols) + col + cq, Ncols)
                    cute.arch.sync_warp()
    tmem.relinquish_alloc_permit()
    pipeline.NamedBarrier(barrier_id=2, num_threads=576).arrive_and_wait()
    tmem.free(tmem_ptr)
    cute.arch.griddepcontrol_wait()


def _make_x6f1_host(BNW):
    NST = _x6f1_stages(BNW)

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aA: Int64,
        aB: Int64,
        aC: Int64,
        aBias: Int64,
        aMask: Int64,
        aPl: Int64,
        aGm: Int64,
        rowsA: Int32,
        colsA: Int32,
        rowsB: Int32,
        colsB: Int32,
        Mrows: Int32,
        Ncols: Int32,
        ka_t: Int32,
        kb_t: Int32,
        nkt: Int32,
        b_koff: Int32,
        ldc: Int32,
        mtl: Int32,
        ntl: Int32,
        npr: Int32,
        wsav: Int32,
        aZx: Int64,
        nZx: Int32,
        stream,
    ):
        mA = cute.make_tensor(
            cute.make_ptr(BFloat16, aA, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsA, colsA), stride=(colsA, 1)),
        )
        mB = cute.make_tensor(
            cute.make_ptr(BFloat16, aB, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsB, colsB), stride=(colsB, 1)),
        )
        tiler = (X6C_BM, BNW, X6_BK)
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (X6C_BM, BNW, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, tiler, BFloat16, 3 * NST)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, tiler, BFloat16, 3 * NST)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, cute.select(a_sl, mode=[0, 1, 2]), tiler, tiled_mma, vmnk.shape
        )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, cute.select(b_sl, mode=[0, 1, 2]), tiler, tiled_mma, vmnk.shape
        )
        _x6f1_kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b,
            tB,
            a_sl,
            b_sl,
            vmnk,
            aC,
            aBias,
            aMask,
            aPl,
            aGm,
            Mrows,
            Ncols,
            ka_t,
            kb_t,
            nkt,
            b_koff,
            ldc,
            ntl,
            mtl * ntl,
            wsav,
            aZx,
            nZx,
            BNW,
            NST,
            min(4, 512 // BNW),
        ).launch(
            grid=[2 * npr, 1, 1], block=[576, 1, 1], cluster=[2, 1, 1], stream=stream, use_pdl=True
        )

    return _host


def _x6f1_fn(BNW):
    return _get(
        ("x6f_f1", BNW), lambda: _make_x6f1_host(BNW), 7, [Int32(128)] * 15 + [Int64(0), Int32(0)]
    )


XC_ST = 3
XC_NT = 320


@cute.struct
class _XSStorage:
    ab_mbar: cute.struct.MemRange[cutlass.Int64, XC_ST * 2]
    cv_mbar: cute.struct.MemRange[cutlass.Int64, XC_ST * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def _x6s_kernel(
    tiled_mma: cute.TiledMma,
    tma_p: cute.CopyAtom,
    mP: cute.Tensor,
    tma_f: cute.CopyAtom,
    mF: cute.Tensor,
    a_sl: cute.ComposedLayout,
    b_sl: cute.ComposedLayout,
    f_sl: cute.ComposedLayout,
    aC: Int64,
    aBias: Int64,
    aMask: Int64,
    aGm: Int64,
    aPl: Int64,
    Mrows: Int32,
    ka_t: Int32,
    kb_t: Int32,
    nkt: Int32,
    b_koff: Int32,
    ldc: Int32,
    ldp: Int32,
    wsav: Int32,
    tan_tile: Int32,
    EPI: cutlass.Constexpr,
    FOLD: cutlass.Constexpr,
    COMB: cutlass.Constexpr,
    COAL: cutlass.Constexpr,
    CVT: cutlass.Constexpr,
):
    """CVT 1: A arrives as fp32 (split on chip), B as planes; CVT 2: A as planes, B as fp32."""
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidy, bidx, bidz = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(_XSStorage)
    sA = smem.allocate_tensor(
        element_type=BFloat16, layout=a_sl.outer, byte_alignment=1024, swizzle=a_sl.inner
    )
    sB = smem.allocate_tensor(
        element_type=BFloat16, layout=b_sl.outer, byte_alignment=1024, swizzle=b_sl.inner
    )
    sF = smem.allocate_tensor(
        element_type=Float32, layout=f_sl.outer, byte_alignment=1024, swizzle=f_sl.inner
    )
    smem.allocate_tensor(Float32, cute.make_layout(8 * 32 * 32 if COAL else 4), byte_alignment=16)
    tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=XC_NT)
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar, allocator_warp_id=0
    )

    tx_bytes = 3 * cute.size_in_bytes(
        BFloat16, cute.select(b_sl if CVT == 1 else a_sl, mode=[0, 1, 2])
    ) + cute.size_in_bytes(Float32, cute.select(f_sl, mode=[0, 1, 2]))
    ab_pipe = pipeline.PipelineTmaUmma.create(
        num_stages=XC_ST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=tx_bytes,
        barrier_storage=storage.ab_mbar.data_ptr(),
    )
    ab_producer, ab_consumer = ab_pipe.make_participants()
    ab_tw = ab_pipe.make_consumer()
    cv_producer, cv_consumer = pipeline.PipelineAsyncUmma.create(
        num_stages=XC_ST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        barrier_storage=storage.cv_mbar.data_ptr(),
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=2,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
        barrier_storage=storage.acc_mbar.data_ptr(),
    ).make_participants()

    kt0 = Int32(0)
    n_my = nkt
    a_kt0 = kt0
    b_kt0 = kt0 + b_koff
    if bidx == tan_tile:
        b_kt0 = kt0
    bn = bidy
    fb = bidz
    kh = Int32(0)
    if const_expr(FOLD):
        if const_expr(FOLD == 2):
            fb = bidz // 2
            kh = bidz - 2 * fb
        a_kt0 = fb * (HD // X6_BK) + kh * nkt
        b_kt0 = kh * nkt
        bn = (fb // 4) * 2
        if fb % 4 != 0:
            bn = bn + 1
    p_kt0 = a_kt0
    p_kn = ka_t
    f_kt0 = b_kt0
    if const_expr(CVT == 1):
        p_kt0 = b_kt0
        p_kn = kb_t
        f_kt0 = a_kt0

    thr_mma = tiled_mma.get_slice(0)
    gP = cute.local_tile(mP, X6_TILER, (bidx, bn, None), proj=(None, 1, 1))
    gF = cute.local_tile(mF, X6_TILER, (bidx, bn, None), proj=(1, None, 1))
    tCgP = thr_mma.partition_B(gP)
    tCgF = thr_mma.partition_A(gF)
    sPT = sB
    sPC = sA
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(X6_TILER[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 if COMB else 4))
    tPsP, tPgP = cpasync.tma_partition(
        tma_p, 0, cute.make_layout(1), cute.group_modes(sPT, 0, 3), cute.group_modes(tCgP, 0, 3)
    )
    tFsF, tFgF = cpasync.tma_partition(
        tma_f, 0, cute.make_layout(1), cute.group_modes(sF, 0, 3), cute.group_modes(tCgF, 0, 3)
    )

    tmem.allocate(256 if COMB else 512)
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    acc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

    if warp_idx == 9:
        cpasync.prefetch_descriptor(tma_p)
        cpasync.prefetch_descriptor(tma_f)
        for kt in cutlass.range(XC_ST, n_my):
            cute.prefetch(tma_f, tFgF[(None, f_kt0 + kt)])
        st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, XC_ST)
        for j in cutlass.range_constexpr(XC_ST):
            if j < n_my:
                ab_pipe.producer_acquire(st)
                cute.copy(
                    tma_f,
                    tFgF[(None, f_kt0 + j)],
                    tFsF[(None, j)],
                    tma_bar_ptr=ab_pipe.producer_get_barrier(st),
                )
            st.advance()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        st0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, XC_ST)
        for j in cutlass.range_constexpr(XC_ST):
            if j < n_my:
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tma_p,
                        tPgP[(None, p * p_kn + p_kt0 + j)],
                        tPsP[(None, j * 3 + p)],
                        tma_bar_ptr=ab_pipe.producer_get_barrier(st0),
                    )
            st0.advance()
        for kt in cutlass.range(XC_ST, n_my):
            ab_pipe.producer_acquire(st)
            bar = ab_pipe.producer_get_barrier(st)
            cute.copy(tma_f, tFgF[(None, f_kt0 + kt)], tFsF[(None, st.index)], tma_bar_ptr=bar)
            for p in cutlass.range_constexpr(3):
                cute.copy(
                    tma_p,
                    tPgP[(None, p * p_kn + p_kt0 + kt)],
                    tPsP[(None, st.index * 3 + p)],
                    tma_bar_ptr=bar,
                )
            st.advance()
        ab_pipe.producer_tail(st)
    else:
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    if warp_idx == 9:
        pass
    elif warp_idx == 8:
        for kp in cutlass.range(n_my // X6_KP):
            acc_empty = acc_producer.acquire_and_advance()
            accH = acc_base[(None, None, None, acc_empty.index if COMB else acc_empty.index * 2)]
            accC = accH if COMB else acc_base[(None, None, None, acc_empty.index * 2 + 1)]
            for sub in cutlass.range_constexpr(X6_KP):
                ab_full = ab_consumer.wait_and_advance()
                cv_full = cv_consumer.wait_and_advance()
                for kb in cutlass.range_constexpr(X6_BK // 16):
                    for pq in cutlass.range_constexpr(6):
                        pa = X6_PAIRS[pq][0]
                        pb = X6_PAIRS[pq][1]
                        if const_expr(pq == 5):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0)
                            cute.gemm(
                                tiled_mma,
                                accH,
                                tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                accH,
                            )
                        else:
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, sub > 0 or kb > 0 or pq > 0)
                            cute.gemm(
                                tiled_mma,
                                accC,
                                tCrA[(None, None, kb, ab_full.index * 3 + pa)],
                                tCrB[(None, None, kb, ab_full.index * 3 + pb)],
                                accC,
                            )
                ab_full.release()
                cv_full.release()
            acc_empty.commit()
        acc_producer.tail()
    elif warp_idx < 8:
        acc0 = acc_base[(None, None, None, 0)]
        epi_tiler = ((cute.size(acc0, mode=[0, 0]), cute.size(acc0, mode=[0, 1]) // X6_SUB),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx % 128)
        gCt = cute.make_tensor(
            cute.make_ptr(Float32, aC, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((X6_BM, X6_BN), stride=(X6_BN, 1)),
        )
        tDgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gCt), epi_tiler))
        racc_t = cute.make_rmem_tensor(tDgC[None, None, 0].shape, Float32)
        main = cute.make_rmem_tensor(cute.make_layout(X6_BN // 2), Float32)
        for j in cutlass.range_constexpr(X6_BN // 2):
            main[j] = Float32(0.0)
        half_n = warp_idx // 4
        cvt_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
        )
        cvt_copy = cute.make_cotiled_copy(
            cvt_atom, cute.make_layout((256, 8), stride=(8, 1)), sPC[(None, None, None, 0)].layout
        )
        thr_cvt = cvt_copy.get_slice(tidx)
        tXsF = thr_cvt.partition_S(sF)
        tXsP = thr_cvt.partition_D(sPC)
        nsl = [None] * (cute.rank(tXsF) - 1)
        rF = cute.make_rmem_tensor(tXsF[tuple(nsl + [0])].shape, Float32)
        rP = cute.make_rmem_tensor(tXsF[tuple(nsl + [0])].shape, BFloat16)
        npro = Int32(0)
        for kt in cutlass.range(n_my):
            f_full = ab_tw.wait_and_advance()
            c_empty = cv_producer.acquire_and_advance()
            cute.autovec_copy(tXsF[tuple(nsl + [f_full.index])], rF)
            xv = rF.load()
            hv = _bf16_hi_vec(xv)
            rP.store(hv)
            cute.autovec_copy(rP, tXsP[tuple(nsl + [c_empty.index * 3])])
            r1 = xv - hv.to(Float32)
            mv = r1.to(BFloat16)
            rP.store(mv)
            cute.autovec_copy(rP, tXsP[tuple(nsl + [c_empty.index * 3 + 1])])
            rP.store((r1 - mv.to(Float32)).to(BFloat16))
            cute.autovec_copy(rP, tXsP[tuple(nsl + [c_empty.index * 3 + 2])])
            cute.arch.fence_proxy("async.shared", space="cta")
            c_empty.commit()
            if kt % X6_KP == X6_KP - 1 and kt >= 2 * X6_KP - 1:
                acc_full = acc_consumer.wait_and_advance()
                for h in cutlass.range_constexpr(1 if COMB else 2):
                    tDt = tmem_thr_copy.partition_S(
                        cute.zipped_divide(
                            acc_base[
                                (
                                    None,
                                    None,
                                    None,
                                    acc_full.index + h if COMB else acc_full.index * 2 + h,
                                )
                            ],
                            epi_tiler,
                        )
                    )
                    for i in cutlass.range_constexpr(X6_SUB // 2):
                        chunk = 2 * i + half_n
                        cute.copy(tmem_tiled_copy, tDt[None, None, chunk], racc_t)
                        for j in cutlass.range_constexpr(32):
                            main[i * 32 + j] = main[i * 32 + j] + racc_t[j]
                cute.arch.fence_view_async_tmem_load()
                acc_full.release()
                npro = npro + 1
        for kp in cutlass.range(npro, n_my // X6_KP):
            acc_full = acc_consumer.wait_and_advance()
            for h in cutlass.range_constexpr(1 if COMB else 2):
                tDt = tmem_thr_copy.partition_S(
                    cute.zipped_divide(
                        acc_base[
                            (
                                None,
                                None,
                                None,
                                acc_full.index + h if COMB else acc_full.index * 2 + h,
                            )
                        ],
                        epi_tiler,
                    )
                )
                for i in cutlass.range_constexpr(X6_SUB // 2):
                    chunk = 2 * i + half_n
                    cute.copy(tmem_tiled_copy, tDt[None, None, chunk], racc_t)
                    for j in cutlass.range_constexpr(32):
                        main[i * 32 + j] = main[i * 32 + j] + racc_t[j]
            cute.arch.fence_view_async_tmem_load()
            acc_full.release()
        cv_producer.tail()
        racc = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        rv = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        rb = cute.make_rmem_tensor(cute.make_layout(32), BFloat16)
        row = bidx * X6_BM + (tidx % 128)
        if row < Mrows:
            for i in cutlass.range_constexpr(X6_SUB // 2):
                chunk = 2 * i + half_n
                for j in cutlass.range_constexpr(32):
                    racc[j] = main[i * 32 + j]
                zoff = Int32(0)
                _x6_epilogue(
                    racc,
                    rv,
                    rb,
                    row,
                    bn * X6_BN + chunk * 32,
                    fb * NB + chunk * 32 + kh * Mrows * ldc,
                    aC,
                    aBias,
                    aMask,
                    aPl,
                    Mrows,
                    ldc,
                    ldp,
                    zoff,
                    wsav,
                    EPI,
                )
    tmem.relinquish_alloc_permit()
    pipeline.NamedBarrier(barrier_id=2, num_threads=XC_NT).arrive_and_wait()
    tmem.free(tmem_ptr)
    cute.arch.griddepcontrol_wait()


def _make_x6s_host(EPI, FOLD, COMB, COAL, CVT):
    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aA: Int64,
        aB: Int64,
        aC: Int64,
        aBias: Int64,
        aMask: Int64,
        aGm: Int64,
        aPl: Int64,
        rowsA: Int32,
        colsA: Int32,
        rowsB: Int32,
        colsB: Int32,
        Mrows: Int32,
        ka_t: Int32,
        kb_t: Int32,
        nkt: Int32,
        b_koff: Int32,
        ldc: Int32,
        ldp: Int32,
        gx: Int32,
        gy: Int32,
        gz: Int32,
        wsav: Int32,
        tan_tile: Int32,
        stream,
    ):
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (X6_BM, X6_BN, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, X6_TILER, BFloat16, 3 * XC_ST)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, X6_TILER, BFloat16, 3 * XC_ST)
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        mF = cute.make_tensor(
            cute.make_ptr(Float32, aA, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsA, colsA), stride=(colsA, 1)),
        )
        mPl = cute.make_tensor(
            cute.make_ptr(BFloat16, aB, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((rowsB, colsB), stride=(colsB, 1)),
        )
        f_sl = sm100_utils.make_smem_layout_a(tiled_mma, X6_TILER, Float32, XC_ST)
        tma_f, tF = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, mF, cute.select(f_sl, mode=[0, 1, 2]), X6_TILER, tiled_mma
        )
        tma_p, tP = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mPl, cute.select(b_sl, mode=[0, 1, 2]), X6_TILER, tiled_mma
        )
        _x6s_kernel(
            tiled_mma,
            tma_p,
            tP,
            tma_f,
            tF,
            a_sl,
            b_sl,
            f_sl,
            aC,
            aBias,
            aMask,
            aGm,
            aPl,
            Mrows,
            ka_t,
            kb_t,
            nkt,
            b_koff,
            ldc,
            ldp,
            wsav,
            tan_tile,
            EPI,
            FOLD,
            COMB,
            COAL,
            CVT,
        ).launch(grid=[gy, gx, gz], block=[XC_NT, 1, 1], stream=stream, use_pdl=True)

    return _host


@cute.jit
def _store_split8(x: cute.Tensor, dst: cute.Tensor, base: Int32, plane: Int32):
    """Split the 8 fp32 values of x into bf16 hi / mid / lo and store them at dst[base + p plane + (0..7)] (16 B)."""
    h8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    xv = x.load()
    hv = _bf16_hi_vec(xv)
    h8.store(hv)
    cute.autovec_copy(h8, cute.local_tile(dst, (8,), (base // 8,)))
    r1 = xv - hv.to(Float32)
    mv = r1.to(BFloat16)
    h8.store(mv)
    cute.autovec_copy(h8, cute.local_tile(dst, (8,), ((base + plane) // 8,)))
    r2 = r1 - mv.to(Float32)
    h8.store(r2.to(BFloat16))
    cute.autovec_copy(h8, cute.local_tile(dst, (8,), ((base + 2 * plane) // 8,)))


@cute.jit
def _wsplit_body(
    aSrc: Int64,
    aDst: Int64,
    R: Int32,
    K: Int32,
    bidx: Int32,
    tidx: Int32,
    NT: cutlass.Constexpr,
    NG: cutlass.Constexpr,
    NSUM: cutlass.Constexpr = 1,
):
    """Block = NT threads x NG groups of 8 consecutive fp32 of the rows (all loads issued first); each group split into bf16 planes [hi | mid | lo] with 16-byte stores."""
    fS = _T(Float32, aSrc, 16)
    fD = _T(BFloat16, aDst, 16)
    K8 = K // 8
    x = cute.make_rmem_tensor(cute.make_layout(8 * NG), Float32)
    y = cute.make_rmem_tensor(cute.make_layout(8 * NG if NSUM > 1 else 8), Float32)
    for j in cutlass.range_constexpr(NG):
        idx = (bidx * NG + j) * NT + tidx
        if idx < R * K8:
            cute.autovec_copy(cute.local_tile(fS, (8,), (idx,)), cute.local_tile(x, (8,), (j,)))
            if const_expr(NSUM > 1):
                cute.autovec_copy(
                    cute.local_tile(fS, (8,), (R * K8 + idx,)), cute.local_tile(y, (8,), (j,))
                )
    if const_expr(NSUM > 1):
        for j in cutlass.range_constexpr(8 * NG):
            x[j] = x[j] + y[j]
    for j in cutlass.range_constexpr(NG):
        idx = (bidx * NG + j) * NT + tidx
        if idx < R * K8:
            r = idx // K8
            q = idx - r * K8
            _store_split8(cute.local_tile(x, (8,), (j,)), fD, r * (3 * K) + 8 * q, K)


@cute.jit
def _wtsplit_body(
    aW0: Int64,
    aW1: Int64,
    aW2: Int64,
    aW3: Int64,
    aDst: Int64,
    aCen: Int64,
    aWid: Int64,
    aEnv: Int64,
    aQ: Int64,
    bidx: Int32,
    tidx: Int32,
):
    fD = _T(BFloat16, aDst, 16)
    if bidx == 0:
        fCen = _T(Float32, aCen, 16)
        fWid = _T(Float32, aWid, 16)
        fQ = _T(Float32, aQ, 16)
        w64 = Float64(fWid[tidx])
        fQ[tidx] = Float32(Float64(LOG2E) / (Float64(2.0) * w64 * w64))
        if tidx < 32:
            lane = tidx
            for g in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    m0 = g * NB + lane + 32 * k
                    c = fCen[m0]
                    w = fWid[m0]
                    lo = -cute.arch.warp_reduction_max(-(c - Float32(WSUP) * w))
                    hi = cute.arch.warp_reduction_max(c + Float32(WSUP) * w)
                    if lane == 0:
                        fQ[2 * NB + 2 * (g * 4 + k)] = lo
                        fQ[2 * NB + 2 * (g * 4 + k) + 1] = hi
        if tidx < 2:
            fQ[2 * NB + 16 + tidx] = _env_hinv(_T(Float32, aEnv, 16)[3 * tidx])
    sel = bidx // 64
    idx = (bidx % 64) * 256 + tidx
    m = idx // 128
    j4 = idx % 128
    aW = aW0
    if sel == 1:
        aW = aW1
    elif sel == 2:
        aW = aW2
    elif sel == 3:
        aW = aW3
    fW = _T(Float32, aW, 16)
    x = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(4):
        x[e] = fW[(4 * j4 + e) * NB + m]
    _store_split4(x, fD, (sel * NB + m) * (3 * HD) + 4 * j4, HD)


@cute.kernel
def _wprep_kernel(
    aWpf: Int64,
    aWpc: Int64,
    aW2: Int64,
    aW2c: Int64,
    aWn: Int64,
    aWnc: Int64,
    nbw: Int32,
    nb2: Int32,
    D: cutlass.Constexpr,
    WSUM: cutlass.Constexpr,
):
    """Weight-only (cached with the prep / fold, launched without PDL on a fresh-weights call): the W' bf16 planes (embedding_readout_in's B, the WSUM fold partials added in order), the w_post2 planes (embedding_readout_out's B) and the w_node planes (embedding_node_linear's B: the dn columns only under the cached T_an table)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if bidx < nbw:
        _wsplit_body(aWpf, aWpc, HD2, KF, bidx, tidx, 128, WP_NG if WSUM > 1 else MOM_NG, WSUM)
    elif bidx < nbw + nb2:
        _wsplit_body(aW2, aW2c, D, HD2, bidx - nbw, tidx, 128, MOM_NG)
    else:
        _wsplit_rows(
            aWn + Int64(D * 4), aWnc, D, D, 2 * D, 3 * D, bidx - nbw - nb2, tidx, 128, MOM_NG
        )


def _make_wprep_host(D, WSUM):
    nbw = HD2 * KF // (8 * 128 * (WP_NG if WSUM > 1 else MOM_NG))
    nb2, nbn = _msplit_blocks(D)

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aWpf: Int64,
        aWpc: Int64,
        aW2: Int64,
        aW2c: Int64,
        aWn: Int64,
        aWnc: Int64,
        stream,
    ):
        _wprep_kernel(aWpf, aWpc, aW2, aW2c, aWn, aWnc, nbw, nb2, D, WSUM).launch(
            grid=[nbw + nb2 + nbn, 1, 1], block=[128, 1, 1], stream=stream
        )

    return _host


def _wn_half_blocks(D: int, nt: int, DN: bool = False) -> int:
    """CTAs (nt threads x WN_NG groups of 8 fp32) splitting one row half of w_node (D / 2 rows x 2 D, or (DN) only the dn columns [D, 2 D)) into planes."""
    return -(-(D // 2) * (D if DN else 2 * D) // (8 * nt * WN_NG))


@cute.jit
def _wsplit_rows(
    aSrc: Int64,
    aDst: Int64,
    R: Int32,
    K: Int32,
    sld: Int32,
    dld: Int32,
    bidx: Int32,
    tidx: Int32,
    NT: cutlass.Constexpr,
    NG: cutlass.Constexpr,
):
    """_wsplit_body for strided rows: rows r < R of K fp32 at aSrc + r sld -> bf16 [hi | mid | lo] planes at aDst + r dld (plane stride K)."""
    fS = _T(Float32, aSrc, 16)
    fD = _T(BFloat16, aDst, 16)
    K8 = K // 8
    x = cute.make_rmem_tensor(cute.make_layout(8 * NG), Float32)
    for j in cutlass.range_constexpr(NG):
        idx = (bidx * NG + j) * NT + tidx
        if idx < R * K8:
            r = idx // K8
            q = idx - r * K8
            cute.autovec_copy(
                cute.local_tile(fS, (8,), ((r * sld + 8 * q) // 8,)), cute.local_tile(x, (8,), (j,))
            )
    for j in cutlass.range_constexpr(NG):
        idx = (bidx * NG + j) * NT + tidx
        if idx < R * K8:
            r = idx // K8
            q = idx - r * K8
            _store_split8(cute.local_tile(x, (8,), (j,)), fD, r * dld + 8 * q, K)


WN_NG = 4


@cute.jit
def _wn_half_split(
    aWn: Int64,
    aWnc: Int64,
    half: cutlass.Constexpr,
    b: Int32,
    tidx: Int32,
    D: cutlass.Constexpr,
    NT: cutlass.Constexpr,
):
    """w_node rows [half D / 2, (half + 1) D / 2) -> their bf16 hi / mid / lo planes (input -> workspace only: no predecessor of this call touches either, so these CTAs run without the grid-dependency wait)."""
    _wsplit_rows(
        aWn + Int64((half * (D // 2) * (2 * D) + D) * 4),
        aWnc + Int64(half * (D // 2) * (3 * D) * 2),
        D // 2,
        D,
        2 * D,
        3 * D,
        b,
        tidx,
        NT,
        WN_NG,
    )


@cute.kernel
def _act1_kernel(
    aP: Int64,
    aBias: Int64,
    aAm: Int64,
    aH: Int64,
    aPl: Int64,
    aWn: Int64,
    aWnc: Int64,
    M: Int32,
    wsav: Int32,
    KS1: cutlass.Constexpr,
    NSP: cutlass.Constexpr,
    D: cutlass.Constexpr,
    RPC: cutlass.Constexpr = 1,
):
    """CTAs [0, NSP): (wait-free) w_node rows [0, D / 2) plane split, overlapping embedding_readout_in."""
    q, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    if bid < NSP:
        cute.arch.griddepcontrol_launch_dependents()
        _wn_half_split(aWn, aWnc, 0, bid, q, D, HD2 // 4)
    else:
        if const_expr(RPC == 2):
            _act1_row2(aP, aBias, aAm, aH, aPl, M, wsav, (bid - NSP) * 2, q, KS1)
        else:
            _act1_row(aP, aBias, aAm, aH, aPl, M, wsav, bid - NSP, q, KS1)
    cute.arch.griddepcontrol_wait()


@cute.jit
def _act1_row2(
    aP: Int64,
    aBias: Int64,
    aAm: Int64,
    aH: Int64,
    aPl: Int64,
    M: Int32,
    wsav: Int32,
    row0: Int32,
    q: Int32,
    KS1: cutlass.Constexpr,
):
    """Two adjacent rows per CTA; load every partial for both rows before either row's arithmetic (slab 0 = h_pre, slabs z >= 1 = the workspace, as _act1_row)."""
    fP = _T(Float32, aP, 16)
    fB = _T(Float32, aBias, 16)
    fH = _T(Float32, aH, 16)
    fPl = _T(BFloat16, aPl, 16)
    pv = cute.make_rmem_tensor(cute.make_layout(8 * KS1), Float32)
    v = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    s = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    bb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    am0 = _T(Int32, aAm, 16)[row0] != 0
    am1 = _T(Int32, aAm, 16)[row0 + 1] != 0
    cute.autovec_copy(cute.local_tile(fB, (4,), (q,)), bb)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    for r in cutlass.range_constexpr(2):
        cute.autovec_copy(
            cute.local_tile(fH, (4,), ((row0 + r) * (HD2 // 4) + q,)),
            cute.local_tile(pv, (4,), (r * KS1,)),
        )
        for z in cutlass.range_constexpr(1, KS1):
            cute.autovec_copy(
                cute.local_tile(fP, (4,), (((z - 1) * M + row0 + r) * (HD2 // 4) + q,)),
                cute.local_tile(pv, (4,), (r * KS1 + z,)),
            )
    for r in cutlass.range_constexpr(2):
        am = am0
        if const_expr(r == 1):
            am = am1
        row = row0 + r
        for e in cutlass.range_constexpr(4):
            v[e] = Float32(0.0)
        if am:
            for e in cutlass.range_constexpr(4):
                v[e] = pv[(r * KS1) * 4 + e]
            for z in cutlass.range_constexpr(1, KS1):
                for e in cutlass.range_constexpr(4):
                    v[e] = v[e] + pv[(r * KS1 + z) * 4 + e]
            for e in cutlass.range_constexpr(4):
                v[e] = v[e] + bb[e]
        if wsav != 0:
            cute.autovec_copy(v, cute.local_tile(fH, (4,), (row * (HD2 // 4) + q,)))
        for e in cutlass.range_constexpr(4):
            s[e] = _silu(v[e])
        _store_split4(s, fPl, row * (3 * HD2) + 4 * q, HD2)


@cute.jit
def _act1_row(
    aP: Int64,
    aBias: Int64,
    aAm: Int64,
    aH: Int64,
    aPl: Int64,
    M: Int32,
    wsav: Int32,
    row: Int32,
    q: Int32,
    KS1: cutlass.Constexpr,
):
    fP = _T(Float32, aP, 16)
    fB = _T(Float32, aBias, 16)
    fH = _T(Float32, aH, 16)
    fPl = _T(BFloat16, aPl, 16)
    v = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    u = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    s = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    bb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    am = _T(Int32, aAm, 16)[row] != 0
    cute.autovec_copy(cute.local_tile(fB, (4,), (q,)), bb)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    for e in cutlass.range_constexpr(4):
        v[e] = Float32(0.0)
    if am:
        cute.autovec_copy(cute.local_tile(fH, (4,), (row * (HD2 // 4) + q,)), v)
        for z in cutlass.range_constexpr(1, KS1):
            cute.autovec_copy(cute.local_tile(fP, (4,), (((z - 1) * M + row) * (HD2 // 4) + q,)), u)
            for e in cutlass.range_constexpr(4):
                v[e] = v[e] + u[e]
        for e in cutlass.range_constexpr(4):
            v[e] = v[e] + bb[e]
    for e in cutlass.range_constexpr(4):
        s[e] = Float32(0.0)
        if wsav != 0:
            s[e] = v[e]
    if wsav != 0:
        cute.autovec_copy(s, cute.local_tile(fH, (4,), (row * (HD2 // 4) + q,)))
    for e in cutlass.range_constexpr(4):
        s[e] = _silu(v[e])
    _store_split4(s, fPl, row * (3 * HD2) + 4 * q, HD2)


def _make_act1_host(KS1, D, WNL, DN=False, RPC=1):
    nsp = _wn_half_blocks(D, HD2 // 4, DN) if WNL else 0

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aP: Int64,
        aBias: Int64,
        aAm: Int64,
        aH: Int64,
        aPl: Int64,
        aWn: Int64,
        aWnc: Int64,
        M: Int32,
        wsav: Int32,
        stream,
    ):
        _act1_kernel(aP, aBias, aAm, aH, aPl, aWn, aWnc, M, wsav, KS1, nsp, D, RPC).launch(
            grid=[M // RPC + nsp, 1, 1], block=[HD2 // 4, 1, 1], stream=stream, use_pdl=True
        )

    return _host


@cute.jit
def _uvec_body(
    aWcs: Int64,
    aWc: Int64,
    aBc: Int64,
    aGc: Int64,
    aWs: Int64,
    aBs: Int64,
    aGs: Int64,
    aU: Int64,
    bidx: Int32,
    tidx: Int32,
    D: cutlass.Constexpr,
    WPB: cutlass.Constexpr,
):
    fWcs = _T(Float32, aWcs, 16)
    fWc = _T(Float32, aWc, 16)
    fBc = _T(Float32, aBc, 16)
    fGc = _T(Float32, aGc, 16)
    fWs = _T(Float32, aWs, 16)
    fBs = _T(Float32, aBs, 16)
    fGs = _T(Float32, aGs, 16)
    fU = _T(Float32, aU, 16)
    lane = tidx % 32
    n = bidx * WPB + tidx // 32
    D4 = D // 4
    w1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    w2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    a = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    b = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    g = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    s0 = Float32(0.0)
    s1 = Float32(0.0)
    s2 = Float32(0.0)
    s3 = Float32(0.0)
    for c in cutlass.range_constexpr(D // 128):
        q = c * 32 + lane
        cute.autovec_copy(cute.local_tile(fWcs, (4,), (n * 2 * D4 + q,)), w1)
        cute.autovec_copy(cute.local_tile(fWcs, (4,), (n * 2 * D4 + D4 + q,)), w2)
        cute.autovec_copy(cute.local_tile(fGc, (4,), (q,)), g)
        cute.autovec_copy(cute.local_tile(fWc, (4,), (q,)), a)
        cute.autovec_copy(cute.local_tile(fBc, (4,), (q,)), b)
        for e in cutlass.range_constexpr(4):
            s0 = s0 + w1[e] * (g[e] * a[e])
            s1 = s1 + w1[e] * (g[e] * b[e])
        cute.autovec_copy(cute.local_tile(fGs, (4,), (q,)), g)
        cute.autovec_copy(cute.local_tile(fWs, (4,), (q,)), a)
        cute.autovec_copy(cute.local_tile(fBs, (4,), (q,)), b)
        for e in cutlass.range_constexpr(4):
            s2 = s2 + w2[e] * (g[e] * a[e])
            s3 = s3 + w2[e] * (g[e] * b[e])
    s0 = cute.arch.warp_reduction_sum(s0)
    s1 = cute.arch.warp_reduction_sum(s1)
    s2 = cute.arch.warp_reduction_sum(s2)
    s3 = cute.arch.warp_reduction_sum(s3)
    if lane == 0:
        fU[n] = s0
        fU[D + n] = s1
        fU[2 * D + n] = s2
        fU[3 * D + n] = s3


@cute.jit
def _cs_pre(
    fU: cute.Tensor,
    q: Int32,
    D4: cutlass.Constexpr,
    r_c: Float32,
    cq: Float32,
    r_s: Float32,
    sp: Float32,
    t0: cute.Tensor,
    t1: cute.Tensor,
    t2: cute.Tensor,
    out: cute.Tensor,
):
    """cs_pre[4q .. 4q + 3] = r_c (c u0 + u1) + r_s (s u2 + u3)."""
    cute.autovec_copy(cute.local_tile(fU, (4,), (q,)), t0)
    cute.autovec_copy(cute.local_tile(fU, (4,), (D4 + q,)), t1)
    cute.autovec_copy(cute.local_tile(fU, (4,), (2 * D4 + q,)), t2)
    cute.autovec_copy(cute.local_tile(fU, (4,), (3 * D4 + q,)), out)
    for e in cutlass.range_constexpr(4):
        out[e] = r_c * (cq * t0[e] + t1[e]) + r_s * (sp * t2[e] + out[e])


def _prep_ranges(D):
    """Latency-bound blocks first (fp64 envelope table, transposed readout planes, u vectors), then the bandwidth-bound w_post1 plane split (w_post2 / w_node are split by the moments launch's extra CTAs)."""
    b1 = (2 * (ENV_NI + 1) + ENV_TPB - 1) // ENV_TPB
    b2 = b1 + 256
    return b1, b2, b2 + HD2 * 8 * HD // 8 // (256 * (WS_PER // 2))


@cute.kernel
def _prep_kernel(
    aW1: Int64,
    aW1c: Int64,
    aW2: Int64,
    aW2c: Int64,
    aWn: Int64,
    aWnc: Int64,
    aWo0: Int64,
    aWm0: Int64,
    aWo1: Int64,
    aWm1: Int64,
    aWbc: Int64,
    aCen: Int64,
    aWid: Int64,
    aQ: Int64,
    aEnv: Int64,
    aTab: Int64,
    aWcs: Int64,
    aWc: Int64,
    aBc: Int64,
    aGc: Int64,
    aWs: Int64,
    aBs: Int64,
    aGs: Int64,
    aU: Int64,
    aWat: Int64,
    aGat: Int64,
    aAnc: Int64,
    eps: Float32,
    D: cutlass.Constexpr,
    EDF: cutlass.Constexpr,
):
    b1, b2, b3 = _prep_ranges(D)
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if bidx < b1:
        if const_expr(EDF):
            _envtab_df_body(aEnv, aTab, bidx, tidx)
        else:
            _envtab_body(aEnv, aTab, bidx, tidx)
    elif bidx < b2:
        _wtsplit_body(aWo0, aWm0, aWo1, aWm1, aWbc, aCen, aWid, aEnv, aQ, bidx - b1, tidx)
    else:
        _wsplit_body(aW1, aW1c, HD2, 8 * HD, bidx - b2, tidx, 256, WS_PER // 2)
    cute.arch.griddepcontrol_wait()


def _make_prep_host(D, W1S, EDF):
    nb = _prep_ranges(D)[-1] if W1S else _prep_ranges(D)[1]

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aW1: Int64,
        aW1c: Int64,
        aW2: Int64,
        aW2c: Int64,
        aWn: Int64,
        aWnc: Int64,
        aWo0: Int64,
        aWm0: Int64,
        aWo1: Int64,
        aWm1: Int64,
        aWbc: Int64,
        aCen: Int64,
        aWid: Int64,
        aQ: Int64,
        aEnv: Int64,
        aTab: Int64,
        aWcs: Int64,
        aWc: Int64,
        aBc: Int64,
        aGc: Int64,
        aWs: Int64,
        aBs: Int64,
        aGs: Int64,
        aU: Int64,
        aWat: Int64,
        aGat: Int64,
        aAnc: Int64,
        eps: Float32,
        stream,
    ):
        _prep_kernel(
            aW1,
            aW1c,
            aW2,
            aW2c,
            aWn,
            aWnc,
            aWo0,
            aWm0,
            aWo1,
            aWm1,
            aWbc,
            aCen,
            aWid,
            aQ,
            aEnv,
            aTab,
            aWcs,
            aWc,
            aBc,
            aGc,
            aWs,
            aBs,
            aGs,
            aU,
            aWat,
            aGat,
            aAnc,
            eps,
            D,
            EDF,
        ).launch(grid=[nb, 1, 1], block=[256, 1, 1], stream=stream)

    return _host


ROW_NARROW = False
ROW_MAX_CH = 6


def _row_cfg(d: int, narrow=None):
    k = d // 128
    if ROW_NARROW if narrow is None else narrow:
        w = 1
        while k % w != 0 or k // w > ROW_MAX_CH:
            w += 1
        return k // w, 32 * w
    ch = 1
    while k // ch > 8 and k % (2 * ch) == 0:
        ch *= 2
    return ch, 32 * (k // ch)


@cute.jit
def _ld4(f: cute.Tensor, idx: Int32, r: cute.Tensor, c: cutlass.Constexpr):
    cute.autovec_copy(cute.local_tile(f, (4,), (idx,)), cute.local_tile(r, (4,), (c,)))


@cute.jit
def _st4(r: cute.Tensor, c: cutlass.Constexpr, f: cute.Tensor, idx: Int32):
    cute.autovec_copy(cute.local_tile(r, (4,), (c,)), cute.local_tile(f, (4,), (idx,)))


@cute.jit
def _rsum(sRed: cute.Tensor, slot: cutlass.Constexpr, NW: cutlass.Constexpr) -> Float32:
    t = sRed[slot * 32]
    for w in cutlass.range_constexpr(1, NW):
        t = t + sRed[slot * 32 + w]
    return t


@cute.kernel
def _row1_kernel(
    aP2: Int64,
    aP2o: Int64,
    aWat: Int64,
    aZ: Int64,
    aGat: Int64,
    aGd: Int64,
    aAm: Int64,
    aNin: Int64,
    aSid: Int64,
    aCh: Int64,
    aSp: Int64,
    aWc: Int64,
    aBc: Int64,
    aWs: Int64,
    aBs: Int64,
    aRcs: Int64,
    aU: Int64,
    aGcs: Int64,
    aDsid: Int64,
    aWds: Int64,
    aCst: Int64,
    aWn: Int64,
    aWnc: Int64,
    M: Int32,
    S: Int32,
    eps: Float32,
    wsav: Int32,
    D: cutlass.Constexpr,
    KS2: cutlass.Constexpr,
    BMT: cutlass.Constexpr,
    NSP: cutlass.Constexpr,
):
    """CTAs [0, NSP): (wait-free) w_node rows [D / 2, D) plane split, overlapping embedding_readout_out."""
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    if bid < NSP:
        cute.arch.griddepcontrol_launch_dependents()
        _wn_half_split(aWn, aWnc, 1, bid, tidx, D, _row_cfg(D)[1])
    else:
        _row1_body(
            aP2,
            aP2o,
            aWat,
            aZ,
            aGat,
            aGd,
            aAm,
            aNin,
            aSid,
            aCh,
            aSp,
            aWc,
            aBc,
            aWs,
            aBs,
            aRcs,
            aU,
            aGcs,
            aDsid,
            aWds,
            aCst,
            M,
            S,
            eps,
            wsav,
            bid - NSP,
            tidx,
            D,
            KS2,
            BMT,
        )
    cute.arch.griddepcontrol_wait()


@cute.jit
def _row1_body(
    aP2: Int64,
    aP2o: Int64,
    aWat: Int64,
    aZ: Int64,
    aGat: Int64,
    aGd: Int64,
    aAm: Int64,
    aNin: Int64,
    aSid: Int64,
    aCh: Int64,
    aSp: Int64,
    aWc: Int64,
    aBc: Int64,
    aWs: Int64,
    aBs: Int64,
    aRcs: Int64,
    aU: Int64,
    aGcs: Int64,
    aDsid: Int64,
    aWds: Int64,
    aCst: Int64,
    M: Int32,
    S: Int32,
    eps: Float32,
    wsav: Int32,
    row: Int32,
    tidx: Int32,
    D: cutlass.Constexpr,
    KS2: cutlass.Constexpr,
    BMT: cutlass.Constexpr,
):
    """p2_pre (sum of embedding_readout_out's split-K partials), nin planes = [rms(w_atom[Z]) g_atom | rms(silu(p2_pre)) g_disp] am."""
    CH, NT_ = _row_cfg(D)
    NW = NT_ // 32
    D4 = D // 4
    fP2 = _T(Float32, aP2, 16)
    fP2o = _T(Float32, aP2o, 16)
    fGd = _T(Float32, aGd, 16)
    fNin = _T(BFloat16, aNin, 16)
    is_row = row < M
    gd = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
    if is_row:
        Int32(_T(Int64, aZ, 8)[row])
        for c in cutlass.range_constexpr(CH):
            q = c * NT_ + tidx
            _ld4(fGd, q, gd, c)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    nrow = (M + BMT - 1) // BMT * BMT
    if row >= M and row < nrow:
        zb = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
        for e in cutlass.range_constexpr(4):
            zb[e] = BFloat16(0.0)
        for c in cutlass.range_constexpr(CH):
            q = c * NT_ + tidx
            for p in cutlass.range_constexpr(3):
                cute.autovec_copy(
                    zb, cute.local_tile(fNin, (4,), ((row * (3 * D) + p * D) // 4 + q,))
                )
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(Float32, cute.make_layout(64), byte_alignment=16)
    lane = tidx % 32
    warp = tidx // 32
    is_smp = row >= nrow
    v = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
    t4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t3 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    fU = _T(Float32, aU, 16)
    fGcs = _T(Float32, aGcs, 16)
    fWds = _T(Float32, aWds, 16)
    fCst = _T(Float32, aCst, 16)
    amv = Int32(0)
    sidr = row - nrow
    ds = Int32(0)
    s0 = Float32(0.0)
    s1 = Float32(0.0)
    if is_row:
        amv = _T(Int32, aAm, 16)[row]
        for c in cutlass.range_constexpr(CH):
            q = c * NT_ + tidx
            _ld4(fP2o, row * D4 + q, v, c)
            for zz in cutlass.range_constexpr(1, KS2):
                cute.autovec_copy(cute.local_tile(fP2, (4,), (((zz - 1) * M + row) * D4 + q,)), t4)
                for e in cutlass.range_constexpr(4):
                    v[4 * c + e] = v[4 * c + e] + t4[e]
            if const_expr(KS2 > 1):
                if wsav != 0:
                    _st4(v, c, fP2o, row * D4 + q)
            for e in cutlass.range_constexpr(4):
                a = _silu(v[4 * c + e])
                v[4 * c + e] = a
                s0 = s0 + a * a
    elif is_smp:
        cq = _T(Float32, aCh, 16)[sidr]
        sp = _T(Float32, aSp, 16)[sidr]
        if sp == Float32(0.0):
            sp = Float32(SPIN_ZERO)
        r_c = _T(Float32, aRcs, 8)[sidr * 2]
        r_s = _T(Float32, aRcs, 8)[sidr * 2 + 1]
        ds = _T(Int32, aDsid, 16)[sidr]
        for c in cutlass.range_constexpr(CH):
            q = c * NT_ + tidx
            _cs_pre(fU, q, D4, r_c, cq, r_s, sp, t0, t1, t2, t3)
            for e in cutlass.range_constexpr(4):
                a = _silu(t3[e])
                v[4 * c + e] = a
                s0 = s0 + a * a
    s0 = cute.arch.warp_reduction_sum(s0)
    s1 = cute.arch.warp_reduction_sum(s1)
    if lane == 0:
        sRed[warp] = s0
        sRed[32 + warp] = s1
    cute.arch.sync_threads()
    r0 = cute.math.rsqrt(_rsum(sRed, 0, NW) / Float32(D) + eps)
    if is_row:
        am = amv != 0
        for c in cutlass.range_constexpr(CH):
            q = c * NT_ + tidx
            for e in cutlass.range_constexpr(4):
                t4[e] = Float32(0.0)
                if am:
                    t4[e] = v[4 * c + e] * r0 * gd[4 * c + e]
            _store_split4(t4, fNin, row * (3 * D) + 4 * q, D)
    elif is_smp:
        for c in cutlass.range_constexpr(CH):
            q = c * NT_ + tidx
            cute.autovec_copy(cute.local_tile(fGcs, (4,), (q,)), t0)
            cute.autovec_copy(cute.local_tile(fWds, (4,), (ds * D4 + q,)), t2)
            for e in cutlass.range_constexpr(4):
                t1[e] = v[4 * c + e] * r0 * t0[e] + t2[e]
            _st4(t1, 0, fCst, sidr * D4 + q)


def _make_row1_host(D, KS2, BMT, WNL, DN=False):
    _, nt = _row_cfg(D)
    nsp = _wn_half_blocks(D, nt, DN) if WNL else 0

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aP2: Int64,
        aP2o: Int64,
        aWat: Int64,
        aZ: Int64,
        aGat: Int64,
        aGd: Int64,
        aAm: Int64,
        aNin: Int64,
        aSid: Int64,
        aCh: Int64,
        aSp: Int64,
        aWc: Int64,
        aBc: Int64,
        aWs: Int64,
        aBs: Int64,
        aRcs: Int64,
        aU: Int64,
        aGcs: Int64,
        aDsid: Int64,
        aWds: Int64,
        aCst: Int64,
        aWn: Int64,
        aWnc: Int64,
        M: Int32,
        S: Int32,
        eps: Float32,
        wsav: Int32,
        stream,
    ):
        nrow = (M + BMT - 1) // BMT * BMT
        _row1_kernel(
            aP2,
            aP2o,
            aWat,
            aZ,
            aGat,
            aGd,
            aAm,
            aNin,
            aSid,
            aCh,
            aSp,
            aWc,
            aBc,
            aWs,
            aBs,
            aRcs,
            aU,
            aGcs,
            aDsid,
            aWds,
            aCst,
            aWn,
            aWnc,
            M,
            S,
            eps,
            wsav,
            D,
            KS2,
            BMT,
            nsp,
        ).launch(grid=[nsp + nrow + S, 1, 1], block=[nt, 1, 1], stream=stream, use_pdl=True)

    return _host


@cute.jit
def _cst_gather_body(
    fCst: cute.Tensor, s: Int32, cs: cute.Tensor, tidx: Int32, D: cutlass.Constexpr
):
    """Gather one in-bounds prefix-table row without introducing caller bindings at a runtime branch join."""
    CH, NT_ = _row_cfg(D)
    D4 = D // 4
    for c in cutlass.range_constexpr(CH):
        q = c * NT_ + tidx
        _ld4(fCst, s * D4 + q, cs, c)


@cute.jit
def _csl_stream_body(
    aU: Int64,
    aCh: Int64,
    aSp: Int64,
    aDsid: Int64,
    aWch: Int64,
    aBch: Int64,
    aWsp: Int64,
    aBsp: Int64,
    aGcs: Int64,
    aWds: Int64,
    s: Int32,
    eps: Float32,
    tidx: Int32,
    sRed: cute.Tensor,
    cs: cute.Tensor,
    D: cutlass.Constexpr,
):
    """One CTA's direct charge/spin row, from call inputs and cached weight-only U; all temporaries local."""
    CH, NT_ = _row_cfg(D)
    NW = NT_ // 32
    D4 = D // 4
    lane = tidx % 32
    warp = tidx // 32
    fWds = _T(Float32, aWds, 16)
    t0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    fU = _T(Float32, aU, 16)
    cq = _T(Float32, aCh, 16)[s]
    sp = _T(Float32, aSp, 16)[s]
    dsl = _T(Int32, aDsid, 16)[s]
    if sp == Float32(0.0):
        sp = Float32(SPIN_ZERO)
    s_c = Float32(0.0)
    s_s = Float32(0.0)
    for c in cutlass.range_constexpr(CH):
        q = c * NT_ + tidx
        _ld4(_T(Float32, aWch, 16), q, t0, 0)
        _ld4(_T(Float32, aBch, 16), q, t1, 0)
        for e in cutlass.range_constexpr(4):
            tqc = cq * t0[e] + t1[e]
            s_c = s_c + tqc * tqc
        _ld4(_T(Float32, aWsp, 16), q, t0, 0)
        _ld4(_T(Float32, aBsp, 16), q, t1, 0)
        for e in cutlass.range_constexpr(4):
            tqs = sp * t0[e] + t1[e]
            s_s = s_s + tqs * tqs
    s_c = cute.arch.warp_reduction_sum(s_c)
    s_s = cute.arch.warp_reduction_sum(s_s)
    if lane == 0:
        sRed[warp] = s_c
        sRed[32 + warp] = s_s
    cute.arch.sync_threads()
    r_c = Float32(1.0) / cute.math.sqrt(_rsum(sRed, 0, NW) / Float32(D) + eps)
    r_s = Float32(1.0) / cute.math.sqrt(_rsum(sRed, 1, NW) / Float32(D) + eps)
    ssc = Float32(0.0)
    t3 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for c in cutlass.range_constexpr(CH):
        q = c * NT_ + tidx
        _cs_pre(fU, q, D4, r_c, cq, r_s, sp, t0, t1, t2, t3)
        for e in cutlass.range_constexpr(4):
            acs = _silu(t3[e])
            cs[4 * c + e] = acs
            ssc = ssc + acs * acs
    ssc = cute.arch.warp_reduction_sum(ssc)
    if lane == 0:
        sRed[64 + warp] = ssc
    cute.arch.sync_threads()
    rn = Float32(1.0) / cute.math.sqrt(_rsum(sRed, 2, NW) / Float32(D) + eps)
    for c in cutlass.range_constexpr(CH):
        q = c * NT_ + tidx
        _ld4(_T(Float32, aGcs, 16), q, t0, 0)
        _ld4(fWds, dsl * D4 + q, t1, 0)
        for e in cutlass.range_constexpr(4):
            cs[4 * c + e] = cs[4 * c + e] * rn * t0[e] + t1[e]


@cute.kernel
def _final_kernel(
    aP3: Int64,
    aP3o: Int64,
    aU: Int64,
    aWc: Int64,
    aBc: Int64,
    aWs: Int64,
    aBs: Int64,
    aCh: Int64,
    aSp: Int64,
    aDsid: Int64,
    aSid: Int64,
    aAm: Int64,
    aWds: Int64,
    aGn: Int64,
    aGcs: Int64,
    aGin: Int64,
    aX0: Int64,
    aXn: Int64,
    aXe: Int64,
    aZ: Int64,
    aTan: Int64,
    aSsq: Int64,
    aWch: Int64,
    aBch: Int64,
    aWsp: Int64,
    aBsp: Int64,
    M: Int32,
    M3: Int32,
    toff: Int32,
    eps: Float32,
    hp: Int32,
    xs: Int32,
    D: cutlass.Constexpr,
    KS3: cutlass.Constexpr,
    TC: cutlass.Constexpr,
    NSQ: cutlass.Constexpr,
    CSL: cutlass.Constexpr,
):
    """node_pre (sum of embedding_node_linear's split-K partials; NSQ > 0: embedding_node_linear ran on the un-normalized silu(p2_pre) g_disp planes and the row's rms factor r_dn = 1 / sqrt(sum of embedding_readout_out's NSQ tile sums of squares / D + eps) is applied here, the same linear map), node = rms(silu(node_pre)) g_node, cs = rms(silu(r_c (c u0 + u1) + r_s (s u2 + u3))) g_cs, x0 = ((node + w_ds[dataset_id[sid]]) + cs) am, xn0 = rms(x0) g_in0 (bf16 and fp32)."""
    CH, NT_ = _row_cfg(D, ROW_NARROW and not CSL)
    NW = NT_ // 32
    D4 = D // 4
    fP3 = _T(Float32, aP3, 16)
    fP3o = _T(Float32, aP3o, 16)
    fCst = _T(Float32, aTan, 16)
    fGn = _T(Float32, aGn, 16)
    fGin = _T(Float32, aGin, 16)
    fWds = _T(Float32, aWds, 16)
    fX0 = _T(Float32, aX0, 16)
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    gn = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
    for c in cutlass.range_constexpr(CH):
        _ld4(fGn, c * NT_ + tidx, gn, c)
    am = _T(Int32, aAm, 16)[row] != 0
    s = _T(Int32, aSid, 16)[row]
    if s < 0:
        s = Int32(0)
    if const_expr(CSL):
        if not am:
            s = Int32(0)
    zt = Int32(0)
    tc = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
    zt = Int32(_T(Int64, aZ, 8)[row])
    if zt < 0 or zt >= ZMAX:
        zt = Int32(0)
    if const_expr(TC):
        for c in cutlass.range_constexpr(CH):
            _ld4(_T(Float32, aBc, 16), zt * D4 + c * NT_ + tidx, tc, c)
    lane = tidx % 32
    warp = tidx // 32
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(Float32, cute.make_layout(3 * 32), byte_alignment=16)
    v = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
    cs = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
    t0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    t2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    xb = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
    if const_expr(CSL):
        wc = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        bc = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        wsp = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        bsp = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        u0 = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        u1 = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        u2 = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        u3 = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        gcs = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        wds = cute.make_rmem_tensor(cute.make_layout(4 * CH), Float32)
        fU = _T(Float32, aU, 16)
        cq = _T(Float32, aCh, 16)[s]
        sp = _T(Float32, aSp, 16)[s]
        dsl = _T(Int32, aDsid, 16)[s]
        for c in cutlass.range_constexpr(CH):
            q = c * NT_ + tidx
            _ld4(_T(Float32, aWch, 16), q, wc, c)
            _ld4(_T(Float32, aBch, 16), q, bc, c)
            _ld4(_T(Float32, aWsp, 16), q, wsp, c)
            _ld4(_T(Float32, aBsp, 16), q, bsp, c)
            _ld4(fU, q, u0, c)
            _ld4(fU, D4 + q, u1, c)
            _ld4(fU, 2 * D4 + q, u2, c)
            _ld4(fU, 3 * D4 + q, u3, c)
            _ld4(_T(Float32, aGcs, 16), q, gcs, c)
        for c in cutlass.range_constexpr(CH):
            _ld4(fWds, dsl * D4 + c * NT_ + tidx, wds, c)
        if sp == Float32(0.0):
            sp = Float32(SPIN_ZERO)
        s_c = Float32(0.0)
        s_s = Float32(0.0)
        for i in cutlass.range_constexpr(4 * CH):
            tqc = cq * wc[i] + bc[i]
            s_c = s_c + tqc * tqc
        for i in cutlass.range_constexpr(4 * CH):
            tqs = sp * wsp[i] + bsp[i]
            s_s = s_s + tqs * tqs
        s_c = cute.arch.warp_reduction_sum(s_c)
        s_s = cute.arch.warp_reduction_sum(s_s)
        if lane == 0:
            sRed[warp] = s_c
            sRed[32 + warp] = s_s
        cute.arch.sync_threads()
        r_c = cute.math.rsqrt(_rsum(sRed, 0, NW) / Float32(D) + eps)
        r_s = cute.math.rsqrt(_rsum(sRed, 1, NW) / Float32(D) + eps)
        ssc = Float32(0.0)
        for i in cutlass.range_constexpr(4 * CH):
            acs = _silu(r_c * (cq * u0[i] + u1[i]) + r_s * (sp * u2[i] + u3[i]))
            cs[i] = acs
            ssc = ssc + acs * acs
        ssc = cute.arch.warp_reduction_sum(ssc)
        if lane == 0:
            sRed[64 + warp] = ssc
        cute.arch.sync_threads()
        rn = cute.math.rsqrt(_rsum(sRed, 2, NW) / Float32(D) + eps)
        for i in cutlass.range_constexpr(4 * CH):
            cs[i] = cs[i] * rn * gcs[i] + wds[i]
    if const_expr(not CSL):
        if s >= M:
            _csl_stream_body(
                aU, aCh, aSp, aDsid, aWch, aBch, aWsp, aBsp, aGcs, aWds, s, eps, tidx, sRed, cs, D
            )
    cute.arch.griddepcontrol_wait()
    if const_expr(not CSL):
        if s < M and am:
            _cst_gather_body(fCst, s, cs, tidx, D)
        if not am:
            for i in cutlass.range_constexpr(4 * CH):
                cs[i] = Float32(0.0)
    _T(Int32, aDsid, 16)[s]
    r_dn = Float32(1.0)
    if const_expr(NSQ > 0):
        fSq = _T(Float32, aSsq, 16)
        sq = fSq[row]
        for nt in cutlass.range_constexpr(1, NSQ):
            sq = sq + fSq[nt * M + row]
        r_dn = cute.math.rsqrt(sq / Float32(D) + eps)
    r_nd = Float32(0.0)
    q = Int32(0)
    for ph in range(2):
        a0 = Float32(0.0)
        b0 = Float32(0.0)
        if ph == 0:
            for c in cutlass.range_constexpr(CH):
                q = c * NT_ + tidx
                _ld4(fP3o, row * D4 + q, v, c)
                for zz in cutlass.range_constexpr(1, KS3):
                    cute.autovec_copy(
                        cute.local_tile(fP3, (4,), (((zz - 1) * M3 + row) * D4 + q,)), t0
                    )
                    for e in cutlass.range_constexpr(4):
                        v[4 * c + e] = v[4 * c + e] + t0[e]
                if const_expr(NSQ > 0):
                    for e in cutlass.range_constexpr(4):
                        v[4 * c + e] = v[4 * c + e] * r_dn
                for e in cutlass.range_constexpr(4):
                    if am:
                        v[4 * c + e] = v[4 * c + e] + tc[4 * c + e]
                if hp != 0:
                    _st4(v, c, fP3o, row * D4 + q)
            for i in cutlass.range_constexpr(4 * CH):
                a = _silu(v[i])
                v[i] = a
                b0 = b0 + a * a
            b0 = cute.arch.warp_reduction_sum(b0)
            if lane == 0:
                sRed[warp] = b0
        else:
            for c in cutlass.range_constexpr(CH):
                q = c * NT_ + tidx
                for e in cutlass.range_constexpr(4):
                    nd = v[4 * c + e] * r_nd * gn[4 * c + e]
                    xv = nd + cs[4 * c + e]
                    if not am:
                        xv = Float32(0.0)
                    v[4 * c + e] = xv
                    a0 = a0 + xv * xv
                _st4(v, c, fX0, row * D4 + q)
                _ld4(fGin, q, cs, c)
            a0 = cute.arch.warp_reduction_sum(a0)
            if lane == 0:
                sRed[32 + warp] = a0
        cute.arch.sync_threads()
        if ph == 0:
            r_nd = cute.math.rsqrt(_rsum(sRed, 0, NW) / Float32(D) + eps)
    r_x = cute.math.rsqrt(_rsum(sRed, 1, NW) / Float32(D) + eps)
    for c in cutlass.range_constexpr(CH):
        q = c * NT_ + tidx
        for e in cutlass.range_constexpr(4):
            t1[e] = v[4 * c + e] * r_x * cs[4 * c + e]
            if not am:
                t1[e] = Float32(0.0)
        for e in cutlass.range_constexpr(4):
            t2[e] = Float32(0.0)
            if hp == 1:
                t2[e] = t1[e]
                t1[e] = Float32(0.0)
        if xs == 0:
            cute.autovec_copy(t2, cute.local_tile(_T(Float32, aXe, 16), (4,), (row * D4 + q,)))
        xb.store(t1.load().to(BFloat16))
        cute.autovec_copy(xb, cute.local_tile(_T(BFloat16, aXn, 16), (4,), (row * D4 + q,)))
    cute.arch.griddepcontrol_wait()


def _make_final_host(D, KS3, CAP, TC=False, NSQ=0, CSL=False):
    _, nt = _row_cfg(D, ROW_NARROW and not CSL)

    @cute.jit
    def _host(
        anchor: cute.Tensor,
        aP3: Int64,
        aP3o: Int64,
        aU: Int64,
        aWc: Int64,
        aBc: Int64,
        aWs: Int64,
        aBs: Int64,
        aCh: Int64,
        aSp: Int64,
        aDsid: Int64,
        aSid: Int64,
        aAm: Int64,
        aWds: Int64,
        aGn: Int64,
        aGcs: Int64,
        aGin: Int64,
        aX0: Int64,
        aXn: Int64,
        aXe: Int64,
        aZ: Int64,
        aTan: Int64,
        aSsq: Int64,
        aWch: Int64,
        aBch: Int64,
        aWsp: Int64,
        aBsp: Int64,
        M: Int32,
        M3: Int32,
        toff: Int32,
        eps: Float32,
        hp: Int32,
        xs: Int32,
        stream,
    ):
        _final_kernel(
            aP3,
            aP3o,
            aU,
            aWc,
            aBc,
            aWs,
            aBs,
            aCh,
            aSp,
            aDsid,
            aSid,
            aAm,
            aWds,
            aGn,
            aGcs,
            aGin,
            aX0,
            aXn,
            aXe,
            aZ,
            aTan,
            aSsq,
            aWch,
            aBch,
            aWsp,
            aBsp,
            M,
            M3,
            toff,
            eps,
            hp,
            xs,
            D,
            KS3,
            TC,
            NSQ,
            CSL,
        ).launch(
            grid=[M, 1, 1],
            block=[nt, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=(
                0
                if (ROW_NARROW and not CSL)
                else (
                    2048 // nt
                    if (FINAL_FULL and _row_cfg(D)[0] == 1 and not CSL)
                    else max(1, 65536 // (48 * nt))
                )
                if CAP
                else 0
            ),
        )

    return _host


_COMPILED = {}


def _fake():
    return make_fake_tensor(Float32, (cute.sym_int(),), stride=(1,), assumed_align=16)


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _get(key, maker, nargs_i64, scalars):
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(
            maker(),
            _fake(),
            *([Int64(0)] * nargs_i64),
            *scalars,
            _stream(),
            options="--enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


MOM_MIN_BLOCKS = 6
MOM_W1_RPS = 11
MOM_W1_MINB = 5
MOM_W2_RPS = 8
COAL_MIN_M = 16
F12_CONS = 1.0
F3_CONS_NARROW = 1.0
F3_CONS = 8.0
MOM_SPLIT_M = 512
FOLD_CHIP_MAX_M = 1024
ENV_DF_MAX_M = 1024
FOLD_FULL_M = 128
WN_LATE_MAX_M = 1024
X6_PERSIST_TILES = SM_COUNT
PLANE_CACHE = True


def _pick6(m: int, n: int, k: int) -> int:
    """Split-K factor of a six_term GEMM: minimise waves x (k-tiles per CTA + fill / epilogue) on 148 SMs (1 CTA / SM); a split costs the consumer's partial reduction."""
    ctas = -(-m // X6_BM) * (n // X6_BN)
    kt = k // X6_BK
    best = None
    for ks in (1, 2, 4, 8, 16):
        if kt % ks or (kt // ks) % X6_KP or (ks > 1 and kt // ks < 2 * X6_KP):
            continue
        cost = -(-ctas * ks // SM_COUNT) * (kt // ks + 4) + (
            (1.0 + 0.25 * ks + ctas * ks / float(SM_COUNT)) if ks > 1 else 0.0
        )
        if best is None or cost < best[0] - 1e-9:
            best = (cost, ks)
    return best[1]


def _pick_direct(
    mt: int, n: int, k: int, cons: float = 1.0, live: bool = False, unev: bool = False
):
    """One-wave direct grid (N tile width BN in {128, 64}, split-K KS dividing the k-tiles): minimise the per-CTA k-loop (operand bytes at ~100 GB/s per SM vs MMA issue time per 32-k tile) + the partial slab store + the consumers' partial reduction."""
    kt = k // X6_BK
    best = None
    for bn in (128, 64):
        if n % bn:
            continue
        nt = n // bn
        for ks in range(1, kt + 1):
            if live:
                if ks > 4:
                    continue
                kpc = -(-kt // ks)
                kpc += kpc % X6_KP
            elif unev and kt % ks:
                if ks > 4 or kt // X6_KP < ks:
                    continue
                kpc = -(-(kt // X6_KP) // ks) * X6_KP
            else:
                if kt % ks or (kt // ks) % X6_KP:
                    continue
                kpc = kt // ks
            ctas = mt * nt * ks
            if ctas > X6_PERSIST_TILES:
                continue
            tk = max((X6_BM * X6_BK * 6 + bn * X6_BK * 6) / 1.0e5, 12 * (bn // 2) / 1900.0)
            cost = (
                kpc * tk
                + X6_BM * bn * 4 / 1.0e5
                + 1.0
                + (cons * ks * mt * X6_BM * n * 4 / (SM_COUNT * 1.0e5) if ks > 1 else 0.0)
            )
            if best is None or cost < best[0] - 1e-9:
                best = (cost, ks, bn)
    return None if best is None else (best[1], best[2])


def _pick_pair(mt: int, mtp: int, n: int, k: int):
    """Choose split-K and whether a multi-wave readout should use persistent 2-CTA 256x128 pair tiles."""
    ks = _pick6(mt * X6_BM, n, k)
    tiles = mt * (n // X6_BN) * ks
    if tiles <= X6_PERSIST_TILES:
        return ks, False
    ks2 = _pick6(mtp * X6C_BM, n, k)
    tiles2 = 2 * mtp * (n // X6_BN) * ks2
    if -(-tiles2 // X6_PERSIST_TILES) <= -(-tiles // X6_PERSIST_TILES):
        return ks2, True
    return ks, False


SKF = True
SKF_GROUP_US = 1.05
SKF_BW = 6.0e12
SKF_MAX_KS = 3
SKF_BN64 = 1.4
SKF_SPAN = 0.75


def _sk_fill(mtp: int, m: int, n: int, k: int, ks_d: int, bn_d: int):
    """(KS, pairs) of a 2-CTA 256 x 128 static Stream-K grid (64-k promotion groups over all SM pairs, exact contributor bound KS <= SKF_MAX_KS) whose interval is at most SKF_SPAN of the one-wave direct grid's per-CTA groups (split ks_d, tile width bn_d); among those, the least interval x group time + partial slabs beyond slab 0 (slab 0 is the consumer's output buffer)."""
    if n % X6_BN or k % 64:
        return None
    gdir = (k // 64) / ks_d * (bn_d / X6_BN) * (SKF_BN64 if bn_d < X6_BN else 1.0)
    tiles = mtp * (n // X6_BN)
    ng = k // 64
    total = tiles * ng
    best = None
    for npr in range(1, NPAIRS + 1):
        span = -(-total // npr)
        if -(-total // span) != npr:
            continue
        ks = max((t * ng + ng - 1) // span - (t * ng) // span + 1 for t in range(tiles))
        if ks > SKF_MAX_KS or span > SKF_SPAN * gdir:
            continue
        t = span * SKF_GROUP_US + (ks - 1) * m * n * 6.0 / SKF_BW * 1e6
        if best is None or t < best[0] - 1e-9:
            best = (t, ks, npr)
    return None if best is None else best[1:]


def _x6s_fn(EPI, FOLD, COMB, COAL, CVT):
    return _get(
        ("x6s", EPI, FOLD, COMB, COAL, CVT),
        lambda: _make_x6s_host(EPI, FOLD, COMB, COAL, CVT),
        7,
        [Int32(128)] * 11 + [Int32(1)] * 5,
    )


F1_CLUS_MT1 = (4, 2, 64)
HYB_SKIP_D = (2048,)
MOM_SPLIT8_MAX_M = 256
MOM_PAD = 18 * 1024
CSL_MAX_M = SM_COUNT
HYB = True
CLUS_MIN_BN = 64
CLUS_MAX_MT = 4
CLUS_MAX = None


def _x6k_fn(EPIK, KS, KSKIP, COMB, KPK, PD, BNK, NSQ, BMK=128):
    return _get(
        ("x6k", EPIK, KS, KSKIP, COMB, KPK, PD, BNK, NSQ, EPIK in X6K_LATE, BMK),
        lambda: _make_x6k_host(EPIK, KS, KSKIP, COMB, KPK, PD, BNK, NSQ, BMK),
        13,
        [Int32(128)] * 9 + [Int32(1)] * 3 + [Float32(1e-6)],
    )


def _pick_clus(mt: int, n: int, kt: int, narrow: bool = False):
    """Cluster split-K (portable cluster <= 8 CTAs) and tile width: least per-CTA MMA work (k-tiles x width) within one 148-CTA wave; ties keep the wider tile (fewer promotions)."""
    best = None
    for bn in (CLUS_MIN_BN, 128):
        for ks in (8, 4, 2, 1):
            if n % bn or kt % ks or mt * (n // bn) * ks > X6_PERSIST_TILES:
                continue
            if mt * (n // bn) > CLUS_MAX[ks]:
                continue
            cost = (kt // ks) * (bn + (0 if narrow else 8))
            if best is None or cost < best[0]:
                best = (cost, ks, (2 if (kt // ks) % 2 == 0 else 1), bn)
    return None if best is None else best[1:]


def _x6_fn(EPI, KS, KSKIP, FOLD, COMB=False, COAL=False, BN=128, NSQ=0, UNEV=False):
    return _get(
        ("x6", EPI, KS, KSKIP, FOLD, COMB, COAL, BN, NSQ, UNEV),
        lambda: _make_x6_host(EPI, KS, KSKIP, FOLD, COMB, COAL, BN, NSQ, UNEV),
        8,
        [Int32(128)] * 11 + [Int32(1)] * 5 + [Float32(1e-6)],
    )


def _x6p_fn(KS, KSKIP, COMB=False, COAL=False):
    return _get(
        ("x6p", KS, KSKIP, COMB, COAL),
        lambda: _make_x6p_host(KS, KSKIP, COMB, COAL),
        8,
        [Int32(128)] * 11 + [Int32(1)] * 5 + [Float32(1e-6)],
    )


def _x6c_fn(KS, KSKIP, COMB, BN=X6_BN, CLAMP=True):
    return _get(
        ("x6c", KS, KSKIP, COMB, BN, CLAMP),
        lambda: _make_x6c_host(KS, KSKIP, COMB, True, BN, CLAMP),
        5,
        [Int32(128)] * 15,
    )


def _x6_readout_fn(KS, KSKIP, COMB, logical_tiles, COAL, NSQ=0, UNEV=False):
    """F1-F3 only: persist when the logical 128x128 split-K grid exceeds one 148-CTA B300 wave."""
    if logical_tiles > X6_PERSIST_TILES:
        if not (not UNEV):
            raise AssertionError
        return _x6p_fn(KS, KSKIP, COMB, COAL)
    return _x6_fn(0, KS, KSKIP, False, COMB, COAL, 128, NSQ, UNEV)


class _Plan:
    def __init__(self, dev, p, n, d, c, sraw, hp, wide=False):
        self.wide = bool(wide)
        global CLUS_MAX
        if CLUS_MAX is None:
            CLUS_MAX = {k: utils.HardwareInfo().get_max_active_clusters(k) for k in (8, 4, 2, 1)}
        m = p * n
        self.m, self.d = m, d
        f32, bf = torch.float32, torch.bfloat16
        mt = -(-m // X6_BM)
        mtp = -(-m // X6C_BM)
        self.mtp = mtp
        xt = 0 if TANC else 1
        self.ks1, self.c2_1 = _pick_pair(mt, mtp, HD2, KF)
        self.ks2, self.c2_2 = _pick_pair(mt, mtp, d, HD2)
        self.ks3, self.c2_3 = _pick_pair(mt + xt, mtp + xt, d, d)
        self.bn1 = self.bn2 = self.bn3 = X6_BN
        dk1 = _pick_direct(mt, HD2, KF, F12_CONS, F1_ANY_KS)
        if dk1 is not None and dk1[0] <= 8:
            self.ks1, self.bn1 = dk1
            self.c2_1 = False
        dk2 = _pick_direct(mt, d, HD2, F12_CONS, False, X6_UNEV)
        if dk2 is not None:
            self.ks2, self.bn2 = dk2
            self.c2_2 = False
        dk3 = _pick_direct(
            mt + xt,
            d,
            d,
            F3_CONS_NARROW if (d < 1024 and mt > CLUS_MAX_MT) else F3_CONS,
            False,
            X6_UNEV,
        )
        if dk3 is not None:
            self.ks3, self.bn3 = dk3
            self.c2_3 = False
        self.bnw2, self.ntl2 = _pick_fx(mtp, d)
        self.bnw3, self.ntl3 = _pick_fx(mtp, d)
        self.f2x = X6F_23 and self.c2_2 and _fx_ok(mtp, d, HD2, self.bnw2, self.ntl2)
        self.f3x = X6F_23 and self.c2_3 and TANC and _fx_ok(mtp, d, d, self.bnw3, self.ntl3)
        if self.f2x:
            self.ks2, self.c2_2 = 1, False
        if self.f3x:
            self.ks3, self.c2_3 = 1, False
        nar = mt <= 2 and d <= 1280
        c1 = _pick_clus(mt, HD2, KF // X6_BK, nar)
        if mt == 1:
            c1 = F1_CLUS_MT1
        c2 = _pick_clus(mt, d, HD2 // X6_BK, nar)
        self.bmk1 = 64 if m <= 128 else 128
        self.bmk2 = 64 if m <= 128 and -(-m // 64) * (d // 64) <= CLUS_MAX[4] else 128
        if self.bmk1 == 64:
            c1 = (4, 2, 64)
        if self.bmk2 == 64:
            c2 = (4, 2, 64)
        self.mt1 = -(-m // self.bmk1)
        self.mt2 = -(-m // self.bmk2)
        self.hyb = (
            HYB and TANC and mt <= CLUS_MAX_MT and d not in HYB_SKIP_D and None not in (c1, c2)
        )
        kp1 = kp2 = 1
        if self.hyb:
            (self.ks1, kp1, self.bn1), (self.ks2, kp2, self.bn2) = c1, c2
            self.c2_1 = self.c2_2 = False
        self.q1 = self.q2 = self.q3 = None
        if SKF and TANC and not self.hyb:
            if not self.c2_2:
                self.q2 = _sk_fill(mtp, m, d, HD2, self.ks2, self.bn2)
                if self.q2 is not None:
                    self.ks2, self.c2_2 = self.q2[0], True
            if not self.c2_3:
                self.q3 = _sk_fill(mtp, m, d, d, self.ks3, self.bn3)
                if self.q3 is not None:
                    self.ks3, self.c2_3 = self.q3[0], True
        self.bnw1, self.ntl1 = _pick_fx(mtp, HD2)
        self.f1x = (
            not self.hyb
            and self.c2_1
            and PLANE_CACHE
            and _fx_ok(mtp, HD2, KF, self.bnw1, self.ntl1)
        )
        if self.f1x:
            self.ks1, self.c2_1 = 1, False
            self.q1 = None
        self.f1n = False
        if F1N and not (self.hyb or self.f1x) and not self.c2_1 and PLANE_CACHE:
            nd = mt * (HD2 // self.bn1) * self.ks1
            cost_d = -(-nd // SM_COUNT) * self.bn1 * (KF // 64) / self.ks1
            best = None
            for bnw in F1N_BNW:
                ntl = -(-HD2 // bnw)
                if mtp * ntl > NPAIRS:
                    continue
                cost = bnw * (KF // 64)
                if best is None or cost < best[0]:
                    best = (cost, bnw, ntl)
            if best is not None and best[0] < F1N_RATIO * cost_d:
                self.f1n = True
                self.bnw1, self.ntl1 = best[1], best[2]
                self.ks1, self.c2_1 = 1, False
                self.q1 = None
        self.bmt = X6C_BM if self.c2_3 else X6_BM
        self.tb = -(-m // self.bmt) * self.bmt
        self.m3 = self.tb if TANC else self.tb + ZMAX
        self.dn = TANC
        self.onchip = m <= FOLD_CHIP_MAX_M
        edf = m <= ENV_DF_MAX_M
        self.fold_halves = self.onchip and m < FOLD_FULL_M
        self.wcls = (d, self.dn, self.onchip, self.fold_halves, edf)
        self._wspec = {
            "wbc": ((4 * NB, 3 * HD), bf),
            "tanc": ((ZMAX, d), f32) if TANC else None,
            "wpc": ((HD2, 3 * KF), bf),
            "w2c": ((d, 3 * HD2), bf),
            "wnc": ((d, 3 * d if self.dn else 3 * 2 * d), bf),
            "u": ((4, d), f32),
            "w1c": None if self.onchip else ((HD2, 3 * 8 * HD), bf),
            "q": ((2 * NB + 18,), f32),
            "wpf": ((2, HD2, KF), f32),
            "tab": ((2 * (ENV_NI + 1) * 4,), f32),
            "tabcoef": ((2 * (ENV_NI + 1) * 8,), f32),
        }
        if not (TANC):
            raise AssertionError(
                "the shared row buffers assume the cached T_an table (no weight planes in nc's tail tile)"
            )
        self.anc_off = self.tb * 3 * d * 2
        self.nc_zero = self.hyb and self.tb > m
        self._rspec = {
            "fc": ((m, 3 * KF), bf),
            "gflags": ((((2 * mtp + 3) // 4) * 4 + m,), torch.int32),
            "hc": ((m, 3 * HD2), bf),
            "nc": ((self.tb + X6_BM, 3 * d), bf),
            "p1": ((self.ks1, m, HD2), f32),
            "p2": ((self.ks2, m, d), f32) if self.ks2 > 1 else None,
            "p3": ((self.ks3, self.m3, d), f32),
        }
        self.dev = dev
        self.prep = _get(
            ("prep", d, not self.onchip, edf),
            lambda: _make_prep_host(d, not self.onchip, edf),
            27,
            [Float32(1e-6)],
        )
        self.fold = (
            _x6s_fn(3, 2 if self.fold_halves else 1, False, False, 1)
            if self.onchip
            else _x6_fn(3, 1, False, True)
        )
        coal = m >= COAL_MIN_M
        self.g1 = (
            _x6f1_fn(self.bnw1)
            if self.f1x
            else _x6f_fn(self.bnw1, True)
            if self.f1n
            else _x6c_fn(self.ks1, True, True, X6_BN, self.q1 is None)
            if self.c2_1
            else _x6_fn(0, self.ks1, True, False, True, coal, self.bn1)
            if self.bn1 != X6_BN
            else _x6_readout_fn(self.ks1, True, True, mt * (HD2 // X6_BN) * self.ks1, coal)
        )
        self.wnl = m <= WN_LATE_MAX_M and not PLANE_CACHE
        act_rpc = (
            2
            if (
                not self.hyb and (m > MOM_W1_RPS * SM_COUNT or (not self.c2_1 and m > 8 * SM_COUNT))
            )
            else 1
        )
        self.act1 = (
            _get(
                ("act1", self.ks1, d, self.wnl, self.dn, act_rpc),
                lambda: _make_act1_host(self.ks1, d, self.wnl, self.dn, act_rpc),
                7,
                [Int32(16), Int32(1)],
            )
            if not self.hyb
            else None
        )
        uev2 = (HD2 // X6_BK) % self.ks2 != 0
        uev3 = (d // X6_BK) % self.ks3 != 0
        self.g2 = (
            _x6f_fn(self.bnw2, False)
            if self.f2x
            else _x6c_fn(self.ks2, False, True, X6_BN, self.q2 is None)
            if self.c2_2
            else _x6_fn(0, self.ks2, False, False, True, coal, self.bn2, 0, uev2)
            if self.bn2 != X6_BN
            else _x6_readout_fn(self.ks2, False, True, mt * (d // X6_BN) * self.ks2, coal, 0, uev2)
        )
        self.f3scale = self.hyb and d <= 1024
        nsq3 = d // self.bn2 if self.f3scale else 0
        if not (not (self.f3scale and (mt + xt) * (d // X6_BN) * self.ks3 > X6_PERSIST_TILES)):
            raise AssertionError
        self.g3 = (
            _x6f_fn(self.bnw3, False)
            if self.f3x
            else _x6c_fn(self.ks3, False, True, X6_BN, self.q3 is None)
            if self.c2_3
            else _x6_fn(0, self.ks3, False, False, True, coal, self.bn3, nsq3, uev3)
            if self.bn3 != X6_BN
            else _x6_readout_fn(
                self.ks3, False, True, (mt + xt) * (d // X6_BN) * self.ks3, coal, nsq3, uev3
            )
        )
        if self.hyb:
            self._rspec["ssq"] = ((d // self.bn2, m), f32)
            self.g1 = _x6k_fn(1, self.ks1, True, True, kp1, d, self.bn1, 1, self.bmk1)
            self.g2 = _x6k_fn(2, self.ks2, False, True, kp2, d, self.bn2, 1, self.bmk2)
        self.envcoeff = _get(("envcoeff",), _make_envcoeff_host, 3, [])
        self.msplit = 1 if (not self.hyb and m > MOM_W2_RPS * SM_COUNT and not self.wide) else 4
        self.mwpr = 2 if (self.msplit == 1 and m <= MOM_W1_RPS * SM_COUNT) else 1
        mom_cap = m >= 1024
        wsum = 2 if self.fold_halves else 1
        wn_mom = not self.wnl and not PLANE_CACHE
        w2_mom = not PLANE_CACHE
        self.wprep = (
            _get(("wprep", d, wsum), lambda: _make_wprep_host(d, wsum), 6, [])
            if PLANE_CACHE
            else None
        )
        mtan = not TANC
        mpad = MOM_PAD if (self.hyb and self.bmk1 == 64 and m <= X6_PERSIST_TILES) else 0
        self.mom_first = _get(
            (
                "mom",
                self.msplit,
                d,
                mtan,
                mom_cap,
                wn_mom,
                wsum,
                w2_mom,
                "first",
                not PLANE_CACHE,
                self.hyb or CST_MOM,
                mpad,
                self.mwpr,
                self.wide,
            ),
            lambda: _make_mom_host(
                self.msplit,
                d,
                mtan,
                mom_cap,
                wn_mom,
                wsum,
                w2_mom,
                True,
                not PLANE_CACHE,
                self.hyb or CST_MOM,
                mpad,
                self.mwpr,
                self.wide,
            ),
            44,
            [Int32(16)] * 10 + [Float32(6.0), Float32(1e-6), Int32(1)],
        )
        self.uprep = (
            _get(("uprep", d), lambda: _make_uprep_host(d), 8, [])
            if (d > CU_MAX_D or self.hyb)
            else None
        )
        self.tanc_fn = (
            _get(("tanc", d), lambda: _make_tanc_host(d), 4, [Float32(1e-6)])
            if self._wspec["tanc"] is not None
            else None
        )
        self.wp = None
        self.row1 = (
            _get(
                ("row1", d, self.ks2, self.bmt, self.wnl, self.dn),
                lambda: _make_row1_host(d, self.ks2, self.bmt, self.wnl, self.dn),
                23,
                [Int32(16), Int32(16), Float32(1e-6), Int32(1)],
            )
            if not self.hyb
            else None
        )
        self.raw_prefix = min(sraw, m)
        self._rspec["rcs"] = ((self.raw_prefix, 2), f32)
        self._rspec["cstab"] = ((self.raw_prefix, d), f32)
        cap = m > 512
        tcf = self._wspec["tanc"] is not None
        nsq = 0 if self.f3scale else (d // self.bn2 if self.hyb else 0)
        self.csl = self.hyb and (m <= CSL_MAX_M or d <= 1280)
        self.final = _get(
            ("final", d, self.ks3, cap, tcf, nsq, self.csl),
            lambda: _make_final_host(d, self.ks3, cap, tcf, nsq, self.csl),
            26,
            [Int32(16)] * 3 + [Float32(1e-6), Int32(1), Int32(0)],
        )

    def bind(self, wp):
        """Point the plan at the call's buffers: the weight entry ``wp`` and fresh views of the shared row buffers."""
        self.wp = wp
        for k in self._wspec:
            setattr(self, k, wp.buf.get(k))
        for k, spec in self._rspec.items():
            if k == "nc" and self.nc_zero:
                self.nc = _nc_zeroed(self.dev, self.m, self.tb, spec[0], spec[1])
                continue
            setattr(self, k, None if spec is None else _grow(k, spec[0], spec[1], self.dev))

    def unbind(self):
        """Drop the call's views (a cached plan must not keep a retired buffer alive)."""
        for k in (*self._wspec, *self._rspec):
            setattr(self, k, None)
        self.wp = None


_PLANS = OrderedDict()


_ARENA = {}
_retired = []
_WPL = OrderedDict()
_WPL_MAX = 8
_NC0 = OrderedDict()
_NC0_MAX = 8


def _nc_zeroed(dev, m, tb, shape, dtype):
    key = (str(dev), int(m), int(tb), tuple(int(x) for x in shape), dtype)
    buf = _NC0.get(key)
    if buf is None:
        buf = _NC0[key] = torch.zeros(shape, dtype=dtype, device=dev)
        while len(_NC0) > _NC0_MAX:
            _retired.append(_NC0.popitem(last=False)[1])
    else:
        _NC0.move_to_end(key)
    return buf


def _grow(name, shape, dtype, dev):
    """A ``shape`` view of the (name, device) buffer, grown to a power of two when it is too small (the old one retired, never freed here)."""
    numel = 1
    for s in shape:
        numel *= int(s)
    key = (name, str(dev))
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < numel or buf.dtype != dtype:
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty((1 << max(int(numel) - 1, 1).bit_length(),), dtype=dtype, device=dev)
        _ARENA[key] = buf
    return buf[:numel].view(*shape)


class _WPlanes:
    """The weight-derived buffers of one (device, weight set, class) and the versions / weakrefs they were prepared from."""

    def __init__(self, dev, spec):
        self.buf = {
            k: None if v is None else torch.empty(v[0], dtype=v[1], device=dev)
            for k, v in spec.items()
        }
        self.wver = None
        self.wrefs = None


def _wplanes(pl, wid):
    key = (str(pl.dev), wid, pl.wcls)
    wp = _WPL.get(key)
    if wp is None:
        wp = _WPL[key] = _WPlanes(pl.dev, pl._wspec)
        while len(_WPL) > _WPL_MAX:
            _retired.append(_WPL.popitem(last=False)[1])
    else:
        _WPL.move_to_end(key)
    return wp


def _forget_weight_set(wkey, wid):
    """A weakref callback: the cache entries of one weight set die with its weights."""

    def forget(_ref):
        wp = _WPL.get(wkey)
        if wp is not None and wp.wrefs is not None and any(r() is None for r in wp.wrefs):
            del _WPL[wkey]
            for k in [k for k in _PLANS if k[7] == wid]:
                del _PLANS[k]

    return forget


def _plan(dev, p, n, d, c, sraw, hp, wid=(), wide=False):
    key = (dev, p, n, d, c, sraw, hp, wid, bool(wide))
    pl = _PLANS.get(key)
    if pl is None:
        pl = _PLANS[key] = _Plan(dev, p, n, d, c, sraw, hp, wide)
        while len(_PLANS) > 8:
            _PLANS.popitem(last=False)
    pl.bind(_wplanes(pl, wid))
    return pl


def _prep_and_fold(
    pl,
    an,
    w_post1,
    w_occ0,
    w_mom0,
    w_occ1,
    w_mom1,
    rbf_centers,
    rbf_widths,
    env_params,
    w_cs,
    w_charge,
    b_charge,
    g_charge,
    w_spin,
    b_spin,
    g_spin,
    w_atom,
    g_atom,
    w_node,
    eps,
    w_post2,
):
    """The weight-only launches of a call: prep (the plan's first launch, non-PDL) and the W' fold."""
    ptr = lambda x: x.data_ptr()  # noqa: E731
    z0 = 0
    pl.prep(
        an,
        ptr(w_post1),
        z0 if pl.onchip else ptr(pl.w1c),
        z0,
        z0,
        z0,
        z0,
        ptr(w_occ0),
        ptr(w_mom0),
        ptr(w_occ1),
        ptr(w_mom1),
        ptr(pl.wbc),
        ptr(rbf_centers),
        ptr(rbf_widths),
        ptr(pl.q),
        ptr(env_params),
        ptr(pl.tab),
        ptr(w_cs),
        ptr(w_charge),
        ptr(b_charge),
        ptr(g_charge),
        ptr(w_spin),
        ptr(b_spin),
        ptr(g_spin),
        ptr(pl.u),
        ptr(w_atom),
        ptr(g_atom),
        ptr(pl.nc) + pl.anc_off,
        eps,
    )
    pl.envcoeff(an, ptr(env_params), ptr(pl.tab), ptr(pl.tabcoef))
    if pl.onchip:
        pl.fold(
            an,
            ptr(w_post1),
            ptr(pl.wbc),
            ptr(pl.wpf),
            z0,
            z0,
            z0,
            z0,
            HD2,
            8 * HD,
            4 * NB,
            3 * HD,
            HD2,
            8 * HD // X6_BK,
            HD // X6_BK,
            HD // X6_BK // (2 if pl.fold_halves else 1),
            0,
            KF,
            3 * KF,
            HD2 // X6_BM,
            1,
            16 if pl.fold_halves else 8,
            1,
            -1,
        )
    else:
        pl.fold(
            an,
            ptr(pl.w1c),
            ptr(pl.wbc),
            ptr(pl.wpf),
            z0,
            z0,
            z0,
            z0,
            z0,
            HD2,
            3 * 8 * HD,
            4 * NB,
            3 * HD,
            HD2,
            8 * HD // X6_BK,
            HD // X6_BK,
            HD // X6_BK,
            0,
            KF,
            3 * KF,
            HD2 // X6_BM,
            1,
            8,
            1,
            -1,
            eps,
        )
    if pl.wprep is not None:
        pl.wprep(an, ptr(pl.wpf), ptr(pl.wpc), ptr(w_post2), ptr(pl.w2c), ptr(w_node), ptr(pl.wnc))
    if pl.tanc is not None:
        pl.tanc_fn(an, ptr(w_atom), ptr(g_atom), ptr(w_node), ptr(pl.tanc), eps)
    if pl.uprep is not None:
        pl.uprep(
            an,
            ptr(w_cs),
            ptr(w_charge),
            ptr(b_charge),
            ptr(g_charge),
            ptr(w_spin),
            ptr(b_spin),
            ptr(g_spin),
            ptr(pl.u),
        )


PREP_CACHE = True


def _run_eager(
    nbr_disp,
    nbr_dist,
    pos,
    amask,
    sid,
    Z,
    group_mask,
    tile_rowptr,
    tile_cols,
    charge,
    spin,
    dataset_id,
    w_atom,
    g_atom,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    b_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    w_charge,
    b_charge,
    g_charge,
    w_spin,
    b_spin,
    g_spin,
    w_cs,
    g_cs,
    w_ds,
    rbf_centers,
    rbf_widths,
    env_params,
    g_in0,
    eps,
    list_cutoff,
    hp,
    x0,
    xn0_default,
    xn0_hp,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    *,
    long_range_from_list=False,
):
    p, n, c = (int(s) for s in nbr_dist.shape)
    d = int(w_atom.shape[1])
    sraw = int(charge.shape[0])
    hp = int(hp)
    m = p * n
    t = (n + 127) // 128
    wts = (
        w_post1,
        w_occ0,
        w_mom0,
        w_occ1,
        w_mom1,
        rbf_centers,
        rbf_widths,
        env_params,
        w_cs,
        w_charge,
        b_charge,
        g_charge,
        w_spin,
        b_spin,
        g_spin,
        w_atom,
        g_atom,
        w_node,
        w_post2,
    )
    wid = tuple((id(w), w.data_ptr()) for w in wts)
    pl = _plan(pos.device, p, n, d, c, sraw, hp, wid, bool(long_range_from_list))
    wp = pl.wp
    if wp.wrefs is None or any(r() is not w for r, w in zip(wp.wrefs, wts)):
        wp.wver = None
        forget = _forget_weight_set((str(pl.dev), wid, pl.wcls), wid)
        wp.wrefs = tuple(weakref.ref(w, forget) for w in wts)
    wver = tuple(w._version for w in wts) + (float(eps),)
    fresh = PREP_CACHE is False or wp.wver != wver
    if long_range_from_list:
        if getattr(wp, "wide_cut_ver", None) != wver:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "long_range_from_list: the wide cutoff check needs an eager first call per weight version (not inside a graph capture)"
                )
            wp.wide_cut = float(env_params.detach().reshape(-1, 3)[1:, 0].max())
            wp.wide_cut_ver = wver
        if not wp.wide_cut <= float(list_cutoff):
            raise ValueError(
                f"long_range_from_list: the wide group cutoff {wp.wide_cut} exceeds the list cutoff {float(list_cutoff)}: the image list does not hold every pair the group sums"
            )
    an = pl.u.view(-1)
    eps = float(eps)
    lcut = float(list_cutoff)
    ptr = lambda x: x.data_ptr()  # noqa: E731
    z0 = 0
    mt = -(-m // X6_BM)
    if fresh:
        _prep_and_fold(
            pl,
            an,
            w_post1,
            w_occ0,
            w_mom0,
            w_occ1,
            w_mom1,
            rbf_centers,
            rbf_widths,
            env_params,
            w_cs,
            w_charge,
            b_charge,
            g_charge,
            w_spin,
            b_spin,
            g_spin,
            w_atom,
            g_atom,
            w_node,
            eps,
            w_post2,
        )
        wp.wver = wver
    mom = pl.mom_first
    x1 = hp != 1 and not pl.hyb and pl.ks1 == 2 and d == HD2
    x2 = hp != 1 and not pl.hyb and pl.ks2 == 2
    x3 = hp != 1 and pl.ks3 == 2
    zb = [(None, 0)] * 5
    zx = ZMOM and hp != 1 and not (x1 or x2 or x3)
    zh = ZMOM and hp == 0 and pl.f1x
    zx1 = F1_XZ and pl.f1x and hp != 1 and not zx and not (x1 or x2 or x3)
    if zx:
        zb[0] = (xn0_hp, m * d // 4)
    if zh:
        zb[1] = (h_pre, m * HD2 // 4)
    zf = [ptr(x) if x is not None else 0 for x, _ in zb] + [k for _, k in zb]
    mom(
        an,
        ptr(nbr_disp),
        ptr(nbr_dist),
        ptr(pos),
        ptr(amask),
        ptr(sid),
        ptr(group_mask),
        ptr(tile_rowptr),
        ptr(tile_cols),
        ptr(rbf_centers),
        ptr(pl.gflags),
        ptr(env_params),
        ptr(occ),
        ptr(pl.fc),
        ptr(pl.q),
        ptr(pl.tabcoef),
        ptr(w_post2),
        ptr(pl.w2c),
        ptr(w_node),
        ptr(pl.wnc),
        ptr(w_cs),
        ptr(w_charge),
        ptr(b_charge),
        ptr(g_charge),
        ptr(w_spin),
        ptr(b_spin),
        ptr(g_spin),
        ptr(pl.u),
        ptr(w_atom),
        ptr(g_atom),
        ptr(pl.nc) + pl.anc_off,
        ptr(pl.wpf),
        ptr(pl.wpc),
        ptr(charge),
        ptr(spin),
        ptr(pl.rcs),
        ptr(g_cs),
        ptr(dataset_id),
        ptr(w_ds),
        ptr(pl.cstab),
        *zf,
        m,
        n,
        c,
        t,
        0 if pl.csl else pl.raw_prefix,
        lcut,
        eps,
        hp,
    )
    p1w = xn0_hp if x1 else pl.p1
    kt1 = KF // X6_BK
    mtp = pl.mtp
    if pl.hyb:
        kt2 = HD2 // X6_BK
        pl.g1(
            an,
            ptr(pl.fc),
            ptr(pl.wpc),
            ptr(h_pre),
            ptr(b_post1),
            ptr(amask),
            ptr(pl.gflags) + 4 * (((2 * pl.mtp + 3) // 4) * 4),
            ptr(pl.hc),
            z0,
            z0,
            z0,
            z0,
            z0,
            z0,
            m,
            3 * KF,
            HD2,
            3 * KF,
            m,
            kt1,
            kt1,
            kt1 // pl.ks1,
            0,
            pl.mt1,
            HD2 // pl.bn1,
            hp,
            eps,
        )
        pl.g2(
            an,
            ptr(pl.hc),
            ptr(pl.w2c),
            ptr(p2_pre),
            z0,
            ptr(amask),
            z0,
            ptr(pl.nc),
            ptr(g_disp),
            ptr(pl.ssq),
            z0,
            z0,
            z0,
            z0,
            m,
            3 * HD2,
            d,
            3 * HD2,
            m,
            kt2,
            kt2,
            kt2 // pl.ks2,
            0,
            pl.mt2,
            d // pl.bn2,
            hp,
            eps,
        )
    elif pl.f1x:
        pl.g1(
            an,
            ptr(pl.fc),
            ptr(pl.wpc),
            ptr(h_pre),
            ptr(b_post1),
            ptr(amask),
            ptr(pl.hc),
            ptr(pl.gflags),
            m,
            3 * KF,
            HD2,
            3 * KF,
            m,
            HD2,
            kt1,
            kt1,
            kt1,
            0,
            HD2,
            mtp,
            pl.ntl1,
            min(NPAIRS, mtp * pl.ntl1),
            hp,
            ptr(xn0_hp) if zx1 else z0,
            m * d // 4 if zx1 else 0,
        )
    elif pl.c2_1:
        q = pl.q1
        pl.g1(
            an,
            ptr(pl.fc),
            ptr(pl.wpc),
            ptr(h_pre),
            ptr(p1w),
            ptr(pl.gflags),
            m,
            3 * KF,
            HD2,
            3 * KF,
            m,
            kt1,
            kt1,
            kt1 // pl.ks1,
            0,
            HD2,
            mtp,
            HD2 // X6_BN,
            pl.ks1,
            q[1] if q else min(NPAIRS, mtp * (HD2 // X6_BN) * pl.ks1),
            -1,
        )
    elif pl.f1n:
        pl.g1(
            an,
            ptr(pl.fc),
            ptr(pl.wpc),
            ptr(h_pre),
            z0,
            z0,
            z0,
            z0,
            ptr(pl.gflags),
            m,
            3 * KF,
            HD2,
            3 * KF,
            m,
            HD2,
            kt1,
            kt1,
            kt1,
            0,
            HD2,
            mtp,
            pl.ntl1,
            min(NPAIRS, mtp * pl.ntl1),
            hp,
        )
    else:
        pl.g1(
            an,
            ptr(pl.fc),
            ptr(pl.wpc),
            ptr(p1w),
            ptr(h_pre),
            z0,
            ptr(group_mask),
            z0,
            ptr(pl.gflags) + 4 * (((2 * mtp + 3) // 4) * 4),
            m,
            3 * KF,
            HD2,
            3 * KF,
            m,
            kt1,
            kt1,
            kt1 // pl.ks1,
            0,
            HD2,
            0,
            mt,
            HD2 // pl.bn1,
            pl.ks1,
            1,
            -1,
            eps,
        )
    wnc = ptr(pl.wnc)
    if pl.hyb or pl.f1x:
        pass
    else:
        pl.act1(
            an, ptr(p1w), ptr(b_post1), ptr(amask), ptr(h_pre), ptr(pl.hc), ptr(w_node), wnc, m, hp
        )
    kt2 = HD2 // X6_BK
    out2 = xn0_hp if x2 else (pl.p2 if pl.ks2 > 1 else p2_pre)
    if pl.hyb:
        pass
    elif pl.f2x:
        pl.g2(
            an,
            ptr(pl.hc),
            ptr(pl.w2c),
            ptr(out2),
            z0,
            z0,
            z0,
            z0,
            z0,
            m,
            3 * HD2,
            d,
            3 * HD2,
            m,
            d,
            kt2,
            kt2,
            kt2,
            0,
            d,
            mtp,
            pl.ntl2,
            min(NPAIRS, mtp * pl.ntl2),
            hp,
        )
    elif pl.c2_2:
        q = pl.q2
        pl.g2(
            an,
            ptr(pl.hc),
            ptr(pl.w2c),
            ptr(p2_pre),
            ptr(out2),
            z0,
            m,
            3 * HD2,
            d,
            3 * HD2,
            m,
            kt2,
            kt2,
            kt2 // pl.ks2,
            0,
            d,
            mtp,
            d // X6_BN,
            pl.ks2,
            q[1] if q else min(NPAIRS, mtp * (d // X6_BN) * pl.ks2),
            -1,
        )
    else:
        pl.g2(
            an,
            ptr(pl.hc),
            ptr(pl.w2c),
            ptr(out2),
            ptr(p2_pre),
            z0,
            z0,
            z0,
            z0,
            m,
            3 * HD2,
            d,
            3 * HD2,
            m,
            kt2,
            kt2,
            kt2 // pl.ks2,
            0,
            d,
            0,
            mt,
            d // pl.bn2,
            pl.ks2,
            1,
            -1,
            eps,
        )
    if not pl.hyb:
        pl.row1(
            an,
            ptr(out2),
            ptr(p2_pre),
            ptr(w_atom),
            ptr(Z),
            ptr(g_atom),
            ptr(g_disp),
            ptr(amask),
            ptr(pl.nc),
            ptr(sid),
            ptr(charge),
            ptr(spin),
            ptr(w_charge),
            ptr(b_charge),
            ptr(w_spin),
            ptr(b_spin),
            ptr(pl.rcs),
            ptr(pl.u),
            ptr(g_cs),
            ptr(dataset_id),
            ptr(w_ds),
            ptr(pl.cstab),
            ptr(w_node),
            wnc,
            m,
            0 if CST_MOM else pl.raw_prefix,
            eps,
            hp,
        )
    xs = 1 if (x1 or x2 or x3) else 0
    ktd = d // X6_BK
    out3 = xn0_hp if x3 else pl.p3
    if pl.f3x:
        pl.g3(
            an,
            ptr(pl.nc),
            ptr(pl.wnc),
            ptr(node_pre),
            z0,
            z0,
            z0,
            z0,
            z0,
            m,
            3 * d,
            d,
            3 * d,
            m,
            d,
            ktd,
            ktd,
            ktd,
            0,
            d,
            mtp,
            pl.ntl3,
            min(NPAIRS, mtp * pl.ntl3),
            hp,
        )
    elif pl.c2_3:
        xtl = 0 if TANC else 1
        q = pl.q3
        pl.g3(
            an,
            ptr(pl.nc),
            ptr(pl.wnc),
            ptr(node_pre),
            ptr(out3),
            z0,
            pl.m3,
            3 * d,
            d,
            3 * d if pl.dn else 6 * d,
            m,
            ktd,
            ktd if pl.dn else 2 * ktd,
            ktd // pl.ks3,
            0 if pl.dn else ktd,
            d,
            mtp + xtl,
            d // X6_BN,
            pl.ks3,
            q[1] if q else min(NPAIRS, (mtp + xtl) * (d // X6_BN) * pl.ks3),
            -1 if TANC else mtp,
        )
    else:
        pdn = pl.dn
        pl.g3(
            an,
            ptr(pl.nc),
            ptr(pl.wnc),
            ptr(out3),
            ptr(node_pre),
            z0,
            z0,
            z0,
            ptr(pl.ssq) if pl.hyb else z0,
            pl.m3,
            3 * d,
            d,
            3 * d if pdn else 6 * d,
            m,
            ktd,
            ktd if pdn else 2 * ktd,
            ktd // pl.ks3,
            0 if pdn else ktd,
            d,
            m,
            mt + (0 if TANC else 1),
            d // pl.bn3,
            pl.ks3,
            1,
            -1 if TANC else mt,
            eps,
        )
    pl.final(
        an,
        ptr(out3),
        ptr(node_pre),
        ptr(pl.u),
        ptr(pl.rcs),
        ptr(pl.tanc) if pl.tanc is not None else z0,
        z0,
        z0,
        ptr(charge),
        ptr(spin),
        ptr(dataset_id),
        ptr(sid),
        ptr(amask),
        ptr(w_ds),
        ptr(g_node),
        ptr(g_cs),
        ptr(g_in0),
        ptr(x0),
        ptr(xn0_default),
        ptr(xn0_hp),
        ptr(Z),
        ptr(pl.cstab),
        ptr(pl.ssq) if pl.hyb else z0,
        ptr(w_charge),
        ptr(b_charge),
        ptr(w_spin),
        ptr(b_spin),
        m,
        m,
        pl.tb,
        eps,
        hp,
        1 if (zx or zx1) else xs,
    )
    pl.unbind()
    return pl


def run(*args, long_range_from_list=False):
    """Eager launch sequence: every call re-reads every input and rewrites every output (no graph or result cache; only compiled kernels and per-shape workspaces are reused)."""
    _run_eager(*args, long_range_from_list=long_range_from_list)
