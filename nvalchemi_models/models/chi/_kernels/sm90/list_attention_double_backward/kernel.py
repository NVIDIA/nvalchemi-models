# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List attention double backward (the VJP of the full backward) in CuTe DSL for Hopper H100 (sm_90a).

The double backward is the Hessian-vector product of the first-order loss L1 = <go, o> + <dD, D>: every second-order
output is the TANGENT of the corresponding first-order quantity when the primal inputs move along the second cotangents
(dd_q, dd_k, dd_v, dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos), and g2_go / g2_dD are the tangents of hm o / hm D.
The kernels therefore evaluate the first-order backward on DUAL numbers (value, tangent) -- forward mode over the
reverse pass -- in fp32, and keep the tangent parts.  Oracle semantics kept exactly: the pair value enters dD . g as
bf16 (straight-through tangent), and dd_q / dd_k / dd_v reach the graph through the bf16 casts of dq / dk / dv (the
oracle's autograd rounds the cotangent of a bf16 tensor to bf16), so they are rounded to bf16 on load (bf16 keeps the
fp32 exponent range: no scaling issue at any cotangent magnitude).

Launches per row chunk (stream ordered, no cross-CTA waits; workspaces written by an earlier launch before they are
read; launches 2 / 3 are PDL and griddepcontrol_wait before any read):
  gate      (non-PDL) warp per row: the row's image list grouped into pairs (consecutive slots of one column); lane
            per pair: per list head the dual pair statistics W = sum w (value, tangent), bias tangent, e = dD.g and its
            tangent; zero-init of the reduction targets; bf16 copies of dd_k / dd_v; the list row blocks.
  attn      ONE launch for all heads (k_attnM): CTA per (32-row block, head, pack), 32x32 tiles, dense heads in the low
            head slots (long dense CTAs dispatch first, the short list CTAs fill the wave tail): sweep 1 = row
            statistics (sum p Sdot, Delta, Delta dot), sweep 2 = p, pdot, dS, dSdot per pair -> g2_q / g2_go (rows),
            g2_k / g2_v (column partials, fp32 vector atomics), list pair records (p, pdot, dS, dSdot), dense-group
            geometry (g2_pos, g2_params[1]).
  list bwd  warp per row: lane per slot -- the slot's dual geometry, per head the gate weight, t_L and its tangent,
            the geometry gradient's tangent (g2_nbr_disp), g2_params[0]; lanes over basis channels -- g2_gq (row) and
            g2_gk (column vector reductions), g2_dD.

SMOOTH ATTENTION CUTOFF ONLY (the smooth cutoff + the soft gate clamp is the one contract): w_L = exp(m (1 - env) + t(d_L) sat(s_L)), b = log max(sum w, e^m), list
z = T cap(x) + b (T = t(min d) over the pair's in-window images), dense z = t(d) cap(x) + m (1 - env) inside c1; the
host uses the fixed smooth/soft contract and fixed taper width delta=0.5.
"""

# ------------------------------------------------------------------------- varhead geometry (VARHEAD_DESIGN.md)
# (H_, HL_) are compile-time constants of THIS module instance.  A plain import gives the original (24, 12).
# `run` derives (H, HL) from q.shape[1] / gq.shape[2]; for any other geometry it forwards the call to a private copy
# of this file exec'd with `_VARHEAD_GEOMETRY` preset (`_varhead_module`), so every @cute.jit / @cute.kernel body,
# every derived constant and the compile cache of that copy see the other geometry.  Several geometries can live
# in one process (teacher + student); each copy compiles and caches its own kernels.
import functools as _vh_functools
import hashlib as _vh_hashlib
import importlib.util as _vh_ilu
import os as _vh_os
import sys as _vh_sys
import threading as _vh_threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint32

VARHEAD_DH = 128
VARHEAD_HL_MIN = 4
VARHEAD_HL_MAX = (
    16  # per-file limit: k_gw2 phase (c) maps lanes to (list head, channel half), 2 * HL <= 32
)


def varhead_check(H, HL, DH=VARHEAD_DH):
    """Reject geometries outside the envelope this file was ported and reviewed for."""
    H, HL, DH = int(H), int(HL), int(DH)
    if DH != VARHEAD_DH:
        raise ValueError(f"varhead: head dim must be {VARHEAD_DH}, got DH={DH}")
    if H != 2 * HL:
        raise ValueError(f"varhead: dense:list must be 1:1 (H == 2*HL), got H={H}, HL={HL}")
    if HL % 4 != 0 or not (VARHEAD_HL_MIN <= HL <= VARHEAD_HL_MAX):
        raise ValueError(
            f"varhead: HL must be a multiple of 4 in [{VARHEAD_HL_MIN}, {VARHEAD_HL_MAX}] for "
            f"{_vh_os.path.basename(__file__)}, got HL={HL}"
        )
    return H, HL


def varhead_check_c(C):
    """Validate the runtime list capacity: multiples of 256 in [256, 1024]."""
    C = int(C)
    if C % 256 != 0 or not 256 <= C <= 1024:
        raise ValueError(
            f"varhead: list capacity C must be a multiple of 256 in [256, 1024], got C={C}"
        )
    return C


_VARHEAD_GEOMETRY = globals().get("_VARHEAD_GEOMETRY", (24, 12))
H_, HL_ = varhead_check(_VARHEAD_GEOMETRY[0], _VARHEAD_GEOMETRY[1])
_VH_LOCK = _vh_threading.Lock()


def _varhead_module(H, HL):
    """The module instance compiled for (H, HL): a private exec of this file, registered in sys.modules under a
    name unique to (this file's absolute path, H, HL) so every importer of this file shares one instance."""
    path = _vh_os.path.abspath(__file__)
    stem = _vh_os.path.splitext(_vh_os.path.basename(path))[0]
    tag = _vh_hashlib.sha1(path.encode(), usedforsecurity=False).hexdigest()[:10]
    name = f"_varhead_{stem}_{tag}_h{H}_hl{HL}"
    with _VH_LOCK:
        mod = _vh_sys.modules.get(name)
        if mod is None:
            spec = _vh_ilu.spec_from_file_location(name, path)
            mod = _vh_ilu.module_from_spec(spec)
            mod._VARHEAD_GEOMETRY = (H, HL)
            _vh_sys.modules[name] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                del _vh_sys.modules[name]
                raise
    return mod


def _varhead_entry(fn):
    """Entry decorator: derive (H, HL) from q (arg 0) / gq (arg 6), validate, and run `fn` of the instance compiled
    for that geometry (this instance when it matches)."""

    @_vh_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        gq = args[6] if len(args) > 6 else kwargs["gq"]
        if q.dim() != 4 or gq.dim() != 4:
            raise ValueError("varhead: q must be (P, H, N, DH) and gq (P, N, HL, NB)")
        H, HL = varhead_check(q.shape[1], gq.shape[2], q.shape[3])
        nd = args[4] if len(args) > 4 else kwargs["nbr_dist"]
        if nd.dim() != 3:
            raise ValueError("varhead: nbr_dist must be (P, NR, C)")
        varhead_check_c(nd.shape[2])
        if (H, HL) == (H_, HL_):
            return fn(*args, **kwargs)
        return getattr(_varhead_module(H, HL), fn.__name__)(*args, **kwargs)

    return wrapper


# ----------------------------------------------------------------------------------------------- end varhead
DH_ = 128
CD_ = 24  # vh:not-head
NB_ = 64
CVT_FLAT_N_MAX = ((1 << 31) - 1) // (H_ * (DH_ // 8))
CVT_COL_SEG = 100_000_000
NCH = 19
HARD = -1.0e4
CLAMP = 10.0

# --- soft radial-gate saturation -------------------------------
# RAD_CLAMP_SOFT_KNEE: the soft knee a of the radial-gate saturation (the only clamp of this kernel).
RAD_CLAMP_SOFT_KNEE = 9.0
_GC_A = 9.0  # knee a
_GC_W = 1.0  # c - a
_GC_K = -2.0 * 1.4426950408889634 / _GC_W  # -2 log2(e) / (c - a): exp(-2u) = exp2(_GC_K (|x| - a))


def gate_soft2(x):
    """(soft(x), d soft / dx) of one gate pre-logit (trace-time helper): one MUFU exp2 and one MUFU reciprocal shared by
    the value and the derivative (gate_soft / gate_soft_grad fused; e = exp(-2u) <= 2^13 for every x: well conditioned)."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K), approx=True, ftz=True)
    ep = Float32(1.0) + e
    rep = cute.arch.rcp_approx(ep)
    th = (Float32(1.0) - e) * rep
    y = Float32(_GC_A) + Float32(_GC_W) * th
    g = Float32(4.0) * e * (rep * rep)
    inside = ax <= Float32(_GC_A)
    return fsel(inside, x, fsel(x >= Float32(0.0), y, -y)), fsel(inside, 1.0, g)


# --- end soft radial-gate saturation ---------------------------------------------------------------------------------
# --- smooth attention cutoff ------------------------------------
# The taper t(d) width delta = 0.5 is a compile-time constant of the kernel
# (the params table stays the untailed (2, 4); no params[8]),
# and the logit cap has knee 8, width 2, limit 10. Second planes of the
# doubled workspaces (offsets from the geometry, never from the flat size): rec1 stores head-independent
# [T, T', # images at T, 0] records once at HL <= 12, and replicates them per head at HL 16 for the latter gate's
# coalesced-store schedule; rec2 [cap(x), cap'(x)x', F, F'] at every head geometry;
# wst [sat(s), tangent].
ATTN_CUTOFF_SMOOTH = True  # the only contract of this bundle
CM_DELTA = 0.5  # the compile-time taper width; the entry refuses another process value
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = (
    -2.0 * 1.4426950408889634 / _CM_W
)  # exp(-2 v) = exp2(_CM_K (|x| - knee)), v = (|x| - knee) / width


# --- end smooth attention cutoff (module level) ----------------------------------------------------------------------
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
BT = 32  # attention tile (rows = cols)
LDS = 132  # padded smem row stride of a (32, 128) operand tile
BLK_EXTRA = 2
MAXT = 132  # all dense-live timed rows fit; larger calls use the exact all-tiles fallback
MAXB = 384  # key-block flag table of the list attention (N <= 12288 columns get the exact tile skip; larger N
# visits every key tile -- exact, slower); row blocks are per chunk (<= ROWS_MAX rows)

# ---- varhead derived constants (pure Python of H_ / HL_; VARHEAD_DESIGN.md).  At (24, 12) every value is the
# original literal.
# The gate (k_gw2) and list-backward (k_lbwd2) basis phases split the warp as hp = lane // 16 (head parity) x 4 shells
# x 4 harmonic groups: a lane owns the list heads hh = 2 mh + hp, mh < MH, of its parity.
MH = HL_ // 2  # list heads per head parity (6 at HL = 12)
# k_gw2 phase (b): the second transpose-butterfly stage (offset 4) halves the MH heads, so the writer lanes own K3
K3 = MH // 2  # list heads per writer lane after the butterfly (3 at HL = 12)
if not (HL_ % 4 == 0 and K3 >= 1):
    raise AssertionError("varhead: the gate butterfly halves the per-parity heads (HL % 4 == 0)")
if not (2 * HL_ <= 32):
    raise AssertionError(
        "varhead: k_gw2 phase (c) maps lanes to (list head, channel half): 2 * HL <= 32"
    )
# Phase (c) uses every lane at the small geometries: G_LPH lanes cooperatively own one head's 19 channels.
G_LPH = {4: 8, 8: 4, 12: 2, 16: 2}[HL_]
G_NU = (NCH + G_LPH - 1) // G_LPH
G_LSH = {2: 1, 4: 2, 8: 3}[G_LPH]
if not (G_LPH * HL_ <= 32):
    raise AssertionError()
# k_gwc launch bound: 3 CTAs / SM was tuned for HL = 12, where the gate's one-slot gk / dd_gk
# lookahead holds 16 MH = 96 floats per lane; at HL = 16 it holds 128, so the bound drops to 2 CTAs / SM
# (spill-free at these bounds with the packed-bf16 gk lookahead)
# Use the lower-traffic direct gate where its head-parity mapping applies; the
# H=32 specialization retains the bundle's lower-register fallback.
GATE_DIRECT = HL_ < VARHEAD_HL_MAX
# k_gw2_direct slot loops (phases b / c) unrolled by 2 where the register file has room (HL = 4); 0 = no unroll
G_UNR = 2 if HL_ <= 8 else 0  # vh:geom-threshold
GW_MIN_BLOCKS = ({4: 6, 8: 4, 12: 4, 16: 4} if GATE_DIRECT else {4: 5, 8: 4, 12: 4, 16: 3})[
    HL_
]  # vh:geom-threshold
GW_THREADS = 128
# k_lbwd2: 3 CTAs / SM where the stash and the register file allow it (HL = 4: 72 KB smem)
LB2_MIN_BLOCKS = 3 if HL_ <= 4 else 2  # vh:geom-threshold
# k_lbwd2 visits each 32-row window's rows by descending candidate count (k_win's row order).
LB_SORT = True
LB_VAR = 3
# Wave-size scheduling thresholds are derived from the actual device SM count in _run_one.
# At HL<=12 preload every head's rec2 record for a slot batch and park it in the slot stash.
LB_R2B = True
LB_R2H = HL_ if HL_ <= 12 else 4
# Runtime roll of the phase-B head loop.  Keep each small constexpr group in
# ascending order so fp32 accumulation order is unchanged.
LB_HROLL = 3 if HL_ % 3 == 0 else 2
if not (HL_ % LB_HROLL == 0):
    raise AssertionError()
LB_SROLL = 6 if HL_ % 6 == 0 else LB_HROLL
if not (HL_ % LB_SROLL == 0):
    raise AssertionError()
# Kernels NOT launched by `host` (k_zero, k_gate, k_gw, k_gp, k_attn, k_attn2, k_attn3, k_cvt, k_lbwd) are never traced;
# their head-dependent constants follow the same rules but were not reviewed beyond that.


# ----------------------------------------------------------------------------------------------- helpers
@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


@cute.jit
def fsel(c, a, b):
    return Float32(a) if c else Float32(b)


@cute.jit
def hmul2(a, b):
    """Hopper scalar lowering of Blackwell's packed f32x2 multiply."""
    return (a[0] * b[0], a[1] * b[1])


@cute.jit
def hfma2(a, b, c):
    """Hopper scalar lowering of Blackwell's packed f32x2 FMA."""
    return (cute.fma(a[0], b[0], c[0]), cute.fma(a[1], b[1], c[1]))


@cute.jit
def isel(c, a, b):
    return Int32(a) if c else Int32(b)


@cute.jit
def list_rank(cnt, bl, nscan: cutlass.Constexpr[int]):
    rk = Int32(0)
    for j in cutlass.range_constexpr(nscan):
        cj = cute.arch.shuffle_sync(cnt, j)
        rk = rk + isel(cj > cnt or (cj == cnt and j < bl), Int32(1), Int32(0))
    return rk


def fexp(x):
    return cute.math.exp(x)


def flog(x):
    return cute.math.log(x)


class Dl:
    """dual number (value, tangent) of DSL Float32 scalars; trace-time only (never carried across staged control flow)."""

    def __init__(self, v, t):
        self.v = v
        self.t = t

    def __add__(a, b):
        if isinstance(b, Dl):
            return Dl(a.v + b.v, a.t + b.t)
        return Dl(a.v + b, a.t)

    __radd__ = __add__

    def __sub__(a, b):
        if isinstance(b, Dl):
            return Dl(a.v - b.v, a.t - b.t)
        return Dl(a.v - b, a.t)

    def __rsub__(a, b):
        return Dl(b - a.v, -a.t)

    def __mul__(a, b):
        if isinstance(b, Dl):
            return Dl(a.v * b.v, a.t * b.v + a.v * b.t)
        return Dl(a.v * b, a.t * b)

    __rmul__ = __mul__

    def __neg__(a):
        return Dl(-a.v, -a.t)

    def __truediv__(a, b):
        if isinstance(b, Dl):
            q = a.v / b.v
            return Dl(q, (a.t - q * b.t) / b.v)
        return Dl(a.v / b, a.t / b)


def dexp(a):
    e = fexp(a.v)
    return Dl(e, e * a.t)


def dsel(c, a, b):
    if not isinstance(a, Dl):
        a = Dl(a, 0.0)
    if not isinstance(b, Dl):
        b = Dl(b, 0.0)
    return Dl(fsel(c, a.v, b.v), fsel(c, a.t, b.t))


def real_sh(x, y, z):
    x2, y2, z2 = x * x, y * y, z * z
    one = Dl(Float32(1.0), Float32(0.0))
    return [
        one,
        x,
        y,
        z,
        x * y,
        y * z,
        2.0 * z2 - x2 - y2,
        x * z,
        x2 - y2,
        y * (3.0 * x2 - y2),
        x * y * z,
        y * (4.0 * z2 - x2 - y2),
        z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2),
        x * (4.0 * z2 - x2 - y2),
        z * (x2 - y2),
        x * (x2 - 3.0 * y2),
    ]


def sh_grad_dot(H, x, y, z):
    """sum_a H[a] dY_a/du at u = (x, y, z)."""
    x2, y2, z2 = x * x, y * y, z * z
    gx = (
        H[1]
        + H[4] * y
        + H[6] * (-2.0 * x)
        + H[7] * z
        + H[8] * (2.0 * x)
        + H[9] * (6.0 * x * y)
        + H[10] * (y * z)
        + H[11] * (-2.0 * x * y)
        + H[12] * (-6.0 * x * z)
        + H[13] * (4.0 * z2 - 3.0 * x2 - y2)  # vh:not-head
        + H[14] * (2.0 * x * z)
        + H[15] * (3.0 * x2 - 3.0 * y2)
    )
    gy = (
        H[2]
        + H[4] * x
        + H[5] * z
        + H[6] * (-2.0 * y)
        + H[8] * (-2.0 * y)
        + H[9] * (3.0 * x2 - 3.0 * y2)
        + H[10] * (x * z)
        + H[11] * (4.0 * z2 - x2 - 3.0 * y2)
        + H[12] * (-6.0 * y * z)
        + H[13] * (-2.0 * x * y)  # vh:not-head
        + H[14] * (-2.0 * y * z)
        + H[15] * (-6.0 * x * y)
    )
    gz = (
        H[3]
        + H[5] * y
        + H[6] * (4.0 * z)
        + H[7] * x
        + H[10] * (x * y)
        + H[11] * (8.0 * y * z)
        + H[12] * (6.0 * z2 - 3.0 * x2 - 3.0 * y2)
        + H[13] * (8.0 * x * z)
        + H[14] * (x2 - y2)
    )  # vh:not-head
    return gx, gy, gz


def mono(x, y, z, k):
    return [
        x,
        y,
        z,
        x * x,
        y * y,
        z * z,
        x * y,
        x * z,
        y * z,
        x * x * x * k,
        y * y * y * k,
        z * z * z * k,
        x * x * y * k,
        x * x * z * k,
        y * y * x * k,
        y * y * z * k,
        z * z * x * k,
        z * z * y * k,
        x * y * z * k,
    ]


def mono_grad_dot(df, x, y, z, k):
    """sum_c df[c] df_c/dv at v = (x, y, z)."""
    gx = (
        df[0]
        + 2.0 * df[3] * x
        + df[6] * y
        + df[7] * z
        + k
        * (
            3.0 * df[9] * x * x
            + 2.0 * df[12] * x * y
            + 2.0 * df[13] * x * z
            + df[14] * y * y
            + df[16] * z * z  # vh:not-head
            + df[18] * y * z
        )
    )
    gy = (
        df[1]
        + 2.0 * df[4] * y
        + df[6] * x
        + df[8] * z
        + k
        * (
            3.0 * df[10] * y * y
            + df[12] * x * x
            + 2.0 * df[14] * x * y
            + 2.0 * df[15] * y * z
            + df[17] * z * z  # vh:not-head
            + df[18] * x * z
        )
    )
    gz = (
        df[2]
        + 2.0 * df[5] * z
        + df[7] * x
        + df[8] * y
        + k
        * (
            3.0 * df[11] * z * z
            + df[13] * x * x
            + df[15] * y * y
            + 2.0 * df[16] * x * z
            + 2.0 * df[17] * y * z
            + df[18] * x * y
        )
    )
    return gx, gy, gz


def frcp(x):
    return cute.arch.rcp_approx(x)


def fdiv(a, b):
    """a / b to ~0.5 ulp without IEEE division: reciprocal plus one FMA residual correction."""
    r = cute.arch.rcp_approx(b)
    q = a * r
    return cute.math.fma(cute.math.fma(-b, q, a), r, q)


def fsqrt(x):
    """Corrected MUFU square root for normal positive inputs (callers clamp x to at least 1e-30)."""
    y = cute.math.rsqrt(x, approx=True, ftz=True)
    s_ = x * y
    e_ = cute.math.fma(-s_, s_, x)
    return cute.math.fma(e_, y * Float32(0.5), s_)


def env_dual_acc(d, c, a, b, dsafe, need_params: cutlass.Constexpr[bool]):
    """Accurate list-slot envelope using corrected fp32 division and direct pow/log evaluation."""
    xv = fdiv(d.v, c.v)
    x = Dl(xv, fdiv(d.t - xv * c.t, c.v))
    inside = x.v < Float32(1.0)
    big = x.v > Float32(1e-30)
    xs = Dl(
        fsel(inside, cute.arch.fmax(x.v, Float32(1e-30)), 0.5),
        fsel(inside, fsel(big, x.t, 0.0), 0.0),
    )
    lx = Dl(cute.math.log(xs.v), fdiv(xs.t, xs.v))
    tv = cute.math.exp(a.v * lx.v)
    t = Dl(tv, tv * (a.t * lx.v + a.v * lx.t))
    inner = 1.0 - t
    ipos = inner.v > Float32(0.0)
    ins = dsel(ipos, inner, 1.0)
    li = Dl(cute.math.log(ins.v), fdiv(ins.t, ins.v))
    bm1 = b - 1.0
    pv = cute.math.exp(bm1.v * li.v)
    ipm1 = Dl(pv, pv * (bm1.t * li.v + bm1.v * li.t))
    ipm1 = dsel(ipos, ipm1, 0.0)
    env = ipm1 * inner
    tim = t * ipm1
    num = (b * a) * tim
    qv = fdiv(num.v, dsafe.v)
    envp = Dl(-qv, -fdiv(num.t - qv * dsafe.t, dsafe.v))
    ec = Dl(0.0, 0.0)
    ea = Dl(0.0, 0.0)
    eb = Dl(0.0, 0.0)
    if cutlass.const_expr(need_params):
        ecv = fdiv(num.v, c.v)
        ec = Dl(ecv, fdiv(num.t - ecv * c.t, c.v))
        ea = -(b * tim * lx)
        eb = env * li
    z = 0.0
    return (
        dsel(inside, env, z),
        dsel(inside, envp, z),
        dsel(inside, ec, z),
        dsel(inside, ea, z),
        dsel(inside, eb, z),
        inside,
    )


# ----------------------------------------------------------------------------------------------- smooth cutoff
def cut_taper_dual(d, c, dl):
    """Duals of the taper and its slope at the dual distance d / cutoff c (Dl, trace-time): (t, t'), with tangents
    t' (d.t - c.t) and t'' (d.t - c.t); t'' = -6 (1 - 2 u) / delta^2 inside the ramp, 0 outside (t is C1)."""
    rdl = cute.math.rcp(dl, approx=True)
    uu = (d.v - c.v) * rdl + Float32(1.0)
    u = cute.arch.fmin(cute.arch.fmax(uu, Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - (u * u) * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    tpp = fsel(
        uu > Float32(0.0),
        fsel(uu < Float32(1.0), Float32(-6.0) * rdl * rdl * (Float32(1.0) - Float32(2.0) * u), 0.0),
        0.0,
    )
    dd = d.t - c.t
    return Dl(t, tp * dd), Dl(tp, tpp * dd)


def cut_cap3(x):
    """(cap(x), cap'(x), cap''(x)), fp32 (trace-time): cap'' = 0 inside the knee, -sign(x) sech^2 tanh beyond.
    MUFU exp2 and ONE MUFU reciprocal (no IEEE divisions): e = exp(-2 v) <= 2^12 for every x, so 1 / (1 + e) is
    well conditioned; the approximations are ~1 ulp of the tanh / sech^2 values that enter the fp32 logit."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K), approx=True, ftz=True)
    ep = Float32(1.0) + e
    rep = cute.arch.rcp_approx(ep)
    th = (Float32(1.0) - e) * rep
    y = Float32(_CM_KNEE) + Float32(_CM_W) * th
    g = Float32(4.0) * e * (rep * rep)
    inside = ax <= Float32(_CM_KNEE)
    pos = x >= Float32(0.0)
    return (
        fsel(inside, x, fsel(pos, y, -y)),
        fsel(inside, 1.0, g),
        fsel(inside, 0.0, fsel(pos, -g * th, g * th)),
    )


def cm_satp_dual(y, inbit):
    """Dual of d sat / ds of one gate from its saturated value y (Dl) and the producer's bit (hard: inside the cap;
    soft: inside the knee): hard (bit, 0); soft 1 inside, else 1 - tau^2 with tau = (|y| - a) / (c - a), tangent
    -2 sign(y) tau y.t / (c - a)."""
    if RAD_CLAMP_SOFT_KNEE is None:  # (a trace-time Python helper, not DSL code)
        return Dl(fsel(inbit, 1.0, 0.0), Float32(0.0))
    ay = cute.arch.fmax(y.v, -y.v)
    tau = cute.arch.fmin(
        cute.arch.fmax((ay - Float32(_GC_A)) * Float32(1.0 / _GC_W), Float32(0.0)), Float32(1.0)
    )
    gt = Float32(-2.0 / _GC_W) * fsel(y.v >= Float32(0.0), 1.0, -1.0) * tau * y.t
    return Dl(fsel(inbit, 1.0, Float32(1.0) - tau * tau), fsel(inbit, 0.0, gt))


def dense_env_dual(valid, d, c, a, b, dsafe, need_params: cutlass.Constexpr[bool]):
    """Dense envelope: accurate log / exp / expm1, divisions as reciprocal + one FMA residual correction (fdiv)."""
    xv = fdiv(d.v, c.v)
    x = Dl(xv, fdiv(d.t - xv * c.t, c.v))
    inside = x.v < Float32(1.0)
    big = x.v > Float32(1e-30)
    xs = Dl(
        fsel(inside, cute.arch.fmax(x.v, Float32(1e-30)), 0.5),
        fsel(inside, fsel(big, x.t, 0.0), 0.0),
    )
    lx = Dl(cute.math.log(xs.v), fdiv(xs.t, xs.v))
    al = a * lx
    tv = cute.math.exp(al.v)
    t = Dl(tv, tv * al.t)
    inner = Dl(-cute.math.expm1(al.v), -t.t)
    ipos = inner.v > Float32(0.0)
    ins = dsel(ipos, inner, 1.0)
    li = Dl(cute.math.log(ins.v), fdiv(ins.t, ins.v))
    bl = (b - 1.0) * li
    ipm1v = cute.math.exp(bl.v)
    ipm1 = dsel(ipos, Dl(ipm1v, ipm1v * bl.t), 0.0)
    env = ipm1 * inner
    tim = t * ipm1
    num = (b * a) * tim
    rds = fdiv(Float32(1.0), dsafe.v)
    qv = num.v * rds
    envp = Dl(-qv, -(num.t - qv * dsafe.t) * rds)
    ec = Dl(0.0, 0.0)
    ea = Dl(0.0, 0.0)
    eb = Dl(0.0, 0.0)
    if cutlass.const_expr(need_params):
        rc = fdiv(Float32(1.0), c.v)
        ec = num * Dl(rc, -(c.t * rc) * rc)
        ea = -(b * tim * lx)
        eb = env * li
    z = 0.0
    return (
        dsel(inside, env, z),
        dsel(inside, envp, z),
        dsel(inside, ec, z),
        dsel(inside, ea, z),
        dsel(inside, eb, z),
    )


def cm_dense_geom(
    valid,
    rx,
    ry,
    rz,
    tx,
    ty,
    tz,
    c1,
    a1,
    b1,
    tc1,
    ta1,
    tb1,
    rc1,
    need_params: cutlass.Constexpr[bool],
):
    """The dense pair's dual distance and envelope with IEEE fp32 elementary operations."""
    d2 = rx * rx + ry * ry + rz * rz
    dz = d2 > Float32(1e-12)
    dn = fsqrt(cute.arch.fmax(d2, Float32(1e-30)))
    rdn = fdiv(Float32(1.0), dn)
    d = Dl(fsel(dz, dn, 0.0), fsel(dz, (rx * tx + ry * ty + rz * tz) * rdn, 0.0))
    dsafe = dsel(dz, d, 1.0)
    env, envp, ec, ea, eb = dense_env_dual(
        valid, d, Dl(c1, tc1), Dl(a1, ta1), Dl(b1, tb1), dsafe, need_params
    )
    return d, dz, rdn, dsafe, env, envp, ec, ea, eb


def dense_taper_dual(d, c, dl):
    rdl = fdiv(Float32(1.0), dl)
    uu = (d.v - c.v) * rdl + Float32(1.0)
    u = cute.arch.fmin(cute.arch.fmax(uu, Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - (u * u) * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    tpp = fsel(
        uu > Float32(0.0),
        fsel(uu < Float32(1.0), Float32(-6.0) * rdl * rdl * (Float32(1.0) - Float32(2.0) * u), 0.0),
        0.0,
    )
    dd = d.t - c.t
    return Dl(t, tp * dd), Dl(tp, tpp * dd)


def dense_cap3(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K))
    ep = Float32(1.0) + e
    rep = fdiv(Float32(1.0), ep)
    th = (Float32(1.0) - e) * rep
    y = Float32(_CM_KNEE) + Float32(_CM_W) * th
    g = Float32(4.0) * e * (rep * rep)
    inside = ax <= Float32(_CM_KNEE)
    pos = x >= Float32(0.0)
    return (
        fsel(inside, x, fsel(pos, y, -y)),
        fsel(inside, 1.0, g),
        fsel(inside, 0.0, fsel(pos, -g * th, g * th)),
    )


# ----------------------------------------------------------------------------------------------- zero init


# ----------------------------------------------------------------------------------------------- slot geometry


def slot_geom2(
    rx,
    ry,
    rz,
    tx,
    ty,
    tz,
    dist,
    lns,
    lc,
    c0,
    a0,
    b0,
    tc0,
    ta0,
    tb0,
    m0,
    cub,
    rc0,
    need_params: cutlass.Constexpr[bool],
    fast_sqrt=False,
):
    """Accurate fp32 list-slot geometry; ``rc0`` remains in the stable kernel ABI but is not used here."""
    R = [Dl(rx, tx), Dl(ry, ty), Dl(rz, tz)]
    rr = rx * rx + ry * ry + rz * rz
    dn = fsqrt(cute.arch.fmax(rr, Float32(1e-30)))
    dv = fsel(lns, dn, dist)
    dt = fsel(lns, (rx * tx + ry * ty + rz * tz) * frcp(dn), 0.0)
    d = Dl(dv, dt)
    dsafe = dsel(lns, d, 1.0)
    env, envp, ec, ea, eb, inside = env_dual_acc(
        d, Dl(c0, tc0), Dl(a0, ta0), Dl(b0, tb0), dsafe, need_params
    )
    xg = (1.0 - env) * m0
    isig = fdiv(Float32(8.0), lc)
    sh = []
    shp = []
    for r in range(4):
        zz = (d - lc * (0.125 * (2 * r + 1))) * isig
        if r == 0:
            sv = cute.math.exp2(zz.v * zz.v * Float32(-0.5 * LOG2E), approx=True, ftz=True)
            s_ = Dl(sv, sv * (-(zz.v * zz.t)))
        else:
            s_ = dexp(zz * zz * (-0.5))
        sh.append(s_)
        shp.append(-(zz * isig) * s_)
    big = d.v > Float32(1e-6)
    dcl = dsel(big, d, 1e-6)
    rdc = frcp(dcl.v)
    idc = Dl(rdc, -(dcl.t * rdc) * rdc)
    U = [-(R[c] * idc) for c in range(3)]
    Y = real_sh(U[0], U[1], U[2])
    V = [-R[c] for c in range(3)]
    F = mono(V[0], V[1], V[2], cub)
    return R, d, dsafe, env, envp, ec, ea, eb, inside, xg, sh, shp, U, Y, V, F


# ----------------------------------------------------------------------------------------------- gate


# ----------------------------------------------------------------------------------------------- gate (two passes)


SB = 32  # slots per stash batch (lane-per-slot phases)
SBG = 16  # four independent direct-gate warps use mirrored 16-slot stashes; fallback uses the same slot batch
GST = (
    80 + 2 * HL_
)  # gate stash floats per slot: sh 0..7, Y 8..39, F 40..77, xg 78..79, w 80..80 + 2 HL - 1 (104 at HL = 12)


@cute.jit
def gate_pair_start(mCmp: cute.Tensor, wrowc, t, ncand, lane):
    """First compacted-slot pair start x >= t, found cooperatively by one warp."""
    res = ncand
    found = Int32(0)
    for it in cutlass.range(0, (ncand - t + 63) // 32):
        if found == 0:
            x = t + 32 * it + lane
            xs = cutlass.min(x, ncand - 1)
            xp = cutlass.max(xs - 1, 0)
            pcur = Int32(0)
            pprv = Int32(0)
            if x < ncand and x > 0:
                pcur = ld(mCmp, wrowc + Int64(xs)) >> 16
                pprv = ld(mCmp, wrowc + Int64(xp)) >> 16
            isst = x >= ncand or x == 0 or pcur != pprv
            ball = Int32(cute.arch.vote_ballot_sync(isst))
            if ball != Int32(0):
                found = Int32(1)
                res = t + 32 * it + cute.arch.popc((ball - Int32(1)) ^ ball) - Int32(1)
    return cutlass.min(res, ncand)


@cute.jit
def k_gw2_direct(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDDgq: cute.Tensor,
    mDDgk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mDDnd: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mHm: cute.Tensor,
    mDD: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPst: cute.Tensor,
    mWst: cute.Tensor,
    mCmp: cute.Tensor,
    mNc: cute.Tensor,
    mCmb: cute.Tensor,
    mRec1: cute.Tensor,
    mRecB: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2nd: cute.Tensor,
    mG2gk: cute.Tensor,
    mG2pos: cute.Tensor,
    mG2pos64: cute.Tensor,
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    rb: Int32,
    nrc: Int32,
    zstride: Int32,
    PC: Int32,
    C: Int32,
    lc: Float32,
    cub: Float32,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    gk: Int32,
    bxoff: Int32,
):
    """warp per row.  Scan: the row's pairs (runs of consecutive live slots of one column) and the compaction of the
    live slots inside the envelope cutoff ((pair << 16) | slot).  Per batch of 32 compacted slots: (a) lane per slot:
    the dual slot geometry -> stash; (b) slot loop, lanes over (head parity, shell, 4 harmonics): the dual gate
    logits of all HL_ list heads from coalesced gk / dd_gk row loads (transpose-butterfly reduction over the basis),
    w = exp(m (1 - env) + clamp(s)); (c) slot loop, lane = list head: w -> slot workspace, clamp flags, and the pair
    statistics W = sum w, e = dD . bf16(g), A = dD . g (+ tangents) -> pair record when the pair ends (pairs without
    an in-cutoff slot get the empty record)."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, p, _ = cute.arch.block_idx()
    bx = bx - bxoff  # the conversion CTAs lead the launch grid
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_dgq = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * NB_, 4), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_st = smem.allocate_tensor(
        Float32,
        cute.make_layout((GST, SBG, 4), stride=(1, GST + 1, (GST + 1) * SBG)),
        byte_alignment=16,
    )
    s_si = smem.allocate_tensor(
        Int32, cute.make_layout((3, SBG, 4), stride=(1, 3, 3 * SBG)), byte_alignment=16
    )
    gw = bx * 4 + wi
    iw = gw // gk
    ks = gw - iw * gk
    i = rb + iw
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    nrc64 = Int64(nrc)
    far = lc * 2.0
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    m0 = ld(mPar, Int64(3))
    rc0 = Float32(1.0) / c0
    tc0 = ld(mDDpar, p64 * Int64(6) + Int64(0))
    ta0 = ld(mDDpar, p64 * Int64(6) + Int64(1))
    tb0 = ld(mDDpar, p64 * Int64(6) + Int64(2))
    # smooth cutoff: per slot (t, t') and (sat(s), tangent) of every list head; the open pair's T / tie state
    s_tp = smem.allocate_tensor(
        Float32, cute.make_layout((2, SBG, 4), stride=(1, 2, 2 * SBG)), byte_alignment=16
    )
    s_ys = smem.allocate_tensor(
        Float32,
        cute.make_layout((2 * HL_, SBG, 4), stride=(1, 2 * HL_ + 1, (2 * HL_ + 1) * SBG)),
        byte_alignment=16,
    )
    cm_T = cute.make_rmem_tensor(
        cute.make_layout(3), Float32
    )  # the open pair: T, sum of T tangents at T, # at T
    cm_dl = Float32(CM_DELTA)
    cm_em = cute.math.exp2(m0 * Float32(LOG2E))  # e^m: the pair-bias floor
    _, cm_npk, _ = cute.arch.grid_dim()
    cm_h1 = (
        Int64(cm_npk) * Int64(HL_) * nrc64 * Int64(PC) * Int64(4)
    )  # rec1 plane 2 (the host's P HL nrc PC 4)
    _cm_hw = Int64(cm_npk) * nrc64 * Int64(C) * Int64(HL_) * Int64(2)  # wst plane 2 (P nrc C HL 2)
    hp = lane // 16
    qq = lane - hp * 16
    rsh = qq // 4
    a4 = (qq - rsh * 4) * 4
    b3 = (lane >> 3) & 1
    b2 = (lane >> 2) & 1
    sln_ = lane & (SBG - 1)
    gkb0 = (mGk.iterator + (p64 * sgk_p + Int64(hp) * sgk_h + Int64(16 * rsh + a4))).toint()
    gksn = sgk_n * Int64(2)
    gksh = sgk_h * Int64(4)
    dgb0 = (p64 * N64 * Int64(HL_) + Int64(hp)) * Int64(NB_) + Int64(16 * rsh + a4)
    dgsn = Int64(HL_ * NB_)
    dgsh = Int64(2 * NB_)
    if iw < nrc:
        row = p64 * NR64 + Int64(i)
        wrow = p64 * nrc64 + Int64(iw)
        gqr = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
        for mh in cutlass.range_constexpr(MH):
            ld_bf4_packed(
                mGq,
                p64 * sgq_p + Int64(i) * sgq_n + Int64(2 * mh + hp) * sgq_h + Int64(16 * rsh + a4),
                gqr[None, mh],
            )
        for m in cutlass.range_constexpr(HL_ * NB_ // 128):
            idx = 4 * lane + 128 * m
            f4q = ld_f4(mDDgq, row * Int64(HL_ * NB_) + Int64(idx))
            cute.autovec_copy(
                f4q,
                cute.make_tensor(
                    sptr(s_dgq, wi * (HL_ * NB_) + idx, Float32, 16), cute.make_layout(4)
                ),
            )
        hpart = lane & (G_LPH - 1)
        hactive = lane < G_LPH * HL_
        hcl = cutlass.min(lane // G_LPH, HL_ - 1)
        rixb = ((p64 * Int64(HL_) + Int64(hcl)) * nrc64 + Int64(iw)) * Int64(PC)
        hmh = ld(mHm, row * Int64(H_) + Int64(hcl))
        ddr = cute.make_rmem_tensor(cute.make_layout(G_NU), Float32)
        for u in cutlass.range_constexpr(G_NU):
            c = G_LPH * u + hpart
            ddr[u] = fsel(
                c < NCH,
                ld(mDD, (row * Int64(HL_) + Int64(hcl)) * Int64(CD_) + Int64(c if c < NCH else 0))
                * hmh,
                0.0,
            )
        rowc = row * Int64(C)
        wrowc = wrow * Int64(C)
        prow = wrow * Int64(PC)
        # Preserve the direct gate's full displacement-gradient clear, partitioned across the four independent
        # row warps.  The later list backward overwrites every candidate slot.
        znd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        znd4.fill(0.0)
        for zq in cutlass.range(ks * 32 + lane, (C * 3) // 4, gk * 32):
            cute.autovec_copy(
                znd4,
                cute.make_tensor(
                    sptr(mG2nd, rowc * Int64(3) + Int64(4 * zq), Float32, 16), cute.make_layout(4)
                ),
            )
        npair = Int32(0)
        prevc = Int32(-1)
        ncand = Int32(0)
        cb = Int32(0)
        scanning = Int32(1)
        # the next chunk's distances (the dead test itself) are loaded one chunk ahead
        distn = ld(mDist, rowc + Int64(lane))
        while cb < C and scanning != Int32(0):
            lv_ = cb + lane
            dist = distn
            if cb + Int32(32) < C:
                distn = ld(mDist, rowc + Int64(lv_ + 32))
            lv = dist < far
            all_live = cute.arch.vote_all_sync(lv)
            # compaction of the live slots inside the envelope cutoff (every other w is exactly 0)
            cand = lv and dist < c0
            col = Int32(0)
            if cand:
                col = ld(mCol, rowc + Int64(lv_))
            ballc = cute.arch.vote_ballot_sync(cand)
            lower = Uint32(ballc) & ((Uint32(1) << lane) - Uint32(1))
            has_lower = lower != Uint32(0)
            prev_lane = isel(has_lower, Int32(cute.arch.bfind(lower)), Int32(0))
            pv = isel(has_lower, cute.arch.shuffle_sync(col, prev_lane), prevc)
            has_prev = has_lower or prevc >= Int32(0)
            stt = cand and ((not has_prev) or (col != pv))
            ball = cute.arch.vote_ballot_sync(stt)
            rank = cute.arch.popc(ball & ((Int32(1) << lane) - Int32(1)))
            if stt and ks == 0:
                st(mPcol, prow + Int64(npair + rank), col)
            kp0 = npair + rank - isel(stt, Int32(0), Int32(1))
            npair = npair + cute.arch.popc(ball)
            has_cand = Uint32(ballc) != Uint32(0)
            last_lane = isel(has_cand, Int32(cute.arch.bfind(Uint32(ballc))), Int32(0))
            prevc = isel(has_cand, cute.arch.shuffle_sync(col, last_lane), prevc)
            posc = ncand + cute.arch.popc(ballc & ((Int32(1) << lane) - Int32(1)))
            # All row warps scan in lockstep so they derive identical compacted ranks; one warp writes each entry.
            if cand and (posc % gk) == ks:
                st(mCmp, wrowc + Int64(posc), (kp0 << 16) | lv_)
            ncand = ncand + cute.arch.popc(ballc)
            cb = cb + Int32(32)
            if not all_live:
                scanning = Int32(0)
        if lane == 0 and ks == 0:
            st(mNpair, wrow, npair)
            st(mNc, wrow, ncand)
        # visibility of the compacted array among THIS ROW's gk warps only: a named barrier per row group (id 1 + the
        # row's slot in the CTA, 32 gk threads), so a CTA's out-of-range row never leaves a barrier half-reached
        cute.arch.barrier(barrier_id=Int32(1) + wi // gk, number_of_threads=Int32(32) * gk)
        singleton_pairs = ncand == npair
        # Give each warp a pair-aligned compacted-slot slice.  A pair never straddles two warps, so its original
        # slot order and reduction order are unchanged.
        s_lo = gate_pair_start(mCmp, wrowc, (ks * ncand) // gk, ncand, lane)
        s_hi = gate_pair_start(mCmp, wrowc, ((ks + 1) * ncand) // gk, ncand, lane)
        pkn = Int32(0)
        if ncand > 0:
            pkn = ld(mCmp, wrowc + Int64(s_lo + sln_ if s_lo + sln_ < ncand else Int32(0)))
        # pair accumulators (lane = list head)
        kcur = Int32(-1)
        aWv = Float32(0.0)
        aWt = Float32(0.0)
        aEv = Float32(0.0)
        aEt = Float32(0.0)
        num = cute.make_rmem_tensor(cute.make_layout(G_NU), Float32)
        num.fill(0.0)
        cm_T[0] = Float32(-1.0)
        cm_T[1] = Float32(0.0)
        cm_T[2] = Float32(0.0)
        for cb2 in cutlass.range(s_lo, s_hi, SBG):
            # ---------------- (a) lane = slot (lanes 16..31 mirror 0..15): dual geometry -> stash
            ce2 = cb2 + sln_
            lv2 = ce2 < s_hi
            pk2 = pkn
            cen2 = ce2 + SBG
            pkn = ld(mCmp, wrowc + Int64(cen2 if cen2 < ncand else Int32(0)))
            l2 = pk2 & Int32(0xFFFF)
            kp2 = pk2 >> 16
            # Pair runs are contiguous in the compacted list.  Mark the exact one-slot runs so mixed crystal rows
            # can use the direct singleton algebra without forcing every other pair in the row through it.
            pkm = cute.arch.shuffle_sync_up(pk2, 1)
            pkp = cute.arch.shuffle_sync_down(pk2, 1)
            if sln_ == 0:
                pkm = ld(mCmp, wrowc + Int64(ce2 - 1 if ce2 > 0 else Int32(0)))
            if sln_ == SBG - 1:
                pkp = ld(mCmp, wrowc + Int64(ce2 + 1 if ce2 + 1 < ncand else Int32(0)))
            single2 = (
                lv2
                and (ce2 == 0 or (pkm >> 16) != kp2)
                and (ce2 + 1 >= ncand or (pkp >> 16) != kp2)
            )
            so = rowc + Int64(l2)
            dist2 = Float32(0.0)
            col2 = Int32(0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            tx = Float32(0.0)
            ty = Float32(0.0)
            tz = Float32(0.0)
            lns = False
            if lv2:
                dist2 = ld(mDist, so)
                col2 = ld(mCol, so)
                rx = ld(mDisp, so * Int64(3))
                ry = ld(mDisp, so * Int64(3) + Int64(1))
                rz = ld(mDisp, so * Int64(3) + Int64(2))
                lns = dist2 > Float32(0.0)
                if lns:
                    tx = ld(mDDnd, so * Int64(3))
                    ty = ld(mDDnd, so * Int64(3) + Int64(1))
                    tz = ld(mDDnd, so * Int64(3) + Int64(2))
            R, d, dsafe, env, envp, ec, ea, eb, inside, xg, sh, shp, U, Y, V, F = slot_geom2(
                rx,
                ry,
                rz,
                tx,
                ty,
                tz,
                dist2,
                lns,
                lc,
                c0,
                a0,
                b0,
                tc0,
                ta0,
                tb0,
                m0,
                cub,
                rc0,
                False,
                fast_sqrt=True,
            )
            inw = lv2 and env.v > Float32(0.0)
            cm_tD, _cm_tpD = cut_taper_dual(d, Dl(c0, tc0), cm_dl)
            s_tp[0, sln_, wi] = cm_tD.v
            s_tp[1, sln_, wi] = cm_tD.t
            for r in cutlass.range_constexpr(4):
                s_st[2 * r, sln_, wi] = sh[r].v
                s_st[2 * r + 1, sln_, wi] = sh[r].t
            for a in cutlass.range_constexpr(16):
                s_st[8 + 2 * a, sln_, wi] = Y[a].v
                s_st[8 + 2 * a + 1, sln_, wi] = Y[a].t
            for c in cutlass.range_constexpr(NCH):
                s_st[40 + 2 * c, sln_, wi] = F[c].v
                s_st[40 + 2 * c + 1, sln_, wi] = F[c].t
            s_st[78, sln_, wi] = xg.v
            s_st[79, sln_, wi] = xg.t
            s_si[0, sln_, wi] = isel(inw, 1, 0) | isel(single2, 2, 0)
            s_si[1, sln_, wi] = col2
            s_si[2, sln_, wi] = kp2
            cute.arch.sync_warp()
            nb = cutlass.min(s_hi - cb2, SBG)
            # ---------------- (b) slot loop, lanes over basis channels: gate logits of the HL_ list heads
            for sl in cutlass.range(nb, unroll=G_UNR):
                jcur_gate = s_si[1, sl, wi]
                # the slot column's gk row (bytes): row base + column term, then 2 head strides per head
                gka = gkb0 + Int64(jcur_gate) * gksn
                dga = dgb0 + Int64(jcur_gate) * dgsn
                shv = s_st[2 * rsh, sl, wi]
                sht = s_st[2 * rsh + 1, sl, wi]
                yv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                yt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for e in cutlass.range_constexpr(4):
                    yv[e] = s_st[8 + 2 * (a4 + e), sl, wi]
                    yt[e] = s_st[8 + 2 * (a4 + e) + 1, sl, wi]
                r6 = cute.make_rmem_tensor(cute.make_layout(MH), Float32)
                for mh in cutlass.range_constexpr(MH):
                    hh = 2 * mh + hp
                    gk4 = ld_bf4_at(mGk, gka)
                    gka = gka + gksh
                    gt4 = ld_f4(mDDgk, dga)
                    dga = dga + dgsh
                    q4 = unpack_bf4(gqr[0, mh], gqr[1, mh])
                    qt4 = ld_f4(s_dgq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
                    pv2 = (Float32(0.0), Float32(0.0))
                    pt2 = (Float32(0.0), Float32(0.0))
                    for e2 in cutlass.range_constexpr(2):
                        e0 = 2 * e2
                        e1 = e0 + 1
                        q2 = (q4[e0], q4[e1])
                        gk2 = (gk4[e0], gk4[e1])
                        yv2 = (yv[e0], yv[e1])
                        gv2 = hmul2(q2, gk2)
                        gt2 = hfma2((qt4[e0], qt4[e1]), gk2, hmul2(q2, (gt4[e0], gt4[e1])))
                        pv2 = hfma2(gv2, yv2, pv2)
                        pt2 = hfma2(gt2, yv2, hfma2(gv2, (yt[e0], yt[e1]), pt2))
                    pv = pv2[0] + pv2[1]
                    pt = pt2[0] + pt2[1]
                    vv = shv * pv
                    vt = sht * pv + shv * pt
                    mine = fsel(b3 != 0, vt, vv)
                    oth = fsel(b3 != 0, vv, vt)
                    r6[mh] = mine + cute.arch.shuffle_sync_bfly(oth, offset=8)
                r4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for k4 in cutlass.range_constexpr(4):
                    if cutlass.const_expr(k4 < K3):
                        mine = fsel(b2 != 0, r6[K3 + k4], r6[k4])
                        oth = fsel(b2 != 0, r6[k4], r6[K3 + k4])
                        r4[k4] = mine + cute.arch.shuffle_sync_bfly(oth, offset=4)
                    else:
                        r4[k4] = Float32(0.0)
                b1s = ((lane >> 1) & 1) != 0
                b0s = (lane & 1) != 0
                for k2 in cutlass.range_constexpr(2):
                    mine = fsel(b1s, r4[2 + k2], r4[k2])
                    oth = fsel(b1s, r4[k2], r4[2 + k2])
                    r4[k2] = mine + cute.arch.shuffle_sync_bfly(oth, offset=2)
                mine1 = fsel(b0s, r4[1], r4[0])
                oth1 = fsel(b0s, r4[0], r4[1])
                prv = mine1 + cute.arch.shuffle_sync_bfly(oth1, offset=1)
                prt = cute.arch.shuffle_sync_bfly(prv, offset=8)
                kk3 = 2 * ((lane >> 1) & 1) + (lane & 1)
                cmb = Int32(0)
                if b3 == 0 and kk3 < K3:
                    xgd = Dl(s_st[78, sl, wi], s_st[79, sl, wi])
                    inws = (s_si[0, sl, wi] & Int32(1)) != 0
                    hw = 2 * (K3 * b2 + kk3) + hp
                    cmk = prv >= Float32(-CLAMP) and prv <= Float32(CLAMP)
                    s_ = Dl(
                        cute.arch.fmin(cute.arch.fmax(prv, Float32(-CLAMP)), Float32(CLAMP)),
                        fsel(cmk, prt, 0.0),
                    )
                    if cutlass.const_expr(RAD_CLAMP_SOFT_KNEE is not None):  # soft knee
                        gs_v, gs_g = gate_soft2(prv)
                        s_ = Dl(gs_v, gs_g * prt)
                        cmk = prv >= Float32(-_GC_A) and prv <= Float32(
                            _GC_A
                        )  # bit = inside the knee
                    xw = (
                        xgd + Dl(s_tp[0, sl, wi], s_tp[1, sl, wi]) * s_
                    )  # the gate tapered per image: t(d) sat(s)
                    w = dexp(xw)
                    s_ys[2 * hw, sl, wi] = s_.v
                    s_ys[2 * hw + 1, sl, wi] = s_.t
                    singles = singleton_pairs or ((s_si[0, sl, wi] & Int32(2)) != 0)
                    s_st[80 + 2 * hw, sl, wi] = fsel(inws, w.v, 0.0)
                    s_st[80 + 2 * hw + 1, sl, wi] = fsel(inws, fsel(singles, xw.t, w.t), 0.0)
                    cmb = isel(cmk, Int32(1) << hw, Int32(0))
                cmb = cute.arch.warp_redux_sync(cmb, "or")
                if lane == 0:
                    singles = singleton_pairs or ((s_si[0, sl, wi] & Int32(2)) != 0)
                    st(
                        mCmb,
                        wrowc + Int64(cb2 + sl),
                        cmb | isel(singles, Int32(1) << HL_, Int32(0)),
                    )
            cute.arch.sync_warp()
            # ---------------- (c) slot loop, lane = list head: slot workspace + pair statistics -> pair records
            nbg = isel(singleton_pairs, Int32(0), nb)
            for sl2 in cutlass.range(nbg, unroll=G_UNR):
                kps = s_si[2, sl2, wi]
                slot_single = (s_si[0, sl2, wi] & Int32(2)) != 0
                if kps != kcur or slot_single:
                    if kcur >= 0:
                        has = aWv > Float32(0.0)
                        Ws = fsel(has, aWv, 1.0)
                        rWs = frcp(Ws)
                        A_ = aEv * rWs
                        et_ = (aEt - A_ * aWt) * rWs
                        er_ = A_
                        if hactive and hpart == 0:
                            rix = rixb + Int64(kcur)
                            ro = rix * Int64(4)
                            wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            # The direct (HL <= 12) gate writes the head-independent taper/tie record once.  Its
                            # lower register pressure tolerates the lane predicate and benefits from less traffic.
                            # recb carries the head-specific true log-W tangent and floor bit (sign of 1/W).
                            cm_flr = aWv < cm_em
                            cm_nT = cute.arch.fmax(cm_T[2], Float32(1.0))
                            wr4[0] = fsel(
                                has, flog(cute.arch.fmax(aWv, cm_em)), HARD
                            )  # b = log max(W, e^m); HARD: no in-window image
                            wr4[1] = fsel(cm_flr, 0.0, fsel(has, aWt * rWs, 0.0))
                            wr4[2] = fsel(has, er_, 0.0)
                            wr4[3] = fsel(has, et_, 0.0)
                            cute.autovec_copy(
                                wr4,
                                cute.make_tensor(sptr(mRec1, ro, Float32, 16), cute.make_layout(4)),
                            )
                            cm4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cm4[0] = fsel(has, cm_T[0], 0.0)
                            cm4[1] = fsel(has, cm_T[1] * frcp(cm_nT), 0.0)
                            cm4[2] = fsel(has, cm_nT, 0.0)
                            cm4[3] = Float32(0.0)
                            if hcl == 0:
                                cm_ro = (
                                    (p64 * nrc64 + Int64(iw)) * Int64(PC) + Int64(kcur)
                                ) * Int64(4)
                                cute.autovec_copy(
                                    cm4,
                                    cute.make_tensor(
                                        sptr(mRec1, cm_h1 + cm_ro, Float32, 16), cute.make_layout(4)
                                    ),
                                )
                            if not singleton_pairs:
                                wr2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                wr2[0] = fsel(has, A_, 0.0)
                                wr2[1] = fsel(has, fsel(cm_flr, -rWs, rWs), 0.0)
                                wr2[2] = fsel(
                                    has, et_, 0.0
                                )  # e' (k_lbwd2 reads A, 1/W, e' in one 16 B load)
                                wr2[3] = fsel(has, aWt * rWs, 0.0)  # true log-W tangent
                                cute.autovec_copy(
                                    wr2,
                                    cute.make_tensor(
                                        sptr(mRecB, rix * Int64(4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                )
                    kcur = isel(slot_single, Int32(-1), kps)
                    aWv = Float32(0.0)
                    aWt = Float32(0.0)
                    aEv = Float32(0.0)
                    aEt = Float32(0.0)
                    num.fill(0.0)
                    cm_T[0] = Float32(-1.0)
                    cm_T[1] = Float32(0.0)
                    cm_T[2] = Float32(0.0)
                wv = s_st[80 + 2 * hcl, sl2, wi]
                wt = s_st[80 + 2 * hcl + 1, sl2, wi]
                if slot_single:
                    erp = Float32(0.0)
                    fdt = Float32(0.0)
                    for u in cutlass.range_constexpr(G_NU):
                        c = G_LPH * u + hpart
                        if c < NCH:
                            fv = s_st[40 + 2 * c, sl2, wi]
                            erp = erp + fv * ddr[u]
                            fdt = fdt + s_st[40 + 2 * c + 1, sl2, wi] * ddr[u]
                    for rs_ in cutlass.range_constexpr(G_LSH):
                        erp = erp + cute.arch.shuffle_sync_bfly(erp, offset=1 << rs_)
                        fdt = fdt + cute.arch.shuffle_sync_bfly(fdt, offset=1 << rs_)
                    if hactive and hpart == 0:
                        has = wv > Float32(0.0)
                        rix = rixb + Int64(kps)
                        wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cm_flr = wv < cm_em  # a one-image pair: W = w, T = t(d), no tie
                        cm4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cm4[0] = fsel(has, s_tp[0, sl2, wi], 0.0)
                        cm4[1] = fsel(has, s_tp[1, sl2, wi], 0.0)
                        cm4[2] = fsel(has, 1.0, 0.0)
                        cm4[3] = Float32(0.0)
                        if hcl == 0:
                            cm_ro = ((p64 * nrc64 + Int64(iw)) * Int64(PC) + Int64(kps)) * Int64(4)
                            cute.autovec_copy(
                                cm4,
                                cute.make_tensor(
                                    sptr(mRec1, cm_h1 + cm_ro, Float32, 16), cute.make_layout(4)
                                ),
                            )
                        wr4[0] = fsel(
                            has, flog(cute.arch.fmax(wv, cm_em)), HARD
                        )  # b = log max(w, e^m); HARD: not in the window
                        wr4[1] = fsel(cm_flr, 0.0, fsel(has, wt, 0.0))
                        wr4[2] = fsel(has, erp, 0.0)
                        wr4[3] = fsel(has, fdt, 0.0)
                        cute.autovec_copy(
                            wr4,
                            cute.make_tensor(
                                sptr(mRec1, rix * Int64(4), Float32, 16), cute.make_layout(4)
                            ),
                        )
                        # k_lbwd2's branch-free multi-image path loads recb for EVERY slot of a mixed row: give the
                        # one-image pair an initialized record (its values are never selected)
                        wz4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        wz4.fill(0.0)
                        cute.autovec_copy(
                            wz4,
                            cute.make_tensor(
                                sptr(mRecB, rix * Int64(4), Float32, 16), cute.make_layout(4)
                            ),
                        )
                else:
                    fd2 = (Float32(0.0), Float32(0.0))
                    if cutlass.const_expr(G_NU == 10):
                        for u2 in cutlass.range_constexpr(5):
                            u0 = 2 * u2
                            u1 = u0 + 1
                            c0_ = G_LPH * u0 + hpart
                            c1_ = G_LPH * u1 + hpart
                            fv0 = s_st[40 + 2 * c0_, sl2, wi]
                            ft0 = s_st[40 + 2 * c0_ + 1, sl2, wi]
                            du0 = ddr[u0]
                            fd2 = hfma2((fv0, ft0), (du0, du0), fd2)
                            fv1 = Float32(0.0)
                            if c1_ < NCH:
                                fv1 = s_st[40 + 2 * c1_, sl2, wi]
                                ft1 = s_st[40 + 2 * c1_ + 1, sl2, wi]
                                du1 = ddr[u1]
                                fd2 = hfma2((fv1, ft1), (du1, du1), fd2)
                            num[u0], num[u1] = hfma2((wv, wv), (fv0, fv1), (num[u0], num[u1]))
                    else:
                        for u in cutlass.range_constexpr(G_NU):
                            c = G_LPH * u + hpart
                            if c < NCH:
                                fv = s_st[40 + 2 * c, sl2, wi]
                                ft = s_st[40 + 2 * c + 1, sl2, wi]
                                du = ddr[u]
                                fd2 = hfma2((fv, ft), (du, du), fd2)
                                num[u] = num[u] + wv * fv
                    fdv, fdt = fd2
                    for rs_ in cutlass.range_constexpr(G_LSH):
                        fdv = fdv + cute.arch.shuffle_sync_bfly(fdv, offset=1 << rs_)
                        fdt = fdt + cute.arch.shuffle_sync_bfly(fdt, offset=1 << rs_)
                    aWv = aWv + wv
                    aWt = aWt + wt
                    aEv = aEv + wv * fdv
                    aEt = aEt + wt * fdv + wv * fdt
                    cm_ti = s_tp[0, sl2, wi]
                    if (s_si[0, sl2, wi] & Int32(1)) != Int32(0):  # in-window images only
                        if cm_ti > cm_T[0]:
                            cm_T[0] = cm_ti
                            cm_T[1] = s_tp[1, sl2, wi]
                            cm_T[2] = Float32(1.0)
                        elif (
                            cm_ti == cm_T[0]
                        ):  # an exact tie: T's tangent is the mean over the tied images (amin's split)
                            cm_T[1] = cm_T[1] + s_tp[1, sl2, wi]
                            cm_T[2] = cm_T[2] + Float32(1.0)
            nbs = isel(singleton_pairs, nb, Int32(0))
            for sl2 in cutlass.range(nbs, unroll=G_UNR):
                kps = s_si[2, sl2, wi]
                wv = s_st[80 + 2 * hcl, sl2, wi]
                wt = s_st[80 + 2 * hcl + 1, sl2, wi]
                erp = Float32(0.0)
                fdt = Float32(0.0)
                for u in cutlass.range_constexpr(G_NU):
                    c = G_LPH * u + hpart
                    if c < NCH:
                        fv = s_st[40 + 2 * c, sl2, wi]
                        erp = erp + fv * ddr[u]
                        fdt = fdt + s_st[40 + 2 * c + 1, sl2, wi] * ddr[u]
                for rs_ in cutlass.range_constexpr(G_LSH):
                    erp = erp + cute.arch.shuffle_sync_bfly(erp, offset=1 << rs_)
                    fdt = fdt + cute.arch.shuffle_sync_bfly(fdt, offset=1 << rs_)
                if hactive and hpart == 0:
                    has = wv > Float32(0.0)
                    rix = rixb + Int64(kps)
                    wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cm_flr = wv < cm_em  # a one-image pair: W = w, T = t(d), no tie
                    cm4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cm4[0] = fsel(has, s_tp[0, sl2, wi], 0.0)
                    cm4[1] = fsel(has, s_tp[1, sl2, wi], 0.0)
                    cm4[2] = fsel(has, 1.0, 0.0)
                    cm4[3] = Float32(0.0)
                    if hcl == 0:
                        cm_ro = ((p64 * nrc64 + Int64(iw)) * Int64(PC) + Int64(kps)) * Int64(4)
                        cute.autovec_copy(
                            cm4,
                            cute.make_tensor(
                                sptr(mRec1, cm_h1 + cm_ro, Float32, 16), cute.make_layout(4)
                            ),
                        )
                    wr4[0] = fsel(
                        has, flog(cute.arch.fmax(wv, cm_em)), HARD
                    )  # b = log max(w, e^m); HARD: not in the window
                    wr4[1] = fsel(cm_flr, 0.0, fsel(has, wt, 0.0))
                    wr4[2] = fsel(has, erp, 0.0)
                    wr4[3] = fsel(has, fdt, 0.0)
                    cute.autovec_copy(
                        wr4,
                        cute.make_tensor(
                            sptr(mRec1, rix * Int64(4), Float32, 16), cute.make_layout(4)
                        ),
                    )
            cute.arch.sync_warp()
            ce3 = cb2 + lane
            if (
                lane < nb
            ):  # every slot: (w, w', sat(s), sat(s)') of each list head -> ONE 16 B wst record per (slot, head)
                # (k_lbwd2 reads the image weight dual and the gate factor t sat' / t' sat from one load; singleton
                # slots' weight entries are never read, so the unconditional store is harmless)
                for hh in cutlass.range_constexpr(HL_):
                    cm_rwo = ((wrow * Int64(HL_) + Int64(hh)) * Int64(C) + Int64(ce3)) * Int64(4)
                    cm_y4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cm_y4[0] = s_st[80 + 2 * hh, lane, wi]
                    cm_y4[1] = s_st[80 + 2 * hh + 1, lane, wi]
                    cm_y4[2] = s_ys[2 * hh, lane, wi]
                    cm_y4[3] = s_ys[2 * hh + 1, lane, wi]
                    cute.autovec_copy(
                        cm_y4,
                        cute.make_tensor(sptr(mWst, cm_rwo, Float32, 16), cute.make_layout(4)),
                    )
            cute.arch.sync_warp()
        if kcur >= 0:
            has = aWv > Float32(0.0)
            Ws = fsel(has, aWv, 1.0)
            rWs = frcp(Ws)
            A_ = aEv * rWs
            et_ = (aEt - A_ * aWt) * rWs
            er_ = A_
            if hactive and hpart == 0:
                rix = rixb + Int64(kcur)
                ro = rix * Int64(4)
                wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                # Direct gate: lane 0 writes the common taper/tie record once.
                cm_flr = aWv < cm_em
                cm_nT = cute.arch.fmax(cm_T[2], Float32(1.0))
                wr4[0] = fsel(
                    has, flog(cute.arch.fmax(aWv, cm_em)), HARD
                )  # b = log max(W, e^m); HARD: no in-window image
                wr4[1] = fsel(cm_flr, 0.0, fsel(has, aWt * rWs, 0.0))
                wr4[2] = fsel(has, er_, 0.0)
                wr4[3] = fsel(has, et_, 0.0)
                cute.autovec_copy(
                    wr4, cute.make_tensor(sptr(mRec1, ro, Float32, 16), cute.make_layout(4))
                )
                cm4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cm4[0] = fsel(has, cm_T[0], 0.0)
                cm4[1] = fsel(has, cm_T[1] * frcp(cm_nT), 0.0)
                cm4[2] = fsel(has, cm_nT, 0.0)
                cm4[3] = Float32(0.0)
                if hcl == 0:
                    cm_ro = ((p64 * nrc64 + Int64(iw)) * Int64(PC) + Int64(kcur)) * Int64(4)
                    cute.autovec_copy(
                        cm4,
                        cute.make_tensor(
                            sptr(mRec1, cm_h1 + cm_ro, Float32, 16), cute.make_layout(4)
                        ),
                    )
                if not singleton_pairs:
                    wr2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    wr2[0] = fsel(has, A_, 0.0)
                    wr2[1] = fsel(has, fsel(cm_flr, -rWs, rWs), 0.0)
                    wr2[2] = fsel(has, et_, 0.0)  # e' (k_lbwd2 reads A, 1/W, e' in one 16 B load)
                    wr2[3] = fsel(has, aWt * rWs, 0.0)  # true log-W tangent
                    cute.autovec_copy(
                        wr2,
                        cute.make_tensor(
                            sptr(mRecB, rix * Int64(4), Float32, 16), cute.make_layout(4)
                        ),
                    )
    if rb == 0:
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        # Balance the reduction-target clears as (column, head-quarter) units so no row warp carries one whole
        # column while its peers idle.  Each element still has exactly one zero writer.
        for u in cutlass.range(gw, 4 * N, zstride):
            j = u // 4
            hq = u - 4 * j
            j64 = Int64(j)
            crow = p64 * N64 + j64
            for hh in cutlass.range_constexpr(H_ // 4):
                oz = ((p64 * Int64(H_) + Int64(hq * (H_ // 4) + hh)) * N64 + j64) * Int64(
                    DH_
                ) + Int64(4 * lane)
                cute.autovec_copy(
                    z4, cute.make_tensor(sptr(mG2k, oz, Float32, 16), cute.make_layout(4))
                )
                cute.autovec_copy(
                    z4, cute.make_tensor(sptr(mG2v, oz, Float32, 16), cute.make_layout(4))
                )
            for mz in cutlass.range_constexpr(HL_ * NB_ // 128):
                if hq == mz % 4:
                    cute.autovec_copy(
                        z4,
                        cute.make_tensor(
                            sptr(
                                mG2gk,
                                crow * Int64(HL_ * NB_) + Int64(128 * mz + 4 * lane),
                                Float32,
                                16,
                            ),
                            cute.make_layout(4),
                        ),
                    )
            if hq == 0 and lane < 3:
                st(mG2pos, crow * Int64(3) + Int64(lane), Float32(0.0))
                st(mG2pos64, crow * Int64(3) + Int64(lane), Float64(0.0))
        if gw == 0 and lane < 6:
            st(mG2par, p64 * Int64(6) + Int64(lane), Float32(0.0))


@cute.jit
def k_gw2(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDDgq: cute.Tensor,
    mDDgk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mDDnd: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mHm: cute.Tensor,
    mDD: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPst: cute.Tensor,
    mWst: cute.Tensor,
    mCmp: cute.Tensor,
    mNc: cute.Tensor,
    mCmb: cute.Tensor,
    mRec1: cute.Tensor,
    mRecB: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2nd: cute.Tensor,
    mG2gk: cute.Tensor,
    mG2pos: cute.Tensor,
    mG2pos64: cute.Tensor,
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    rb: Int32,
    nrc: Int32,
    zstride: Int32,
    PC: Int32,
    C: Int32,
    lc: Float32,
    cub: Float32,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    bxoff: Int32,
):
    """warp per row.  Scan: the row's pairs (runs of consecutive live slots of one column) and the compaction of the
    live slots inside the envelope cutoff ((pair << 16) | slot).  Per batch of 32 compacted slots: (a) lane per slot:
    the dual slot geometry -> stash; (b) slot loop, lanes over (head parity, shell, 4 harmonics): the dual gate
    logits of all HL_ list heads from coalesced gk / dd_gk row loads (transpose-butterfly reduction over the basis),
    w = exp(m (1 - env) + clamp(s)); (c) slot loop, lane = list head: w -> slot workspace, clamp flags, and the pair
    statistics W = sum w, e = dD . bf16(g), A = dD . g (+ tangents) -> pair record when the pair ends (pairs without
    an in-cutoff slot get the empty record)."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, p, _ = cute.arch.block_idx()
    bx = bx - bxoff  # the conversion CTAs lead the launch grid
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_dgq = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * NB_, 4), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_st = smem.allocate_tensor(
        Float32,
        cute.make_layout((GST, SBG, 4), stride=(1, GST + 1, (GST + 1) * SBG)),
        byte_alignment=16,
    )
    s_si = smem.allocate_tensor(
        Int32, cute.make_layout((3, SBG, 4), stride=(1, 3, 3 * SBG)), byte_alignment=16
    )
    iw = bx * 4 + wi
    i = rb + iw
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    nrc64 = Int64(nrc)
    far = lc * 2.0
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    m0 = ld(mPar, Int64(3))
    rc0 = Float32(1.0) / c0
    tc0 = ld(mDDpar, p64 * Int64(6) + Int64(0))
    ta0 = ld(mDDpar, p64 * Int64(6) + Int64(1))
    tb0 = ld(mDDpar, p64 * Int64(6) + Int64(2))
    # smooth cutoff: per slot (t, t') and (sat(s), tangent) of every list head; the open pair's T / tie state
    s_tp = smem.allocate_tensor(
        Float32, cute.make_layout((2, SBG, 4), stride=(1, 2, 2 * SBG)), byte_alignment=16
    )
    s_ys = smem.allocate_tensor(
        Float32,
        cute.make_layout((2 * HL_, SBG, 4), stride=(1, 2 * HL_ + 1, (2 * HL_ + 1) * SBG)),
        byte_alignment=16,
    )
    cm_T = cute.make_rmem_tensor(
        cute.make_layout(3), Float32
    )  # the open pair: T, sum of T tangents at T, # at T
    cm_dl = Float32(CM_DELTA)
    cm_em = cute.math.exp2(m0 * Float32(LOG2E))  # e^m: the pair-bias floor
    _, cm_npk, _ = cute.arch.grid_dim()
    cm_h1 = (
        Int64(cm_npk) * Int64(HL_) * nrc64 * Int64(PC) * Int64(4)
    )  # rec1 plane 2 (the host's P HL nrc PC 4)
    _cm_hw = Int64(cm_npk) * nrc64 * Int64(C) * Int64(HL_) * Int64(2)  # wst plane 2 (P nrc C HL 2)
    hp = lane // 16
    qq = lane - hp * 16
    rsh = qq // 4
    a4 = (qq - rsh * 4) * 4
    b3 = (lane >> 3) & 1
    b2 = (lane >> 2) & 1
    sln_ = lane & (SBG - 1)
    gkb0 = (mGk.iterator + (p64 * sgk_p + Int64(hp) * sgk_h + Int64(16 * rsh + a4))).toint()
    gksn = sgk_n * Int64(2)
    gksh = sgk_h * Int64(4)
    dgb0 = (p64 * N64 * Int64(HL_) + Int64(hp)) * Int64(NB_) + Int64(16 * rsh + a4)
    dgsn = Int64(HL_ * NB_)
    dgsh = Int64(2 * NB_)
    if iw < nrc:
        row = p64 * NR64 + Int64(i)
        wrow = p64 * nrc64 + Int64(iw)
        gqr = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
        for mh in cutlass.range_constexpr(MH):
            ld_bf4_packed(
                mGq,
                p64 * sgq_p + Int64(i) * sgq_n + Int64(2 * mh + hp) * sgq_h + Int64(16 * rsh + a4),
                gqr[None, mh],
            )
        for m in cutlass.range_constexpr(HL_ * NB_ // 128):
            idx = 4 * lane + 128 * m
            f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            cute.autovec_copy(
                cute.make_tensor(
                    sptr(mDDgq, row * Int64(HL_ * NB_) + Int64(idx), Float32, 16),
                    cute.make_layout(4),
                ),
                f4,
            )
            cute.autovec_copy(
                f4,
                cute.make_tensor(
                    sptr(s_dgq, wi * (HL_ * NB_) + idx, Float32, 16), cute.make_layout(4)
                ),
            )
        hpart = lane & 1
        hactive = lane < 2 * HL_
        hcl = cutlass.min(lane // 2, HL_ - 1)
        hmh = ld(mHm, row * Int64(H_) + Int64(hcl))
        ddr = cute.make_rmem_tensor(cute.make_layout(10), Float32)
        for u in cutlass.range_constexpr(10):
            c = 2 * u + hpart
            ddr[u] = fsel(
                c < NCH,
                ld(mDD, (row * Int64(HL_) + Int64(hcl)) * Int64(CD_) + Int64(c if c < NCH else 0))
                * hmh,
                0.0,
            )
        rowc = row * Int64(C)
        wrowc = wrow * Int64(C)
        prow = wrow * Int64(PC)
        npair = Int32(0)
        prevc = Int32(-1)
        done = Int32(0)
        ncand = Int32(0)
        for cb in cutlass.range(0, C, 32):
            if done == 0:
                lv_ = cb + lane
                dist = ld(mDist, rowc + Int64(lv_))
                lv = dist < far
                lb = cute.arch.vote_ballot_sync(lv)
                nl = cute.arch.popc(lb)
                # compaction of the live slots inside the envelope cutoff (every other w is exactly 0)
                cand = lv and dist < c0
                col = Int32(0)
                if cand:
                    col = ld(mCol, rowc + Int64(lv_))
                ballc = cute.arch.vote_ballot_sync(cand)
                lower = Uint32(ballc) & ((Uint32(1) << lane) - Uint32(1))
                has_lower = lower != Uint32(0)
                prev_lane = isel(has_lower, Int32(cute.arch.bfind(lower)), Int32(0))
                pv = isel(has_lower, cute.arch.shuffle_sync(col, prev_lane), prevc)
                has_prev = has_lower or prevc >= Int32(0)
                stt = cand and ((not has_prev) or (col != pv))
                ball = cute.arch.vote_ballot_sync(stt)
                rank = cute.arch.popc(ball & ((Int32(1) << lane) - Int32(1)))
                if stt:
                    st(mPcol, prow + Int64(npair + rank), col)
                kp0 = npair + rank - isel(stt, Int32(0), Int32(1))
                npair = npair + cute.arch.popc(ball)
                has_cand = Uint32(ballc) != Uint32(0)
                last_lane = isel(has_cand, Int32(cute.arch.bfind(Uint32(ballc))), Int32(0))
                prevc = isel(has_cand, cute.arch.shuffle_sync(col, last_lane), prevc)
                posc = ncand + cute.arch.popc(ballc & ((Int32(1) << lane) - Int32(1)))
                if cand:
                    st(mCmp, wrowc + Int64(posc), (kp0 << 16) | lv_)
                ncand = ncand + cute.arch.popc(ballc)
                if nl < 32:
                    done = Int32(1)
        if lane == 0:
            st(mNpair, wrow, npair)
            st(mNc, wrow, ncand)
        cute.arch.sync_warp()
        singleton_pairs = ncand == npair
        pkn = Int32(0)
        if ncand > 0:
            pkn = ld(mCmp, wrowc + Int64(sln_ if sln_ < ncand else Int32(0)))
        # pair accumulators (lane = list head)
        kcur = Int32(-1)
        aWv = Float32(0.0)
        aWt = Float32(0.0)
        aEv = Float32(0.0)
        aEt = Float32(0.0)
        num = cute.make_rmem_tensor(cute.make_layout(10), Float32)
        num.fill(0.0)
        cm_T[0] = Float32(-1.0)
        cm_T[1] = Float32(0.0)
        cm_T[2] = Float32(0.0)
        for cb2 in cutlass.range(0, ncand, SBG):
            # ---------------- (a) lane = slot (lanes 16..31 mirror 0..15): dual geometry -> stash
            ce2 = cb2 + sln_
            lv2 = ce2 < ncand
            pk2 = pkn
            cen2 = ce2 + SBG
            pkn = ld(mCmp, wrowc + Int64(cen2 if cen2 < ncand else Int32(0)))
            l2 = pk2 & Int32(0xFFFF)
            kp2 = pk2 >> 16
            pkm = cute.arch.shuffle_sync_up(pk2, 1)
            pkp = cute.arch.shuffle_sync_down(pk2, 1)
            if sln_ == 0:
                pkm = ld(mCmp, wrowc + Int64(ce2 - 1 if ce2 > 0 else Int32(0)))
            if sln_ == SBG - 1:
                pkp = ld(mCmp, wrowc + Int64(ce2 + 1 if ce2 + 1 < ncand else Int32(0)))
            single2 = (
                lv2
                and (ce2 == 0 or (pkm >> 16) != kp2)
                and (ce2 + 1 >= ncand or (pkp >> 16) != kp2)
            )
            so = rowc + Int64(l2)
            dist2 = Float32(0.0)
            col2 = Int32(0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            tx = Float32(0.0)
            ty = Float32(0.0)
            tz = Float32(0.0)
            lns = False
            if lv2:
                dist2 = ld(mDist, so)
                col2 = ld(mCol, so)
                rx = ld(mDisp, so * Int64(3))
                ry = ld(mDisp, so * Int64(3) + Int64(1))
                rz = ld(mDisp, so * Int64(3) + Int64(2))
                lns = dist2 > Float32(0.0)
                if lns:
                    tx = ld(mDDnd, so * Int64(3))
                    ty = ld(mDDnd, so * Int64(3) + Int64(1))
                    tz = ld(mDDnd, so * Int64(3) + Int64(2))
            R, d, dsafe, env, envp, ec, ea, eb, inside, xg, sh, shp, U, Y, V, F = slot_geom2(
                rx,
                ry,
                rz,
                tx,
                ty,
                tz,
                dist2,
                lns,
                lc,
                c0,
                a0,
                b0,
                tc0,
                ta0,
                tb0,
                m0,
                cub,
                rc0,
                False,
            )
            inw = lv2 and env.v > Float32(0.0)
            cm_tD, _cm_tpD = cut_taper_dual(d, Dl(c0, tc0), cm_dl)
            s_tp[0, sln_, wi] = cm_tD.v
            s_tp[1, sln_, wi] = cm_tD.t
            for r in cutlass.range_constexpr(4):
                s_st[2 * r, sln_, wi] = sh[r].v
                s_st[2 * r + 1, sln_, wi] = sh[r].t
            for a in cutlass.range_constexpr(16):
                s_st[8 + 2 * a, sln_, wi] = Y[a].v
                s_st[8 + 2 * a + 1, sln_, wi] = Y[a].t
            for c in cutlass.range_constexpr(NCH):
                s_st[40 + 2 * c, sln_, wi] = F[c].v
                s_st[40 + 2 * c + 1, sln_, wi] = F[c].t
            s_st[78, sln_, wi] = xg.v
            s_st[79, sln_, wi] = xg.t
            s_si[0, sln_, wi] = isel(inw, 1, 0) | isel(single2, 2, 0)
            s_si[1, sln_, wi] = col2
            s_si[2, sln_, wi] = kp2
            cute.arch.sync_warp()
            nb = cutlass.min(ncand - cb2, SBG)
            # ---------------- (b) slot loop, lanes over basis channels: gate logits of the HL_ list heads
            # gk / dd_gk rows one slot ahead (the slot loop is load-latency bound; one slot of lookahead keeps the
            # register file under the 3-CTA/SM cap)
            # TODO-VERIFY(varhead): 16 MH lookahead floats per lane (96 at HL = 12, 128 at HL = 16) -- check spills
            # gk (bf16) is held packed (2 words per 4 channels): half the lookahead registers
            gkn = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
            gtn = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
            gkc = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
            gtc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
            j0n = s_si[1, 0, wi]
            # gk row addresses in bytes: lane base + column term per slot + 2 head strides per head
            gka = gkb0 + Int64(j0n) * gksn
            dga = dgb0 + Int64(j0n) * dgsn
            for mh in cutlass.range_constexpr(MH):
                hh = 2 * mh + hp
                ld_bf4_packed_at(mGk, gka, gkn[None, mh])
                gka = gka + gksh
                t4 = ld_f4(mDDgk, dga)
                dga = dga + dgsh
                for e in cutlass.range_constexpr(4):
                    gtn[e, mh] = t4[e]
            for sl in cutlass.range(nb):
                for mh in cutlass.range_constexpr(MH):
                    for e in cutlass.range_constexpr(2):
                        gkc[e, mh] = gkn[e, mh]
                    for e in cutlass.range_constexpr(4):
                        gtc[e, mh] = gtn[e, mh]
                if sl + 1 < nb:
                    jn = s_si[1, sl + 1, wi]
                    gkan = gkb0 + Int64(jn) * gksn
                    dgan = dgb0 + Int64(jn) * dgsn
                    for mh in cutlass.range_constexpr(MH):
                        hh = 2 * mh + hp
                        ld_bf4_packed_at(mGk, gkan, gkn[None, mh])
                        gkan = gkan + gksh
                        t4n = ld_f4(mDDgk, dgan)
                        dgan = dgan + dgsh
                        for e in cutlass.range_constexpr(4):
                            gtn[e, mh] = t4n[e]
                shv = s_st[2 * rsh, sl, wi]
                sht = s_st[2 * rsh + 1, sl, wi]
                yv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                yt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for e in cutlass.range_constexpr(4):
                    yv[e] = s_st[8 + 2 * (a4 + e), sl, wi]
                    yt[e] = s_st[8 + 2 * (a4 + e) + 1, sl, wi]
                vals = cute.make_rmem_tensor(cute.make_layout(2 * MH), Float32)
                for mh in cutlass.range_constexpr(MH):
                    hh = 2 * mh + hp
                    q4 = unpack_bf4(gqr[0, mh], gqr[1, mh])
                    qt4 = ld_f4(s_dgq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
                    gk4 = unpack_bf4(gkc[0, mh], gkc[1, mh])
                    pv2 = (Float32(0.0), Float32(0.0))
                    pt2 = (Float32(0.0), Float32(0.0))
                    for e2 in cutlass.range_constexpr(2):
                        e0 = 2 * e2
                        e1 = e0 + 1
                        q2 = (q4[e0], q4[e1])
                        gk2 = (gk4[e0], gk4[e1])
                        yv2 = (yv[e0], yv[e1])
                        gv2 = hmul2(q2, gk2)
                        gt2 = hfma2((qt4[e0], qt4[e1]), gk2, hmul2(q2, (gtc[e0, mh], gtc[e1, mh])))
                        pv2 = hfma2(gv2, yv2, pv2)
                        pt2 = hfma2(gt2, yv2, hfma2(gv2, (yt[e0], yt[e1]), pt2))
                    pv = pv2[0] + pv2[1]
                    pt = pt2[0] + pt2[1]
                    vals[mh] = shv * pv
                    vals[MH + mh] = sht * pv + shv * pt
                r6 = cute.make_rmem_tensor(cute.make_layout(MH), Float32)
                for k6 in cutlass.range_constexpr(MH):
                    mine = fsel(b3 != 0, vals[MH + k6], vals[k6])
                    oth = fsel(b3 != 0, vals[k6], vals[MH + k6])
                    r6[k6] = mine + cute.arch.shuffle_sync_bfly(oth, offset=8)
                r3 = cute.make_rmem_tensor(cute.make_layout(K3), Float32)
                for k3 in cutlass.range_constexpr(K3):
                    mine = fsel(b2 != 0, r6[K3 + k3], r6[k3])
                    oth = fsel(b2 != 0, r6[k3], r6[K3 + k3])
                    r3[k3] = mine + cute.arch.shuffle_sync_bfly(oth, offset=4)
                r4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for k4 in cutlass.range_constexpr(4):
                    if cutlass.const_expr(k4 < K3):
                        r4[k4] = r3[k4]
                    else:
                        r4[k4] = Float32(0.0)
                b1s = ((lane >> 1) & 1) != 0
                b0s = (lane & 1) != 0
                for k2 in cutlass.range_constexpr(2):
                    mine = fsel(b1s, r4[2 + k2], r4[k2])
                    oth = fsel(b1s, r4[k2], r4[2 + k2])
                    r4[k2] = mine + cute.arch.shuffle_sync_bfly(oth, offset=2)
                mine1 = fsel(b0s, r4[1], r4[0])
                oth1 = fsel(b0s, r4[0], r4[1])
                prv = mine1 + cute.arch.shuffle_sync_bfly(oth1, offset=1)
                prt = cute.arch.shuffle_sync_bfly(prv, offset=8)
                kk3 = 2 * ((lane >> 1) & 1) + (lane & 1)
                cmb = Int32(0)
                if b3 == 0 and kk3 < K3:
                    xgd = Dl(s_st[78, sl, wi], s_st[79, sl, wi])
                    inws = (s_si[0, sl, wi] & Int32(1)) != 0
                    hw = 2 * (K3 * b2 + kk3) + hp
                    cmk = prv >= Float32(-CLAMP) and prv <= Float32(CLAMP)
                    s_ = Dl(
                        cute.arch.fmin(cute.arch.fmax(prv, Float32(-CLAMP)), Float32(CLAMP)),
                        fsel(cmk, prt, 0.0),
                    )
                    if cutlass.const_expr(RAD_CLAMP_SOFT_KNEE is not None):  # soft knee
                        gs_v, gs_g = gate_soft2(prv)
                        s_ = Dl(gs_v, gs_g * prt)
                        cmk = prv >= Float32(-_GC_A) and prv <= Float32(
                            _GC_A
                        )  # bit = inside the knee
                    xw = (
                        xgd + Dl(s_tp[0, sl, wi], s_tp[1, sl, wi]) * s_
                    )  # the gate tapered per image: t(d) sat(s)
                    w = dexp(xw)
                    s_ys[2 * hw, sl, wi] = s_.v
                    s_ys[2 * hw + 1, sl, wi] = s_.t
                    s_st[80 + 2 * hw, sl, wi] = fsel(inws, w.v, 0.0)
                    s_st[80 + 2 * hw + 1, sl, wi] = fsel(
                        inws, fsel(singleton_pairs, xw.t, w.t), 0.0
                    )
                    cmb = isel(cmk, Int32(1) << hw, Int32(0))
                cmb = cute.arch.warp_redux_sync(cmb, "or")
                if lane == 0:
                    singles = singleton_pairs or ((s_si[0, sl, wi] & Int32(2)) != 0)
                    st(
                        mCmb,
                        wrowc + Int64(cb2 + sl),
                        cmb | isel(singles, Int32(1) << HL_, Int32(0)),
                    )
            cute.arch.sync_warp()
            # ---------------- (c) slot loop, lane = list head: slot workspace + pair statistics -> pair records
            nbg = isel(singleton_pairs, Int32(0), nb)
            for sl2 in cutlass.range(nbg):
                kps = s_si[2, sl2, wi]
                if kps != kcur:
                    if kcur >= 0:
                        has = aWv > Float32(0.0)
                        Ws = fsel(has, aWv, 1.0)
                        rWs = frcp(Ws)
                        A_ = aEv * rWs
                        et_ = (aEt - A_ * aWt) * rWs
                        er_ = A_
                        if hactive and hpart == 0:
                            rix = (
                                ((p64 * Int64(HL_) + Int64(hcl)) * nrc64 + Int64(iw)) * Int64(PC)
                            ) + Int64(kcur)
                            ro = rix * Int64(4)
                            wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            # Replicate taper/tie per head for coalesced stores; backward reads head 0's copy.  recb
                            # carries the head-specific true log-W tangent and floor bit (as the sign of 1/W).
                            cm_flr = aWv < cm_em
                            cm_nT = cute.arch.fmax(cm_T[2], Float32(1.0))
                            wr4[0] = fsel(
                                has, flog(cute.arch.fmax(aWv, cm_em)), HARD
                            )  # b = log max(W, e^m); HARD: no in-window image
                            wr4[1] = fsel(cm_flr, 0.0, fsel(has, aWt * rWs, 0.0))
                            wr4[2] = fsel(has, er_, 0.0)
                            wr4[3] = fsel(has, et_, 0.0)
                            cute.autovec_copy(
                                wr4,
                                cute.make_tensor(sptr(mRec1, ro, Float32, 16), cute.make_layout(4)),
                            )
                            cm4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cm4[0] = fsel(has, cm_T[0], 0.0)
                            cm4[1] = fsel(has, cm_T[1] * frcp(cm_nT), 0.0)
                            cm4[2] = fsel(has, cm_nT, 0.0)
                            cm4[3] = Float32(0.0)
                            cute.autovec_copy(
                                cm4,
                                cute.make_tensor(
                                    sptr(mRec1, cm_h1 + ro, Float32, 16), cute.make_layout(4)
                                ),
                            )
                            if not singleton_pairs:
                                wr2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                wr2[0] = fsel(has, A_, 0.0)
                                wr2[1] = fsel(has, fsel(cm_flr, -rWs, rWs), 0.0)
                                wr2[2] = fsel(
                                    has, et_, 0.0
                                )  # e' (k_lbwd2 reads A, 1/W, e' in one 16 B load)
                                wr2[3] = fsel(has, aWt * rWs, 0.0)  # true log-W tangent
                                cute.autovec_copy(
                                    wr2,
                                    cute.make_tensor(
                                        sptr(mRecB, rix * Int64(4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                )
                    kcur = kps
                    aWv = Float32(0.0)
                    aWt = Float32(0.0)
                    aEv = Float32(0.0)
                    aEt = Float32(0.0)
                    num.fill(0.0)
                    cm_T[0] = Float32(-1.0)
                    cm_T[1] = Float32(0.0)
                    cm_T[2] = Float32(0.0)
                wv = s_st[80 + 2 * hcl, sl2, wi]
                wt = s_st[80 + 2 * hcl + 1, sl2, wi]
                fd2 = (Float32(0.0), Float32(0.0))
                for u2 in cutlass.range_constexpr(5):
                    u0 = 2 * u2
                    u1 = u0 + 1
                    c0_ = 2 * u0 + hpart
                    c1_ = 2 * u1 + hpart
                    fv0 = s_st[40 + 2 * c0_, sl2, wi]
                    ft0 = s_st[40 + 2 * c0_ + 1, sl2, wi]
                    du0 = ddr[u0]
                    fd2 = hfma2((fv0, ft0), (du0, du0), fd2)
                    fv1 = Float32(0.0)
                    if c1_ < NCH:
                        fv1 = s_st[40 + 2 * c1_, sl2, wi]
                        ft1 = s_st[40 + 2 * c1_ + 1, sl2, wi]
                        du1 = ddr[u1]
                        fd2 = hfma2((fv1, ft1), (du1, du1), fd2)
                    num[u0], num[u1] = hfma2((wv, wv), (fv0, fv1), (num[u0], num[u1]))
                fdv, fdt = fd2
                fdv = fdv + cute.arch.shuffle_sync_bfly(fdv, offset=1)
                fdt = fdt + cute.arch.shuffle_sync_bfly(fdt, offset=1)
                aWv = aWv + wv
                aWt = aWt + wt
                aEv = aEv + wv * fdv
                aEt = aEt + wt * fdv + wv * fdt
                cm_ti = s_tp[0, sl2, wi]
                if (s_si[0, sl2, wi] & Int32(1)) != Int32(0):  # in-window images only
                    if cm_ti > cm_T[0]:
                        cm_T[0] = cm_ti
                        cm_T[1] = s_tp[1, sl2, wi]
                        cm_T[2] = Float32(1.0)
                    elif (
                        cm_ti == cm_T[0]
                    ):  # an exact tie: T's tangent is the mean over the tied images (amin's split)
                        cm_T[1] = cm_T[1] + s_tp[1, sl2, wi]
                        cm_T[2] = cm_T[2] + Float32(1.0)
            nbs = isel(singleton_pairs, nb, Int32(0))
            for sl2 in cutlass.range(nbs):
                kps = s_si[2, sl2, wi]
                wv = s_st[80 + 2 * hcl, sl2, wi]
                wt = s_st[80 + 2 * hcl + 1, sl2, wi]
                erp = Float32(0.0)
                fdt = Float32(0.0)
                for u in cutlass.range_constexpr(10):
                    c = 2 * u + hpart
                    if c < NCH:
                        fv = s_st[40 + 2 * c, sl2, wi]
                        erp = erp + fv * ddr[u]
                        fdt = fdt + s_st[40 + 2 * c + 1, sl2, wi] * ddr[u]
                erp = erp + cute.arch.shuffle_sync_bfly(erp, offset=1)
                fdt = fdt + cute.arch.shuffle_sync_bfly(fdt, offset=1)
                if hactive and hpart == 0:
                    has = wv > Float32(0.0)
                    rix = (
                        ((p64 * Int64(HL_) + Int64(hcl)) * nrc64 + Int64(iw)) * Int64(PC)
                    ) + Int64(kps)
                    wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cm_flr = wv < cm_em  # a one-image pair: W = w, T = t(d), no tie
                    cm4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cm4[0] = fsel(has, s_tp[0, sl2, wi], 0.0)
                    cm4[1] = fsel(has, s_tp[1, sl2, wi], 0.0)
                    cm4[2] = fsel(has, 1.0, 0.0)
                    cm4[3] = Float32(0.0)
                    cute.autovec_copy(
                        cm4,
                        cute.make_tensor(
                            sptr(mRec1, cm_h1 + rix * Int64(4), Float32, 16), cute.make_layout(4)
                        ),
                    )
                    wr4[0] = fsel(
                        has, flog(cute.arch.fmax(wv, cm_em)), HARD
                    )  # b = log max(w, e^m); HARD: not in the window
                    wr4[1] = fsel(cm_flr, 0.0, fsel(has, wt, 0.0))
                    wr4[2] = fsel(has, erp, 0.0)
                    wr4[3] = fsel(has, fdt, 0.0)
                    cute.autovec_copy(
                        wr4,
                        cute.make_tensor(
                            sptr(mRec1, rix * Int64(4), Float32, 16), cute.make_layout(4)
                        ),
                    )
            cute.arch.sync_warp()
            ce3 = cb2 + lane
            if (
                lane < nb
            ):  # every slot: (w, w', sat(s), sat(s)') of each list head -> ONE 16 B wst record per (slot, head)
                # (k_lbwd2 reads the image weight dual and the gate factor t sat' / t' sat from one load; singleton
                # slots' weight entries are never read, so the unconditional store is harmless)
                for hh in cutlass.range_constexpr(HL_):
                    cm_rwo = ((wrow * Int64(HL_) + Int64(hh)) * Int64(C) + Int64(ce3)) * Int64(4)
                    cm_y4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cm_y4[0] = s_st[80 + 2 * hh, lane, wi]
                    cm_y4[1] = s_st[80 + 2 * hh + 1, lane, wi]
                    cm_y4[2] = s_ys[2 * hh, lane, wi]
                    cm_y4[3] = s_ys[2 * hh + 1, lane, wi]
                    cute.autovec_copy(
                        cm_y4,
                        cute.make_tensor(sptr(mWst, cm_rwo, Float32, 16), cute.make_layout(4)),
                    )
            cute.arch.sync_warp()
        if kcur >= 0:
            has = aWv > Float32(0.0)
            Ws = fsel(has, aWv, 1.0)
            rWs = frcp(Ws)
            A_ = aEv * rWs
            et_ = (aEt - A_ * aWt) * rWs
            er_ = A_
            if hactive and hpart == 0:
                rix = (((p64 * Int64(HL_) + Int64(hcl)) * nrc64 + Int64(iw)) * Int64(PC)) + Int64(
                    kcur
                )
                ro = rix * Int64(4)
                wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                # Replicate the common taper/tie record per head for coalesced warp stores; backward reads head 0.
                cm_flr = aWv < cm_em
                cm_nT = cute.arch.fmax(cm_T[2], Float32(1.0))
                wr4[0] = fsel(
                    has, flog(cute.arch.fmax(aWv, cm_em)), HARD
                )  # b = log max(W, e^m); HARD: no in-window image
                wr4[1] = fsel(cm_flr, 0.0, fsel(has, aWt * rWs, 0.0))
                wr4[2] = fsel(has, er_, 0.0)
                wr4[3] = fsel(has, et_, 0.0)
                cute.autovec_copy(
                    wr4, cute.make_tensor(sptr(mRec1, ro, Float32, 16), cute.make_layout(4))
                )
                cm4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cm4[0] = fsel(has, cm_T[0], 0.0)
                cm4[1] = fsel(has, cm_T[1] * frcp(cm_nT), 0.0)
                cm4[2] = fsel(has, cm_nT, 0.0)
                cm4[3] = Float32(0.0)
                cute.autovec_copy(
                    cm4, cute.make_tensor(sptr(mRec1, cm_h1 + ro, Float32, 16), cute.make_layout(4))
                )
                if not singleton_pairs:
                    wr2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    wr2[0] = fsel(has, A_, 0.0)
                    wr2[1] = fsel(has, fsel(cm_flr, -rWs, rWs), 0.0)
                    wr2[2] = fsel(has, et_, 0.0)  # e' (k_lbwd2 reads A, 1/W, e' in one 16 B load)
                    wr2[3] = fsel(has, aWt * rWs, 0.0)  # true log-W tangent
                    cute.autovec_copy(
                        wr2,
                        cute.make_tensor(
                            sptr(mRecB, rix * Int64(4), Float32, 16), cute.make_layout(4)
                        ),
                    )
    if rb == 0:
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        for j in cutlass.range(iw, N, zstride):
            j64 = Int64(j)
            crow = p64 * N64 + j64
            for hz in cutlass.range_constexpr(H_):
                oz = ((p64 * Int64(H_) + Int64(hz)) * N64 + j64) * Int64(DH_) + Int64(4 * lane)
                cute.autovec_copy(
                    z4, cute.make_tensor(sptr(mG2k, oz, Float32, 16), cute.make_layout(4))
                )
                cute.autovec_copy(
                    z4, cute.make_tensor(sptr(mG2v, oz, Float32, 16), cute.make_layout(4))
                )
            for mz in cutlass.range_constexpr(HL_ * NB_ // 128):
                cute.autovec_copy(
                    z4,
                    cute.make_tensor(
                        sptr(
                            mG2gk, crow * Int64(HL_ * NB_) + Int64(128 * mz + 4 * lane), Float32, 16
                        ),
                        cute.make_layout(4),
                    ),
                )
            if lane < 3:
                st(mG2pos, crow * Int64(3) + Int64(lane), Float32(0.0))
                st(mG2pos64, crow * Int64(3) + Int64(lane), Float64(0.0))
        if iw == 0 and lane < 6:
            st(mG2par, p64 * Int64(6) + Int64(lane), Float32(0.0))


CVT_HG = 8
if not (H_ % CVT_HG == 0):
    raise AssertionError()
GATE_TAIL_CVT = False
CVT_U = 6


@cute.jit
def cvt_body(
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    p64,
    c,
    nchunk,
    hgrp,
    nseg,
    segcols,
    N: Int32,
    tidx,
):
    """dd_k / dd_v (fp32) of pack p -> bf16 copies (round to nearest: the oracle's bf16 cotangents of the bf16 dq /
    dk / dv) for the attention's cp.async operand stream; 8 elements per chunk, 6 chunks in flight per thread."""
    unit = c // nchunk
    cc = c - unit * nchunk
    hgidx = unit // nseg
    seg = unit - hgidx * nseg
    h0 = hgidx * hgrp
    hg = cutlass.min(hgrp, H_ - h0)
    col0 = seg * segcols
    ncol = cutlass.min(segcols, N - col0)
    n8unit = hg * ncol * (DH_ // 8)
    strd = nchunk * 128
    _, npk, _ = cute.arch.grid_dim()
    vpl = Int64(npk) * Int64(H_) * Int64(N) * Int64(DH_)
    for q0 in cutlass.range(cc * 128 + tidx, n8unit, strd * CVT_U):
        fk = cute.make_rmem_tensor(cute.make_layout((8, CVT_U), stride=(1, 8)), Float32)
        fv = cute.make_rmem_tensor(cute.make_layout((8, CVT_U), stride=(1, 8)), Float32)
        for u in cutlass.range_constexpr(CVT_U):
            q = q0 + u * strd
            if q < n8unit:
                off = ((p64 * Int64(H_) + Int64(h0)) * Int64(N) + Int64(col0)) * Int64(DH_) + Int64(
                    q
                ) * Int64(8)
                cute.autovec_copy(
                    cute.make_tensor(sptr(mDk, off, Float32, 16), cute.make_layout(8)), fk[None, u]
                )
                cute.autovec_copy(
                    cute.make_tensor(sptr(mDv, off, Float32, 16), cute.make_layout(8)), fv[None, u]
                )
        for u in cutlass.range_constexpr(CVT_U):
            q = q0 + u * strd
            if q < n8unit:
                off = ((p64 * Int64(H_) + Int64(h0)) * Int64(N) + Int64(col0)) * Int64(DH_) + Int64(
                    q
                ) * Int64(8)
                bk = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                bk.store(fk[None, u].load().to(BFloat16))
                cute.autovec_copy(
                    bk, cute.make_tensor(sptr(mKdb, off, BFloat16, 16), cute.make_layout(8))
                )
                bv8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                bv8.store(fv[None, u].load().to(BFloat16))
                cute.autovec_copy(
                    bv8, cute.make_tensor(sptr(mVdb, off, BFloat16, 16), cute.make_layout(8))
                )
                # the two bf16 residual planes of dd_v (planes 1 / 2 of the vdb workspace, P H N DH apart): the
                # attention's 3-plane dd_v operand streams in by cp.async instead of a synchronous fp32 load + split
                vr1 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                vr2 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                for x in cutlass.range_constexpr(8):
                    vr1[x] = (fv[x, u] - bv8[x].to(Float32)).to(BFloat16)
                    vr2[x] = (fv[x, u] - bv8[x].to(Float32) - vr1[x].to(Float32)).to(BFloat16)
                cute.autovec_copy(
                    vr1, cute.make_tensor(sptr(mVdb, off + vpl, BFloat16, 16), cute.make_layout(8))
                )
                # The third plane feeds only the dense heads' operand stream when the list path omits dd_v_lo2.
                if cutlass.const_expr(LIST_DDV_LO2):
                    cute.autovec_copy(
                        vr2,
                        cute.make_tensor(
                            sptr(mVdb, off + vpl + vpl, BFloat16, 16), cute.make_layout(8)
                        ),
                    )
                else:
                    if h0 + q // (ncol * (DH_ // 8)) >= HL_:
                        cute.autovec_copy(
                            vr2,
                            cute.make_tensor(
                                sptr(mVdb, off + vpl + vpl, BFloat16, 16), cute.make_layout(8)
                            ),
                        )


@cute.kernel
def k_gwc(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDDgq: cute.Tensor,
    mDDgk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mDDnd: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mHm: cute.Tensor,
    mDD: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPst: cute.Tensor,
    mWst: cute.Tensor,
    mCmp: cute.Tensor,
    mNc: cute.Tensor,
    mCmb: cute.Tensor,
    mRec1: cute.Tensor,
    mRecB: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2nd: cute.Tensor,
    mG2gk: cute.Tensor,
    mG2pos: cute.Tensor,
    mG2pos64: cute.Tensor,
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    PC: Int32,
    C: Int32,
    lc: Float32,
    cub: Float32,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    nrb: Int32,
    ncv: Int32,
    nchunk: Int32,
    hgrp: Int32,
    nseg: Int32,
    segcols: Int32,
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    gridx: Int32,
    do_cvt: Int32,
    mKblk: cute.Tensor,
    mKbor: cute.Tensor,
    gk: Int32,
):
    """the gate (CTAs bx < nrb of every pack) and the bf16 cotangent copies (CTAs bx >= nrb: pure streaming work that
    rides on the gate's idle memory bandwidth) in one launch; the branch is CTA-uniform (no CTA barriers in either)."""
    # PDL lets the dependent window grid become resident during this tail; its
    # first workspace reads are protected by griddepcontrol_wait.
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bxr, p, _ = cute.arch.block_idx()
    # the ncv streaming conversion CTAs (and the row-block scan) LEAD the grid: they start in the first wave and are
    # done long before the gate's last wave, instead of trailing every pack's gate CTAs
    bx = isel(bxr < ncv, bxr + nrb, bxr - ncv)
    if bx < nrb:
        if cutlass.const_expr(GATE_DIRECT):
            k_gw2_direct(
                mGq,
                mGk,
                mDDgq,
                mDDgk,
                mDisp,
                mDist,
                mCol,
                mDDnd,
                mPar,
                mDDpar,
                mHm,
                mDD,
                mNpair,
                mPcol,
                mPst,
                mWst,
                mCmp,
                mNc,
                mCmb,
                mRec1,
                mRecB,
                mG2k,
                mG2v,
                mG2nd,
                mG2gk,
                mG2pos,
                mG2pos64,
                mG2par,
                N,
                NR,
                rb,
                nrc,
                nrb * 4,
                PC,
                C,
                lc,
                cub,
                sgq_p,
                sgq_n,
                sgq_h,
                sgk_p,
                sgk_n,
                sgk_h,
                mDk,
                mDv,
                mKdb,
                mVdb,
                gk,
                ncv,
            )
        else:
            k_gw2(
                mGq,
                mGk,
                mDDgq,
                mDDgk,
                mDisp,
                mDist,
                mCol,
                mDDnd,
                mPar,
                mDDpar,
                mHm,
                mDD,
                mNpair,
                mPcol,
                mPst,
                mWst,
                mCmp,
                mNc,
                mCmb,
                mRec1,
                mRecB,
                mG2k,
                mG2v,
                mG2nd,
                mG2gk,
                mG2pos,
                mG2pos64,
                mG2par,
                N,
                NR,
                rb,
                nrc,
                nrb * 4,
                PC,
                C,
                lc,
                cub,
                sgq_p,
                sgq_n,
                sgq_h,
                sgk_p,
                sgk_n,
                sgk_h,
                ncv,
            )
    else:
        if bx == nrb:
            # the row blocks of k_attnL32 (one warp per pack; warp-collective only, no CTA barrier)
            if tidx < 32:
                blk_scan(
                    mSid,
                    mBlk,
                    Int64(p),
                    N,
                    nrc,
                    Int64(p) * Int64(N) + Int64(row0 + rb),
                    gridx,
                    cute.arch.lane_idx(),
                )
        if do_cvt != 0 and tidx < 128:
            cvt_body(mDk, mDv, mKdb, mVdb, Int64(p), bx - nrb, nchunk, hgrp, nseg, segcols, N, tidx)
    cute.arch.griddepcontrol_wait()  # PDL transitivity (install patch): every CTA joins the programmatic predecessor at the very end


# ----------------------------------------------------------------------------------------------- attention
@cute.jit
def dense_S(valid, S0, Sd0, scale, rx, ry, rz, tx, ty, tz, c1, a1, b1, tc1, ta1, tb1, m1, rc1, dl):
    """Dense sweep-0 score (dual) under the smooth contract: t(d) cap(x) + m (1 - env) inside c1, HARD beyond (t = 0
    there) and on invalid pairs (the caller zeroes their p).  The per-element identity-knee test skips the cap SFU work
    whenever |x| <= 8."""
    d, dz, rdn, dsafe, env, envp, ec, ea, eb = cm_dense_geom(
        valid, rx, ry, rz, tx, ty, tz, c1, a1, b1, tc1, ta1, tb1, rc1, False
    )
    eok = valid and env.v > Float32(0.0)
    bias = (1.0 - env) * m1
    tD, _tp = dense_taper_dual(d, Dl(c1, tc1), dl)
    x = S0 * scale
    xd = Sd0 * scale
    cc = x
    cp = Float32(1.0)
    incap = cute.arch.fmax(x, -x) <= Float32(_CM_KNEE)
    if not incap:
        cc, cp, _cpp = dense_cap3(x)
    S = fsel(eok, tD.v * cc + bias.v, HARD)
    Sd = fsel(eok, tD.t * cc + tD.v * cp * xd + bias.t, 0.0)
    return S, Sd


# ----------------------------------------------------------------------------------------------- attention (mma.sync)
LDB = 136  # bf16 smem row stride of a (32, 128) operand tile (272 B rows: 16-byte aligned, bank-staggered)
LDE = 40  # bf16 smem row stride of a (32, 32) elementwise tile


@cute.jit
def sptr(t: cute.Tensor, off, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(dtype, (t.iterator + off).toint(), t.memspace, assumed_align=align)


@cute.jit
def ld_bf4(t: cute.Tensor, off):
    """4 bf16 (8-byte aligned) -> 4 fp32 (exact)."""
    if cutlass.const_expr(HL_ <= 16):
        w = cute.make_rmem_tensor(cute.make_layout(2), Int32)
        cute.autovec_copy(cute.make_tensor(sptr(t, off, Int32, 8), cute.make_layout(2)), w)
        return unpack_bf4(w[0], w[1])
    else:
        b = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
        cute.autovec_copy(cute.make_tensor(sptr(t, off, BFloat16, 8), cute.make_layout(4)), b)
        f = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        f.store(b.load().to(Float32))
        return f


@cute.jit
def ld_bf4_packed(t: cute.Tensor, off, dst: cute.Tensor):
    """4 bf16 (8-byte aligned) -> 2 packed Int32 words in dst (register lookahead at half the fp32 footprint)."""
    cute.autovec_copy(cute.make_tensor(sptr(t, off, Int32, 8), cute.make_layout(2)), dst)


@cute.jit
def ld_bf4_at(t: cute.Tensor, addr):
    """4 bf16 at byte address addr (8-byte aligned, inside t's buffer) -> 4 fp32 (exact)."""
    w = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(Int32, addr, t.memspace, assumed_align=8), cute.make_layout(2)
        ),
        w,
    )
    return unpack_bf4(w[0], w[1])


@cute.jit
def ld_bf4_packed_at(t: cute.Tensor, addr, dst: cute.Tensor):
    """4 bf16 at byte address addr (8-byte aligned, inside t's buffer) -> 2 packed Int32 words in dst."""
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(Int32, addr, t.memspace, assumed_align=8), cute.make_layout(2)
        ),
        dst,
    )


@cute.jit
def unpack_bf4(w0, w1):
    """2 packed bf16x2 words -> 4 fp32 (exact: bf16 bits << 16)."""
    u = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    u[0] = w0 << 16
    u[1] = w0 & Int32(-65536)
    u[2] = w1 << 16
    u[3] = w1 & Int32(-65536)
    return cute.recast_tensor(u, Float32)


@cute.jit
def ld_f4(t: cute.Tensor, off):
    f = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.autovec_copy(cute.make_tensor(sptr(t, off, Float32, 16), cute.make_layout(4)), f)
    return f


@cute.jit
def ld_f4a(addr, ms):
    f = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.autovec_copy(
        cute.make_tensor(cute.make_ptr(Float32, addr, ms, assumed_align=16), cute.make_layout(4)), f
    )
    return f


@cute.jit
def ld_i2(t: cute.Tensor, off):
    w = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    cute.autovec_copy(cute.make_tensor(sptr(t, off, Int32, 8), cute.make_layout(2)), w)
    return w


@cute.jit
def ld_f2(t: cute.Tensor, off):
    f = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cute.autovec_copy(cute.make_tensor(sptr(t, off, Float32, 8), cute.make_layout(2)), f)
    return f


@cute.jit
def ld_f2a(addr, ms):
    f = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cute.autovec_copy(
        cute.make_tensor(cute.make_ptr(Float32, addr, ms, assumed_align=8), cute.make_layout(2)), f
    )
    return f


@cute.jit
def mma_ldm(tm: cute.TiledMma, thr, acc: cute.Tensor, sA: cute.Tensor, sB: cute.Tensor, cpA, cpB):
    """acc += A B^T with ldmatrix fragment loads (cpA / cpB: tiled copies matching the operand's smem majorness)."""
    rA = tm.make_fragment_A(thr.partition_A(sA))
    rB = tm.make_fragment_B(thr.partition_B(sB))
    cute.copy(cpA, cpA.partition_S(sA), cpA.retile(rA))
    cute.copy(cpB, cpB.partition_S(sB), cpB.retile(rB))
    cute.gemm(tm, acc, rA, rB, acc)


@cute.jit
def mma5(
    tm: cute.TiledMma,
    thr,
    aS: cute.Tensor,
    aSd: cute.Tensor,
    aP: cute.Tensor,
    aPd: cute.Tensor,
    sQ_: cute.Tensor,
    sQd_: cute.Tensor,
    sGo_: cute.Tensor,
    sK_: cute.Tensor,
    sKd_: cute.Tensor,
    sV_: cute.Tensor,
    sVd_: cute.Tensor,
    sVdlo_: cute.Tensor,
    sVdlo2_: cute.Tensor,
    cpA,
    cpB,
    lo2: cutlass.Constexpr[bool] = True,
):
    """S += Q K^T, Sd += Qd K^T + Q Kd^T, P += Go V^T, Pd += Go Vd^T: k-block interleaved (five independent
    accumulator chains per k-block, each operand fragment loaded once, next k-block's fragments loaded ahead)."""
    rQ = tm.make_fragment_A(thr.partition_A(sQ_))
    rQd = tm.make_fragment_A(thr.partition_A(sQd_))
    rGo = tm.make_fragment_A(thr.partition_A(sGo_))
    rK = tm.make_fragment_B(thr.partition_B(sK_))
    rKd = tm.make_fragment_B(thr.partition_B(sKd_))
    rV = tm.make_fragment_B(thr.partition_B(sV_))
    rVd = tm.make_fragment_B(thr.partition_B(sVd_))
    rVdlo = tm.make_fragment_B(thr.partition_B(sVdlo_))
    rVdlo2 = tm.make_fragment_B(thr.partition_B(sVdlo2_))
    cQ = cpA.partition_S(sQ_)
    cQd = cpA.partition_S(sQd_)
    cGo = cpA.partition_S(sGo_)
    cK = cpB.partition_S(sK_)
    cKd = cpB.partition_S(sKd_)
    cV = cpB.partition_S(sV_)
    cVd = cpB.partition_S(sVd_)
    cVdlo = cpB.partition_S(sVdlo_)
    cVdlo2 = cpB.partition_S(sVdlo2_)
    vQ_ = cpA.retile(rQ)
    vQd_ = cpA.retile(rQd)
    vGo_ = cpA.retile(rGo)
    vK_ = cpB.retile(rK)
    vKd_ = cpB.retile(rKd)
    vV_ = cpB.retile(rV)
    vVd_ = cpB.retile(rVd)
    vVdlo_ = cpB.retile(rVdlo)
    vVdlo2_ = cpB.retile(rVdlo2)
    nk = cute.size(cQ.shape[2])
    cute.copy(cpA, cQ[None, None, 0], vQ_[None, None, 0])
    cute.copy(cpA, cQd[None, None, 0], vQd_[None, None, 0])
    cute.copy(cpA, cGo[None, None, 0], vGo_[None, None, 0])
    cute.copy(cpB, cK[None, None, 0], vK_[None, None, 0])
    cute.copy(cpB, cKd[None, None, 0], vKd_[None, None, 0])
    cute.copy(cpB, cV[None, None, 0], vV_[None, None, 0])
    cute.copy(cpB, cVd[None, None, 0], vVd_[None, None, 0])
    cute.copy(cpB, cVdlo[None, None, 0], vVdlo_[None, None, 0])
    if cutlass.const_expr(lo2):
        cute.copy(cpB, cVdlo2[None, None, 0], vVdlo2_[None, None, 0])
    for kb in cutlass.range_constexpr(nk):
        if cutlass.const_expr(kb < nk - 1):
            cute.copy(cpA, cQ[None, None, kb + 1], vQ_[None, None, kb + 1])
            cute.copy(cpA, cQd[None, None, kb + 1], vQd_[None, None, kb + 1])
            cute.copy(cpA, cGo[None, None, kb + 1], vGo_[None, None, kb + 1])
            cute.copy(cpB, cK[None, None, kb + 1], vK_[None, None, kb + 1])
            cute.copy(cpB, cKd[None, None, kb + 1], vKd_[None, None, kb + 1])
            cute.copy(cpB, cV[None, None, kb + 1], vV_[None, None, kb + 1])
            cute.copy(cpB, cVd[None, None, kb + 1], vVd_[None, None, kb + 1])
            cute.copy(cpB, cVdlo[None, None, kb + 1], vVdlo_[None, None, kb + 1])
            if cutlass.const_expr(lo2):
                cute.copy(cpB, cVdlo2[None, None, kb + 1], vVdlo2_[None, None, kb + 1])
        cute.gemm(tm, aS, rQ[None, None, kb], rK[None, None, kb], aS)
        cute.gemm(tm, aSd, rQd[None, None, kb], rK[None, None, kb], aSd)
        cute.gemm(tm, aP, rGo[None, None, kb], rV[None, None, kb], aP)
        cute.gemm(tm, aSd, rQ[None, None, kb], rKd[None, None, kb], aSd)
        cute.gemm(tm, aPd, rGo[None, None, kb], rVd[None, None, kb], aPd)
        cute.gemm(tm, aPd, rGo[None, None, kb], rVdlo[None, None, kb], aPd)
        if cutlass.const_expr(lo2):
            cute.gemm(tm, aPd, rGo[None, None, kb], rVdlo2[None, None, kb], aPd)


# ----------------------------------------------------------------------------------------------- bf16 operand copies


# ----------------------------------------------------------------------------------------------- attention (64 x 32)
BM = 64  # query rows per CTA (16 warps)
BN = 32  # key columns per tile
NTH4 = 512


@cute.jit
def cpa16(atom, src: cute.Tensor, soff, dst: cute.Tensor, doff):
    """one 16-byte cp.async (8 bf16) global -> smem."""
    cute.copy(
        atom,
        cute.make_tensor(sptr(src, soff, BFloat16, 16), cute.make_layout(8)),
        cute.make_tensor(sptr(dst, doff, BFloat16, 16), cute.make_layout(8)),
    )


@cute.jit
def cpa16a(atom, saddr, sms, dst: cute.Tensor, doff):
    """One 16-byte cp.async from a precomputed global byte address to SMEM."""
    cute.copy(
        atom,
        cute.make_tensor(
            cute.make_ptr(BFloat16, saddr, sms, assumed_align=16), cute.make_layout(8)
        ),
        cute.make_tensor(sptr(dst, doff, BFloat16, 16), cute.make_layout(8)),
    )


@cute.jit
def issue_cols4(
    cpi, cpf, mAmask, mSid, mPos, mDpos, sCI, sCS, sCP, sCD, stg, p64, N64, N, j0, tidx
):
    """the key tile's column info (amask, sid, pos, dpos) -> smem stage stg (4-byte cp.async; columns past N get
    amask 0 by plain stores)."""
    if tidx < BN:
        j = j0 + tidx
        if j < N:
            ao = p64 * N64 + Int64(j)
            cute.copy(
                cpi,
                cute.make_tensor(mAmask.iterator + ao, cute.make_layout(1)),
                cute.make_tensor(sCI.iterator + (stg * BN + tidx), cute.make_layout(1)),
            )
            cute.copy(
                cpi,
                cute.make_tensor(mSid.iterator + ao, cute.make_layout(1)),
                cute.make_tensor(sCS.iterator + (stg * BN + tidx), cute.make_layout(1)),
            )
        else:
            sCI[stg * BN + tidx] = Int32(0)
            sCS[stg * BN + tidx] = Int32(-2)
    elif tidx < 4 * BN:
        t = tidx - BN
        a = 3 * j0 + t
        if a < 3 * N:
            go_ = p64 * N64 * Int64(3) + Int64(a)
            cute.copy(
                cpf,
                cute.make_tensor(mPos.iterator + go_, cute.make_layout(1)),
                cute.make_tensor(sCP.iterator + (stg * 3 * BN + t), cute.make_layout(1)),
            )
            cute.copy(
                cpf,
                cute.make_tensor(mDpos.iterator + go_, cute.make_layout(1)),
                cute.make_tensor(sCD.iterator + (stg * 3 * BN + t), cute.make_layout(1)),
            )
        else:
            sCP[stg * 3 * BN + t] = Float32(0.0)
            sCD[stg * 3 * BN + t] = Float32(0.0)


@cute.jit
def rec_fetch4(mPcol, mRec1, sNp, sCur, scl, kk4, r16, p64, N64, h64, PC, i0, wi, lane):
    """list heads: this lane's candidate pair (cursor + lane) of the warp's 4 rows -> registers."""
    for rq in cutlass.range_constexpr(4):
        sr = 4 * wi + rq
        si_ = i0 + sr
        k_ = sCur[sr] + lane
        kk4[rq] = k_
        scl[rq] = Int32(1 << 30)
        for z in cutlass.range_constexpr(4):
            r16[z, rq] = Float32(0.0)
        if k_ < sNp[sr]:
            scl[rq] = ld(mPcol, (p64 * N64 + Int64(si_)) * Int64(PC) + Int64(k_))
            sro = ((((p64 * Int64(HL_) + h64) * N64 + Int64(si_)) * Int64(PC)) + Int64(k_)) * Int64(
                4
            )
            cute.autovec_copy(
                cute.make_tensor(sptr(mRec1, sro, Float32, 16), cute.make_layout(4)), r16[None, rq]
            )


@cute.jit
def rec_scatter5(sCur, scl, kk4, r16, sRb, sRbt, sRe, sRet, sRk, j0, it, tidx, wi, lane):
    """list heads: the fetched pairs whose column falls in [j0, j0 + BN) -> record tiles, tagged with the consuming
    iteration (entries of earlier tiles never match: no clearing pass); cursors advance (lane 0 of the row's warp).
    No barrier: the caller places it (the tiles' previous readers must have passed a CTA barrier)."""
    for rq in cutlass.range_constexpr(4):
        sr = 4 * wi + rq
        scol = scl[rq]
        cons = scol < j0 + BN
        if cons and scol >= j0:
            sW = r16[0, rq]
            shs = sW > Float32(0.0)
            sRb[sr, scol - j0] = fsel(shs, flog(fsel(shs, sW, 1.0)), HARD)
            sRbt[sr, scol - j0] = r16[1, rq]
            sRe[sr, scol - j0] = r16[2, rq]
            sRet[sr, scol - j0] = r16[3, rq]
            sRk[sr, scol - j0] = (it << 10) | kk4[rq]
        bc = cute.arch.vote_ballot_sync(cons)
        if lane == 0:
            sCur[sr] = sCur[sr] + cute.arch.popc(bc)


@cute.jit
def rec_scatter6(sCur, scl, kk4, r16, sRb, sRbt, sRe, sRet, sRk, j0, it, tidx, wi, lane):
    """list heads, sweep 1: as rec_scatter5 for the sweep-0 pair values (S, Sdot, dP, dPdot) stored in the pair
    records (raw copies, no bias transform)."""
    for rq in cutlass.range_constexpr(4):
        sr = 4 * wi + rq
        scol = scl[rq]
        cons = scol < j0 + BN
        if cons and scol >= j0:
            sRb[sr, scol - j0] = r16[0, rq]
            sRbt[sr, scol - j0] = r16[1, rq]
            sRe[sr, scol - j0] = r16[2, rq]
            sRet[sr, scol - j0] = r16[3, rq]
            sRk[sr, scol - j0] = (it << 10) | kk4[rq]
        bc = cute.arch.vote_ballot_sync(cons)
        if lane == 0:
            sCur[sr] = sCur[sr] + cute.arch.popc(bc)


# ----------------------------------------------------------------------------------------------- list attention (pair-sparse)
LDR = BN + 1  # fp32 smem row stride of a raw (64, 32) score tile


@cute.jit
def gptr(base, off, t: cute.Tensor, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    """typed pointer base + off (base: a pointer into t's memory)."""
    return cute.make_ptr(dtype, (base + off).toint(), t.memspace, assumed_align=align)


@cute.jit
def win_fetch2t(pcb, rcb, rcb2, mRec, cur, npr, scl, r16, x8, PC, wi, lane):
    """win_fetch2 + the pair's (T, T') from the record's SECOND plane (base rcb2) -> x8: prefetched one window ahead
    with the first-plane record, so the smooth-cutoff load leaves the pair walk's critical path."""
    for rq in cutlass.range_constexpr(4):
        sr = 4 * wi + rq
        k_ = cur[rq] + lane
        scl[rq] = Int32(1 << 30)
        for z in cutlass.range_constexpr(4):
            r16[z, rq] = Float32(0.0)
        x8[0, rq] = Float32(0.0)
        x8[1, rq] = Float32(0.0)
        if k_ < npr[rq]:
            o_ = sr * PC + k_
            scl[rq] = (pcb + o_).load()
            cute.autovec_copy(
                cute.make_tensor(gptr(rcb, o_ * 4, mRec, Float32, 16), cute.make_layout(4)),
                r16[None, rq],
            )
            cute.autovec_copy(
                cute.make_tensor(gptr(rcb2, o_ * 4, mRec, Float32, 8), cute.make_layout(2)),
                x8[None, rq],
            )


@cute.jit
def win_fetch2rt(pcb, rcb, rcb2, mRec, cur, scl, r16, x8, PC, wi, lane):
    """win_fetch2r + the pair's (F, F') = second-plane record elements 2, 3 (base rcb2) -> x8 (sweep 1's dS factor,
    prefetched one window ahead with the first-plane record)."""
    for rq in cutlass.range_constexpr(4):
        sr = 4 * wi + rq
        k_ = cur[rq] - 32 + lane
        scl[rq] = Int32(-1)
        for z in cutlass.range_constexpr(4):
            r16[z, rq] = Float32(0.0)
        x8[0, rq] = Float32(0.0)
        x8[1, rq] = Float32(0.0)
        if k_ >= 0:
            o_ = sr * PC + k_
            scl[rq] = (pcb + o_).load()
            cute.autovec_copy(
                cute.make_tensor(gptr(rcb, o_ * 4, mRec, Float32, 16), cute.make_layout(4)),
                r16[None, rq],
            )
            cute.autovec_copy(
                cute.make_tensor(gptr(rcb2, o_ * 4 + 2, mRec, Float32, 8), cute.make_layout(2)),
                x8[None, rq],
            )


@cute.jit
def mma_ldm3(
    tm: cute.TiledMma,
    thr,
    acc: cute.Tensor,
    sA: cute.Tensor,
    sA2: cute.Tensor,
    sA3: cute.Tensor,
    sB: cute.Tensor,
    cpA,
    cpB,
):
    """acc += (A + A2 + A3) B^T; a three-bf16 expansion preserves an fp32 coefficient."""
    rA = tm.make_fragment_A(thr.partition_A(sA))
    rA2 = tm.make_fragment_A(thr.partition_A(sA2))
    rA3 = tm.make_fragment_A(thr.partition_A(sA3))
    rB = tm.make_fragment_B(thr.partition_B(sB))
    cute.copy(cpA, cpA.partition_S(sA), cpA.retile(rA))
    cute.copy(cpA, cpA.partition_S(sA2), cpA.retile(rA2))
    cute.copy(cpA, cpA.partition_S(sA3), cpA.retile(rA3))
    cute.copy(cpB, cpB.partition_S(sB), cpB.retile(rB))
    cute.gemm(tm, acc, rA, rB, acc)
    cute.gemm(tm, acc, rA2, rB, acc)
    cute.gemm(tm, acc, rA3, rB, acc)


@cute.jit
def mma_rows_s1(
    tm: cute.TiledMma,
    thr,
    accQ: cute.Tensor,
    accO: cute.Tensor,
    eDSd: cute.Tensor,
    eDS: cute.Tensor,
    ePd: cute.Tensor,
    ePdlo: cute.Tensor,
    eP: cute.Tensor,
    ePlo: cute.Tensor,
    tK: cute.Tensor,
    tKd: cute.Tensor,
    tV: cute.Tensor,
    tVd: cute.Tensor,
    tVdlo: cute.Tensor,
    tVdlo2: cute.Tensor,
    cpA,
    cpB,
):
    """The list sweep-1 row outputs, every operand fragment loaded once: accO += (P + Plo) Vd + (P + Plo)
    Vdlo + P Vdlo2 + (Pd + Pdlo) V; accQ += DSd K + DS Kd."""
    rA = tm.make_fragment_A(thr.partition_A(eP))
    rA2 = tm.make_fragment_A(thr.partition_A(ePlo))
    rB = tm.make_fragment_B(thr.partition_B(tVd))
    rB2 = tm.make_fragment_B(thr.partition_B(tVdlo))
    cute.copy(cpA, cpA.partition_S(eP), cpA.retile(rA))
    cute.copy(cpA, cpA.partition_S(ePlo), cpA.retile(rA2))
    cute.copy(cpB, cpB.partition_S(tVd), cpB.retile(rB))
    cute.copy(cpB, cpB.partition_S(tVdlo), cpB.retile(rB2))
    cute.gemm(tm, accO, rA, rB, accO)
    cute.gemm(tm, accO, rA2, rB, accO)
    cute.gemm(tm, accO, rA, rB2, accO)
    cute.copy(cpA, cpA.partition_S(ePd), cpA.retile(rA))
    cute.copy(cpA, cpA.partition_S(ePdlo), cpA.retile(rA2))
    cute.copy(cpB, cpB.partition_S(tV), cpB.retile(rB2))
    cute.gemm(tm, accO, rA, rB2, accO)
    cute.gemm(tm, accO, rA2, rB2, accO)
    cute.copy(cpA, cpA.partition_S(eDSd), cpA.retile(rA))
    cute.copy(cpB, cpB.partition_S(tK), cpB.retile(rB))
    cute.copy(cpA, cpA.partition_S(eDS), cpA.retile(rA2))
    cute.copy(cpB, cpB.partition_S(tKd), cpB.retile(rB2))
    cute.gemm(tm, accQ, rA, rB, accQ)
    cute.gemm(tm, accQ, rA2, rB2, accQ)


# ----------------------------------------------------------------------------------------------- list attention, 32-row tiles


@cute.jit
def blk_scan(
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    p64,
    N: Int32,
    nrc: Int32,
    sidbase: Int64,
    gridx: Int32,
    lane,
):
    """One warp: the ROW BLOCKS of pack p for k_attnL32 -- maximal runs of at most 32 consecutive rows of one sid
    (padding rows form sid -1 runs) -> mBlk[p] = [nblk, start_0, ..., start_{nblk-1}, N], mBor[p, n] = block of row n.
    Every row lies in exactly one block, blocks are ascending and contiguous, so the pair-exact key-tile skip of
    k_attnL32 applies unchanged; a block never straddles two samples, so a row block visits only its own sample's
    key blocks.  When the count exceeds the launch grid the fixed 32-row tiles are used instead (same exactness)."""
    # rows of the chunk: n in [0, nrc) is the column atom sidbase + n (sidbase = p * N + row0 + rb)
    N = nrc
    base = p64 * (Int64(nrc) + Int64(2))
    nblk = Int32(0)
    psid = Int32(-2)
    prs = Int32(-1)
    lmle = (Int32(2) << lane) - Int32(1)
    for cb in cutlass.range(0, N, 32):
        n = cb + lane
        inb = n < N
        s = ld(mSid, sidbase + Int64(cutlass.min(n, N - 1)))
        s = isel(inb, s, Int32(-2))
        sp = cute.arch.shuffle_sync_up(s, 1)
        sp = isel(lane == 0, psid, sp)
        isrun = inb and (s != sp)
        rs = isel(isrun, n, Int32(-1))
        rs = isel(lane == 0, cutlass.max(rs, prs), rs)
        for dsh in cutlass.range_constexpr(5):
            qv = cute.arch.shuffle_sync_up(rs, 1 << dsh)
            rs = cutlass.max(rs, qv)
        isblk = inb and (((n - rs) & 31) == 0)
        ball = cute.arch.vote_ballot_sync(isblk)
        # inclusive start count - 1: the block this row belongs to (= the exclusive count for a start row)
        bid = nblk + cute.arch.popc(ball & lmle) - Int32(1)
        if isblk:
            st(mBlk, base + Int64(1 + bid), n)
        nblk = nblk + cute.arch.popc(ball)
        psid = cute.arch.shuffle_sync(s, 31)
        prs = cute.arch.shuffle_sync(rs, 31)
    if nblk > gridx:
        nblk = (N + 31) // 32
        for b in cutlass.range(lane, nblk, 32):
            st(mBlk, base + Int64(1 + b), b * 32)
    if lane == 0:
        st(mBlk, base, nblk)
        st(mBlk, base + Int64(1 + nblk), N)


BM2 = 32  # query rows per CTA of k_attnL32 (8 warps, 2 CTAs / SM: single-stage key buffers)
NTH2 = 256


@cute.jit
def blk_scan_smem(sSid: cute.Tensor, sBk: cute.Tensor, nrc: Int32, gridx: Int32, lane):
    """blk_scan (one warp) over the chunk's sids staged in smem -> sBk = [nblk, start_0, .., start_{nblk-1}, nrc]: the
    identical row blocks (k_win derives them from the inputs before the gate completes)."""
    N = nrc
    cap = Int32(ORD_CAP // 32 + 6)
    nblk = Int32(0)
    psid = Int32(-2)
    prs = Int32(-1)
    lmle = (Int32(2) << lane) - Int32(1)
    for cb in cutlass.range(0, N, 32):
        n = cb + lane
        inb = n < N
        s = sSid[cutlass.min(n, N - 1)]
        s = isel(inb, s, Int32(-2))
        sp = cute.arch.shuffle_sync_up(s, 1)
        sp = isel(lane == 0, psid, sp)
        isrun = inb and (s != sp)
        rs = isel(isrun, n, Int32(-1))
        rs = isel(lane == 0, cutlass.max(rs, prs), rs)
        for dsh in cutlass.range_constexpr(5):
            qv = cute.arch.shuffle_sync_up(rs, 1 << dsh)
            rs = cutlass.max(rs, qv)
        isblk = inb and (((n - rs) & 31) == 0)
        ball = cute.arch.vote_ballot_sync(isblk)
        bid = nblk + cute.arch.popc(ball & lmle) - Int32(1)
        if isblk and bid < cap:
            sBk[1 + bid] = n
        nblk = nblk + cute.arch.popc(ball)
        psid = cute.arch.shuffle_sync(s, 31)
        prs = cute.arch.shuffle_sync(rs, 31)
    if nblk > gridx:
        nblk = (N + 31) // 32
        for b in cutlass.range(lane, nblk, 32):
            sBk[1 + b] = b * 32
    cute.arch.sync_warp()
    if lane == 0:
        sBk[0] = nblk
        sBk[1 + nblk] = N


BM2 = 32  # query rows per CTA of k_attnL32 (8 warps, 2 CTAs / SM: single-stage key buffers)
NTH2 = 256
DCH = 1  # dense column outputs in one 128-wide chunk


@cute.jit
def issue_rows2(
    cpa, mQ, mGo, sQ, sGo, p64, h64, N, i0, tidx, sq_p, sq_h, sq_n, sgo_p, sgo_n, sgo_h
):
    """issue_rows4 for BM2 rows / NTH2 threads."""
    for e in cutlass.range_constexpr(BM2 * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        ri = cutlass.min(i0 + r, N - 1)
        cpa16(cpa, mQ, p64 * sq_p + h64 * sq_h + Int64(ri) * sq_n + Int64(seg), sQ, r * LDB + seg)
        cpa16(
            cpa, mGo, p64 * sgo_p + Int64(ri) * sgo_n + h64 * sgo_h + Int64(seg), sGo, r * LDB + seg
        )


@cute.jit
def fetch_qd2(mDq, rqd, p64, N64, h64, N, i0, tidx):
    for e in cutlass.range_constexpr(BM2 * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        ri = cutlass.min(i0 + r, N - 1)
        cute.autovec_copy(
            cute.make_tensor(
                sptr(
                    mDq,
                    ((p64 * Int64(H_) + h64) * N64 + Int64(ri)) * Int64(DH_) + Int64(seg),
                    Int32,
                    16,
                ),
                cute.make_layout(8),
            ),
            rqd[None, e],
        )


@cute.jit
def store_qd2(rqd, sQd, tidx):
    for e in cutlass.range_constexpr(BM2 * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        fv8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        for j in cutlass.range_constexpr(8):
            fv8[j] = rqd[j, e].bitcast(Float32)
        bh8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
        bh8.store(fv8.load().to(BFloat16))
        cute.autovec_copy(
            bh8, cute.make_tensor(sptr(sQd, r * LDB + seg, BFloat16, 16), cute.make_layout(8))
        )


@cute.jit
def key_bases(mK, mV, mKdb, mVdb, mDv, p64, N64, h64, sk_p, sk_h, sv_p, sv_h):
    """Byte base addresses of the (pack, head) K / V / bf16 dK / bf16 dV slices (once per CTA)."""
    kba = (mK.iterator + (p64 * sk_p + h64 * sk_h)).toint()
    vba = (mV.iterator + (p64 * sv_p + h64 * sv_h)).toint()
    _, _, npk = cute.arch.grid_dim()
    dbo = (p64 * Int64(H_) + h64) * N64 * Int64(DH_ * 2)
    # vdb planes 1 / 2 (the bf16 residuals of dd_v, written by cvt_body) sit P H N DH elements apart
    vplb = Int64(npk) * Int64(H_) * N64 * Int64(DH_ * 2)
    return kba, vba, mKdb.iterator.toint() + dbo, mVdb.iterator.toint() + dbo, vplb


@cute.jit
def issue_keys3(
    cpa,
    kb_,
    mK,
    mV,
    mKdb,
    mVdb,
    mDv,
    sK,
    sV,
    sKd,
    sVd,
    sVdlo,
    sVdlo2,
    N,
    j0,
    tidx,
    sk_n,
    sv_n,
    lo2: cutlass.Constexpr[bool] = True,
):
    """issue_keys2 with the per-CTA slice bases hoisted; list heads can omit the third dd_v residual plane."""
    kba, vba, kdba, vdba, vplb = kb_
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        rj = cutlass.min(j0 + r, N - 1)
        do_ = r * DH_ + (seg ^ ((r & 7) << 3))  # KSW-swizzled, unpadded 256-byte key rows
        rj64 = Int64(rj)
        cpa16a(cpa, kba + rj64 * (sk_n * Int64(2)) + Int64(2 * seg), mK.memspace, sK, do_)
        cpa16a(cpa, vba + rj64 * (sv_n * Int64(2)) + Int64(2 * seg), mV.memspace, sV, do_)
        wob = rj64 * Int64(DH_ * 2) + Int64(2 * seg)
        cpa16a(cpa, kdba + wob, mKdb.memspace, sKd, do_)
        cpa16a(cpa, vdba + wob, mVdb.memspace, sVd, do_)
        cpa16a(cpa, vdba + vplb + wob, mVdb.memspace, sVdlo, do_)
        if cutlass.const_expr(lo2):
            cpa16a(cpa, vdba + vplb + vplb + wob, mVdb.memspace, sVdlo2, do_)


@cute.jit
def load_row_infoB(
    mHm,
    mAmask,
    mSid,
    mLse,
    mNpair,
    sRow,
    sNp,
    sAct,
    p64,
    N64,
    NR64,
    NRC64,
    row0,
    rb,
    h64,
    nrc,
    i0,
    blen,
    tidx,
    lane,
):
    """Row BLOCK [i0, i0 + blen) of the chunk: rows past the block length are inactive; the block's head-live
    flag (any live row) through a warp ballot (the whole last warp takes this branch).  Row i of the chunk is the
    call's row rb + i (row-indexed tensors, NR rows per pack) = column atom row0 + rb + i (amask / sid);
    per-row workspaces are chunk-indexed (nrc rows per pack)."""
    if tidx >= NTH2 - BM2:
        rr = tidx - (NTH2 - BM2)
        ri = i0 + rr
        inb = rr < blen
        rc = Int64(cutlass.min(ri, nrc - 1))
        rl = Int64(rb) + rc
        am = ld(mAmask, p64 * N64 + Int64(row0) + rl)
        sd = ld(mSid, p64 * N64 + Int64(row0) + rl)
        hm = ld(mHm, (p64 * NR64 + rl) * Int64(H_) + h64)
        rlse = ld(mLse, (p64 * Int64(H_) + h64) * NR64 + rl)
        np_ = ld(mNpair, p64 * NRC64 + rc)
        rok = inb and am != 0 and sd >= 0 and hm != Float32(0.0)
        rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rv4[0] = fsel(inb, rlse, 0.0)
        rv4[1] = fsel(rok, 1.0, 0.0)
        rv4[2] = fsel(inb, Float32(sd), -1.0)
        rv4[3] = Float32(0.0)
        cute.autovec_copy(
            rv4, cute.make_tensor(sptr(sRow, rr * 4, Float32, 16), cute.make_layout(4))
        )
        sNp[rr] = isel(rok, np_, 0)
        bl = cute.arch.vote_ballot_sync(rok)
        if lane == 0:
            sAct[0] = bl


PMAP_N = 4096  # gathered list windows need N <= PMAP_N (the list CTA's byte column -> key row map)
WIN_CONTIG = 1024  # list window table header >= WIN_CONTIG: contiguous greedy windows (count = header - WIN_CONTIG)
WBIG = 1 << 30  # window column-list pad (above every column; key loads clamp it to column N - 1)


@cute.jit
def wcol(mWin: cute.Tensor, wb, w, hdr, flg, N, lane):
    """Column of key row `lane` of list window w (WBIG past the window's columns): the GATHERED list (header < WIN_CONTIG:
    entries [BN w, BN w + BN) of the block's ascending distinct pair columns), a contiguous greedy window (header >=
    WIN_CONTIG: start + lane) or, beyond the window tables (flg false), the fixed tile w.  w >= 0."""
    v = Int32(WBIG)
    if flg:
        if hdr < WIN_CONTIG:
            ix = BN * w + lane
            if ix < hdr:
                v = ld(mWin, wb + Int64(1 + ix))
        else:
            bs = ld(mWin, wb + Int64(1 + cutlass.min(w, MAXB - 1)))
            if bs + lane < N:
                v = bs + lane
    else:
        if w * BN + lane < N:
            v = w * BN + lane
    return v


@cute.jit
def wcol_end(wc):
    """One past the window's largest column (every remaining pair column below it belongs to the window)."""
    return cute.arch.warp_redux_sync(isel(wc < Int32(WBIG), wc, Int32(-1)), "max") + Int32(1)


@cute.jit
def pair_bitmap_g(sBm: cute.Tensor, sPm: cute.Tensor, gath, scl, wc, wend, wi, lane):
    """pair_bitmap for a window given by its warp-held column list: bit t of row r iff the row has a pair in the
    window's column t (key row of a column: c - start, gathered: the CTA's column map sPm)."""
    j0n = cute.arch.shuffle_sync(wc, 0)
    for rq in cutlass.range_constexpr(4):
        sc_ = scl[rq]
        inw_ = sc_ >= j0n and sc_ < wend
        ps_ = sc_ - j0n
        if gath:
            if inw_:
                ps_ = Int32(sPm[sc_])
        bit_ = isel(inw_, Int32(1) << isel(inw_, ps_, Int32(0)), Int32(0))
        m_ = cute.arch.warp_redux_sync(bit_, "or")
        if lane == 0:
            sBm[4 * wi + rq] = m_


@cute.jit
def issue_keys_g(
    cpa,
    kb_,
    mK,
    mV,
    mKdb,
    mVdb,
    mDv,
    sK,
    sV,
    sKd,
    sVd,
    sVdlo,
    sVdlo2,
    N,
    wc,
    tidx,
    sk_n,
    sv_n,
    lo2: cutlass.Constexpr[bool] = True,
):
    """issue_keys3 for a GATHERED key window: key row r streams column wc[r] (the warp-held column list; pads load
    column N - 1, a finite row whose tile entries carry no pair)."""
    kba, vba, kdba, vdba, vplb = kb_
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        rj = cutlass.min(cute.arch.shuffle_sync(wc, r), N - 1)
        do_ = r * DH_ + (seg ^ ((r & 7) << 3))  # KSW-swizzled, unpadded 256-byte key rows
        rj64 = Int64(rj)
        cpa16a(cpa, kba + rj64 * (sk_n * Int64(2)) + Int64(2 * seg), mK.memspace, sK, do_)
        cpa16a(cpa, vba + rj64 * (sv_n * Int64(2)) + Int64(2 * seg), mV.memspace, sV, do_)
        wob = rj64 * Int64(DH_ * 2) + Int64(2 * seg)
        cpa16a(cpa, kdba + wob, mKdb.memspace, sKd, do_)
        cpa16a(cpa, vdba + wob, mVdb.memspace, sVd, do_)
        cpa16a(cpa, vdba + vplb + wob, mVdb.memspace, sVdlo, do_)
        if cutlass.const_expr(lo2):
            cpa16a(cpa, vdba + vplb + vplb + wob, mVdb.memspace, sVdlo2, do_)


@cute.jit
def attnL_body(
    smem,
    bz,
    hx,
    pz,
    mWin: cute.Tensor,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mDpos: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mKblk: cute.Tensor,
    mKbor: cute.Tensor,
    mRec1: cute.Tensor,
    mRec2: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    PC: Int32,
    scale: Float32,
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
    pre: Int32,
    pre_i0: Int32,
    pre_bl: Int32,
):
    """LIST heads: CTA per (row BLOCK of <= 32 rows, head, pack), 8 warps; row and key blocks are the sample-aligned
    runs of blk_scan (so a block visits only its own sample's key blocks), the key blocks holding a pair of the rows (exact
    skip), operands through the 2-stage cp.async ring as k_attn4.  The softmax algebra is PAIR-sparse: the MMA threads
    deposit the raw score tiles (sweep 0), and the row's warp walks the row's pair list (lane = pair, the pairs of the
    current key tile) -- every other tile entry has the HARD bias, p = 0 exactly.  Sweep 0: S, Sdot, dP, dPdot of the
    pair (+ record) -> pair workspace, row statistics (lane partials, warp reduced); sweep 1 (no score MMAs): the stored
    values -> p, pdot, dS, dSdot -> pair records and the bf16 operand tiles of the output MMAs (sparse writes, cleared
    after use)."""
    tidx, _, _ = cute.arch.thread_idx()
    _, _, npk = cute.arch.grid_dim()
    # packs in reverse launch order: the last CTAs write the pair records of the packs k_lbwd2 (forward order,
    # launched next) reads first, while they are still L2-resident
    p = npk - 1 - pz
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    h = hx
    rpl = cute.make_layout((BM2, LDB), stride=(LDB, 1))
    sQ = smem.allocate_tensor(BFloat16, rpl, byte_alignment=128)
    sQd = smem.allocate_tensor(BFloat16, rpl, byte_alignment=128)
    sGo = smem.allocate_tensor(BFloat16, rpl, byte_alignment=128)
    kpl = cute.make_layout((BN, DH_), stride=(DH_, 1))  # 256-byte rows, XOR-swizzled views below
    sK = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sKd = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sV = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sVd = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sVdlo = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    if cutlass.const_expr(LIST_DDV_LO2):
        sVdlo2 = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    else:
        sVdlo2 = sVdlo  # third dd_v plane unused by the list heads: alias, no allocation
    epl = cute.make_layout((BM2, LDE), stride=(LDE, 1))
    ETB = BM2 * LDE * 2
    # Element tiles in TWO buffers of seven bf16 tiles, alternating per sweep-1 window.  Clearing/filling one buffer
    # cannot race with the previous window's output MMAs reading the other, so no closing CTA barrier is needed.
    # Buffer 0 carries one extra tile so the sweep-0 raw-score tile sRw (16.5 KiB) fits over it.
    sU = smem.allocate_tensor(cutlass.Int8, cute.make_layout(14 * ETB), byte_alignment=128)
    sPb = cute.make_tensor(sptr(sU, 0 * ETB, BFloat16, 128), epl)
    sPdb = cute.make_tensor(sptr(sU, 1 * ETB, BFloat16, 128), epl)
    sDSb = cute.make_tensor(sptr(sU, 2 * ETB, BFloat16, 128), epl)
    sDSdb = cute.make_tensor(sptr(sU, 3 * ETB, BFloat16, 128), epl)
    sPlo = cute.make_tensor(sptr(sU, 4 * ETB, BFloat16, 128), epl)
    sPdlo = cute.make_tensor(sptr(sU, 5 * ETB, BFloat16, 128), epl)
    sRw = cute.make_tensor(sptr(sU, 0, Float32, 128), cute.make_layout(BM2 * LDR * 4))
    sRow = smem.allocate_tensor(
        Float32, cute.make_layout((BM2, 4), stride=(4, 1)), byte_alignment=16
    )
    sAct = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    sNp = smem.allocate_tensor(Int32, cute.make_layout(BM2), byte_alignment=16)
    # column -> key row of its GATHERED window (the windows' column sets are disjoint: one map serves them all)
    sPm = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(PMAP_N), byte_alignment=16)
    # per-block min / max pair column tables, aliased onto the raw score tile (sRw is first written in sweep 0,
    # after the barrier that ends the prologue's window construction)
    _sMn = cute.make_tensor(sptr(sRw, 0, Int32, 16), cute.make_layout(MAXB))
    _sMx = cute.make_tensor(sptr(sRw, MAXB + 3, Int32, 16), cute.make_layout(MAXB))
    # pair-occupancy bitmap of the current key window (row -> 32 column bits): MMA warps whose 16 x 8 score sub-tile
    # holds no pair skip the score MMAs (the pair walk reads raw scores at pair positions only)
    sBm = smem.allocate_tensor(Int32, cute.make_layout(BM2), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    h64 = Int64(h)
    NT = (N + BN - 1) // BN
    _big = Int32(1 << 30)
    mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    tmR = cute.make_tiled_mma(mma_op, (2, 4, 1))  # (32, 32) tiles: scores, row outputs (32, 128)
    tmC = cute.make_tiled_mma(mma_op, (2, 4, 1))  # (32, 32) tiles: column outputs (32, 128)
    thrR = tmR.get_slice(tidx)
    thrC = tmC.get_slice(tidx)
    ldA = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
    )
    ldAT = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
    )
    ldB = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16
    )
    ldBT = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), BFloat16
    )
    cpAkR = cute.make_tiled_copy_A(ldA, tmR).get_slice(tidx)
    cpBkR = cute.make_tiled_copy_B(ldB, tmR).get_slice(tidx)
    cpBnR = cute.make_tiled_copy_B(ldBT, tmR).get_slice(tidx)
    cpAmC = cute.make_tiled_copy_A(ldAT, tmC).get_slice(tidx)
    cpBnC = cute.make_tiled_copy_B(ldBT, tmC).get_slice(tidx)
    cpa = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )  # key tiles: L2-only (.cg)
    # single-use row operands (Q / Go): L2-only cp.async (.cg) keeps L1 for the reused key rows
    cpr = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )
    cS = thrR.partition_C(cute.make_identity_tensor((BM2, BN)))
    cO = thrR.partition_C(cute.make_identity_tensor((BM2, DH_)))
    cOC = thrC.partition_C(cute.make_identity_tensor((BN, DH_)))
    NE = cute.size(cS)
    NO = cute.size(cO)
    NOC = cute.size(cOC)
    vQ = cute.make_tensor(sQ.iterator, cute.make_layout((BM2, DH_), stride=(LDB, 1)))
    vQd = cute.make_tensor(sQd.iterator, cute.make_layout((BM2, DH_), stride=(LDB, 1)))
    vGo = cute.make_tensor(sGo.iterator, cute.make_layout((BM2, DH_), stride=(LDB, 1)))
    tQ = cute.make_tensor(sQ.iterator, cute.make_layout((DH_, BM2), stride=(1, LDB)))
    tQd = cute.make_tensor(sQd.iterator, cute.make_layout((DH_, BM2), stride=(1, LDB)))
    tGo = cute.make_tensor(sGo.iterator, cute.make_layout((DH_, BM2), stride=(1, LDB)))
    # Aligned 256-byte key rows with the 16-byte chunk index XORed by (row & 7): cp.async rows land on whole
    # 128-byte bank lines and every 8-row ldmatrix stays conflict-free (issue_keys3/issue_keys_g use this mapping).
    ksw = cute.make_swizzle(3, 3, 4)
    kst = cute.make_composed_layout(ksw, 0, cute.make_layout((BN, DH_), stride=(DH_, 1)))
    kstT = cute.make_composed_layout(ksw, 0, cute.make_layout((DH_, BN), stride=(1, DH_)))
    vK3 = cute.make_tensor(sK.iterator, kst)
    vKd3 = cute.make_tensor(sKd.iterator, kst)
    vV3 = cute.make_tensor(sV.iterator, kst)
    vVd3 = cute.make_tensor(sVd.iterator, kst)
    vVdlo3 = cute.make_tensor(sVdlo.iterator, kst)
    vVdlo23 = cute.make_tensor(sVdlo2.iterator, kst)
    tK3 = cute.make_tensor(sK.iterator, kstT)
    tKd3 = cute.make_tensor(sKd.iterator, kstT)
    tV3 = cute.make_tensor(sV.iterator, kstT)
    tVd3 = cute.make_tensor(sVd.iterator, kstT)
    tVdlo3 = cute.make_tensor(sVdlo.iterator, kstT)
    tVdlo23 = cute.make_tensor(sVdlo2.iterator, kstT)
    _eP = cute.make_tensor(sPb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    _ePd = cute.make_tensor(sPdb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    _eDS = cute.make_tensor(sDSb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    _eDSd = cute.make_tensor(sDSdb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    _ePdT = cute.make_tensor(sPdb.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    _eDST = cute.make_tensor(sDSb.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    _eDSdT = cute.make_tensor(sDSdb.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    _ePlo = cute.make_tensor(sPlo.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    _ePdlo = cute.make_tensor(sPdlo.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    _ePdloT = cute.make_tensor(sPdlo.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    NR64 = Int64(NR)
    NRC64 = Int64(nrc)
    rb64 = Int64(rb)
    kvb_ = (p64 * Int64(H_) + h64) * N64 * Int64(DH_)
    kb_ = key_bases(mK, mV, mKdb, mVdb, mDv, p64, N64, h64, sk_p, sk_h, sv_p, sv_h)
    # exact key-tile skip through the smem flag table (fixed BN-column key tiles); beyond MAXB tiles every key tile is
    # visited (exact: entries that are not pairs carry the HARD bias, p = 0)
    # key tiles: greedy BN-column WINDOWS over the rows' pair columns (a window starts at the first uncovered pair
    # column), built from per-fixed-block flags / min / max tables when the N columns fit MAXB blocks; beyond that
    # every fixed tile is visited (exact: entries that are not pairs carry the HARD bias, p = 0)
    nbk = NT
    flg = nbk <= MAXB
    bbase = p64 * (NRC64 + Int64(2))
    # row BLOCK bz of the pack (blk_scan: sample-aligned runs of <= 32 rows, or the fixed tiles); CTAs past the count
    # have no rows (every row belongs to exactly one block) -- CTA-uniform.  pre != 0: the caller's longest-first
    # ranking warp already read the block's row range (a live block)
    nb = Int32(0)
    i0 = pre_i0
    blen = pre_bl
    if pre == Int32(0):
        nb = ld(mBlk, bbase)
        if bz < nb:
            i0 = ld(mBlk, bbase + Int64(1 + bz))
            blen = ld(mBlk, bbase + Int64(2 + bz)) - i0
    if pre != Int32(0) or bz < nb:
        rqd = cute.make_rmem_tensor(cute.make_layout((8, BM2 * 16 // NTH2), stride=(1, 8)), Int32)
        fetch_qd2(mDq, rqd, p64, NR64, h64, NR, rb + i0, tidx)
        load_row_infoB(
            mHm,
            mAmask,
            mSid,
            mLse,
            mNpair,
            sRow,
            sNp,
            sAct,
            p64,
            N64,
            NR64,
            NRC64,
            row0,
            rb,
            h64,
            nrc,
            i0,
            blen,
            tidx,
            lane,
        )
        # the block's key windows, built once per row block by k_win (head-independent: the pair columns of the
        # block's live rows; a head's masked rows only make some windows contribute nothing): [count, starts..]
        gxw, _, _ = cute.arch.grid_dim()
        wb = (p64 * Int64(gxw) + Int64(bz)) * Int64(MAXB + 1)
        # window table header: the gathered list's column count, or WIN_CONTIG + the contiguous window count
        whdr = Int32(0)
        if flg:
            whdr = ld(mWin, wb)
        gath = flg and whdr < WIN_CONTIG
        if gath:
            for t in cutlass.range(tidx, whdr, NTH2):
                sPm[ld(mWin, wb + Int64(1 + t))] = cutlass.Uint8(t % BN)
        # the row operands and the first window's keys stream in during the prologue's row-info / window-table
        # latency (CTA-uniform; read straight from the window list, every path drains them before exit)
        issue_rows2(
            cpr,
            mQ,
            mGo,
            sQ,
            sGo,
            p64,
            h64,
            NR,
            rb + i0,
            tidx,
            sq_p,
            sq_h,
            sq_n,
            sgo_p,
            sgo_n,
            sgo_h,
        )
        cute.arch.cp_async_commit_group()
        nJ = isel(flg, isel(whdr < WIN_CONTIG, (whdr + BN - 1) // BN, whdr - WIN_CONTIG), nbk)
        # every warp holds the current (wcA) and the next (wcB) window's column list, lane t = key row t
        wcA = wcol(mWin, wb, Int32(0), whdr, flg, N, lane)
        wcB = wcol(mWin, wb, Int32(1), whdr, flg, N, lane)
        if nJ > 0:
            issue_keys_g(
                cpa,
                kb_,
                mK,
                mV,
                mKdb,
                mVdb,
                mDv,
                sK,
                sV,
                sKd,
                sVd,
                sVdlo,
                sVdlo2,
                N,
                wcA,
                tidx,
                sk_n,
                sv_n,
                LIST_DDV_LO2,
            )
        cute.arch.cp_async_commit_group()
        cute.arch.barrier()
        ract = sAct[0] != Int32(0)
        accQ = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, DH_)), Float32)
        accO = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, DH_)), Float32)
        accQ.fill(0.0)
        accO.fill(0.0)
        if ract:
            store_qd2(rqd, sQd, tidx)
            # a key tile holding none of the rows' pairs has the HARD bias everywhere -> p = 0 exactly and no
            # contribution to any output; flag the tiles holding a pair (exact skip)
            npr = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            lse4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for rq in cutlass.range_constexpr(4):
                sr = 4 * wi + rq
                snpf = sNp[sr]
                npr[rq] = snpf
                lse4[rq] = sRow[sr, 0]
            # per-CTA bases of the rows' pair lists / records: 32-bit offsets (row * PC + pair) below
            pcb = mPcol.iterator + (p64 * NRC64 + Int64(i0)) * Int64(PC)
            rb1 = mRec1.iterator + (
                ((p64 * Int64(HL_) + h64) * NRC64 + Int64(i0)) * Int64(PC)
            ) * Int64(4)
            rb2 = mRec2.iterator + (
                ((p64 * Int64(HL_) + h64) * NRC64 + Int64(i0)) * Int64(PC)
            ) * Int64(4)
            # Smooth cutoff: rec2 stays head-major.  The direct gate stores rec1 geometry once per pair; the
            # register-limited HL16 gate retains head-major replication for coalesced stores.
            cm_rbi = Int64(npk) * Int64(HL_) * NRC64 * Int64(PC) * Int64(4) + (
                ((p64 * Int64(HL_) + h64) * NRC64 + Int64(i0)) * Int64(PC)
            ) * Int64(4)
            cm_rbi1 = cm_rbi
            if cutlass.const_expr(GATE_DIRECT):
                cm_rbi1 = Int64(npk) * Int64(HL_) * NRC64 * Int64(PC) * Int64(4) + (
                    (p64 * NRC64 + Int64(i0)) * Int64(PC)
                ) * Int64(4)
            rb1c = mRec1.iterator + cm_rbi1  # rec1 records: T, T', tie count
            rb2c = mRec2.iterator + cm_rbi
            x8 = cute.make_rmem_tensor(
                cute.make_layout((2, 4)), Float32
            )  # prefetched (T, T') / (F, F') per row
            cur = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            scl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            r16 = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            for rq in cutlass.range_constexpr(4):
                cur[rq] = Int32(0)
            # sweep 0's first pair window (gate records, mostly from HBM) is in flight during the rest of the prologue
            win_fetch2t(pcb, rb1, rb1c, mRec1, cur, npr, scl, r16, x8, PC, wi, lane)
            wendA = wcol_end(wcA)
            pair_bitmap_g(sBm, sPm, gath, scl, wcA, wendA, wi, lane)
            st4 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            prv = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            psm = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            st4.fill(0.0)
            psm.fill(0.0)
            for rq in cutlass.range_constexpr(4):
                prv[rq] = Int32(-1)
            for sweep in cutlass.range_constexpr(2):
                if cutlass.const_expr(sweep == 1):
                    accQ.fill(0.0)
                    accO.fill(0.0)
                # the first key tile's candidate pairs (cursor 0) were fetched ahead (sweep 0: prologue; sweep 1: end of
                # sweep 0); later tiles' are fetched one tile ahead
                for tt in cutlass.range(nJ):
                    # sweep 1 walks the windows in reverse: its first window is sweep 0's last (key stage resident)
                    _wt = tt
                    if cutlass.const_expr(sweep == 1):
                        _wt = nJ - 1 - tt
                    # window wt = the warp-held column list wcA: pair columns in [j0, jend) are the window's (key row
                    # of column c: c - j0, gathered: sPm[c])
                    j0 = cute.arch.shuffle_sync(wcA, 0)
                    jend = wendA
                    # single key stage: the tile's operands were issued once the previous tile's last key reader passed
                    # its barrier (sweep 0: after the score MMAs; sweep 1: after the output MMAs)
                    nxt = tt + 1
                    if cutlass.const_expr(sweep == 0):
                        if nxt == nJ:
                            nxt = Int32(0)
                        # barrier A: this tile's operands are visible and every warp is done with the previous tile's
                        # raw score tile (pair walk)
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier()
                        vK = vK3
                        vKd = vKd3
                        vV = vV3
                        vVd = vVd3
                        aS = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aSd = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aP = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aPd = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aS.fill(0.0)
                        aSd.fill(0.0)
                        aP.fill(0.0)
                        aPd.fill(0.0)
                        # the warp's 16 x 8 sub-tile: rows 16 wm.., columns 8 wn..
                        sbw = sBm[(cS[0][0] // 16) * 16 + (lane & 15)]
                        anyp = cute.arch.vote_any_sync(
                            ((sbw >> ((cS[0][1] // 8) * 8)) & Int32(255)) != Int32(0)
                        )
                        if anyp:
                            mma5(
                                tmR,
                                thrR,
                                aS,
                                aSd,
                                aP,
                                aPd,
                                vQ,
                                vQd,
                                vGo,
                                vK,
                                vKd,
                                vV,
                                vVd,
                                vVdlo3,
                                vVdlo23,
                                cpAkR,
                                cpBkR,
                                LIST_DDV_LO2,
                            )
                            # only pair positions are ever read back: deposit those (the fragment's rows r, r + 8)
                            bmr = [sBm[cS[0][0]], sBm[cS[2][0]]]
                            for e in cutlass.range_constexpr(NE):
                                r_ = cS[e][0]
                                c_ = cS[e][1]
                                if ((bmr[e // 2] >> c_) & Int32(1)) != Int32(0):
                                    rw4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    rw4[0] = aS[e]
                                    rw4[1] = aSd[e]
                                    rw4[2] = aP[e]
                                    rw4[3] = aPd[e]
                                    cute.autovec_copy(
                                        rw4,
                                        cute.make_tensor(
                                            sptr(sRw, (r_ * LDR + c_) * 4, Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                    )
                        # raw scores visible; every warp is done reading the key stage -> the next tile's keys (sweep 1's
                        # first tile after the last one) stream in during the pair walk
                        cute.arch.barrier()
                        if tt + 1 < nJ:
                            issue_keys_g(
                                cpa,
                                kb_,
                                mK,
                                mV,
                                mKdb,
                                mVdb,
                                mDv,
                                sK,
                                sV,
                                sKd,
                                sVd,
                                sVdlo,
                                sVdlo2,
                                N,
                                wcB,
                                tidx,
                                sk_n,
                                sv_n,
                                LIST_DDV_LO2,
                            )
                        cute.arch.cp_async_commit_group()
                        # the row's warp: lane = pair of this key tile -- S, Sdot, dP, dPdot (+ the pair record: bias,
                        # bias tangent, dD . g and its tangent) -> pair workspace, row statistics
                        for rq in cutlass.range_constexpr(4):
                            sr = 4 * wi + rq
                            scol = scl[rq]
                            cons = scol < jend
                            cm_act = cons and scol >= j0
                            # the raw score of the lane's pair (clamped column for inactive lanes: an in-tile smem
                            # read whose value is never used)
                            cm_cc = cutlass.min(cutlass.max(scol - j0, Int32(0)), Int32(BN - 1))
                            if gath:
                                if cm_act:
                                    cm_cc = Int32(sPm[scol])
                            rw = ld_f4(sRw, (sr * LDR + cm_cc) * 4)
                            cm_x = rw[0] * scale
                            cm_xd = rw[1] * scale
                            pvt = Float32(0.0)
                            if cm_act:
                                bv = r16[
                                    0, rq
                                ]  # b = log max(W, e^m) from the gate (HARD: no in-window image)
                                # z = T cap(x) + b (b: the floored pair bias), its tangent T' cap + T cap' x' + b'
                                cm_o = cm_rbi + Int64((sr * PC + cur[rq] + lane) * 4)
                                cm_T2 = (
                                    x8[0, rq],
                                    x8[1, rq],
                                )  # (T, T'): prefetched with the window's records
                                cm_c = cm_x
                                cm_cp = Float32(1.0)
                                cm_cpp = Float32(0.0)
                                incap = cute.arch.fmax(cm_x, -cm_x) <= Float32(_CM_KNEE)
                                if not incap:
                                    cm_c, cm_cp, cm_cpp = cut_cap3(cm_x)
                                S = cm_T2[0] * cm_c + bv
                                Sd = cm_T2[1] * cm_c + cm_T2[0] * cm_cp * cm_xd + r16[1, rq]
                                cm_w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                # k_lbwd2 needs cap and its dual tangent at the tie/ramp site. They are already live
                                # here, so store them at every head geometry and avoid recomputing the cap tail there.
                                cm_w4[0] = cm_c
                                cm_w4[1] = cm_cp * cm_xd
                                cm_w4[2] = (
                                    cm_T2[0] * cm_cp
                                )  # F = T cap'(x): the q.k-path factor of dS
                                cm_w4[3] = cm_T2[1] * cm_cp + cm_T2[0] * cm_cpp * cm_xd
                                cute.autovec_copy(
                                    cm_w4,
                                    cute.make_tensor(
                                        sptr(mRec2, cm_o, Float32, 16), cute.make_layout(4)
                                    ),
                                )
                                dP = rw[2] + r16[2, rq]
                                dPd = rw[3] + r16[3, rq]
                                pv = fexp(S - lse4[rq])
                                pvt = pv
                                st4[4 * rq] = st4[4 * rq] + pv * Sd
                                st4[1 + 4 * rq] = st4[1 + 4 * rq] + pv * dP
                                st4[2 + 4 * rq] = st4[2 + 4 * rq] + pv * Sd * dP
                                st4[3 + 4 * rq] = st4[3 + 4 * rq] + pv * dPd
                                if nJ == 1:
                                    r16[0, rq] = pv
                                    r16[1, rq] = Sd
                                    r16[2, rq] = dP
                                    r16[3, rq] = dPd
                                    x8[0, rq] = cm_w4[2]
                                    x8[1, rq] = cm_w4[3]
                                else:
                                    w40 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    w40[0] = pv
                                    w40[1] = Sd
                                    w40[2] = dP
                                    w40[3] = dPd
                                    cute.autovec_copy(
                                        w40,
                                        cute.make_tensor(
                                            gptr(
                                                rb2,
                                                (sr * PC + cur[rq] + lane) * 4,
                                                mRec2,
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                    )
                            # lane-partial row sum of p (reduced once after the sweep, not per window)
                            psm[rq] = psm[rq] + pvt
                            bc = cute.arch.vote_ballot_sync(cons)
                            cur[rq] = cur[rq] + cute.arch.popc(bc)
                        if tt + 1 < nJ:
                            win_fetch2t(pcb, rb1, rb1c, mRec1, cur, npr, scl, r16, x8, PC, wi, lane)
                            # every MMA warp read this window's bitmap before the deposit barrier
                            wendB = wcol_end(wcB)
                            pair_bitmap_g(sBm, sPm, gath, scl, wcB, wendB, wi, lane)
                            # the next window becomes current; the one after streams in (consumed a window later)
                            wcA = wcB
                            wendA = wendB
                            wcB = wcol(mWin, wb, tt + 2, whdr, flg, N, lane)
                    else:
                        # the row's warp: clear the previous tile's entries of the bf16 operand tiles (every reader
                        # passed barrier A), then the pairs of this key tile -> p, pdot, dS, dSdot
                        # the warp's own 4 rows of the eight bf16 operand tiles (columns 0..31) -> 0 with 16-byte stores
                        ub = (tt & 1) * (7 * ETB)
                        eP_w = cute.make_tensor(
                            sptr(sU, ub, BFloat16, 128),
                            cute.make_layout((BM2, BN), stride=(LDE, 1)),
                        )
                        ePd_w = cute.make_tensor(
                            sptr(sU, ub + ETB, BFloat16, 128),
                            cute.make_layout((BM2, BN), stride=(LDE, 1)),
                        )
                        eDS_w = cute.make_tensor(
                            sptr(sU, ub + 2 * ETB, BFloat16, 128),
                            cute.make_layout((BM2, BN), stride=(LDE, 1)),
                        )
                        eDSd_w = cute.make_tensor(
                            sptr(sU, ub + 3 * ETB, BFloat16, 128),
                            cute.make_layout((BM2, BN), stride=(LDE, 1)),
                        )
                        ePlo_w = cute.make_tensor(
                            sptr(sU, ub + 4 * ETB, BFloat16, 128),
                            cute.make_layout((BM2, BN), stride=(LDE, 1)),
                        )
                        ePdlo_w = cute.make_tensor(
                            sptr(sU, ub + 5 * ETB, BFloat16, 128),
                            cute.make_layout((BM2, BN), stride=(LDE, 1)),
                        )
                        ePdlo2_w = cute.make_tensor(
                            sptr(sU, ub + 6 * ETB, BFloat16, 128),
                            cute.make_layout((BM2, BN), stride=(LDE, 1)),
                        )
                        ePdT_w = cute.make_tensor(
                            sptr(sU, ub + ETB, BFloat16, 128),
                            cute.make_layout((BN, BM2), stride=(1, LDE)),
                        )
                        eDST_w = cute.make_tensor(
                            sptr(sU, ub + 2 * ETB, BFloat16, 128),
                            cute.make_layout((BN, BM2), stride=(1, LDE)),
                        )
                        eDSdT_w = cute.make_tensor(
                            sptr(sU, ub + 3 * ETB, BFloat16, 128),
                            cute.make_layout((BN, BM2), stride=(1, LDE)),
                        )
                        ePdloT_w = cute.make_tensor(
                            sptr(sU, ub + 5 * ETB, BFloat16, 128),
                            cute.make_layout((BN, BM2), stride=(1, LDE)),
                        )
                        ePdlo2T_w = cute.make_tensor(
                            sptr(sU, ub + 6 * ETB, BFloat16, 128),
                            cute.make_layout((BN, BM2), stride=(1, LDE)),
                        )
                        zt8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        zt8.fill(0.0)
                        for zc in cutlass.range_constexpr(3):
                            zq = lane + 32 * zc
                            ztile = zq // 16
                            zrow = 4 * wi + (zq // 4) % 4
                            zcol = 8 * (zq % 4)
                            cute.autovec_copy(
                                zt8,
                                cute.make_tensor(
                                    sptr(
                                        sU, ub + ztile * ETB + (zrow * LDE + zcol) * 2, BFloat16, 16
                                    ),
                                    cute.make_layout(8),
                                ),
                            )
                        if lane < 16:
                            zr2 = 4 * wi + lane // 4
                            zc2 = (lane % 4) * 8
                            cute.autovec_copy(
                                zt8,
                                cute.make_tensor(
                                    sptr(ePdlo2_w, zr2 * LDE + zc2, BFloat16, 16),
                                    cute.make_layout(8),
                                ),
                            )
                        cute.arch.sync_warp()
                        for rq in cutlass.range_constexpr(4):
                            sr = 4 * wi + rq
                            prv[rq] = Int32(-1)
                            scol = scl[rq]
                            # descending walk: the remaining pairs are all below jend; this window's are those >= j0
                            cons = scol >= j0
                            if cons:
                                c_ = scol - j0
                                if gath:
                                    c_ = Int32(sPm[scol])
                                pv = r16[0, rq] * sRow[sr, 3]
                                Sd = r16[1, rq]
                                dP = r16[2, rq]
                                dPd = r16[3, rq]
                                pd = pv * (Sd - sRow[sr, 0])
                                ds = pv * (dP - sRow[sr, 1])
                                dsd = pd * (dP - sRow[sr, 1]) + pv * (dPd - sRow[sr, 2])
                                pvh = pv.to(BFloat16)
                                pdh = pd.to(BFloat16)
                                eP_w[sr, c_] = pvh
                                ePd_w[sr, c_] = pdh
                                pr1 = (pv - pvh.to(Float32)).to(BFloat16)
                                pdr1 = (pd - pdh.to(Float32)).to(BFloat16)
                                pdr2 = (pd - pdh.to(Float32) - pdr1.to(Float32)).to(BFloat16)
                                ePlo_w[sr, c_] = pr1
                                ePdlo_w[sr, c_] = pdr1
                                ePdlo2_w[sr, c_] = pdr2
                                # the q.k-path cotangent dS T cap'(x) (and its tangent) into the dS piece tiles; the
                                # record keeps dS = dL/dz (k_lbwd2: the bias / image path)
                                cm_F2 = (
                                    x8[0, rq],
                                    x8[1, rq],
                                )  # (F, F'): prefetched with the window's records
                                dsf = ds * cm_F2[0]
                                dsdf = dsd * cm_F2[0] + ds * cm_F2[1]
                                eDS_w[sr, c_] = dsf.to(BFloat16)
                                eDSd_w[sr, c_] = dsdf.to(BFloat16)
                                prv[rq] = c_
                                w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                w4[0] = pv
                                w4[1] = pd
                                w4[2] = ds
                                w4[3] = dsd
                                cute.autovec_copy(
                                    w4,
                                    cute.make_tensor(
                                        gptr(
                                            rb2,
                                            (sr * PC + cur[rq] - 32 + lane) * 4,
                                            mRec2,
                                            Float32,
                                            16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                )
                            bc = cute.arch.vote_ballot_sync(cons)
                            cur[rq] = cur[rq] - cute.arch.popc(bc)
                        if tt + 1 < nJ:
                            win_fetch2rt(pcb, rb2, rb2c, mRec2, cur, scl, r16, x8, PC, wi, lane)
                        # this tile's keys (issued after the previous tile's output MMAs) and the bf16 operand tiles
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier()
                        tK = tK3
                        tKd = tKd3
                        tV = tV3
                        tVd = tVd3
                        tVdlo = tVdlo3
                        tVdlo2 = tVdlo23
                        mma_rows_s1(
                            tmR,
                            thrR,
                            accQ,
                            accO,
                            eDSd_w,
                            eDS_w,
                            ePd_w,
                            ePdlo_w,
                            eP_w,
                            ePlo_w,
                            tK,
                            tKd,
                            tV,
                            tVd,
                            tVdlo,
                            tVdlo2,
                            cpAkR,
                            cpBnR,
                        )
                        # The key-stage barrier is needed only when a next window will overwrite it.
                        if tt + 1 < nJ:
                            cute.arch.barrier()
                            issue_keys_g(
                                cpa,
                                kb_,
                                mK,
                                mV,
                                mKdb,
                                mVdb,
                                mDv,
                                sK,
                                sV,
                                sKd,
                                sVd,
                                sVdlo,
                                sVdlo2,
                                N,
                                wcB,
                                tidx,
                                sk_n,
                                sv_n,
                                LIST_DDV_LO2,
                            )
                        cute.arch.cp_async_commit_group()
                        # columns: g2_k += scale (dSd^T Q + dS^T Qd), then g2_v += pd^T Go in the same registers
                        # (one live column accumulator) -- 8-byte reductions straight from the m16n8 C fragment:
                        # (v0, v1) / (v2, v3) are two adjacent columns of rows r / r + 8
                        gkt_ = (mG2k.iterator + kvb_).toint()
                        gvt_ = (mG2v.iterator + kvb_).toint()
                        for kv_ in cutlass.range_constexpr(2):
                            accC = cute.make_rmem_tensor(thrC.partition_shape_C((BN, DH_)), Float32)
                            accC.fill(0.0)
                            if cutlass.const_expr(kv_ == 0):
                                mma_ldm(tmC, thrC, accC, eDSdT_w, tQ, cpAmC, cpBnC)
                                mma_ldm(tmC, thrC, accC, eDST_w, tQd, cpAmC, cpBnC)
                            else:
                                mma_ldm3(
                                    tmC, thrC, accC, ePdT_w, ePdloT_w, ePdlo2T_w, tGo, cpAmC, cpBnC
                                )
                            # A lane-pair exchange turns the m16n8 fragment into aligned float4 reductions: the even
                            # lane owns row r's four adjacent columns, the odd lane row r+8's, halving atomic count.
                            lodd_ = (cute.arch.lane_idx() & 1) != 0
                            for q4 in cutlass.range_constexpr(NOC // 4):
                                ga_ = 2 * q4
                                gb_ = 2 * q4 + 1
                                csc_ = scale if cutlass.const_expr(kv_ == 0) else Float32(1.0)
                                a0_ = accC[2 * ga_] * csc_
                                a1_ = accC[2 * ga_ + 1] * csc_
                                b0_ = accC[2 * gb_] * csc_
                                b1_ = accC[2 * gb_ + 1] * csc_
                                r0_ = cute.arch.shuffle_sync_bfly(fsel(lodd_, a0_, b0_), offset=1)
                                r1_ = cute.arch.shuffle_sync_bfly(fsel(lodd_, a1_, b1_), offset=1)
                                vc4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                vc4[0] = fsel(lodd_, r0_, a0_)
                                vc4[1] = fsel(lodd_, r1_, a1_)
                                vc4[2] = fsel(lodd_, b0_, r0_)
                                vc4[3] = fsel(lodd_, b1_, r1_)
                                kc5 = isel(lodd_, cOC[2 * gb_][0], cOC[2 * ga_][0])
                                kd5 = isel(lodd_, cOC[2 * gb_][1] - 2, cOC[2 * ga_][1])
                                kj5 = cute.arch.shuffle_sync(
                                    wcA, kc5
                                )  # the key row's column (WBIG: a pad row)
                                if kj5 < jend:
                                    ob5 = (Int64(kj5) * Int64(DH_) + Int64(kd5)) * Int64(4)
                                    if (
                                        vc4[0] != Float32(0.0)
                                        or vc4[1] != Float32(0.0)
                                        or vc4[2] != Float32(0.0)
                                        or vc4[3] != Float32(0.0)
                                    ):
                                        cute.arch.atomic_add(
                                            cute.make_ptr(
                                                Float32,
                                                (gkt_ if kv_ == 0 else gvt_) + ob5,
                                                mG2k.memspace,
                                                assumed_align=16,
                                            ),
                                            vc4.load(),
                                        )
                        # No closing barrier: the next window clears/fills the OTHER element buffer, whose last
                        # readers (the output MMAs two windows back) all passed this window's operand barrier.
                        if tt + 1 < nJ:
                            wcA = wcB
                            wendA = wcol_end(wcA)
                            wcB = wcol(
                                mWin, wb, cutlass.max(nJ - 3 - tt, Int32(0)), whdr, flg, N, lane
                            )
                if cutlass.const_expr(sweep == 0):
                    # Per-warp vector clearing at each sweep-1 window replaces the old CTA-wide fill.
                    cute.arch.barrier()
                    # sweep 1 starts at the last window (wcA); its second window's columns stream in now
                    wcB = wcol(mWin, wb, cutlass.max(nJ - 2, Int32(0)), whdr, flg, N, lane)
                    # sweep 1's first pair window: the rows (and their sweep-0 pair values) belong to this warp, so a warp
                    # barrier orders the records; the loads overlap the statistics reduction and the transition barrier
                    cute.arch.sync_warp()
                    for rq in cutlass.range_constexpr(4):
                        cur[rq] = npr[rq]
                    if nJ == 1:
                        for rq in cutlass.range_constexpr(4):
                            src_ = lane - 32 + npr[rq]
                            ok_ = src_ >= 0
                            srcc_ = cutlass.max(src_, Int32(0))
                            for z in cutlass.range_constexpr(4):
                                r16[z, rq] = fsel(
                                    ok_, cute.arch.shuffle_sync(r16[z, rq], srcc_), Float32(0.0)
                                )
                            for z in cutlass.range_constexpr(2):
                                x8[z, rq] = fsel(
                                    ok_, cute.arch.shuffle_sync(x8[z, rq], srcc_), Float32(0.0)
                                )
                            scl[rq] = isel(ok_, cute.arch.shuffle_sync(scl[rq], srcc_), Int32(-1))
                    else:
                        win_fetch2rt(pcb, rb2, rb2c, mRec2, cur, scl, r16, x8, PC, wi, lane)
                    # Reduce-scatter the 16 row-statistic values, then broadcast each completed sum.
                    for stp in cutlass.range_constexpr(4):
                        nh_ = 8 >> stp
                        hb_ = (lane & (16 >> stp)) != 0
                        for i_ in cutlass.range_constexpr(nh_):
                            mine_ = fsel(hb_, st4[i_ + nh_], st4[i_])
                            oth_ = fsel(hb_, st4[i_], st4[i_ + nh_])
                            st4[i_] = mine_ + cute.arch.shuffle_sync_bfly(oth_, offset=16 >> stp)
                    ysum = st4[0] + cute.arch.shuffle_sync_bfly(st4[0], offset=1)
                    for rq in cutlass.range_constexpr(4):
                        for sk in cutlass.range_constexpr(4):
                            st4[sk + 4 * rq] = cute.arch.shuffle_sync(ysum, 2 * (sk + 4 * rq))
                    for rq in cutlass.range_constexpr(4):
                        rs_ = psm[rq]
                        for sh_ in cutlass.range_constexpr(5):
                            rs_ = rs_ + cute.arch.shuffle_sync_bfly(rs_, offset=1 << sh_)
                        rr_ = frcp(rs_)
                        rr_ = rr_ * (Float32(2.0) - rs_ * rr_)
                        rn_ = fsel(rs_ > Float32(0.0), rr_, 1.0)
                        sRow[4 * wi + rq, 3] = rn_
                        for sk in cutlass.range_constexpr(4):
                            st4[sk + 4 * rq] = st4[sk + 4 * rq] * rn_
                    for rq in cutlass.range_constexpr(4):
                        st4[2 + 4 * rq] = (
                            st4[2 + 4 * rq] - st4[4 * rq] * st4[1 + 4 * rq] + st4[3 + 4 * rq]
                        )
                        # lse is dead after sweep 0. Park the three completed row statistics in its shared row record
                        # so the 16-value st4 tensor is not live across sweep 1's MMA accumulator peak.
                        sr_ = 4 * wi + rq
                        sRow[sr_, 0] = st4[4 * rq]
                        sRow[sr_, 1] = st4[1 + 4 * rq]
                        sRow[sr_, 2] = st4[2 + 4 * rq]
                    # Each warp owns its rows and record span; sync_warp above orders its sweep-0 stores and rec2 loads.
                    # Sweep 1 writes only those warp-owned bf16 rows before its existing cp.async wait + CTA barrier.
            cute.arch.cp_async_wait_group(0)
        # the block's first-row byte bases (CTA-uniform); per-element offsets are 32-bit
        qrb_ = (
            mG2q.iterator + ((p64 * Int64(H_) + h64) * NR64 + rb64 + Int64(i0)) * Int64(DH_)
        ).toint()
        orb_ = (
            mG2go.iterator + ((p64 * NR64 + rb64 + Int64(i0)) * Int64(H_) + h64) * Int64(DH_)
        ).toint()
        for e4 in cutlass.range_constexpr(NO // 2):
            orr = cO[2 * e4][0]
            odd = cO[2 * e4][1]
            _oi = i0 + orr
            if orr < blen:
                vq2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                vo2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                vq2[0] = accQ[2 * e4] * scale
                vq2[1] = accQ[2 * e4 + 1] * scale
                vo2[0] = accO[2 * e4]
                vo2[1] = accO[2 * e4 + 1]
                cute.autovec_copy(
                    vq2,
                    cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            qrb_ + Int64((orr * DH_ + odd) * 4),
                            mG2q.memspace,
                            assumed_align=8,
                        ),
                        cute.make_layout(2),
                    ),
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                )
                cute.autovec_copy(
                    vo2,
                    cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            orb_ + Int64((orr * (H_ * DH_) + odd) * 4),
                            mG2go.memspace,
                            assumed_align=8,
                        ),
                        cute.make_layout(2),
                    ),
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                )


@cute.jit
def dense_sweep1_all(
    valid,
    S0: Float32,
    Sd0: Float32,
    dP0: Float32,
    dPd0: Float32,
    lse: Float32,
    sdb: Float32,
    dl: Float32,
    dld: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    tx: Float32,
    ty: Float32,
    tz: Float32,
    c1: Float32,
    a1: Float32,
    b1: Float32,
    tc1: Float32,
    ta1: Float32,
    tb1: Float32,
    m1: Float32,
    rc1: Float32,
    scale: Float32,
    dlt: Float32,
    want_params: cutlass.Constexpr[bool],
):
    """Branch-free dense sweep-1 chain (called only under a warp-uniform any-valid guard) under the smooth contract:
    z = t cap(x) + m (1 - env); the geometry / c1 cotangents gain dS t'(d) cap(x); the returned (ds, dsd) are the
    q.k-path cotangent dS t cap'(x) and its tangent (they only feed the dK / dQ piece products)."""
    d, dz, rdn, dsafe, env, envp, ec, ea, eb = cm_dense_geom(
        valid, rx, ry, rz, tx, ty, tz, c1, a1, b1, tc1, ta1, tb1, rc1, want_params
    )
    eok = valid and env.v > Float32(0.0)
    bias = (1.0 - env) * m1
    tD, tpD = dense_taper_dual(d, Dl(c1, tc1), dlt)
    x = S0 * scale
    xd = Sd0 * scale
    cc = x
    cp = Float32(1.0)
    cpp = Float32(0.0)
    incap = cute.arch.fmax(x, -x) <= Float32(_CM_KNEE)
    if not incap:
        cc, cp, cpp = dense_cap3(x)
    S = fsel(eok, tD.v * cc + bias.v, HARD)
    Sd = fsel(eok, tD.t * cc + tD.v * cp * xd + bias.t, 0.0)
    pv = fsel(valid, cute.math.exp(S - lse), 0.0)
    pd = fsel(valid, pv * (Sd - sdb), 0.0)
    ds = fsel(valid, pv * (dP0 - dl), 0.0)
    dsd = fsel(valid, pd * (dP0 - dl) + pv * (dPd0 - dld), 0.0)
    DSe = Dl(fsel(eok, ds, 0.0), fsel(eok, dsd, 0.0))
    denv = DSe * (-m1)
    tcap = DSe * Dl(tpD.v * cc, tpD.t * cc + tpD.v * cp * xd)  # dL/dd via t'(d) cap(x)
    ddd = denv * envp + tcap
    okg = eok and dz
    R3 = [Dl(rx, tx), Dl(ry, ty), Dl(rz, tz)]
    rds = fsel(dz, rdn, 1.0)
    idsf = Dl(rds, -(dsafe.t * rds) * rds)
    gx2 = fsel(okg, (ddd * (R3[0] * idsf)).t, 0.0)
    gy2 = fsel(okg, (ddd * (R3[1] * idsf)).t, 0.0)
    gz2 = fsel(okg, (ddd * (R3[2] * idsf)).t, 0.0)
    pc2 = Float32(0.0)
    pa2 = Float32(0.0)
    pb2 = Float32(0.0)
    if cutlass.const_expr(want_params):
        pc2 = fsel(eok, (denv * ec - tcap).t, 0.0)
        pa2 = fsel(eok, (denv * ea).t, 0.0)
        pb2 = fsel(eok, (denv * eb).t, 0.0)
    F = tD.v * cp
    Ft = tD.t * cp + tD.v * cpp * xd
    return pv, pd, ds * F, dsd * F + ds * Ft, gx2, gy2, gz2, pc2, pa2, pb2


@cute.jit
def load_row_info2(
    mHm,
    mAmask,
    mSid,
    mLse,
    mPos,
    mDpos,
    sRow,
    sRowg,
    p64,
    N64,
    NR64,
    row0,
    rb64,
    h64,
    nrc,
    i0,
    tidx,
):
    """dense heads, BM2 rows / NTH2 threads: chunk row ri = call row rb + ri = column atom row0 + rb + ri."""
    rr = tidx - (NTH2 - BM2)
    if rr >= 0:
        ri = i0 + rr
        inb = ri < nrc
        rl = rb64 + Int64(cutlass.min(ri, nrc - 1))
        rao = p64 * N64 + Int64(row0) + rl
        am = ld(mAmask, rao)
        sd = ld(mSid, rao)
        hm = ld(mHm, (p64 * NR64 + rl) * Int64(H_) + h64)
        rlse = ld(mLse, (p64 * Int64(H_) + h64) * NR64 + rl)
        rpx = ld(mPos, rao * Int64(3))
        rpy = ld(mPos, rao * Int64(3) + Int64(1))
        rpz = ld(mPos, rao * Int64(3) + Int64(2))
        rdx = ld(mDpos, rao * Int64(3))
        rdy = ld(mDpos, rao * Int64(3) + Int64(1))
        rdz = ld(mDpos, rao * Int64(3) + Int64(2))
        rok = inb and am != 0 and sd >= 0 and hm != Float32(0.0)
        rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rv4[0] = fsel(inb, rlse, 0.0)
        rv4[1] = fsel(rok, 1.0, 0.0)
        rv4[2] = fsel(inb, Float32(sd), -1.0)
        rv4[3] = Float32(0.0)
        cute.autovec_copy(
            rv4, cute.make_tensor(sptr(sRow, rr * 8, Float32, 16), cute.make_layout(4))
        )
        rg4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rg4[0] = fsel(inb, rpx, 0.0)
        rg4[1] = fsel(inb, rpy, 0.0)
        rg4[2] = fsel(inb, rpz, 0.0)
        rg4[3] = fsel(inb, rdx, 0.0)
        cute.autovec_copy(
            rg4, cute.make_tensor(sptr(sRowg, rr * 8, Float32, 16), cute.make_layout(4))
        )
        rg2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        rg2[0] = fsel(inb, rdy, 0.0)
        rg2[1] = fsel(inb, rdz, 0.0)
        cute.autovec_copy(
            rg2, cute.make_tensor(sptr(sRowg, rr * 8 + 4, Float32, 8), cute.make_layout(2))
        )


@cute.jit
def attn4_body(
    smem,
    bz,
    bi0,
    blen,
    hx,
    p,
    mWinD: cute.Tensor,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mDpos: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mRec1: cute.Tensor,
    mRec2: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    mG2pos64: cute.Tensor,
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    PC: Int32,
    scale: Float32,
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
    want_params: cutlass.Constexpr[bool],
    IS_LIST: cutlass.Constexpr[bool],
    ROWS_STAGED: cutlass.Constexpr[bool],
):
    """[k_attn4_32: dense heads only (IS_LIST False), 32-row tiles, 8 warps, single key stage, 2 CTAs / SM]
    SMOOTH: k_attnM traces this body with IS_LIST=False ONLY; its IS_LIST branches (the old in-body list records) are
    never traced and do not implement the smooth list score -- the list heads run attnL_body.
    CTA per (64-row query tile, head, pack), 16 warps.  The overlapping 32-column key tiles are listed once; their
    operands stream through a 2-stage cp.async ring (the next tile is in flight while the current one is processed;
    sweep 1's first tile is prefetched during sweep 0's last).  Sweep 0: row statistics; sweep 1: p, pdot, dS, dSdot
    -> g2_q / g2_go (rows), g2_k / g2_v (fp32 vector atomics), list pair records, dense geometry."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    h = hx if cutlass.const_expr(IS_LIST) else hx + HL_
    rpl = cute.make_layout((BM2, LDB), stride=(LDB, 1))
    sQ = smem.allocate_tensor(BFloat16, rpl, byte_alignment=128)
    sQd = smem.allocate_tensor(BFloat16, rpl, byte_alignment=128)
    sGo = smem.allocate_tensor(BFloat16, rpl, byte_alignment=128)
    kpl = cute.make_layout((BN, DH_), stride=(DH_, 1))  # 256-byte rows, XOR-swizzled views below
    sK = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sKd = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sV = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sVd = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sVdlo = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    sVdlo2 = smem.allocate_tensor(BFloat16, kpl, byte_alignment=128)
    epl = cute.make_layout((BM2, LDE), stride=(LDE, 1))
    sPb = smem.allocate_tensor(BFloat16, epl, byte_alignment=128)
    sPdb = smem.allocate_tensor(BFloat16, epl, byte_alignment=128)
    sDSb = smem.allocate_tensor(BFloat16, epl, byte_alignment=128)
    sDSdb = smem.allocate_tensor(BFloat16, epl, byte_alignment=128)
    # The four contiguous element tiles are idle until sweep 1. Their fp32 alias keeps the last window's
    # S/Sdot and dP/dPdot, avoiding all seven score MMAs when sweep 1 starts on that same window.
    sStash = cute.make_tensor(sptr(sPb, 0, Float32, 16), cute.make_layout(4 * 4 * NTH2))
    assert 4 * 4 * NTH2 * 4 <= 7 * BM2 * LDE * 2, "dense score stash exceeds the element tiles"  # noqa: S101  DSL trace-time check
    sPlo = smem.allocate_tensor(BFloat16, epl, byte_alignment=128)
    sPdlo = smem.allocate_tensor(BFloat16, epl, byte_alignment=128)
    # The score-stash padding tile is reused for the third pd residual in sweep 1.
    sPdlo2 = smem.allocate_tensor(BFloat16, epl, byte_alignment=128)
    ell = (
        cute.make_layout((BM2, BN + 1), stride=(BN + 1, 1))
        if cutlass.const_expr(IS_LIST)
        else cute.make_layout((1, 1), stride=(1, 1))
    )
    sRb = smem.allocate_tensor(Float32, ell, byte_alignment=16)
    sRbt = smem.allocate_tensor(Float32, ell, byte_alignment=16)
    sRe = smem.allocate_tensor(Float32, ell, byte_alignment=16)
    sRet = smem.allocate_tensor(Float32, ell, byte_alignment=16)
    sRk = smem.allocate_tensor(Int32, ell, byte_alignment=16)
    sRow = smem.allocate_tensor(
        Float32, cute.make_layout((BM2, 8), stride=(8, 1)), byte_alignment=16
    )
    sRowg = smem.allocate_tensor(
        Float32, cute.make_layout((BM2, 8), stride=(8, 1)), byte_alignment=16
    )
    sCI = smem.allocate_tensor(
        Int32, cute.make_layout(2 * BN), byte_alignment=16
    )  # amask (2 stages)
    sCS = smem.allocate_tensor(Int32, cute.make_layout(2 * BN), byte_alignment=16)  # sid
    sCP = smem.allocate_tensor(Float32, cute.make_layout(6 * BN), byte_alignment=16)  # pos xyz
    sCD = smem.allocate_tensor(Float32, cute.make_layout(6 * BN), byte_alignment=16)  # dpos xyz
    # dense geometry partial sums: slot = the warp's column block (rows) / row block (columns) -> no smem atomics
    sGeo = smem.allocate_tensor(
        Float32,
        cute.make_layout((BM2 + BN, 4, 4), stride=(4, 1, (BM2 + BN) * 4)),
        byte_alignment=16,
    )
    # CTA-local reduction of the three dense-parameter partials: one slot per each of the eight warps.
    # Zero partials remain exact zeros and are skipped at the final global deposit.
    sPa = smem.allocate_tensor(
        Float32, cute.make_layout((3, NTH2 // 32), stride=(NTH2 // 32, 1)), byte_alignment=16
    )
    # These cursor/flag arrays belong only to the dormant in-body list specialization; k_attnM traces this body for
    # dense heads only (live list heads use attnL_body), so keep one inert cell instead of the full tables.
    auxn = BM2 if cutlass.const_expr(IS_LIST) else 1
    auxt = MAXT if cutlass.const_expr(IS_LIST) else 1
    sCur = smem.allocate_tensor(Int32, cute.make_layout(auxn), byte_alignment=16)
    sNp = smem.allocate_tensor(Int32, cute.make_layout(auxn), byte_alignment=16)
    sTf = smem.allocate_tensor(Int32, cute.make_layout(auxt), byte_alignment=16)
    sJ = smem.allocate_tensor(Int32, cute.make_layout(MAXT + 4), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    rb64 = Int64(rb)
    h64 = Int64(h)
    kvb_ = (p64 * Int64(H_) + h64) * N64 * Int64(DH_)
    kb_ = key_bases(mK, mV, mKdb, mVdb, mDv, p64, N64, h64, sk_p, sk_h, sv_p, sv_h)
    NT = (N + BN - 1) // BN
    g = 0 if cutlass.const_expr(IS_LIST) else 1
    cP = ld(mPar, Int64(4 * g + 0))
    aPar = ld(mPar, Int64(4 * g + 1))
    bP = ld(mPar, Int64(4 * g + 2))
    mP = ld(mPar, Int64(4 * g + 3))
    rcP = Float32(1.0) / cP
    tcP = ld(mDDpar, p64 * Int64(6) + Int64(3 * g + 0))
    taP = ld(mDDpar, p64 * Int64(6) + Int64(3 * g + 1))
    tbP = ld(mDDpar, p64 * Int64(6) + Int64(3 * g + 2))
    cm_dlP = Float32(CM_DELTA)
    _big = Int32(1 << 30)
    mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    tmR = cute.make_tiled_mma(mma_op, (2, 4, 1))  # (32, 32) tiles: scores, row outputs (32, 128)
    tmC = cute.make_tiled_mma(mma_op, (2, 4, 1))  # (32, 32) tiles: column outputs (32, 128)
    thrR = tmR.get_slice(tidx)
    thrC = tmC.get_slice(tidx)
    ldA = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
    )
    ldAT = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
    )
    ldB = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16
    )
    ldBT = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), BFloat16
    )
    cpAkR = cute.make_tiled_copy_A(ldA, tmR).get_slice(tidx)
    cpBkR = cute.make_tiled_copy_B(ldB, tmR).get_slice(tidx)
    cpBnR = cute.make_tiled_copy_B(ldBT, tmR).get_slice(tidx)
    cpAmC = cute.make_tiled_copy_A(ldAT, tmC).get_slice(tidx)
    cpBnC = cute.make_tiled_copy_B(ldBT, tmC).get_slice(tidx)
    cpa = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )  # key tiles: L2-only (.cg)
    # single-use row operands (Q / Go): L2-only cp.async (.cg) keeps L1 for the reused key rows
    cpr = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )
    cpi = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Int32, num_bits_per_copy=32)
    cpf = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
    cS = thrR.partition_C(cute.make_identity_tensor((BM2, BN)))
    cO = thrR.partition_C(cute.make_identity_tensor((BM2, DH_)))
    cOC = thrC.partition_C(cute.make_identity_tensor((BN, DH_)))
    NE = cute.size(cS)
    NO = cute.size(cO)
    _NOC = cute.size(cOC)
    cOCh = thrC.partition_C(cute.make_identity_tensor((BN, DH_ // DCH)))
    NOCH = cute.size(cOCh)
    vQ = cute.make_tensor(sQ.iterator, cute.make_layout((BM2, DH_), stride=(LDB, 1)))
    vQd = cute.make_tensor(sQd.iterator, cute.make_layout((BM2, DH_), stride=(LDB, 1)))
    vGo = cute.make_tensor(sGo.iterator, cute.make_layout((BM2, DH_), stride=(LDB, 1)))
    _tQ = cute.make_tensor(sQ.iterator, cute.make_layout((DH_, BM2), stride=(1, LDB)))
    _tQd = cute.make_tensor(sQd.iterator, cute.make_layout((DH_, BM2), stride=(1, LDB)))
    _tGo = cute.make_tensor(sGo.iterator, cute.make_layout((DH_, BM2), stride=(1, LDB)))
    # Aligned 256-byte key rows with the 16-byte chunk index XORed by (row & 7): cp.async rows land on whole
    # 128-byte bank lines and every 8-row ldmatrix stays conflict-free (issue_keys3 uses this mapping).
    ksw = cute.make_swizzle(3, 3, 4)
    kst = cute.make_composed_layout(ksw, 0, cute.make_layout((BN, DH_), stride=(DH_, 1)))
    kstT = cute.make_composed_layout(ksw, 0, cute.make_layout((DH_, BN), stride=(1, DH_)))
    vK3 = cute.make_tensor(sK.iterator, kst)
    vKd3 = cute.make_tensor(sKd.iterator, kst)
    vV3 = cute.make_tensor(sV.iterator, kst)
    vVd3 = cute.make_tensor(sVd.iterator, kst)
    vVdlo3 = cute.make_tensor(sVdlo.iterator, kst)
    vVdlo23 = cute.make_tensor(sVdlo2.iterator, kst)
    tK3 = cute.make_tensor(sK.iterator, kstT)
    tKd3 = cute.make_tensor(sKd.iterator, kstT)
    tV3 = cute.make_tensor(sV.iterator, kstT)
    tVd3 = cute.make_tensor(sVd.iterator, kstT)
    tVdlo3 = cute.make_tensor(sVdlo.iterator, kstT)
    tVdlo23 = cute.make_tensor(sVdlo2.iterator, kstT)
    eP = cute.make_tensor(sPb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    ePd = cute.make_tensor(sPdb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    eDS = cute.make_tensor(sDSb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    eDSd = cute.make_tensor(sDSdb.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    ePdT = cute.make_tensor(sPdb.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    eDST = cute.make_tensor(sDSb.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    eDSdT = cute.make_tensor(sDSdb.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    ePlo = cute.make_tensor(sPlo.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    ePdlo = cute.make_tensor(sPdlo.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    ePdloT = cute.make_tensor(sPdlo.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    _ePdlo2 = cute.make_tensor(sPdlo2.iterator, cute.make_layout((BM2, BN), stride=(LDE, 1)))
    ePdlo2T = cute.make_tensor(sPdlo2.iterator, cute.make_layout((BN, BM2), stride=(1, LDE)))
    i0 = bi0
    iend = bi0 + blen
    # row-tile liveness, evaluated identically by every warp (lane = row) -> CTA-uniform without a barrier: a tile
    # without a live row of this head (every dense head is masked on periodic samples) skips the operand fetch and
    # the key-tile scan, and only writes its zero outputs
    # exact key-tile skip through the smem range / list tables; beyond MAXT key tiles every tile is visited (exact:
    # the per-element sid test masks every foreign pair)
    flg = NT <= MAXT
    live_ = True
    if cutlass.const_expr(IS_LIST):
        ra_ = i0 + lane
        rl_ = rb64 + Int64(cutlass.min(ra_, nrc - 1))
        rao_ = p64 * N64 + Int64(row0) + rl_
        am_ = ld(mAmask, rao_)
        sd_ = ld(mSid, rao_)
        hm_ = ld(mHm, (p64 * NR64 + rl_) * Int64(H_) + h64)
        okr_ = ra_ < nrc and am_ != 0 and sd_ >= 0 and hm_ != Float32(0.0)
        live_ = cute.arch.vote_any_sync(okr_)
    rqd = cute.make_rmem_tensor(cute.make_layout((8, 2), stride=(1, 8)), Int32)
    if live_:
        fetch_qd2(mDq, rqd, p64, NR64, h64, NR, rb + i0, tidx)
    pc0 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    if cutlass.const_expr(IS_LIST):
        # speculative: the first 32 pair columns of the warp's 4 rows (masked by the pair count after the barrier)
        for rq in cutlass.range_constexpr(4):
            pri = cutlass.min(i0 + 4 * wi + rq, N - 1)
            pc0[rq] = ld(
                mPcol, (p64 * N64 + Int64(pri)) * Int64(PC) + Int64(cutlass.min(lane, PC - 1))
            )
        for fe in cutlass.range_constexpr(BM2 * BN // NTH2):
            fidx = tidx + NTH2 * fe
            fr = fidx // BN
            sRk[fr, fidx - fr * BN] = Int32(-1)
    if live_:
        load_row_info2(
            mHm,
            mAmask,
            mSid,
            mLse,
            mPos,
            mDpos,
            sRow,
            sRowg,
            p64,
            N64,
            NR64,
            row0,
            rb64,
            h64,
            iend,
            i0,
            tidx,
        )
    else:
        # Keep the dead-row path fully initialized before the common barrier/read sites below.
        if tidx < BM2:
            sRow[tidx, 1] = Float32(0.0)
    gxd, _, _ = cute.arch.grid_dim()
    wbd = (p64 * Int64(gxd) + Int64(bz)) * Int64(MAXT + 1)
    if live_ and flg:
        # the block's key windows (k_win, once per 32-row block for all dense heads): [count, starts..]
        for t in cutlass.range(tidx, NT + 1, NTH2):
            sJ[isel(t == NT, MAXT, t)] = ld(mWinD, wbd + Int64(isel(t == NT, 0, t + 1)))
    ract = True
    if cutlass.const_expr(IS_LIST):
        ract = live_
    if ract:
        # the row operands and the first window's keys / column info stream in during the prologue latency
        # (ract is CTA-uniform: every warp evaluates the same row votes)
        if cutlass.const_expr(not ROWS_STAGED):
            issue_rows2(
                cpr,
                mQ,
                mGo,
                sQ,
                sGo,
                p64,
                h64,
                NR,
                rb + i0,
                tidx,
                sq_p,
                sq_h,
                sq_n,
                sgo_p,
                sgo_n,
                sgo_h,
            )
            cute.arch.cp_async_commit_group()
        nJ0 = NT
        j00 = Int32(0)
        if flg:
            nJ0 = ld(mWinD, wbd)
            j00 = ld(mWinD, wbd + Int64(1))
        if nJ0 > 0:
            issue_keys3(
                cpa,
                kb_,
                mK,
                mV,
                mKdb,
                mVdb,
                mDv,
                sK,
                sV,
                sKd,
                sVd,
                sVdlo,
                sVdlo2,
                N,
                j00,
                tidx,
                sk_n,
                sv_n,
            )
            issue_cols4(
                cpi, cpf, mAmask, mSid, mPos, mDpos, sCI, sCS, sCP, sCD, 0, p64, N64, N, j00, tidx
            )
        cute.arch.cp_async_commit_group()
    cute.arch.barrier()
    paracc0 = Float32(0.0)
    paracc1 = Float32(0.0)
    paracc2 = Float32(0.0)
    accQ = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, DH_)), Float32)
    accO = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, DH_)), Float32)
    accQ.fill(0.0)
    accO.fill(0.0)
    gposr = Float64(0.0)
    lane_row_active = False
    for ae in cutlass.range_constexpr(NE):
        lane_row_active = lane_row_active or sRow[cS[ae][0], 1] != Float32(0.0)
    row_warp_active = cute.arch.vote_any_sync(lane_row_active)
    if ract:
        store_qd2(rqd, sQd, tidx)
        if cutlass.const_expr(IS_LIST):
            # list heads: a key tile holding none of the rows' pairs has the HARD bias everywhere -> p = 0 exactly
            # and no contribution to any output; flag the tiles holding a pair (exact skip)
            for rq in cutlass.range_constexpr(4):
                sr = 4 * wi + rq
                snpf = sNp[sr]
                if lane < snpf:
                    sTf[pc0[rq] // BN] = Int32(1)
                for kf in cutlass.range(32, snpf, 32):
                    kq = kf + lane
                    if kq < snpf:
                        cf = ld(mPcol, (p64 * N64 + Int64(i0 + sr)) * Int64(PC) + Int64(kq))
                        sTf[cf // BN] = Int32(1)
            cute.arch.barrier()
        cute.arch.barrier()
        nJ = NT
        if flg:
            nJ = sJ[MAXT]
        scl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        kk4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        r16 = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
        for sweep in cutlass.range_constexpr(2):
            a1 = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            a1.fill(0.0)
            if cutlass.const_expr(IS_LIST):
                # the first key tile's candidate pairs (cursor 0); later tiles' are fetched one tile ahead
                if nJ > 0:
                    if cutlass.const_expr(sweep == 0):
                        rec_fetch4(
                            mPcol, mRec1, sNp, sCur, scl, kk4, r16, p64, N64, h64, PC, i0, wi, lane
                        )
                    else:
                        # sweep 1 reads back the pair values sweep 0 stored in the pair records (no score MMAs);
                        # it scatters tile t's records during tile t - 1's output MMAs; tile 0's here (the record
                        # tiles' sweep-0 readers passed the transition's barriers), published by the first barrier A
                        rec_fetch4(
                            mPcol, mRec2, sNp, sCur, scl, kk4, r16, p64, N64, h64, PC, i0, wi, lane
                        )
                        rec_scatter6(
                            sCur,
                            scl,
                            kk4,
                            r16,
                            sRb,
                            sRbt,
                            sRe,
                            sRet,
                            sRk,
                            isel(flg, sJ[0], Int32(0)),
                            nJ,
                            tidx,
                            wi,
                            lane,
                        )
                        cute.arch.sync_warp()
                        if nJ > 1:
                            rec_fetch4(
                                mPcol,
                                mRec2,
                                sNp,
                                sCur,
                                scl,
                                kk4,
                                r16,
                                p64,
                                N64,
                                h64,
                                PC,
                                i0,
                                wi,
                                lane,
                            )
            for tt in cutlass.range(nJ):
                it = tt + sweep * nJ
                # dense heads: sweep 1 walks the windows in reverse -> its first window is sweep 0's last one, whose
                # keys are still in the (single) key stage.  Index the dense metadata ring by the physical window,
                # too, so that last window stays in place across the sweep transition instead of being copied again
                # solely to match the monotonically increasing iteration parity.
                wt = tt
                if cutlass.const_expr(sweep == 1 and not IS_LIST):
                    wt = nJ - 1 - tt
                stg = it & 1
                if cutlass.const_expr(not IS_LIST):
                    stg = wt & 1
                # window start column: greedy window (flag mode) or fixed tile wt (all-tiles fallback)
                j0 = isel(flg, sJ[cutlass.min(wt, MAXT - 1)], wt * BN)
                # barrier A: this tile's operands (cp.async, issued one tile ago) and records are visible, and every
                # warp is done with the previous tile (its operand stage, element tiles and records are free)
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                # next tile -> the other stage; sweep 1's first tile is prefetched by sweep 0's last iteration
                nxt = tt + 1
                if cutlass.const_expr(sweep == 0):
                    if nxt == nJ:
                        nxt = Int32(0)
                # the next tile's window: sweep 0 -> tt + 1, then (wrap) sweep 1's first = the last window (dense) or
                # window 0 (list); sweep 1 -> the next lower window (dense) or tt + 1 (list)
                nwin = nxt
                if cutlass.const_expr(not IS_LIST):
                    if cutlass.const_expr(sweep == 0):
                        nwin = isel(tt + 1 == nJ, nJ - 1, tt + 1)
                    else:
                        nwin = nJ - 2 - tt
                # Dense sweep 1 consumes the retained last-window metadata from its original stage.  Suppress the
                # old transition copy; sweep 1 issues its penultimate window normally while consuming the last one.
                col_nxt = nxt
                if cutlass.const_expr((not IS_LIST) and sweep == 0):
                    col_nxt = isel(tt + 1 == nJ, nJ, nxt)
                if cutlass.const_expr((not IS_LIST) and sweep == 1):
                    col_nxt = isel(tt == 0, nJ, col_nxt)
                # column info: 2 stages (the next tile's now); keys: one stage, issued after this tile's last reader
                if col_nxt < nJ:
                    issue_cols4(
                        cpi,
                        cpf,
                        mAmask,
                        mSid,
                        mPos,
                        mDpos,
                        sCI,
                        sCS,
                        sCP,
                        sCD,
                        1 - stg,
                        p64,
                        N64,
                        N,
                        isel(flg, sJ[cutlass.min(nwin, MAXT - 1)], nwin * BN),
                        tidx,
                    )
                cute.arch.cp_async_commit_group()
                cb_ = stg * BN
                cg_ = stg * (3 * BN)
                if cutlass.const_expr(IS_LIST and sweep == 0):
                    rec_scatter5(
                        sCur, scl, kk4, r16, sRb, sRbt, sRe, sRet, sRk, j0, it, tidx, wi, lane
                    )
                    cute.arch.barrier()
                    # the next tile's candidate pairs (cursors final after the barrier): in flight during this tile
                    if tt + 1 < nJ:
                        rec_fetch4(
                            mPcol, mRec1, sNp, sCur, scl, kk4, r16, p64, N64, h64, PC, i0, wi, lane
                        )
                vK = vK3
                vKd = vKd3
                vV = vV3
                vVd = vVd3
                aS = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                aSd = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                aP = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                aPd = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                aS.fill(0.0)
                aSd.fill(0.0)
                aP.fill(0.0)
                aPd.fill(0.0)
                if cutlass.const_expr((not IS_LIST) and sweep == 1):
                    if tt == 0:
                        # Sweep 1's first window is sweep 0's last: all four score fragments return from the stash.
                        for k2 in cutlass.range_constexpr(NE // 2):
                            sv4 = ld_f4(sStash, (k2 * NTH2 + tidx) * 4)
                            aS[2 * k2] = sv4[0]
                            aSd[2 * k2] = sv4[1]
                            aS[2 * k2 + 1] = sv4[2]
                            aSd[2 * k2 + 1] = sv4[3]
                            pv4 = ld_f4(sStash, ((NE // 2 + k2) * NTH2 + tidx) * 4)
                            aP[2 * k2] = pv4[0]
                            aPd[2 * k2] = pv4[1]
                            aP[2 * k2 + 1] = pv4[2]
                            aPd[2 * k2 + 1] = pv4[3]
                        # Every thread holds its stash before the aliased element tiles are written.
                        cute.arch.barrier()
                    else:
                        if row_warp_active:
                            mma5(
                                tmR,
                                thrR,
                                aS,
                                aSd,
                                aP,
                                aPd,
                                vQ,
                                vQd,
                                vGo,
                                vK,
                                vKd,
                                vV,
                                vVd,
                                vVdlo3,
                                vVdlo23,
                                cpAkR,
                                cpBkR,
                            )
                elif cutlass.const_expr(not (IS_LIST and sweep == 1)):
                    if row_warp_active:
                        mma5(
                            tmR,
                            thrR,
                            aS,
                            aSd,
                            aP,
                            aPd,
                            vQ,
                            vQd,
                            vGo,
                            vK,
                            vKd,
                            vV,
                            vVd,
                            vVdlo3,
                            vVdlo23,
                            cpAkR,
                            cpBkR,
                        )
                    if cutlass.const_expr((not IS_LIST) and sweep == 0):
                        if tt + 1 == nJ:
                            # The last window's four score fragments -> thread-private float4 slots.
                            for k2 in cutlass.range_constexpr(NE // 2):
                                sw4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                sw4[0] = aS[2 * k2]
                                sw4[1] = aSd[2 * k2]
                                sw4[2] = aS[2 * k2 + 1]
                                sw4[3] = aSd[2 * k2 + 1]
                                cute.autovec_copy(
                                    sw4,
                                    cute.make_tensor(
                                        sptr(sStash, (k2 * NTH2 + tidx) * 4, Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                )
                                pw4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                pw4[0] = aP[2 * k2]
                                pw4[1] = aPd[2 * k2]
                                pw4[2] = aP[2 * k2 + 1]
                                pw4[3] = aPd[2 * k2 + 1]
                                cute.autovec_copy(
                                    pw4,
                                    cute.make_tensor(
                                        sptr(
                                            sStash, ((NE // 2 + k2) * NTH2 + tidx) * 4, Float32, 16
                                        ),
                                        cute.make_layout(4),
                                    ),
                                )
                if cutlass.const_expr(sweep == 0):
                    # every warp is done with the key stage (sweep 0 reads it only in the score MMAs) -> the next
                    # tile's keys (sweep 1's first tile after the last one) stream in during the element work
                    cute.arch.barrier()
                    if nxt < nJ and nwin != tt:
                        issue_keys3(
                            cpa,
                            kb_,
                            mK,
                            mV,
                            mKdb,
                            mVdb,
                            mDv,
                            sK,
                            sV,
                            sKd,
                            sVd,
                            sVdlo,
                            sVdlo2,
                            N,
                            isel(flg, sJ[cutlass.min(nwin, MAXT - 1)], nwin * BN),
                            tidx,
                            sk_n,
                            sv_n,
                        )
                    cute.arch.cp_async_commit_group()
                # Exact dense liveness below guards arithmetic only; synchronization remains CTA-uniform.
                gacc = cute.make_rmem_tensor(cute.make_layout((3, 4)), Float32)
                gacc.fill(0.0)
                if cutlass.const_expr(not IS_LIST):
                    # The fragment is two rows x two adjacent columns: vector-load each shared operand once.
                    c0v = cS[0][1]
                    ciw = ld_i2(sCI, cb_ + c0v)
                    csw = ld_i2(sCS, cb_ + c0v)
                    rwv = [ld_f4(sRow, cS[2 * kq][0] * 8) for kq in range(2)]
                    vl = []
                    anyv = False
                    for e in cutlass.range_constexpr(NE):
                        kq = e // 2
                        mq = e % 2
                        csd_ = csw[mq]
                        v_ = (
                            rwv[kq][1] != Float32(0.0)
                            and ciw[mq] != Int32(0)
                            and csd_ >= Int32(0)
                            and rwv[kq][2] == Float32(csd_)
                        )
                        vl.append(v_)
                        anyv = anyv or v_
                    wany = cute.arch.vote_any_sync(anyv)
                    if cutlass.const_expr(sweep == 0):
                        # unguarded: invalid elements add exact zeros (pv = 0, finite operands); the loop-carried row
                        # statistics then update in place instead of through a warp-predicated merge
                        if True:
                            cpv = [ld_f2(sCP, cg_ + 3 * c0v + 2 * u) for u in range(3)]
                            cdv = [ld_f2(sCD, cg_ + 3 * c0v + 2 * u) for u in range(3)]
                            cxyz = [
                                [cpv[0][0], cpv[0][1], cpv[1][0]],
                                [cpv[1][1], cpv[2][0], cpv[2][1]],
                            ]
                            dxyz = [
                                [cdv[0][0], cdv[0][1], cdv[1][0]],
                                [cdv[1][1], cdv[2][0], cdv[2][1]],
                            ]
                            for kq in cutlass.range_constexpr(2):
                                rgv = ld_f4(sRowg, cS[2 * kq][0] * 8)
                                rg2 = ld_f2(sRowg, cS[2 * kq][0] * 8 + 4)
                                for mq in cutlass.range_constexpr(2):
                                    e = 2 * kq + mq
                                    S, Sd = dense_S(
                                        vl[e],
                                        aS[e],
                                        aSd[e],
                                        scale,
                                        rgv[0] - cxyz[mq][0],
                                        rgv[1] - cxyz[mq][1],
                                        rgv[2] - cxyz[mq][2],
                                        rgv[3] - dxyz[mq][0],
                                        rg2[0] - dxyz[mq][1],
                                        rg2[1] - dxyz[mq][2],
                                        cP,
                                        aPar,
                                        bP,
                                        tcP,
                                        taP,
                                        tbP,
                                        mP,
                                        rcP,
                                        cm_dlP,
                                    )
                                    dP = aP[e]
                                    dPd = aPd[e]
                                    pv = fsel(vl[e], cute.math.exp(S - rwv[kq][0]), 0.0)
                                    a1[0, e] = a1[0, e] + pv * Sd
                                    a1[1, e] = a1[1, e] + pv * dP
                                    a1[2, e] = a1[2, e] + pv * Sd * dP
                                    a1[3, e] = a1[3, e] + pv * dPd
                    else:
                        # per row pair (kq): the two adjacent-column elements -> bf16x2 operand stores and the
                        # geometry / parameter partials right away (half the live element results of a 4-wide block)
                        cpv = [ld_f2(sCP, cg_ + 3 * c0v + 2 * u) for u in range(3)]
                        cdv = [ld_f2(sCD, cg_ + 3 * c0v + 2 * u) for u in range(3)]
                        cxyz = [
                            [cpv[0][0], cpv[0][1], cpv[1][0]],
                            [cpv[1][1], cpv[2][0], cpv[2][1]],
                        ]
                        dxyz = [
                            [cdv[0][0], cdv[0][1], cdv[1][0]],
                            [cdv[1][1], cdv[2][0], cdv[2][1]],
                        ]
                        for kq in cutlass.range_constexpr(2):
                            rp = cute.make_rmem_tensor(cute.make_layout((10, 2)), Float32)
                            rp.fill(0.0)
                            if wany:
                                rgv = ld_f4(sRowg, cS[2 * kq][0] * 8)
                                rg2 = ld_f2(sRowg, cS[2 * kq][0] * 8 + 4)
                                rsv = ld_f2(sRow, cS[2 * kq][0] * 8 + 4)
                                for mq in cutlass.range_constexpr(2):
                                    e = 2 * kq + mq
                                    pv, pd, ds, dsd, gx2, gy2, gz2, pc2, pa2, pb2 = (
                                        dense_sweep1_all(
                                            vl[e],
                                            aS[e],
                                            aSd[e],
                                            aP[e],
                                            aPd[e],
                                            rwv[kq][0],
                                            rwv[kq][3],
                                            rsv[0],
                                            rsv[1],
                                            rgv[0] - cxyz[mq][0],
                                            rgv[1] - cxyz[mq][1],
                                            rgv[2] - cxyz[mq][2],
                                            rgv[3] - dxyz[mq][0],
                                            rg2[0] - dxyz[mq][1],
                                            rg2[1] - dxyz[mq][2],
                                            cP,
                                            aPar,
                                            bP,
                                            tcP,
                                            taP,
                                            tbP,
                                            mP,
                                            rcP,
                                            scale,
                                            cm_dlP,
                                            want_params,
                                        )
                                    )
                                    rp[0, mq] = pv
                                    rp[1, mq] = pd
                                    rp[2, mq] = ds
                                    rp[3, mq] = dsd
                                    rp[4, mq] = gx2
                                    rp[5, mq] = gy2
                                    rp[6, mq] = gz2
                                    rp[7, mq] = pc2
                                    rp[8, mq] = pa2
                                    rp[9, mq] = pb2
                            # m16n8 C fragment: elements (2 kq, 2 kq + 1) are adjacent columns (even first) of one
                            # row -> one bf16x2 store per tile
                            r_ = cS[2 * kq][0]
                            c_ = cS[2 * kq][1]
                            for tq in cutlass.range_constexpr(4):
                                bh2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                                bh2[0] = rp[tq, 0].to(BFloat16)
                                bh2[1] = rp[tq, 1].to(BFloat16)
                                tdst = (
                                    sPb
                                    if cutlass.const_expr(tq == 0)
                                    else (
                                        sPdb
                                        if cutlass.const_expr(tq == 1)
                                        else (sDSb if cutlass.const_expr(tq == 2) else sDSdb)
                                    )
                                )
                                cute.autovec_copy(
                                    bh2,
                                    cute.make_tensor(
                                        sptr(tdst, r_ * LDE + c_, BFloat16, 4), cute.make_layout(2)
                                    ),
                                )
                            for mq in cutlass.range_constexpr(2):
                                c2_ = c_ + mq
                                pvh = rp[0, mq].to(BFloat16)
                                pdh = rp[1, mq].to(BFloat16)
                                pr1 = (rp[0, mq] - pvh.to(Float32)).to(BFloat16)
                                pdr1 = (rp[1, mq] - pdh.to(Float32)).to(BFloat16)
                                pdr2 = (rp[1, mq] - pdh.to(Float32) - pdr1.to(Float32)).to(BFloat16)
                                sPlo[r_, c2_] = pr1
                                sPdlo[r_, c2_] = pdr1
                                sPdlo2[r_, c2_] = pdr2
                            for mq in cutlass.range_constexpr(2):
                                e = 2 * kq + mq
                                gacc[0, e] = rp[4, mq]
                                gacc[1, e] = rp[5, mq]
                                gacc[2, e] = rp[6, mq]
                                if cutlass.const_expr(want_params):
                                    paracc0 = paracc0 + rp[7, mq]
                                    paracc1 = paracc1 + rp[8, mq]
                                    paracc2 = paracc2 + rp[9, mq]
                for e in cutlass.range_constexpr(NE if IS_LIST else 0):
                    r_ = cS[e][0]
                    c_ = cS[e][1]
                    csd_ = sCS[cb_ + c_]
                    valid = (
                        sRow[r_, 1] != Float32(0.0)
                        and sCI[cb_ + c_] != Int32(0)
                        and csd_ >= Int32(0)
                        and sRow[r_, 2] == Float32(csd_)
                    )
                    bv = Float32(0.0)
                    bt = Float32(0.0)
                    ev = Float32(0.0)
                    et = Float32(0.0)
                    rhit = False
                    rk_ = sRk[r_, c_]
                    rhit = (rk_ >> 10) == it
                    if cutlass.const_expr(sweep == 0):
                        bv = Float32(HARD)
                    if rhit:
                        bv = sRb[r_, c_]
                        bt = sRbt[r_, c_]
                        ev = sRe[r_, c_]
                        et = sRet[r_, c_]
                    S = bv
                    Sd = bt
                    dP = ev
                    dPd = et
                    pv = Float32(0.0)
                    if cutlass.const_expr(sweep == 1):
                        pv = fsel(valid and rhit, fexp(S - sRow[r_, 0]), 0.0)
                    else:
                        S = aS[e] * scale + bv
                        Sd = aSd[e] * scale + bt
                        dP = aP[e] + ev
                        dPd = aPd[e] + et
                        pv = fsel(valid, fexp(S - sRow[r_, 0]), 0.0)
                        if rhit and valid:
                            kp0 = sRk[r_, c_]
                            wro0 = (
                                (((p64 * Int64(HL_) + h64) * N64 + Int64(i0 + r_)) * Int64(PC))
                                + Int64(kp0 & Int32(1023))
                            ) * Int64(4)
                            w40 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            w40[0] = S
                            w40[1] = Sd
                            w40[2] = dP
                            w40[3] = dPd
                            cute.autovec_copy(
                                w40,
                                cute.make_tensor(
                                    sptr(mRec2, wro0, Float32, 16), cute.make_layout(4)
                                ),
                            )
                    if cutlass.const_expr(sweep == 0):
                        a1[0, e] = a1[0, e] + pv * Sd
                        a1[1, e] = a1[1, e] + pv * dP
                        a1[2, e] = a1[2, e] + pv * Sd * dP
                        a1[3, e] = a1[3, e] + pv * dPd
                    else:
                        sdb = sRow[r_, 3]
                        dl = sRow[r_, 4]
                        dld = sRow[r_, 5]
                        pd = pv * (Sd - sdb)
                        ds = pv * (dP - dl)
                        dsd = pd * (dP - dl) + pv * (dPd - dld)
                        pvh = pv.to(BFloat16)
                        pdh = pd.to(BFloat16)
                        pdr1 = (pd - pdh.to(Float32)).to(BFloat16)
                        sPb[r_, c_] = pvh
                        sPdb[r_, c_] = pdh
                        sPlo[r_, c_] = (pv - pvh.to(Float32)).to(BFloat16)
                        sPdlo[r_, c_] = pdr1
                        sPdlo2[r_, c_] = (pd - pdh.to(Float32) - pdr1.to(Float32)).to(BFloat16)
                        sDSb[r_, c_] = ds.to(BFloat16)
                        sDSdb[r_, c_] = dsd.to(BFloat16)
                        kp = sRk[r_, c_]
                        if (kp >> 10) == it and valid:
                            wro = (
                                (((p64 * Int64(HL_) + h64) * N64 + Int64(i0 + r_)) * Int64(PC))
                                + Int64(kp & Int32(1023))
                            ) * Int64(4)
                            w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            w4[0] = pv
                            w4[1] = pd
                            w4[2] = ds
                            w4[3] = dsd
                            cute.autovec_copy(
                                w4,
                                cute.make_tensor(
                                    sptr(mRec2, wro, Float32, 16), cute.make_layout(4)
                                ),
                            )
                if cutlass.const_expr(sweep == 1 and not IS_LIST):
                    # elements (0, 1) / (2, 3) share a row, (0, 2) / (1, 3) share a column (m16n8 C fragment):
                    # rows reduced over the quad (lanes ^1, ^2), columns over the 8 row groups (lanes ^4, ^8, ^16);
                    # one plain store per (row | column, dim) and warp into the warp's partial slot
                    wn_ = cS[0][1] // 8
                    wm_ = cS[0][0] // 16
                    rg8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    cg8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    rg8.fill(0.0)
                    cg8.fill(0.0)
                    for cdim in cutlass.range_constexpr(3):
                        for q2 in cutlass.range_constexpr(2):
                            rg8[2 * cdim + q2] = gacc[cdim, 2 * q2] + gacc[cdim, 2 * q2 + 1]
                            cg8[2 * cdim + q2] = gacc[cdim, q2] + gacc[cdim, q2 + 2]
                    for stp in cutlass.range_constexpr(2):
                        nh_ = 4 >> stp
                        hb_ = (lane & (1 << stp)) != 0
                        for i_ in cutlass.range_constexpr(nh_):
                            mine_ = fsel(hb_, rg8[i_ + nh_], rg8[i_])
                            oth_ = fsel(hb_, rg8[i_], rg8[i_ + nh_])
                            rg8[i_] = mine_ + cute.arch.shuffle_sync_bfly(oth_, offset=1 << stp)
                    for stp in cutlass.range_constexpr(3):
                        nh_ = 4 >> stp
                        hb_ = (lane & (4 << stp)) != 0
                        for i_ in cutlass.range_constexpr(nh_):
                            mine_ = fsel(hb_, cg8[i_ + nh_], cg8[i_])
                            oth_ = fsel(hb_, cg8[i_], cg8[i_ + nh_])
                            cg8[i_] = mine_ + cute.arch.shuffle_sync_bfly(oth_, offset=4 << stp)
                    rcd_ = 2 * (lane & 1) + ((lane >> 1) & 1)
                    if rcd_ < 3:
                        for i_ in cutlass.range_constexpr(2):
                            sGeo[cS[0][0] + 8 * i_, rcd_, wn_] = rg8[i_]
                    ccd_ = 2 * ((lane >> 2) & 1) + ((lane >> 3) & 1)
                    if ccd_ < 3:
                        sGeo[BM2 + cS[0][1] + ((lane >> 4) & 1), ccd_, wm_] = -cg8[0]
                if cutlass.const_expr(sweep == 1):
                    cute.arch.barrier()
                    if cutlass.const_expr(IS_LIST):
                        # the next tile's records (this tile's record readers passed the barrier above)
                        if tt + 1 < nJ:
                            rec_scatter6(
                                sCur,
                                scl,
                                kk4,
                                r16,
                                sRb,
                                sRbt,
                                sRe,
                                sRet,
                                sRk,
                                isel(flg, sJ[cutlass.min(tt + 1, MAXT - 1)], (tt + 1) * BN),
                                it + 1,
                                tidx,
                                wi,
                                lane,
                            )
                            cute.arch.sync_warp()
                            if tt + 2 < nJ:
                                rec_fetch4(
                                    mPcol,
                                    mRec2,
                                    sNp,
                                    sCur,
                                    scl,
                                    kk4,
                                    r16,
                                    p64,
                                    N64,
                                    h64,
                                    PC,
                                    i0,
                                    wi,
                                    lane,
                                )
                    if cutlass.const_expr(not IS_LIST):
                        # Row atoms have the same query row across all key tiles: keep their partial in a register
                        # and emit once at the end. Column atoms still emit once per key tile.
                        if tidx < BM2 * 3:
                            gsl = tidx // 3
                            gcd = tidx - gsl * 3
                            gposr = (
                                gposr
                                + Float64(sGeo[gsl, gcd, 0])
                                + Float64(sGeo[gsl, gcd, 1])
                                + Float64(sGeo[gsl, gcd, 2])
                                + Float64(sGeo[gsl, gcd, 3])
                            )
                        if tidx >= BM2 * 3 and tidx < (BM2 + BN) * 3:
                            gsl = tidx // 3
                            gcd = tidx - gsl * 3
                            gat = j0 + gsl - BM2
                            if gat < N:
                                gsum = Float64(sGeo[gsl, gcd, 0]) + Float64(sGeo[gsl, gcd, 1])
                                if gsum != Float64(0.0):
                                    cute.arch.atomic_add(
                                        mG2pos64.iterator
                                        + ((p64 * N64 + Int64(gat)) * Int64(3) + Int64(gcd)),
                                        gsum,
                                        scope="gpu",
                                    )
                    tK = tK3
                    tKd = tKd3
                    tV = tV3
                    tVd = tVd3
                    tVdlo = tVdlo3
                    tVdlo2 = tVdlo23
                    # unguarded: a warp whose rows are all dead adds exact zeros (its P / dS rows are zero), and the
                    # accumulators update in place (no predicated-chain register copies)
                    if True:
                        # Same seven products as the list sweep-1 rows, with each operand fragment loaded once.
                        mma_rows_s1(
                            tmR,
                            thrR,
                            accQ,
                            accO,
                            eDSd,
                            eDS,
                            ePd,
                            ePdlo,
                            eP,
                            ePlo,
                            tK,
                            tKd,
                            tV,
                            tVd,
                            tVdlo,
                            tVdlo2,
                            cpAkR,
                            cpBnR,
                        )
                    if cutlass.const_expr(not IS_LIST):
                        # The smaller dense geometries benefit from overlapping the next key load with
                        # the column MMAs; HL16 keeps the later issue point to avoid cp.async contention.
                        if tt + 1 < nJ:
                            cute.arch.barrier()
                            issue_keys3(
                                cpa,
                                kb_,
                                mK,
                                mV,
                                mKdb,
                                mVdb,
                                mDv,
                                sK,
                                sV,
                                sKd,
                                sVd,
                                sVdlo,
                                sVdlo2,
                                N,
                                isel(flg, sJ[cutlass.min(nwin, MAXT - 1)], nwin * BN),
                                tidx,
                                sk_n,
                                sv_n,
                            )
                        cute.arch.cp_async_commit_group()
                    # columns: g2_k += scale (dSd^T Q + dS^T Qd), g2_v += pd^T Go -- fp32 vector reductions, in two
                    # 64-wide head-dim halves (half the accumulator registers)
                    for hf in cutlass.range_constexpr(DCH):
                        tQh = cute.make_tensor(
                            sQ.iterator + hf * (DH_ // DCH),
                            cute.make_layout((DH_ // DCH, BM2), stride=(1, LDB)),
                        )
                        tQdh = cute.make_tensor(
                            sQd.iterator + hf * (DH_ // DCH),
                            cute.make_layout((DH_ // DCH, BM2), stride=(1, LDB)),
                        )
                        tGoh = cute.make_tensor(
                            sGo.iterator + hf * (DH_ // DCH),
                            cute.make_layout((DH_ // DCH, BM2), stride=(1, LDB)),
                        )
                        # g2_k (2 contractions) then g2_v (1) through ONE register C fragment (half the live column
                        # accumulators); 8-byte reductions straight from the m16n8 C fragment
                        gkt_ = (mG2k.iterator + (kvb_ + Int64(j0) * Int64(DH_))).toint()
                        gvt_ = (mG2v.iterator + (kvb_ + Int64(j0) * Int64(DH_))).toint()
                        for kv_ in cutlass.range_constexpr(2):
                            accC = cute.make_rmem_tensor(
                                thrC.partition_shape_C((BN, DH_ // DCH)), Float32
                            )
                            accC.fill(0.0)
                            if cutlass.const_expr(kv_ == 0):
                                mma_ldm(tmC, thrC, accC, eDSdT, tQh, cpAmC, cpBnC)
                                mma_ldm(tmC, thrC, accC, eDST, tQdh, cpAmC, cpBnC)
                            else:
                                mma_ldm3(tmC, thrC, accC, ePdT, ePdloT, ePdlo2T, tGoh, cpAmC, cpBnC)
                            # Same lane-pair reshaping as the list path: one aligned float4 atomic per row fragment.
                            lodd_ = (cute.arch.lane_idx() & 1) != 0
                            for q4 in cutlass.range_constexpr(NOCH // 4):
                                ga_ = 2 * q4
                                gb_ = 2 * q4 + 1
                                csc_ = scale if cutlass.const_expr(kv_ == 0) else Float32(1.0)
                                a0_ = accC[2 * ga_] * csc_
                                a1_ = accC[2 * ga_ + 1] * csc_
                                b0_ = accC[2 * gb_] * csc_
                                b1_ = accC[2 * gb_ + 1] * csc_
                                r0_ = cute.arch.shuffle_sync_bfly(fsel(lodd_, a0_, b0_), offset=1)
                                r1_ = cute.arch.shuffle_sync_bfly(fsel(lodd_, a1_, b1_), offset=1)
                                vc4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                vc4[0] = fsel(lodd_, r0_, a0_)
                                vc4[1] = fsel(lodd_, r1_, a1_)
                                vc4[2] = fsel(lodd_, b0_, r0_)
                                vc4[3] = fsel(lodd_, b1_, r1_)
                                kc5 = isel(lodd_, cOCh[2 * gb_][0], cOCh[2 * ga_][0])
                                kd5 = (
                                    isel(lodd_, cOCh[2 * gb_][1] - 2, cOCh[2 * ga_][1])
                                    + (DH_ // DCH) * hf
                                )
                                kj5 = j0 + kc5
                                if kj5 < N:
                                    ob5 = Int64((kc5 * DH_ + kd5) * 4)
                                    if (
                                        vc4[0] != Float32(0.0)
                                        or vc4[1] != Float32(0.0)
                                        or vc4[2] != Float32(0.0)
                                        or vc4[3] != Float32(0.0)
                                    ):
                                        cute.arch.atomic_add(
                                            cute.make_ptr(
                                                Float32,
                                                (gkt_ if kv_ == 0 else gvt_) + ob5,
                                                mG2k.memspace,
                                                assumed_align=16,
                                            ),
                                            vc4.load(),
                                        )
                    if cutlass.const_expr(IS_LIST):
                        # HL16 dense (and the dormant list specialization) retain the later issue point.
                        cute.arch.barrier()
                        if tt + 1 < nJ:
                            issue_keys3(
                                cpa,
                                kb_,
                                mK,
                                mV,
                                mKdb,
                                mVdb,
                                mDv,
                                sK,
                                sV,
                                sKd,
                                sVd,
                                sVdlo,
                                sVdlo2,
                                N,
                                isel(flg, sJ[cutlass.min(tt + 1, MAXT - 1)], (tt + 1) * BN),
                                tidx,
                                sk_n,
                                sv_n,
                            )
                        cute.arch.cp_async_commit_group()
            if cutlass.const_expr(sweep == 0):
                wn_ = cS[0][1] // 8
                for q2 in cutlass.range_constexpr(2):
                    r3 = cS[2 * q2][0]
                    for sk in cutlass.range_constexpr(4):
                        sv = a1[sk, 2 * q2] + a1[sk, 2 * q2 + 1]
                        sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=1)
                        sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=2)
                        if (lane & 3) == 0:
                            sGeo[r3, sk, wn_] = sv
                cute.arch.barrier()
                if tidx < BM2:
                    if cutlass.const_expr(IS_LIST):
                        sCur[tidx] = Int32(0)  # sweep 1 walks the pair lists again
                    sg0 = ld_f4(sGeo, tidx * 4 + 0 * (BM2 + BN) * 4)
                    sg1 = ld_f4(sGeo, tidx * 4 + 1 * (BM2 + BN) * 4)
                    sg2 = ld_f4(sGeo, tidx * 4 + 2 * (BM2 + BN) * 4)
                    sg3 = ld_f4(sGeo, tidx * 4 + 3 * (BM2 + BN) * 4)
                    sr0 = sg0[0] + sg1[0] + sg2[0] + sg3[0]
                    sr1 = sg0[1] + sg1[1] + sg2[1] + sg3[1]
                    sr2 = sg0[2] + sg1[2] + sg2[2] + sg3[2]
                    sr3 = sg0[3] + sg1[3] + sg2[3] + sg3[3]
                    sRow[tidx, 3] = sr0
                    sRow[tidx, 4] = sr1
                    sRow[tidx, 5] = sr2 - sr0 * sr1 + sr3
                # The launched dense specialization reaches sweep 1's barrier A before reading these statistics.
                if cutlass.const_expr(IS_LIST):
                    cute.arch.barrier()
        cute.arch.cp_async_wait_group(0)
        if cutlass.const_expr(not IS_LIST):
            if tidx < BM2 * 3:
                if i0 + tidx // 3 < iend and gposr != Float64(0.0):
                    cute.arch.atomic_add(
                        mG2pos64.iterator
                        + (
                            (p64 * N64 + Int64(row0) + rb64 + Int64(i0 + tidx // 3)) * Int64(3)
                            + Int64(tidx - (tidx // 3) * 3)
                        ),
                        gposr,
                        scope="gpu",
                    )
    # the block's first-row byte bases (CTA-uniform); per-element offsets are 32-bit
    qrb_ = (
        mG2q.iterator + ((p64 * Int64(H_) + h64) * NR64 + rb64 + Int64(i0)) * Int64(DH_)
    ).toint()
    orb_ = (
        mG2go.iterator + ((p64 * NR64 + rb64 + Int64(i0)) * Int64(H_) + h64) * Int64(DH_)
    ).toint()
    for e4 in cutlass.range_constexpr(NO // 2):
        orr = cO[2 * e4][0]
        odd = cO[2 * e4][1]
        oi = i0 + orr
        if oi < iend:
            vq2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            vo2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            vq2[0] = accQ[2 * e4] * scale
            vq2[1] = accQ[2 * e4 + 1] * scale
            vo2[0] = accO[2 * e4]
            vo2[1] = accO[2 * e4 + 1]
            cute.autovec_copy(
                vq2,
                cute.make_tensor(
                    cute.make_ptr(
                        Float32, qrb_ + Int64((orr * DH_ + odd) * 4), mG2q.memspace, assumed_align=8
                    ),
                    cute.make_layout(2),
                ),
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
            )
            cute.autovec_copy(
                vo2,
                cute.make_tensor(
                    cute.make_ptr(
                        Float32,
                        orb_ + Int64((orr * (H_ * DH_) + odd) * 4),
                        mG2go.memspace,
                        assumed_align=8,
                    ),
                    cute.make_layout(2),
                ),
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
            )
    if cutlass.const_expr(not IS_LIST):
        if cutlass.const_expr(want_params):
            v0 = cute.arch.warp_reduction_sum(paracc0)
            v1 = cute.arch.warp_reduction_sum(paracc1)
            v2 = cute.arch.warp_reduction_sum(paracc2)
            if lane == 0:
                sPa[0, wi] = v0
                sPa[1, wi] = v1
                sPa[2, wi] = v2
            cute.arch.barrier()
            if tidx < 3:
                pav = Float32(0.0)
                for w_ in cutlass.range_constexpr(NTH2 // 32):
                    pav = pav + sPa[tidx, w_]
                if pav != Float32(0.0):
                    cute.arch.atomic_add(mG2par.iterator + (p64 * Int64(6) + Int64(3 + tidx)), pav)


ORD_CAP = (
    2048  # rows per pack sorted whole-pack by k_win (larger chunks keep the 32-row window sort)
)


@cute.kernel
def k_win(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mWin: cute.Tensor,
    mHm: cute.Tensor,
    mWinD: cute.Tensor,
    N: Int32,
    NR: Int32,
    nrc: Int32,
    row0: Int32,
    rb: Int32,
    PC: Int32,
    mPos: cute.Tensor,
    mPar: cute.Tensor,
    mNc: cute.Tensor,
    mOrd: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    C: Int32,
    lc: Float32,
    rows_one_wave: Int32,
    lb_var_min_ctas: Int32,
):
    """The list heads' key WINDOWS of every row block, once per block (the list CTAs of all HL heads read them):
    greedy BN-column windows over the pair columns of the block's live rows (a window starts at the first pair
    column the previous window does not cover; built from per-fixed-block flag / min / max tables) ->
    mWin[(p, block)] = [count, start_0, .., start_{count-1}, 0 ..] (nbk + 1 entries written).  CTA per (row block,
    pack), 8 warps x 4 rows; nothing is written when the N columns exceed MAXB fixed blocks (the list CTAs then visit
    every fixed tile).  Grid z = 1: the DENSE heads' windows of the fixed 32-row block bz (k_attnM's dense CTAs)
    -> mWinD[(p, bz)]: greedy windows over the columns whose sid equals the sid of a row of the block that is live
    for ANY dense head (a superset of every dense head's windows: a window without a live pair of the head adds
    only masked pairs)."""
    tidx, _, _ = cute.arch.thread_idx()
    bz, p, kz = cute.arch.block_idx()
    gxw, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    # EARLY CTAs (list / dense windows of chunks up to ORD_CAP rows): every operand is a call input -- the row blocks
    # are re-derived from sid exactly as the gate's blk_scan, the list pair columns are the columns of the gate's
    # candidate slots (same live-prefix chunk rule) -- so they run before the dependency wait, in the gate's tail.
    # The rank CTAs (gate slot counts) and the larger chunks (gate tables) wait for the gate first; every CTA waits
    # before it exits, so this grid never completes before the gate (the attention's tables stay ordered after it).
    early = kz < 2 and nrc <= ORD_CAP
    if not early:
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.utils.SmemAllocator()
    sMn = smem.allocate_tensor(Int32, cute.make_layout(MAXB), byte_alignment=16)
    sMx = smem.allocate_tensor(Int32, cute.make_layout(MAXB), byte_alignment=16)
    sJ = smem.allocate_tensor(Int32, cute.make_layout(MAXB + 4), byte_alignment=16)
    sNp = smem.allocate_tensor(Int32, cute.make_layout(BM2), byte_alignment=16)
    sTd = smem.allocate_tensor(Int32, cute.make_layout((MAXT, 2), stride=(2, 1)), byte_alignment=16)
    sKey = smem.allocate_tensor(Int32, cute.make_layout(ORD_CAP), byte_alignment=16)
    sBk = smem.allocate_tensor(Int32, cute.make_layout(ORD_CAP // 32 + 8), byte_alignment=16)
    # pair-column bitmap of the block's live rows (bit c of word b = column b BN + c): the GATHERED list windows
    sBt = smem.allocate_tensor(Int32, cute.make_layout(MAXB), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    NRC64 = Int64(nrc)
    nbk = (N + BN - 1) // BN
    big = Int32(1 << 30)
    bbase = p64 * (NRC64 + Int64(2))
    nb = Int32(0)
    bi0 = Int32(0)
    bln = Int32(0)
    if early:
        # the gate's blk_scan over the chunk's sids, from smem: sBk = [nblk, start_0, .., start_{nblk-1}, nrc]
        sidb = p64 * N64 + Int64(row0 + rb)
        for t in cutlass.range(tidx, nrc, NTH2):
            sKey[t] = ld(mSid, sidb + Int64(t))
        cute.arch.barrier()
        if wi == 0:
            blk_scan_smem(sKey, sBk, nrc, gxw, lane)
        cute.arch.barrier()
        nb = sBk[0]
        if bz < nb:
            bi0 = sBk[1 + bz]
            bln = sBk[2 + bz] - bi0
    else:
        nb = ld(mBlk, bbase)
        if bz < nb:
            bi0 = ld(mBlk, bbase + Int64(1 + bz))
            bln = ld(mBlk, bbase + Int64(2 + bz)) - bi0
    if kz == 2 and nrc <= ORD_CAP:
        # Whole-pack order: rows by descending compacted-slot count (ties by row), so the list-backward grid (pack
        # fastest, then rank) dispatches the heaviest rows of every pack first and the light ones fill the last wave;
        # neighbouring ranks have similar work, so a CTA's warps still reach the closing barriers together.
        for t in cutlass.range(tidx, nrc, NTH2):
            sKey[t] = ld(mNc, p64 * NRC64 + Int64(t))
        cute.arch.barrier()
        # One warp ranks one row.  Each ballot covers 32 candidate rows, preserving the exact descending-count /
        # ascending-row tie order while replacing the per-thread serial scan.
        for r in cutlass.range(bz * (NTH2 // 32) + wi, nrc, gxw * (NTH2 // 32)):
            key = sKey[r]
            rank = Int32(0)
            for jb in cutlass.range(0, nrc, 32):
                j = jb + lane
                kj = sKey[cutlass.min(j, nrc - 1)]
                ahead = j < nrc and (kj > key or (kj == key and j < r))
                rank = rank + cute.arch.popc(cute.arch.vote_ballot_sync(ahead))
            if lane == 0:
                st(mOrd, p64 * NRC64 + Int64(rank), r)
        if bz == 0 and wi == 0:
            _, npk_o, _ = cute.arch.grid_dim()
            var_grid = (
                npk_o * nrc <= rows_one_wave and npk_o * ((nrc * 2 + 3) // 4) >= lb_var_min_ctas
            )
            if var_grid:
                # Whole-pack rank order makes rows with more than one slot batch a prefix.  Record that prefix so
                # list backward can retain two helper warps only for heavy rows and deal light rows one warp.
                nhc = Int32(0)
                for jb in cutlass.range(0, nrc, 32):
                    jh = jb + lane
                    hv = jh < nrc and sKey[cutlass.min(jh, nrc - 1)] > Int32(SB)
                    nhc = nhc + cute.arch.popc(cute.arch.vote_ballot_sync(hv))
                if lane == 0:
                    st(mOrd, Int64(npk_o) * N64 + p64, nhc)
    if kz == 2 and nrc > ORD_CAP:
        # Inside each 32-row window, order rows by descending compacted-slot count so the four warps of a
        # list-backward CTA receive similar work and reach the closing barriers together.
        for w0 in cutlass.range(bz * (NTH2 // 32) + wi, (nrc + 31) // 32, gxw * (NTH2 // 32)):
            r = w0 * 32 + lane
            key = Int32(-1)
            if r < nrc:
                key = ld(mNc, p64 * NRC64 + Int64(r))
            rank = Int32(0)
            for j in cutlass.range_constexpr(32):
                kj = cute.arch.shuffle_sync(key, j)
                rank = rank + isel(kj > key or (kj == key and j < lane), Int32(1), Int32(0))
            if r < nrc:
                st(mOrd, p64 * NRC64 + Int64(w0 * 32 + rank), r)
    if kz == 1:
        if bz < nb and nbk <= MAXT:
            di0_ = bi0
            dbl_ = bln
            ra_ = di0_ + lane
            rl_ = Int64(rb) + Int64(cutlass.min(ra_, nrc - 1))
            rao_ = p64 * N64 + Int64(row0) + rl_
            if wi == 0:
                am0 = ld(mAmask, rao_)
                sd0 = ld(mSid, rao_)
                hmo = (p64 * Int64(NR) + rl_) * Int64(H_) + Int64(HL_)
                hbits = Int32(0)
                for hd in cutlass.range_constexpr(H_ - HL_):
                    hbits = hbits | isel(
                        ld(mHm, hmo + Int64(hd)) != Float32(0.0), Int32(1) << hd, Int32(0)
                    )
                row_ok = lane < dbl_ and am0 != 0 and sd0 >= 0
                hbits = isel(row_ok, hbits, Int32(0))
                block_hbits = cute.arch.warp_redux_sync(hbits, "or")
                if lane == 0:
                    sJ[MAXT + 1] = block_hbits
                ok0 = row_ok and hbits != Int32(0)
                sNp[lane] = sd0
                sMn[lane] = isel(ok0, 1, 0)
            cute.arch.barrier()
            sd_ = sNp[lane]
            okr_ = sMn[lane] != Int32(0)
            # A block with no live dense row needs no dense window.  This is CTA-uniform after the shared-memory
            # liveness reduction above and only suppresses work whose output window count is exactly zero.
            nbkd_ = isel(sJ[MAXT + 1] != Int32(0), nbk, Int32(0))
            # Raw sample ids are unordered.  Match every candidate column against every live row by equality.
            # exact far-column culling (calls with more than 32 key tiles): a column farther than c1 (+ margin) from
            # every live row has the HARD bias on all its pairs -> p = 0 exactly with the input lse (the self pair
            # keeps every live row's lse finite) -> no contribution: it never enters a window.  Tests: the four
            # 8-row groups' position boxes, then the exact minimum distance over the 32 rows (fp32 rounding of the
            # differences is monotone; the 0.1 % margin covers the kernel's own d / c1 rounding)
            boxed = nbk > 32
            c1w = ld(mPar, Int64(4))
            cfar = c1w * Float32(1.001) + Float32(1e-4)
            cfar2 = cfar * cfar
            rpos = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            rbox = cute.make_rmem_tensor(cute.make_layout(24), Float32)
            for c in cutlass.range_constexpr(3):
                rpos[c] = Float32(3.0e38)
            for g in cutlass.range_constexpr(4):
                for c in cutlass.range_constexpr(3):
                    rbox[6 * g + c] = Float32(3.0e38)
                    rbox[6 * g + 3 + c] = Float32(-3.0e38)
            if boxed:
                for c in cutlass.range_constexpr(3):
                    pr_ = ld(mPos, rao_ * Int64(3) + Int64(c))
                    rpos[c] = fsel(okr_, pr_, Float32(3.0e38))
                    gl_ = fsel(okr_, pr_, Float32(3.0e38))
                    gh_ = fsel(okr_, pr_, Float32(-3.0e38))
                    for sh_ in cutlass.range_constexpr(3):
                        gl_ = cute.arch.fmin(gl_, cute.arch.shuffle_sync_bfly(gl_, offset=1 << sh_))
                        gh_ = cute.arch.fmax(gh_, cute.arch.shuffle_sync_bfly(gh_, offset=1 << sh_))
                    for g in cutlass.range_constexpr(4):
                        rbox[6 * g + c] = cute.arch.shuffle_sync(gl_, 8 * g)
                        rbox[6 * g + 3 + c] = cute.arch.shuffle_sync(gh_, 8 * g)
            for t in cutlass.range(wi, nbkd_, NTH2 // 32):
                # warp per 32-atom tile, lane per atom: min / max column whose sid matches a live row's sid
                a_ = t * BN + lane
                ao = p64 * N64 + Int64(cutlass.min(a_, N - 1))
                sd = ld(mSid, ao)
                am = ld(mAmask, ao)
                okc = a_ < N and am != 0 and sd >= 0
                mt = False
                for src_ in cutlass.range_constexpr(32):
                    rs_ = cute.arch.shuffle_sync(sd_, src_)
                    ro_ = cute.arch.shuffle_sync(okr_, src_)
                    mt = mt or (ro_ and sd == rs_)
                okm = okc and mt
                if boxed:
                    pcs = [ld(mPos, ao * Int64(3) + Int64(c)) for c in range(3)]
                    gdm = Float32(3.0e38)
                    for g in cutlass.range_constexpr(4):
                        gd2 = Float32(0.0)
                        for c in cutlass.range_constexpr(3):
                            gc = cute.arch.fmax(
                                cute.arch.fmax(
                                    pcs[c] - rbox[6 * g + 3 + c], rbox[6 * g + c] - pcs[c]
                                ),
                                Float32(0.0),
                            )
                            gd2 = gd2 + gc * gc
                        gdm = cute.arch.fmin(gdm, gd2)
                    okm = okm and gdm <= cfar2
                    if cute.arch.vote_any_sync(okm):
                        dmn = Float32(3.0e38)
                        for src_ in cutlass.range_constexpr(32):
                            qx_ = pcs[0] - cute.arch.shuffle_sync(rpos[0], src_)
                            qy_ = pcs[1] - cute.arch.shuffle_sync(rpos[1], src_)
                            qz_ = pcs[2] - cute.arch.shuffle_sync(rpos[2], src_)
                            dmn = cute.arch.fmin(dmn, qx_ * qx_ + qy_ * qy_ + qz_ * qz_)
                        okm = okm and dmn <= cfar2
                cmn = isel(okm, a_, big)
                cmx = isel(okm, a_, Int32(-1))
                cmn = cute.arch.warp_redux_sync(cmn, "min")
                cmx = cute.arch.warp_redux_sync(cmx, "max")
                if lane == 0:
                    sTd[t, 0] = cmn
                    sTd[t, 1] = cmx
            cute.arch.barrier()
            if wi == 0:
                cnt = Int32(0)
                for jb in cutlass.range(0, nbkd_, 32):
                    jc = jb + lane
                    f = False
                    if jc < nbk:
                        f = sTd[jc, 1] >= Int32(0)
                    bl = cute.arch.vote_ballot_sync(f)
                    if f:
                        sJ[cnt + cute.arch.popc(bl & ((Int32(1) << lane) - Int32(1)))] = jc
                    cnt = cnt + cute.arch.popc(bl)
                cute.arch.sync_warp()
                if lane == 0:
                    nw = Int32(0)
                    wend = Int32(-1)
                    for q in cutlass.range(cnt):
                        bq_ = sJ[q]
                        mx_ = sTd[bq_, 1]
                        if mx_ >= wend:
                            st_ = cutlass.max(sTd[bq_, 0], wend)
                            sJ[nw] = st_
                            nw = nw + Int32(1)
                            wend = st_ + BN
                    sJ[MAXT] = nw
            cute.arch.barrier()
            wbd = (p64 * Int64(gxw) + Int64(bz)) * Int64(MAXT + 1)
            nwd = sJ[MAXT]
            for t in cutlass.range(tidx, nbk + 1, NTH2):
                svd = Int32(0)
                if t > 0 and t - 1 < nwd:
                    svd = sJ[t - 1]
                st(mWinD, wbd + Int64(t), isel(t == 0, nwd, isel(t - 1 < nwd, svd, Int32(0))))
            if tidx == 0 and nbk < MAXT:
                st(mWinD, wbd + Int64(MAXT), sJ[MAXT + 1])
    if kz == 0 and bz < nb and nbk <= MAXB:
        i0 = bi0
        blen = bln
        if tidx >= NTH2 - BM2:
            # lane = row: live rows (padding / sample-less rows have no pairs), pair counts (early: live flag)
            rr = tidx - (NTH2 - BM2)
            rc = Int64(cutlass.min(i0 + rr, nrc - 1))
            ao = p64 * N64 + Int64(row0 + rb) + rc
            am_ = ld(mAmask, ao)
            sd_ = ld(mSid, ao)
            np_ = Int32(1)
            if not early:
                np_ = ld(mNpair, p64 * NRC64 + rc)
            rok = rr < blen and am_ != 0 and sd_ >= 0
            sNp[rr] = isel(rok, np_, 0)
        for t in cutlass.range(tidx, nbk, NTH2):
            sMn[t] = big
            sMx[t] = Int32(-1)
            sBt[t] = Int32(0)
        cute.arch.barrier()
        if early:
            # the columns of the rows' candidate slots (= the gate's pair columns): the gate's chunk rule -- live
            # lv = dist < 2 lc, candidate lv and dist < c0, the scan ends after the first chunk with a dead lane;
            # the warp's four rows advance chunk by chunk together (independent loads in flight)
            c0w = ld(mPar, Int64(0))
            farw = lc * 2.0
            scn = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            for rq in cutlass.range_constexpr(4):
                scn[rq] = isel(sNp[4 * wi + rq] != Int32(0), Int32(1), Int32(0))
            for cbw in cutlass.range(0, C, 32):
                if scn[0] + scn[1] + scn[2] + scn[3] != Int32(0):
                    dsv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    for rq in cutlass.range_constexpr(4):
                        dsv[rq] = Float32(3.0e38)
                        if scn[rq] != Int32(0):
                            rwc = (p64 * Int64(NR) + Int64(rb + i0 + 4 * wi + rq)) * Int64(C)
                            dsv[rq] = ld(mDist, rwc + Int64(cbw + lane))
                    for rq in cutlass.range_constexpr(4):
                        if scn[rq] != Int32(0):
                            lvw = dsv[rq] < farw
                            alw = cute.arch.vote_all_sync(lvw)
                            if lvw and dsv[rq] < c0w:
                                rwc = (p64 * Int64(NR) + Int64(rb + i0 + 4 * wi + rq)) * Int64(C)
                                cfw = ld(mCol, rwc + Int64(cbw + lane))
                                cfw = cutlass.max(cutlass.min(cfw, N - 1), Int32(0))
                                cute.arch.atomic_min(sMn.iterator + cfw // BN, cfw)
                                cute.arch.atomic_max(sMx.iterator + cfw // BN, cfw)
                                cute.arch.atomic_or(
                                    sBt.iterator + cfw // BN, Int32(1) << (cfw % BN)
                                )
                            if not alw:
                                scn[rq] = Int32(0)
        # Batch the first 32 pair columns of this warp's four rows so their global loads overlap; longer rows walk
        # subsequent chunks below in the same order.
        cf4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        np4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        for rq in cutlass.range_constexpr(4):
            snpf = isel(early, Int32(0), sNp[4 * wi + rq])
            np4[rq] = snpf
            cf4[rq] = Int32(0)
            if snpf > 0:
                cf4[rq] = ld(
                    mPcol,
                    (p64 * NRC64 + Int64(i0 + 4 * wi + rq)) * Int64(PC)
                    + Int64(cutlass.min(lane, snpf - 1)),
                )
        for rq in cutlass.range_constexpr(4):
            sr = 4 * wi + rq
            snpf = np4[rq]
            # a row's pair columns are ascending, so inside a 32-pair window the first lane of a block run holds the
            # block's min column and the last lane its max: only those lanes touch the tables
            for kf in cutlass.range(0, snpf, 32):
                kq = kf + lane
                cf = cf4[rq]
                if kf > 0:
                    cf = ld(
                        mPcol,
                        (p64 * NRC64 + Int64(i0 + sr)) * Int64(PC)
                        + Int64(cutlass.min(kq, snpf - 1)),
                    )
                cfc = cutlass.max(cutlass.min(cf, N - 1), Int32(0))
                bq2 = cfc // BN
                cp2 = cute.arch.shuffle_sync_up(cfc, 1)
                cn2 = cute.arch.shuffle_sync_down(cfc, 1)
                vl2 = kq < snpf
                if vl2 and (lane == 0 or (cp2 // BN) != bq2):
                    cute.arch.atomic_min(sMn.iterator + bq2, cfc)
                if vl2 and (lane == 31 or kq + 1 >= snpf or (cn2 // BN) != bq2):
                    cute.arch.atomic_max(sMx.iterator + bq2, cfc)
                if vl2:
                    cute.arch.atomic_or(sBt.iterator + bq2, Int32(1) << (cfc % BN))
        cute.arch.barrier()
        # GATHERED windows: the block's distinct pair columns, ascending (warp 0: popc prefix over the bitmap words)
        # -> mWin[wb] = count (<= MAXB), mWin[wb + 1 + r] = r-th column; window w = list entries [BN w, BN w + BN).
        # A list longer than MAXB entries falls back to the contiguous greedy windows below (header WIN_CONTIG + nw).
        wb = (p64 * Int64(gxw) + Int64(bz)) * Int64(MAXB + 1)
        ucnt = Int32(0)
        if wi == 0:
            _lmlt = (Int32(1) << lane) - Int32(1)
            for jb in cutlass.range(0, nbk, 32):
                jc = jb + lane
                wbits = Int32(0)
                if jc < nbk:
                    wbits = sBt[jc]
                pcn = cute.arch.popc(wbits)
                incl = pcn
                for dsh in cutlass.range_constexpr(5):
                    qv = cute.arch.shuffle_sync_up(incl, 1 << dsh)
                    incl = incl + isel(lane >= (1 << dsh), qv, Int32(0))
                rk = ucnt + incl - pcn
                wrem = wbits
                for _bi in cutlass.range(pcn):
                    lowb = wrem & (Int32(0) - wrem)
                    cbit = cute.arch.popc(lowb - Int32(1))
                    if rk < MAXB:
                        st(mWin, wb + Int64(1 + rk), jc * BN + cbit)
                    rk = rk + Int32(1)
                    wrem = wrem & (wrem - Int32(1))
                ucnt = ucnt + cute.arch.shuffle_sync(incl, 31)
            if lane == 0:
                sJ[MAXB + 1] = ucnt
        # the flagged fixed blocks, ascending (warp 0: ballot compaction), then the greedy windows (lane 0, in place)
        if wi == 0:
            cnt = Int32(0)
            for jb in cutlass.range(0, nbk, 32):
                jc = jb + lane
                f = False
                if jc < nbk:
                    f = sMx[jc] >= Int32(0)
                bl = cute.arch.vote_ballot_sync(f)
                if f:
                    sJ[cnt + cute.arch.popc(bl & ((Int32(1) << lane) - Int32(1)))] = jc
                cnt = cnt + cute.arch.popc(bl)
            cute.arch.sync_warp()
            if lane == 0:
                nw = Int32(0)
                wend = Int32(-1)
                for q in cutlass.range(cnt):
                    bq_ = sJ[q]
                    mx_ = sMx[bq_]
                    if mx_ >= wend:
                        st_ = cutlass.max(sMn[bq_], wend)
                        sJ[nw] = st_
                        nw = nw + Int32(1)
                        wend = st_ + BN
                sJ[MAXB] = nw
        cute.arch.barrier()
        # the gathered list only where it saves windows (equal counts keep the contiguous windows: their sparser
        # 16 x 8 sub-tiles skip more score MMAs)
        ucnt = sJ[MAXB + 1]
        nwg_ = sJ[MAXB]
        if ucnt > MAXB or N > PMAP_N or (ucnt + BN - 1) // BN >= nwg_:
            nw_ = sJ[MAXB]
            for t in cutlass.range(tidx, nbk + 1, NTH2):
                sv_ = Int32(0)
                if t > 0 and t - 1 < nw_:
                    sv_ = sJ[t - 1]
                st(
                    mWin,
                    wb + Int64(t),
                    isel(t == 0, nw_ + WIN_CONTIG, isel(t - 1 < nw_, sv_, Int32(0))),
                )
        elif tidx == 0:
            st(mWin, wb, ucnt)
    if early:
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_wait()  # PDL transitivity (install patch): every CTA joins the programmatic predecessor at the very end


class CarveSmem:
    """trace-time bump allocator over one shared byte buffer: the merged attention kernel's dense and list bodies carve
    their (disjoint-in-time: one body per CTA) operand tiles from the same dynamic smem, so the launch needs only the
    larger of the two footprints (2 CTAs / SM)."""

    def __init__(self, base, cap):
        self.base = base
        self.cap = cap
        self.off = 0

    def allocate_tensor(self, dtype, layout, byte_alignment=16):
        a = byte_alignment
        self.off = -(-self.off // a) * a
        t = cute.make_tensor(sptr(self.base, self.off, dtype, a), layout)
        self.off += cute.cosize(layout) * dtype.width // 8
        assert self.off <= self.cap, ("merged attention smem over budget", self.off, self.cap)  # noqa: S101  DSL trace-time check
        return t


@cute.jit
def dense_zero_rows(mG2q: cute.Tensor, mG2go: cute.Tensor, pz, hy, di0, dbl, rb, NR, tidx):
    """The exact-zero g2_q / g2_go rows of an all-dead dense block (16-byte stores; no smem, no barrier)."""
    zd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    zd4.fill(0.0)
    hd64 = Int64(HL_ + hy)
    for k4 in cutlass.range_constexpr(BM2 * DH_ // (4 * NTH2)):
        e_ = 4 * tidx + 4 * NTH2 * k4
        r_ = e_ // DH_
        c_ = e_ - r_ * DH_
        if r_ < dbl:
            rr_ = Int64(rb) + Int64(di0 + r_)
            cute.autovec_copy(
                zd4,
                cute.make_tensor(
                    sptr(
                        mG2q,
                        ((Int64(pz) * Int64(H_) + hd64) * Int64(NR) + rr_) * Int64(DH_) + Int64(c_),
                        Float32,
                        16,
                    ),
                    cute.make_layout(4),
                ),
            )
            cute.autovec_copy(
                zd4,
                cute.make_tensor(
                    sptr(
                        mG2go,
                        ((Int64(pz) * Int64(NR) + rr_) * Int64(H_) + hd64) * Int64(DH_) + Int64(c_),
                        Float32,
                        16,
                    ),
                    cute.make_layout(4),
                ),
            )


@cute.kernel
def k_attnM(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mDpos: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mKblk: cute.Tensor,
    mKbor: cute.Tensor,
    mRec1: cute.Tensor,
    mRec2: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    mG2pos64: cute.Tensor,
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    PC: Int32,
    scale: Float32,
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
    ndx: Int32,
    mWin: cute.Tensor,
    mWinD: cute.Tensor,
    dfirst: Int32,
    phase: cutlass.Constexpr[int],
    want_params: cutlass.Constexpr[bool],
):
    """ALL heads in one launch: CTA (block bz, head slot hy, pack pz); slots [0, H - HL) run the dense body of head
    HL + hy (blocks bz < ndx), slots [H - HL, H) the list body (pair-sparse) of head hy - (H - HL).  The branch is
    CTA-uniform (each body's barriers are reached by the whole CTA); the two bodies share one smem buffer.  Dense and
    list CTAs interleave on the SMs (no kernel boundary between the two attention passes; outputs are disjoint)."""
    bz0, hy0, pz0 = cute.arch.block_idx()
    gxa, _, gza = cute.arch.grid_dim()
    # Phase 0 is the natural merged grid, phase 1 the list-only prefix, phase 2 the dense-only suffix, and phase 3 a
    # merged grid whose launch ordinals are remapped so every pack's dense CTAs dispatch before the list band.
    # Remapping only CTA coordinates keeps the arithmetic body and output ownership byte-identical.
    hy = hy0 + (H_ - HL_) if cutlass.const_expr(phase == 1) else hy0
    # dispatch order: large calls (dfirst) deal EVERY pack's dense CTAs first (pack-major), so the long dense blocks of
    # the last packs do not trail the launch; small calls keep the per-pack order (dense head slots, then list slots).
    # The list CTAs are re-dealt longest-first below.  Scheduling only.
    if cutlass.const_expr(phase == 3):
        df_ = True
        lin_ = bz0 + gxa * (hy0 + H_ * pz0)
        nden_ = gxa * (H_ - HL_) * gza
        isd_ = lin_ < nden_
        lrl_ = lin_ - nden_
        bz = isel(isd_, lin_ % gxa, Int32(0))
        hy = isel(isd_, (lin_ // gxa) % (H_ - HL_), Int32(H_ - HL_))
        pz = isel(isd_, lin_ // (gxa * (H_ - HL_)), Int32(0))
    else:
        lin_ = bz0 + gxa * (hy0 + H_ * pz0)
        nden_ = gxa * (H_ - HL_) * gza
        df_ = dfirst != Int32(0) if cutlass.const_expr(phase == 0) else False
        # large calls: the launch order (pack-major); the list ordinal is encoded so the rank-major deal below serves
        # (pack pz, head hy) in launch order with only the blocks of each (pack, head) taken longest-first
        lrl_ = isel(
            df_,
            (hy - (H_ - HL_)) + HL_ * ((gza - 1 - pz0) + gza * bz0),
            bz0 + gxa * ((hy - (H_ - HL_)) + HL_ * pz0),
        )
        bz = bz0
        pz = pz0
    tidx, _, _ = cute.arch.thread_idx()
    sm = cutlass.utils.SmemAllocator()
    base = sm.allocate_tensor(cutlass.Int8, cute.make_layout(ATT_SMEM), byte_alignment=1024)
    sLpt = sm.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    # mBlk was published by the non-PDL gate launch, which necessarily completed before k_win began: dense CTAs stage
    # their immutable row operands while the grid waits for k_win's window/liveness tables.  Large calls (dfirst) test
    # the block's liveness from the inputs first (amask / sid / head mask of its rows: the same test k_win publishes in
    # mWinD's spare word): an all-dead block writes its exact-zero g2_q / g2_go rows and exits without the wait, and a
    # block-less dense CTA exits.
    go_on = Int32(1)
    if hy < H_ - HL_:
        dbb_p = Int64(pz) * (Int64(nrc) + Int64(2))
        nbd_p = ld(mBlk, dbb_p)
        if bz < nbd_p:
            di0_p = ld(mBlk, dbb_p + Int64(1 + bz))
            stage_ = Int32(1)
            if df_:
                lane_p = cute.arch.lane_idx()
                dbl_p = ld(mBlk, dbb_p + Int64(2 + bz)) - di0_p
                ra_p = di0_p + lane_p
                rl_p = Int64(rb) + Int64(cutlass.min(ra_p, nrc - 1))
                rao_p = Int64(pz) * Int64(N) + Int64(row0) + rl_p
                am_p = ld(mAmask, rao_p)
                sd_p = ld(mSid, rao_p)
                hm_p = ld(mHm, (Int64(pz) * Int64(NR) + rl_p) * Int64(H_) + Int64(HL_ + hy))
                if not cute.arch.vote_any_sync(
                    lane_p < dbl_p and am_p != 0 and sd_p >= 0 and hm_p != Float32(0.0)
                ):
                    dense_zero_rows(mG2q, mG2go, pz, hy, di0_p, dbl_p, rb, NR, tidx)
                    go_on = Int32(0)
                    stage_ = Int32(0)
            if stage_ != Int32(0):
                pre = CarveSmem(base, ATT_SMEM)
                rpl_p = cute.make_layout((BM2, LDB), stride=(LDB, 1))
                sQ_p = pre.allocate_tensor(BFloat16, rpl_p, byte_alignment=128)
                pre.allocate_tensor(BFloat16, rpl_p, byte_alignment=128)  # sQd
                sGo_p = pre.allocate_tensor(BFloat16, rpl_p, byte_alignment=128)
                cpr_p = cute.make_copy_atom(
                    cute.nvgpu.cpasync.CopyG2SOp(
                        cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
                    ),
                    BFloat16,
                    num_bits_per_copy=128,
                )
                issue_rows2(
                    cpr_p,
                    mQ,
                    mGo,
                    sQ_p,
                    sGo_p,
                    Int64(pz),
                    Int64(HL_ + hy),
                    NR,
                    rb + di0_p,
                    tidx,
                    sq_p,
                    sq_h,
                    sq_n,
                    sgo_p,
                    sgo_n,
                    sgo_h,
                )
                cute.arch.cp_async_commit_group()
        elif df_:
            go_on = Int32(0)
    if go_on != Int32(0):
        if cutlass.const_expr(phase != 2):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if hy < H_ - HL_:
            # k_win publishes exact per-head block liveness in the spare table word for bounded tables.
            lane = cute.arch.lane_idx()
            live_i = Int32(0)
            dbb_ = Int64(pz) * (Int64(nrc) + Int64(2))
            nbd_ = ld(mBlk, dbb_)
            di0_ = Int32(0)
            dbl_ = Int32(0)
            if bz < nbd_:
                di0_ = ld(mBlk, dbb_ + Int64(1 + bz))
                dbl_ = ld(mBlk, dbb_ + Int64(2 + bz)) - di0_
                nbk_ = (N + BN - 1) // BN
                if nbk_ < MAXT:
                    gxd, _, _ = cute.arch.grid_dim()
                    wbd_ = (Int64(pz) * Int64(gxd) + Int64(bz)) * Int64(MAXT + 1)
                    live_i = isel(
                        (ld(mWinD, wbd_ + Int64(MAXT)) & (Int32(1) << hy)) != Int32(0),
                        Int32(1),
                        Int32(0),
                    )
                else:
                    ra_ = di0_ + lane
                    rl_ = Int64(rb) + Int64(cutlass.min(ra_, nrc - 1))
                    rao_ = Int64(pz) * Int64(N) + Int64(row0) + rl_
                    am_ = ld(mAmask, rao_)
                    sd_ = ld(mSid, rao_)
                    hm_ = ld(mHm, (Int64(pz) * Int64(NR) + rl_) * Int64(H_) + Int64(HL_ + hy))
                    live_i = isel(
                        cute.arch.vote_any_sync(
                            lane < dbl_ and am_ != 0 and sd_ >= 0 and hm_ != Float32(0.0)
                        ),
                        Int32(1),
                        Int32(0),
                    )
            live_ = live_i != Int32(0)
            if bz < nbd_ and not live_:
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                # an all-dead block (padding, periodic samples, masked head) contributes nothing: its exact-zero g2_q /
                # g2_go rows are its only output (16-byte stores, no barrier)
                tidx, _, _ = cute.arch.thread_idx()
                zd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                zd4.fill(0.0)
                hd64 = Int64(HL_ + hy)
                for k4 in cutlass.range_constexpr(BM2 * DH_ // (4 * NTH2)):
                    e_ = 4 * tidx + 4 * NTH2 * k4
                    r_ = e_ // DH_
                    c_ = e_ - r_ * DH_
                    ri_ = di0_ + r_
                    if r_ < dbl_:
                        rr_ = Int64(rb) + Int64(ri_)
                        cute.autovec_copy(
                            zd4,
                            cute.make_tensor(
                                sptr(
                                    mG2q,
                                    ((Int64(pz) * Int64(H_) + hd64) * Int64(NR) + rr_) * Int64(DH_)
                                    + Int64(c_),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )
                        cute.autovec_copy(
                            zd4,
                            cute.make_tensor(
                                sptr(
                                    mG2go,
                                    ((Int64(pz) * Int64(NR) + rr_) * Int64(H_) + hd64) * Int64(DH_)
                                    + Int64(c_),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )
            if bz < nbd_ and live_:
                attn4_body(
                    CarveSmem(base, ATT_SMEM),
                    bz,
                    di0_,
                    dbl_,
                    hy,
                    pz,
                    mWinD,
                    mQ,
                    mK,
                    mV,
                    mGo,
                    mDq,
                    mDv,
                    mKdb,
                    mVdb,
                    mLse,
                    mHm,
                    mAmask,
                    mSid,
                    mPos,
                    mDpos,
                    mPar,
                    mDDpar,
                    mNpair,
                    mPcol,
                    mRec1,
                    mRec2,
                    mG2q,
                    mG2k,
                    mG2v,
                    mG2go,
                    mG2pos64,
                    mG2par,
                    N,
                    NR,
                    row0,
                    rb,
                    nrc,
                    PC,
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
                    want_params,
                    False,
                    True,
                )
        else:
            # LONGEST-FIRST list dispatch: the list CTAs (in dispatch order) are re-dealt rank-major -- the
            # k-th list CTA group of HL heads takes pack q's k-th block by descending k_win window count (ties: lower
            # block first), packs interleaved -- so the long row blocks start in the first wave and the short ones fill
            # the tail.  Scheduling only: every block runs the identical body (same arithmetic, same outputs).
            lane_l = cute.arch.lane_idx()
            lr_ = lrl_
            hq_ = lr_ % HL_
            t2_ = lr_ // HL_
            q_ = t2_ % gza
            kq_ = t2_ // gza
            nbq_ = ld(mBlk, Int64(q_) * (Int64(nrc) + Int64(2)))
            lpt_ = ((N + BN - 1) // BN) <= MAXB and nbq_ <= 32 and nbq_ > 1 and kq_ < nbq_
            if tidx < 32:
                if lpt_:
                    bl_ = lane_l
                    cnt_ = Int32(-1)
                    bi0_ = Int32(0)
                    bi1_ = Int32(0)
                    if bl_ < nbq_:
                        cnt_ = ld(mWin, (Int64(q_) * Int64(gxa) + Int64(bl_)) * Int64(MAXB + 1))
                        # window count of either table format (gathered column count / WIN_CONTIG + windows)
                        cnt_ = isel(cnt_ < WIN_CONTIG, (cnt_ + BN - 1) // BN, cnt_ - WIN_CONTIG)
                        qbb_ = Int64(q_) * (Int64(nrc) + Int64(2))
                        bi0_ = ld(mBlk, qbb_ + Int64(1 + bl_))
                        bi1_ = ld(mBlk, qbb_ + Int64(2 + bl_))
                    rk_ = Int32(0)
                    for j_ in cutlass.range_constexpr(32):
                        cj_ = cute.arch.shuffle_sync(cnt_, j_)
                        rk_ = rk_ + isel(
                            cj_ > cnt_ or (cj_ == cnt_ and j_ < bl_), Int32(1), Int32(0)
                        )
                    if bl_ < nbq_ and rk_ == kq_:
                        sLpt[0] = bl_
                        sLpt[1] = bi0_
                        sLpt[2] = bi1_ - bi0_
            cute.arch.barrier()
            bsel_ = kq_
            pre_ = Int32(0)
            pi0_ = Int32(0)
            pbl_ = Int32(0)
            if lpt_:
                bsel_ = sLpt[0]
                pre_ = Int32(1)
                pi0_ = sLpt[1]
                pbl_ = sLpt[2]
            attnL_body(
                CarveSmem(base, ATT_SMEM),
                bsel_,
                hq_,
                gza - 1 - q_,
                mWin,
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDpos,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                pre_,
                pi0_,
                pbl_,
            )
    if cutlass.const_expr(phase == 2):
        if bz0 == Int32(0) and hy0 == Int32(0) and pz0 == Int32(0):
            cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_wait()  # PDL transitivity (install patch): every CTA joins the programmatic predecessor at the very end


@cute.kernel
def k_attnM_list(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mDpos: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mKblk: cute.Tensor,
    mKbor: cute.Tensor,
    mRec1: cute.Tensor,
    mRec2: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    PC: Int32,
    scale: Float32,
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
    mWin: cute.Tensor,
):
    """List-only attention leaf: longest-first block deal with no dense-body register or launch-bound baggage."""
    bz0, hy0, pz0 = cute.arch.block_idx()
    gxa, _, gza = cute.arch.grid_dim()
    tidx, _, _ = cute.arch.thread_idx()
    sm = cutlass.utils.SmemAllocator()
    base = sm.allocate_tensor(cutlass.Int8, cute.make_layout(ATT_SMEM), byte_alignment=1024)
    sLpt = sm.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    # Rank-major deal across heads and packs; each pack's row blocks are then sorted by actual key-window count.
    lr_ = bz0 + gxa * (hy0 + HL_ * pz0)
    hq_ = lr_ % HL_
    t2_ = lr_ // HL_
    q_ = t2_ % gza
    kq_ = t2_ // gza
    nbq_ = ld(mBlk, Int64(q_) * (Int64(nrc) + Int64(2)))
    lpt_ = ((N + BN - 1) // BN) <= MAXB and nbq_ <= 32 and nbq_ > 1 and kq_ < nbq_
    lane_l = cute.arch.lane_idx()
    if tidx < 32:
        if lpt_:
            bl_ = lane_l
            cnt_ = Int32(-1)
            bi0_ = Int32(0)
            bi1_ = Int32(0)
            if bl_ < nbq_:
                cnt_ = ld(mWin, (Int64(q_) * Int64(gxa) + Int64(bl_)) * Int64(MAXB + 1))
                cnt_ = isel(cnt_ < WIN_CONTIG, (cnt_ + BN - 1) // BN, cnt_ - WIN_CONTIG)
                qbb_ = Int64(q_) * (Int64(nrc) + Int64(2))
                bi0_ = ld(mBlk, qbb_ + Int64(1 + bl_))
                bi1_ = ld(mBlk, qbb_ + Int64(2 + bl_))
            rk_ = Int32(0)
            if nbq_ <= Int32(16):
                rk_ = list_rank(cnt_, bl_, 16)
            else:
                rk_ = list_rank(cnt_, bl_, 32)
            if bl_ < nbq_ and rk_ == kq_:
                sLpt[0] = bl_
                sLpt[1] = bi0_
                sLpt[2] = bi1_ - bi0_
    cute.arch.barrier()
    bsel_ = kq_
    pre_ = Int32(0)
    pi0_ = Int32(0)
    pbl_ = Int32(0)
    if lpt_:
        bsel_ = sLpt[0]
        pre_ = Int32(1)
        pi0_ = sLpt[1]
        pbl_ = sLpt[2]
    attnL_body(
        CarveSmem(base, ATT_SMEM),
        bsel_,
        hq_,
        gza - 1 - q_,
        mWin,
        mQ,
        mK,
        mV,
        mGo,
        mDq,
        mDv,
        mKdb,
        mVdb,
        mLse,
        mHm,
        mAmask,
        mSid,
        mPos,
        mDpos,
        mNpair,
        mPcol,
        mBlk,
        mKblk,
        mKbor,
        mRec1,
        mRec2,
        mG2q,
        mG2k,
        mG2v,
        mG2go,
        N,
        NR,
        row0,
        rb,
        nrc,
        PC,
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
        pre_,
        pi0_,
        pbl_,
    )


@cute.kernel
def k_attnM_dense(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mDpos: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mKblk: cute.Tensor,
    mKbor: cute.Tensor,
    mRec1: cute.Tensor,
    mRec2: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    mG2pos64: cute.Tensor,
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    PC: Int32,
    scale: Float32,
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
    ndx: Int32,
    mWin: cute.Tensor,
    mWinD: cute.Tensor,
    dfirst: Int32,
    phase: cutlass.Constexpr[int],
    want_params: cutlass.Constexpr[bool],
):
    """ALL heads in one launch: CTA (block bz, head slot hy, pack pz); slots [0, H - HL) run the dense body of head
    HL + hy (blocks bz < ndx), slots [H - HL, H) the list body (pair-sparse) of head hy - (H - HL).  The branch is
    CTA-uniform (each body's barriers are reached by the whole CTA); the two bodies share one smem buffer.  Dense and
    list CTAs interleave on the SMs (no kernel boundary between the two attention passes; outputs are disjoint)."""
    bz0, hy0, pz0 = cute.arch.block_idx()
    gxa, _, gza = cute.arch.grid_dim()
    # Phase 0 is the natural merged grid, phase 1 the list-only prefix, phase 2 the dense-only suffix, and phase 3 a
    # merged grid whose launch ordinals are remapped so every pack's dense CTAs dispatch before the list band.
    # Remapping only CTA coordinates keeps the arithmetic body and output ownership byte-identical.
    hy = hy0 + (H_ - HL_) if cutlass.const_expr(phase == 1) else hy0
    # dispatch order: large calls (dfirst) deal EVERY pack's dense CTAs first (pack-major), so the long dense blocks of
    # the last packs do not trail the launch; small calls keep the per-pack order (dense head slots, then list slots).
    # The list CTAs are re-dealt longest-first below.  Scheduling only.
    if cutlass.const_expr(phase == 3):
        df_ = True
        lin_ = bz0 + gxa * (hy0 + H_ * pz0)
        nden_ = gxa * (H_ - HL_) * gza
        isd_ = lin_ < nden_
        lrl_ = lin_ - nden_
        bz = isel(isd_, lin_ % gxa, Int32(0))
        hy = isel(isd_, (lin_ // gxa) % (H_ - HL_), Int32(H_ - HL_))
        pz = isel(isd_, lin_ // (gxa * (H_ - HL_)), Int32(0))
    else:
        lin_ = bz0 + gxa * (hy0 + H_ * pz0)
        nden_ = gxa * (H_ - HL_) * gza
        df_ = dfirst != Int32(0) if cutlass.const_expr(phase == 0) else False
        # large calls: the launch order (pack-major); the list ordinal is encoded so the rank-major deal below serves
        # (pack pz, head hy) in launch order with only the blocks of each (pack, head) taken longest-first
        lrl_ = isel(
            df_,
            (hy - (H_ - HL_)) + HL_ * ((gza - 1 - pz0) + gza * bz0),
            bz0 + gxa * ((hy - (H_ - HL_)) + HL_ * pz0),
        )
        bz = bz0
        pz = pz0
    tidx, _, _ = cute.arch.thread_idx()
    sm = cutlass.utils.SmemAllocator()
    base = sm.allocate_tensor(cutlass.Int8, cute.make_layout(ATT_SMEM), byte_alignment=1024)
    sLpt = sm.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    # mBlk was published by the non-PDL gate launch, which necessarily completed before k_win began: dense CTAs stage
    # their immutable row operands while the grid waits for k_win's window/liveness tables.  Large calls (dfirst) test
    # the block's liveness from the inputs first (amask / sid / head mask of its rows: the same test k_win publishes in
    # mWinD's spare word): an all-dead block writes its exact-zero g2_q / g2_go rows and exits without the wait, and a
    # block-less dense CTA exits.
    go_on = Int32(1)
    if hy < H_ - HL_:
        dbb_p = Int64(pz) * (Int64(nrc) + Int64(2))
        nbd_p = ld(mBlk, dbb_p)
        if bz < nbd_p:
            di0_p = ld(mBlk, dbb_p + Int64(1 + bz))
            stage_ = Int32(1)
            if df_:
                lane_p = cute.arch.lane_idx()
                dbl_p = ld(mBlk, dbb_p + Int64(2 + bz)) - di0_p
                ra_p = di0_p + lane_p
                rl_p = Int64(rb) + Int64(cutlass.min(ra_p, nrc - 1))
                rao_p = Int64(pz) * Int64(N) + Int64(row0) + rl_p
                am_p = ld(mAmask, rao_p)
                sd_p = ld(mSid, rao_p)
                hm_p = ld(mHm, (Int64(pz) * Int64(NR) + rl_p) * Int64(H_) + Int64(HL_ + hy))
                if not cute.arch.vote_any_sync(
                    lane_p < dbl_p and am_p != 0 and sd_p >= 0 and hm_p != Float32(0.0)
                ):
                    dense_zero_rows(mG2q, mG2go, pz, hy, di0_p, dbl_p, rb, NR, tidx)
                    go_on = Int32(0)
                    stage_ = Int32(0)
            if stage_ != Int32(0):
                pre = CarveSmem(base, ATT_SMEM)
                rpl_p = cute.make_layout((BM2, LDB), stride=(LDB, 1))
                sQ_p = pre.allocate_tensor(BFloat16, rpl_p, byte_alignment=128)
                pre.allocate_tensor(BFloat16, rpl_p, byte_alignment=128)  # sQd
                sGo_p = pre.allocate_tensor(BFloat16, rpl_p, byte_alignment=128)
                cpr_p = cute.make_copy_atom(
                    cute.nvgpu.cpasync.CopyG2SOp(
                        cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
                    ),
                    BFloat16,
                    num_bits_per_copy=128,
                )
                issue_rows2(
                    cpr_p,
                    mQ,
                    mGo,
                    sQ_p,
                    sGo_p,
                    Int64(pz),
                    Int64(HL_ + hy),
                    NR,
                    rb + di0_p,
                    tidx,
                    sq_p,
                    sq_h,
                    sq_n,
                    sgo_p,
                    sgo_n,
                    sgo_h,
                )
                cute.arch.cp_async_commit_group()
        elif df_:
            go_on = Int32(0)
    if go_on != Int32(0):
        if cutlass.const_expr(phase != 2):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if hy < H_ - HL_:
            # k_win publishes exact per-head block liveness in the spare table word for bounded tables.
            lane = cute.arch.lane_idx()
            live_i = Int32(0)
            dbb_ = Int64(pz) * (Int64(nrc) + Int64(2))
            nbd_ = ld(mBlk, dbb_)
            di0_ = Int32(0)
            dbl_ = Int32(0)
            if bz < nbd_:
                di0_ = ld(mBlk, dbb_ + Int64(1 + bz))
                dbl_ = ld(mBlk, dbb_ + Int64(2 + bz)) - di0_
                nbk_ = (N + BN - 1) // BN
                if nbk_ < MAXT:
                    gxd, _, _ = cute.arch.grid_dim()
                    wbd_ = (Int64(pz) * Int64(gxd) + Int64(bz)) * Int64(MAXT + 1)
                    live_i = isel(
                        (ld(mWinD, wbd_ + Int64(MAXT)) & (Int32(1) << hy)) != Int32(0),
                        Int32(1),
                        Int32(0),
                    )
                else:
                    ra_ = di0_ + lane
                    rl_ = Int64(rb) + Int64(cutlass.min(ra_, nrc - 1))
                    rao_ = Int64(pz) * Int64(N) + Int64(row0) + rl_
                    am_ = ld(mAmask, rao_)
                    sd_ = ld(mSid, rao_)
                    hm_ = ld(mHm, (Int64(pz) * Int64(NR) + rl_) * Int64(H_) + Int64(HL_ + hy))
                    live_i = isel(
                        cute.arch.vote_any_sync(
                            lane < dbl_ and am_ != 0 and sd_ >= 0 and hm_ != Float32(0.0)
                        ),
                        Int32(1),
                        Int32(0),
                    )
            live_ = live_i != Int32(0)
            if bz < nbd_ and not live_:
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                # an all-dead block (padding, periodic samples, masked head) contributes nothing: its exact-zero g2_q /
                # g2_go rows are its only output (16-byte stores, no barrier)
                tidx, _, _ = cute.arch.thread_idx()
                zd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                zd4.fill(0.0)
                hd64 = Int64(HL_ + hy)
                for k4 in cutlass.range_constexpr(BM2 * DH_ // (4 * NTH2)):
                    e_ = 4 * tidx + 4 * NTH2 * k4
                    r_ = e_ // DH_
                    c_ = e_ - r_ * DH_
                    ri_ = di0_ + r_
                    if r_ < dbl_:
                        rr_ = Int64(rb) + Int64(ri_)
                        cute.autovec_copy(
                            zd4,
                            cute.make_tensor(
                                sptr(
                                    mG2q,
                                    ((Int64(pz) * Int64(H_) + hd64) * Int64(NR) + rr_) * Int64(DH_)
                                    + Int64(c_),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )
                        cute.autovec_copy(
                            zd4,
                            cute.make_tensor(
                                sptr(
                                    mG2go,
                                    ((Int64(pz) * Int64(NR) + rr_) * Int64(H_) + hd64) * Int64(DH_)
                                    + Int64(c_),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )
            if bz < nbd_ and live_:
                attn4_body(
                    CarveSmem(base, ATT_SMEM),
                    bz,
                    di0_,
                    dbl_,
                    hy,
                    pz,
                    mWinD,
                    mQ,
                    mK,
                    mV,
                    mGo,
                    mDq,
                    mDv,
                    mKdb,
                    mVdb,
                    mLse,
                    mHm,
                    mAmask,
                    mSid,
                    mPos,
                    mDpos,
                    mPar,
                    mDDpar,
                    mNpair,
                    mPcol,
                    mRec1,
                    mRec2,
                    mG2q,
                    mG2k,
                    mG2v,
                    mG2go,
                    mG2pos64,
                    mG2par,
                    N,
                    NR,
                    row0,
                    rb,
                    nrc,
                    PC,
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
                    want_params,
                    False,
                    True,
                )
        else:
            # LONGEST-FIRST list dispatch: the list CTAs (in dispatch order) are re-dealt rank-major -- the
            # k-th list CTA group of HL heads takes pack q's k-th block by descending k_win window count (ties: lower
            # block first), packs interleaved -- so the long row blocks start in the first wave and the short ones fill
            # the tail.  Scheduling only: every block runs the identical body (same arithmetic, same outputs).
            lane_l = cute.arch.lane_idx()
            lr_ = lrl_
            hq_ = lr_ % HL_
            t2_ = lr_ // HL_
            q_ = t2_ % gza
            kq_ = t2_ // gza
            nbq_ = ld(mBlk, Int64(q_) * (Int64(nrc) + Int64(2)))
            lpt_ = ((N + BN - 1) // BN) <= MAXB and nbq_ <= 32 and nbq_ > 1 and kq_ < nbq_
            if tidx < 32:
                if lpt_:
                    bl_ = lane_l
                    cnt_ = Int32(-1)
                    bi0_ = Int32(0)
                    bi1_ = Int32(0)
                    if bl_ < nbq_:
                        cnt_ = ld(mWin, (Int64(q_) * Int64(gxa) + Int64(bl_)) * Int64(MAXB + 1))
                        # window count of either table format (gathered column count / WIN_CONTIG + windows)
                        cnt_ = isel(cnt_ < WIN_CONTIG, (cnt_ + BN - 1) // BN, cnt_ - WIN_CONTIG)
                        qbb_ = Int64(q_) * (Int64(nrc) + Int64(2))
                        bi0_ = ld(mBlk, qbb_ + Int64(1 + bl_))
                        bi1_ = ld(mBlk, qbb_ + Int64(2 + bl_))
                    rk_ = Int32(0)
                    for j_ in cutlass.range_constexpr(32):
                        cj_ = cute.arch.shuffle_sync(cnt_, j_)
                        rk_ = rk_ + isel(
                            cj_ > cnt_ or (cj_ == cnt_ and j_ < bl_), Int32(1), Int32(0)
                        )
                    if bl_ < nbq_ and rk_ == kq_:
                        sLpt[0] = bl_
                        sLpt[1] = bi0_
                        sLpt[2] = bi1_ - bi0_
            cute.arch.barrier()
            bsel_ = kq_
            pre_ = Int32(0)
            pi0_ = Int32(0)
            pbl_ = Int32(0)
            if lpt_:
                bsel_ = sLpt[0]
                pre_ = Int32(1)
                pi0_ = sLpt[1]
                pbl_ = sLpt[2]
            attnL_body(
                CarveSmem(base, ATT_SMEM),
                bsel_,
                hq_,
                gza - 1 - q_,
                mWin,
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDpos,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                pre_,
                pi0_,
                pbl_,
            )
    if cutlass.const_expr(phase == 2):
        if bz0 == Int32(0) and hy0 == Int32(0) and pz0 == Int32(0):
            cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_wait()  # PDL transitivity (install patch): every CTA joins the programmatic predecessor at the very end


# merged attention launch: one dynamic smem buffer = the larger body footprint; the dense body carries three-bf16
# expansions of p / pdot so rectangular calls meet the fp64-oracle bars.
# bodies' allocations are static: BM2 / BN / LDB / LDE / LDR / MAXB / MAXT / NTH2 only -- CarveSmem asserts the bound)
ATT_SMEM = 107808  # list body: one extra 2.5 KiB pd residual tile; dense reuses its score-stash pad
# List heads do not use dd_v's third bf16 residual plane in dPdot; dense heads retain it for dense geometry.
LIST_DDV_LO2 = False
ATT_MINB = 2
if not (2 * (ATT_SMEM + 1024) <= 233472):
    raise AssertionError("merged attention: two CTAs / SM")


# Global longest-processing-time deal for small merged attention grids.  Costs come only from the device-produced
# window tables; the deal changes CTA dispatch order, not arithmetic or output ownership.
LPT_KB = 96
LPT_KCAP = 85
LPT_WD = 6
LPT_WL = 7
LPT_NPB = NTH2


@cute.jit
def lpt_keys(
    mBlk: cute.Tensor,
    mWin: cute.Tensor,
    mWinD: cute.Tensor,
    nrc: Int32,
    gxa: Int32,
    nbk: Int32,
    p,
    b,
):
    nbp = ld(mBlk, Int64(p) * (Int64(nrc) + Int64(2)))
    kd = Int32(2)
    lb = Int32((1 << (H_ - HL_)) - 1)
    kl = Int32(2)
    if b < nbp:
        nJd = nbk
        if nbk < MAXT:
            wbd = (Int64(p) * Int64(gxa) + Int64(b)) * Int64(MAXT + 1)
            nJd = ld(mWinD, wbd)
            lb = ld(mWinD, wbd + Int64(MAXT)) & Int32((1 << (H_ - HL_)) - 1)
        nJl = nbk
        if nbk <= MAXB:
            c_ = ld(mWin, (Int64(p) * Int64(gxa) + Int64(b)) * Int64(MAXB + 1))
            nJl = isel(c_ < WIN_CONTIG, (c_ + BN - 1) // BN, c_ - WIN_CONTIG)
        kd = cutlass.max(Int32(2), cutlass.min(Int32(LPT_WD) * nJd, Int32(LPT_KCAP)))
        kl = cutlass.max(Int32(2), cutlass.min(Int32(LPT_WL) * nJl, Int32(LPT_KCAP)))
    return nbp, kd, lb, kl


@cute.kernel
def k_attnG(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDv: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mDpos: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mKblk: cute.Tensor,
    mKbor: cute.Tensor,
    mRec1: cute.Tensor,
    mRec2: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    mG2pos64: cute.Tensor,
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    PC: Int32,
    scale: Float32,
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
    ndx: Int32,
    mWin: cute.Tensor,
    mWinD: cute.Tensor,
    want_params: cutlass.Constexpr[bool],
    list_only: cutlass.Constexpr[bool],
):
    # list_only: the split path's list launch (grid (blocks, HL, packs)) deals only the list items, globally
    # longest-first by window count across packs and blocks; the dense items run in their own later launch
    bz0, hy0, pz0 = cute.arch.block_idx()
    gxa, _, gza = cute.arch.grid_dim()
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    sm = cutlass.utils.SmemAllocator()
    base = sm.allocate_tensor(cutlass.Int8, cute.make_layout(ATT_SMEM), byte_alignment=1024)
    sMap = sm.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    HG_ = HL_ if cutlass.const_expr(list_only) else H_
    lin4 = bz0 + gxa * (hy0 + HG_ * pz0)
    nbk = (N + BN - 1) // BN
    npb = gza * gxa
    sHist = cute.make_tensor(sptr(base, 0, Int32, 16), cute.make_layout(LPT_KB))
    sKey = cute.make_tensor(
        sptr(base, 4 * LPT_KB, Int32, 16), cute.make_layout((4, LPT_NPB), stride=(1, 4))
    )
    for t in cutlass.range(tidx, LPT_KB, NTH2):
        sHist[t] = Int32(0)
    cute.arch.barrier()
    for i in cutlass.range(tidx, npb, NTH2):
        p_ = i // gxa
        b_ = i - p_ * gxa
        nbp_, kd_, lb_, kl_ = lpt_keys(mBlk, mWin, mWinD, nrc, gxa, nbk, p_, b_)
        sKey[0, i] = nbp_
        sKey[1, i] = kd_
        sKey[2, i] = lb_
        sKey[3, i] = kl_
        if cutlass.const_expr(list_only):
            if b_ < nbp_:
                cute.arch.atomic_add(sHist.iterator + kl_, Int32(HL_))
            else:
                cute.arch.atomic_add(sHist.iterator + 0, Int32(HL_))
        else:
            if b_ < nbp_:
                nl_ = cute.arch.popc(lb_)
                if nl_ > Int32(0):
                    cute.arch.atomic_add(sHist.iterator + kd_, nl_)
                if nl_ < Int32(H_ - HL_):
                    cute.arch.atomic_add(sHist.iterator + 1, Int32(H_ - HL_) - nl_)
                cute.arch.atomic_add(sHist.iterator + kl_, Int32(HL_))
            else:
                cute.arch.atomic_add(sHist.iterator + 0, Int32(H_))
    cute.arch.barrier()
    if tidx < 32:
        cs = Int32(0)
        for u in cutlass.range_constexpr(LPT_KB // 32):
            cs = cs + sHist[LPT_KB - 1 - (LPT_KB // 32) * lane - u]
        inc = cs
        for dsh in cutlass.range_constexpr(5):
            qv = cute.arch.shuffle_sync_up(inc, 1 << dsh)
            inc = inc + isel(lane >= (1 << dsh), qv, Int32(0))
        run = inc - cs
        for u in cutlass.range_constexpr(LPT_KB // 32):
            k_ = LPT_KB - 1 - (LPT_KB // 32) * lane - u
            hk = sHist[k_]
            if hk > Int32(0) and lin4 >= run and lin4 < run + hk:
                sMap[0] = k_
                sMap[1] = lin4 - run
            run = run + hk
    cute.arch.barrier()
    if tidx < 32:
        kst = sMap[0]
        jj = sMap[1]
        bse = Int32(0)
        found = Int32(0)
        for c0 in cutlass.range(0, npb, 32):
            if found == Int32(0):
                i_ = c0 + lane
                ic_ = cutlass.min(i_, npb - 1)
                p_ = ic_ // gxa
                b_ = ic_ - p_ * gxa
                nbp_ = sKey[0, ic_]
                kd_ = sKey[1, ic_]
                lb_ = sKey[2, ic_]
                kl_ = sKey[3, ic_]
                nl_ = cute.arch.popc(lb_)
                na_ = isel(kd_ == kst, nl_, Int32(0))
                nb_ = isel(kst == Int32(1), Int32(H_ - HL_) - nl_, Int32(0))
                if cutlass.const_expr(list_only):
                    na_ = Int32(0)
                    nb_ = Int32(0)
                nc_ = isel(kl_ == kst, Int32(HL_), Int32(0))
                cnt = isel(b_ < nbp_, na_ + nb_ + nc_, isel(kst == Int32(0), Int32(HG_), Int32(0)))
                cnt = isel(i_ < npb, cnt, Int32(0))
                inc = cnt
                for dsh in cutlass.range_constexpr(5):
                    qv = cute.arch.shuffle_sync_up(inc, 1 << dsh)
                    inc = inc + isel(lane >= (1 << dsh), qv, Int32(0))
                tot = cute.arch.shuffle_sync(inc, 31)
                if bse + tot > jj:
                    found = Int32(1)
                    if cnt > Int32(0) and bse + inc - cnt <= jj and bse + inc > jj:
                        jp = jj - (bse + inc - cnt)
                        typ = Int32(1)
                        hh = jp - (Int32(H_ - HL_))
                        if b_ < nbp_:
                            hh = jp - na_ - nb_
                            if jp < na_ + nb_:
                                typ = Int32(0)
                                want_live = jp < na_
                                jr = isel(want_live, jp, jp - na_)
                                cb_ = Int32(0)
                                for hd in cutlass.range_constexpr(H_ - HL_):
                                    bit = (lb_ >> hd) & Int32(1)
                                    sel_ = isel(want_live, bit, Int32(1) - bit)
                                    if sel_ != Int32(0) and cb_ == jr:
                                        hh = Int32(hd)
                                    cb_ = cb_ + sel_
                        else:
                            if cutlass.const_expr(list_only):
                                hh = jp
                            else:
                                if jp < Int32(H_ - HL_):
                                    typ = Int32(0)
                                    hh = jp
                        sMap[2] = typ
                        sMap[3] = p_
                        sMap[4] = b_
                        sMap[5] = hh
                bse = bse + tot
    cute.arch.barrier()
    typ4 = sMap[2]
    pz = sMap[3]
    bz = sMap[4]
    hy = sMap[5]
    if cutlass.const_expr(list_only):
        attnL_body(
            CarveSmem(base, ATT_SMEM),
            bz,
            hy,
            gza - 1 - pz,
            mWin,
            mQ,
            mK,
            mV,
            mGo,
            mDq,
            mDv,
            mKdb,
            mVdb,
            mLse,
            mHm,
            mAmask,
            mSid,
            mPos,
            mDpos,
            mNpair,
            mPcol,
            mBlk,
            mKblk,
            mKbor,
            mRec1,
            mRec2,
            mG2q,
            mG2k,
            mG2v,
            mG2go,
            N,
            NR,
            row0,
            rb,
            nrc,
            PC,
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
            Int32(0),
            Int32(0),
            Int32(0),
        )
    else:
        if typ4 == Int32(0):
            live_i = Int32(0)
            dbb_ = Int64(pz) * (Int64(nrc) + Int64(2))
            nbd_ = ld(mBlk, dbb_)
            di0_ = Int32(0)
            dbl_ = Int32(0)
            if bz < nbd_:
                di0_ = ld(mBlk, dbb_ + Int64(1 + bz))
                dbl_ = ld(mBlk, dbb_ + Int64(2 + bz)) - di0_
                if nbk < MAXT:
                    wbd_ = (Int64(pz) * Int64(gxa) + Int64(bz)) * Int64(MAXT + 1)
                    live_i = isel(
                        (ld(mWinD, wbd_ + Int64(MAXT)) & (Int32(1) << hy)) != Int32(0),
                        Int32(1),
                        Int32(0),
                    )
                else:
                    ra_ = di0_ + lane
                    rl_ = Int64(rb) + Int64(cutlass.min(ra_, nrc - 1))
                    rao_ = Int64(pz) * Int64(N) + Int64(row0) + rl_
                    am_ = ld(mAmask, rao_)
                    sd_ = ld(mSid, rao_)
                    hm_ = ld(mHm, (Int64(pz) * Int64(NR) + rl_) * Int64(H_) + Int64(HL_ + hy))
                    live_i = isel(
                        cute.arch.vote_any_sync(
                            lane < dbl_ and am_ != 0 and sd_ >= 0 and hm_ != Float32(0.0)
                        ),
                        Int32(1),
                        Int32(0),
                    )
            live_ = live_i != Int32(0)
            if bz < nbd_ and not live_:
                dense_zero_rows(mG2q, mG2go, pz, hy, di0_, dbl_, rb, NR, tidx)
            if bz < nbd_ and live_:
                attn4_body(
                    CarveSmem(base, ATT_SMEM),
                    bz,
                    di0_,
                    dbl_,
                    hy,
                    pz,
                    mWinD,
                    mQ,
                    mK,
                    mV,
                    mGo,
                    mDq,
                    mDv,
                    mKdb,
                    mVdb,
                    mLse,
                    mHm,
                    mAmask,
                    mSid,
                    mPos,
                    mDpos,
                    mPar,
                    mDDpar,
                    mNpair,
                    mPcol,
                    mRec1,
                    mRec2,
                    mG2q,
                    mG2k,
                    mG2v,
                    mG2go,
                    mG2pos64,
                    mG2par,
                    N,
                    NR,
                    row0,
                    rb,
                    nrc,
                    PC,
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
                    want_params,
                    False,
                    False,
                )
        else:
            attnL_body(
                CarveSmem(base, ATT_SMEM),
                bz,
                hy,
                gza - 1 - pz,
                mWin,
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDpos,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                Int32(0),
                Int32(0),
                Int32(0),
            )


# ----------------------------------------------------------------------------------------------- list backward
# list-backward stash layout (floats per slot): sh 0..7, Y 8..39, F 40..77, then per list head dpre (2 HL) and cpi
# (2 HL), then (k_lbwd2 only) shp, rh, dsafe, U, d_d, gm.  k_lbwd2's phase C reuses [40, 104) of a finished slot for
# dH / dHp (64 floats), so the region after the per-head blocks starts at >= 104 (padding below HL = 7).
LB_DPRE = 78  # 78 at HL = 12
LB_CPI = LB_DPRE + 2 * HL_  # 102 at HL = 12
LB_DH_END = 40 + 64  # end of k_lbwd2's phase-C dH / dHp region
LB_SHP = max(LB_CPI + 2 * HL_, LB_DH_END)  # 126 at HL = 12
# TODO-VERIFY(varhead): at HL = 4 the stash is padded (LB_SHP 94 -> 104) so k_lbwd2's phase-C dH / dHp writes cannot
# clobber the rh / dsafe / U / d_d / gm entries phase D reads; g2_nbr_disp at (8, 4) is the check
LB_RH = LB_SHP + 8  # 134
LB_DSF = LB_SHP + 14  # 140
LB_U = LB_SHP + 16  # 142
LB_DD = LB_SHP + 22  # 148
LB_GM = LB_SHP + 24  # 150  # vh:not-head
if not (LB_SHP >= LB_DH_END):
    raise AssertionError("varhead: k_lbwd2 dH region overlaps the slot's geometry stash")
# k_lbwd2 dd_gk one-slot register lookahead; the HL16 direct-deposit path below frees the run accumulator's live range.
LB_TLA = True
LB_GLA = True
LB_ESTASH = True
# k_lbwd2 phase C: branch-free g2_gk run restart (no accumulator phi copies) where the register file has room
LB_GKBF = True
LB_GKDIRECT = HL_ > 12
# k_lbwd2 phase C: ONE gk / dd_gk register buffer per head -- the next slot's row of head mh is issued right after the
# current slot's values of that head are consumed (no current / next buffer copies, half the lookahead registers)
LB_SB1 = LB_GKBF and LB_GLA and LB_TLA
LB_PAIR = (
    HL_ <= 4
)  # vh:geom-threshold  k_lbwd2 phase C walks two slots per iteration (interleaved chains; spills above HL = 4)
LB_HMW = max(16, HL_)  # per-warp head-mask row (16 at HL = 12)
if not (LB_HMW <= 32):
    raise AssertionError("varhead: the head mask is loaded lane per head")
LB_DDM = (HL_ * NCH + 31) // 32  # g2_dD (head, channel) lane passes (8 at HL = 12)
# k_lbwd2 g2_dD register blocking: lane = (DD_BH heads) x (DD_BC channels) of the HL x 20 (19 + 1 pad) grid, so a slot
# costs DD_BH + DD_BC stash pairs per lane instead of 2 per output (the same DD_BH * DD_BC accumulators as LB_DDM)
DD_BH = 2
DD_BC = 4 if (HL_ // 2) * 5 <= 32 else 5
DD_NCB = 20 // DD_BC
DD_N = DD_BH * DD_BC
if not ((HL_ // DD_BH) * DD_NCB <= 32 and DD_NCB * DD_BC == 20 and NCH <= 20):
    raise AssertionError()
LB_ZPM = (HL_ * (CD_ - NCH) + 31) // 32  # g2_dD zero-pad lane passes (2 at HL = 12)
SPS = LB_CPI + 2 * HL_ + 2  # per-slot stash floats (k_lbwd, not launched; 128 at HL = 12)


# k_lbwd2 stash after the per-head blocks: shp (8), d_d (2), gm (6); rh / U / dsafe are recomputed in phase D from the
# slot displacement (global, L1-resident) instead of stashed -- 14 floats / slot less, so HL = 16 holds 2 CTAs / SM
LB2_DD = LB_SHP + 8
LB2_GM = LB_SHP + 10
# k_lbwd2 (HL <= 12): every head's rec2 second-plane (x, x') of the slot's pair is staged into the stash with the
# batched rec2 preload, so the ramp-image branch reads smem instead of issuing a dependent global load per head
LB_X2B = HL_ <= 12  # vh:geom-threshold (HL = 16 keeps the 2-CTA / SM stash budget)
LB2_X2 = LB_SHP + 16
SPS2 = (
    LB_SHP + 16 + (2 * HL_ if LB_X2B else 0)
)  # list-backward stash floats per slot (see k_lbwd2; 166 at HL = 12)
if not ((SPS2 + 1) % 2 == 1):
    raise AssertionError("k_lbwd2 stash row stride must stay odd (bank stagger)")


@cute.jit
def lbc_flush(mG2gk: cute.Tensor, gkacc: cute.Tensor, p64, N64, jcur, hp, rsh, a4):
    """deposit a g2_gk pair run: the lane's 4 channels of its MH heads (16-byte vector reductions)."""
    for mh in cutlass.range_constexpr(MH):
        hh = 2 * mh + hp
        go_ = ((p64 * N64 + Int64(jcur)) * Int64(HL_) + Int64(hh)) * Int64(NB_) + Int64(
            16 * rsh + a4
        )
        v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for e in cutlass.range_constexpr(4):
            v4[e] = gkacc[e, mh]
        cute.arch.atomic_add(sptr(mG2gk, go_, Float32, 16), v4.load())


def dd_slot(s_st, ddacc, sl, okx, wi, lane):
    """g2_dD += cpi (x) F of one slot over the lane's (DD_BH heads x DD_BC channels) block (indices clamped: the
    clamped lanes' sums are never stored).  okx = False gives an exact-zero contribution."""
    hb = lane // DD_NCB
    h0 = DD_BH * hb
    c0 = DD_BC * (lane - hb * DD_NCB)
    cpv = []
    cpt = []
    for bh in range(DD_BH):
        hcl = cutlass.min(h0 + bh, HL_ - 1)
        v_ = s_st[LB_CPI + 2 * hcl, sl, wi]
        t_ = s_st[LB_CPI + 2 * hcl + 1, sl, wi]
        if okx is not True:
            v_ = fsel(okx, v_, 0.0)
            t_ = fsel(okx, t_, 0.0)
        cpv.append(v_)
        cpt.append(t_)
    for bp in range(DD_BC // 2):
        bc0 = 2 * bp
        bc1 = bc0 + 1
        ccl0 = cutlass.min(c0 + bc0, NCH - 1)
        ccl1 = cutlass.min(c0 + bc1, NCH - 1)
        fv2 = (s_st[40 + 2 * ccl0, sl, wi], s_st[40 + 2 * ccl1, sl, wi])
        ft2 = (s_st[40 + 2 * ccl0 + 1, sl, wi], s_st[40 + 2 * ccl1 + 1, sl, wi])
        for bh in range(DD_BH):
            old2 = (ddacc[bh * DD_BC + bc0], ddacc[bh * DD_BC + bc1])
            mid2 = hfma2((cpv[bh], cpv[bh]), ft2, old2)
            r2 = hfma2((cpt[bh], cpt[bh]), fv2, mid2)
            ddacc[bh * DD_BC + bc0] = r2[0]
            ddacc[bh * DD_BC + bc1] = r2[1]
    if DD_BC % 2 != 0:
        bc = DD_BC - 1
        ccl = cutlass.min(c0 + bc, NCH - 1)
        fv = s_st[40 + 2 * ccl, sl, wi]
        ft = s_st[40 + 2 * ccl + 1, sl, wi]
        for bh in range(DD_BH):
            ddacc[bh * DD_BC + bc] = ddacc[bh * DD_BC + bc] + (cpt[bh] * fv + cpv[bh] * ft)


def lbc_slot(
    s_st, s_gq, s_dgq, gk, gt, gqacc, gkacc, ddacc, x2, sl, okx, wi, lane, hp, rsh, a4, bb3, bb2
):
    """k_lbwd2 phase C for one slot (straight-line: no data-dependent branches, so two calls interleave).  okx = 0
    gives exact-zero weights (dpre, cpi) and therefore exact-zero contributions."""
    shv = Dl(s_st[2 * rsh, sl, wi], s_st[2 * rsh + 1, sl, wi])
    zv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    zt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    zv.fill(0.0)
    zt.fill(0.0)
    phv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    pht4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e2 in range(2):
        y0 = a4 + 2 * e2
        yv2 = (s_st[8 + 2 * y0, sl, wi], s_st[8 + 2 * y0 + 2, sl, wi])
        yt2 = (s_st[8 + 2 * y0 + 1, sl, wi], s_st[8 + 2 * y0 + 3, sl, wi])
        phv4[2 * e2], phv4[2 * e2 + 1] = hmul2((shv.v, shv.v), yv2)
        pht4[2 * e2], pht4[2 * e2 + 1] = hfma2((shv.t, shv.t), yv2, hmul2((shv.v, shv.v), yt2))
    for mh in range(MH):
        hh = 2 * mh + hp
        dpv = s_st[LB_DPRE + 2 * hh, sl, wi]
        dpt = s_st[LB_DPRE + 2 * hh + 1, sl, wi]
        if okx is not True:
            dpv = fsel(okx, dpv, 0.0)
            dpt = fsel(okx, dpt, 0.0)
        cq4 = ld_bf4(s_gq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
        cqt4 = ld_f4(s_dgq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
        gk4 = unpack_bf4(gk[0, mh], gk[1, mh])
        dv2 = (dpv, dpv)
        dt2 = (dpt, dpt)
        for e2 in range(2):
            e0 = 2 * e2
            e1 = e0 + 1
            ph2 = (phv4[e0], phv4[e1])
            pt2 = (pht4[e0], pht4[e1])
            gkv2 = (gk4[e0], gk4[e1])
            gkt2 = (gt[e0, mh], gt[e1, mh])
            gqv2 = (cq4[e0], cq4[e1])
            gqt2 = (cqt4[e0], cqt4[e1])
            uv2 = hmul2(dv2, ph2)
            ut2 = hfma2(dt2, ph2, hmul2(dv2, pt2))
            gqacc[e0, mh], gqacc[e1, mh] = hfma2(
                gkv2, ut2, hfma2(gkt2, uv2, (gqacc[e0, mh], gqacc[e1, mh]))
            )
            gkacc[e0, mh], gkacc[e1, mh] = hfma2(
                gqv2, ut2, hfma2(gqt2, uv2, (gkacc[e0, mh], gkacc[e1, mh]))
            )
            gg2 = hmul2(gqv2, gkv2)
            zv[e0], zv[e1] = hfma2(dv2, gg2, (zv[e0], zv[e1]))
            gm2 = hfma2(gqt2, gkv2, hmul2(gqv2, gkt2))
            zt[e0], zt[e1] = hfma2(dt2, gg2, hfma2(dv2, gm2, (zt[e0], zt[e1])))
    dd_slot(s_st, ddacc, sl, okx, wi, lane)
    # dH[a] = sum_h dpre_h sum_r sh_r G_h[16 r + a], dHp[a] (shell derivatives): lane-local partial over the lane's
    # MH heads and shell, transpose-butterfly reduced over (head parity, shell)
    shpv = s_st[LB_SHP + 2 * rsh, sl, wi]
    shpt = s_st[LB_SHP + 2 * rsh + 1, sl, wi]
    v16 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
    for e in range(4):
        v16[e] = shv.v * zv[e]
        v16[4 + e] = shv.t * zv[e] + shv.v * zt[e]
        v16[8 + e] = shpv * zv[e]
        v16[12 + e] = shpt * zv[e] + shpv * zt[e]  # vh:not-head
    x8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    for k8 in range(8):
        mine = fsel(hp != 0, v16[8 + k8], v16[k8])
        oth = fsel(hp != 0, v16[k8], v16[8 + k8])
        x8[k8] = mine + cute.arch.shuffle_sync_bfly(oth, offset=16)
    x4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for k4 in range(4):
        mine = fsel(bb3 != 0, x8[4 + k4], x8[k4])
        oth = fsel(bb3 != 0, x8[k4], x8[4 + k4])
        x4[k4] = mine + cute.arch.shuffle_sync_bfly(oth, offset=8)
    for k2 in range(2):
        mine = fsel(bb2 != 0, x4[2 + k2], x4[k2])
        oth = fsel(bb2 != 0, x4[k2], x4[2 + k2])
        x2[k2] = mine + cute.arch.shuffle_sync_bfly(oth, offset=4)


@cute.jit
def lbc_pair(
    s_st: cute.Tensor,
    s_gq: cute.Tensor,
    s_dgq: cute.Tensor,
    gkA: cute.Tensor,
    gtA: cute.Tensor,
    gkB: cute.Tensor,
    gtB: cute.Tensor,
    gqacc: cute.Tensor,
    gkacc: cute.Tensor,
    gkaccB: cute.Tensor,
    ddacc: cute.Tensor,
    x2A: cute.Tensor,
    x2B: cute.Tensor,
    sl,
    slb,
    hasb,
    wi,
    lane,
    hp,
    rsh,
    a4,
    bb3,
    bb2,
):
    """phase C of two slots (straight-line code: the two slots' chains interleave)."""
    lbc_slot(
        s_st,
        s_gq,
        s_dgq,
        gkA,
        gtA,
        gqacc,
        gkacc,
        ddacc,
        x2A,
        sl,
        True,
        wi,
        lane,
        hp,
        rsh,
        a4,
        bb3,
        bb2,
    )
    lbc_slot(
        s_st,
        s_gq,
        s_dgq,
        gkB,
        gtB,
        gqacc,
        gkaccB,
        ddacc,
        x2B,
        slb,
        hasb,
        wi,
        lane,
        hp,
        rsh,
        a4,
        bb3,
        bb2,
    )


@cute.kernel
def k_lbwd2(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mDDgq: cute.Tensor,
    mDDgk: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mDDnd: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mHm: cute.Tensor,
    mDD: cute.Tensor,
    mNpair: cute.Tensor,
    mPst: cute.Tensor,
    mRec1: cute.Tensor,
    mRecB: cute.Tensor,
    mRec2: cute.Tensor,
    mG2gq: cute.Tensor,
    mG2gk: cute.Tensor,
    mG2nd: cute.Tensor,
    mG2par: cute.Tensor,
    mG2dD: cute.Tensor,
    mCmp: cute.Tensor,
    mWst: cute.Tensor,
    mNc: cute.Tensor,
    mCmb: cute.Tensor,
    N: Int32,
    NR: Int32,
    rbase: Int32,
    nrc: Int32,
    PC: Int32,
    C: Int32,
    lc: Float32,
    cub: Float32,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    mKbor: cute.Tensor,
    lbk: Int32,
    mG2pos64: cute.Tensor,
    mG2pos: cute.Tensor,
    finalize_pos: Int32,
    want_params: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    p, bx, _ = (
        cute.arch.block_idx()
    )  # grid (pack, row rank): every pack's heaviest rows dispatch first
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_gq = smem.allocate_tensor(
        BFloat16, cute.make_layout((HL_ * NB_, 4), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_dgq = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * NB_, 4), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * 20, 4), stride=(1, HL_ * 20)), byte_alignment=16
    )
    s_st = smem.allocate_tensor(
        Float32,
        cute.make_layout((SPS2, SB, 4), stride=(1, SPS2 + 1, (SPS2 + 1) * SB)),
        byte_alignment=16,
    )
    s_si = smem.allocate_tensor(
        Int32, cute.make_layout((5, SB, 4), stride=(1, 5, 5 * SB)), byte_alignment=16
    )
    s_pa = smem.allocate_tensor(Float32, cute.make_layout((3, 4), stride=(4, 1)), byte_alignment=16)
    lbs = isel(lbk == LB_VAR, Int32(2), lbk)
    gwl = bx * 4 + wi
    iw = gwl // lbs
    ks = gwl - iw * lbs
    krow = lbs
    p64 = Int64(p)
    nrc64 = Int64(nrc)
    if cutlass.const_expr(LB_SORT):
        if lbk == LB_VAR:
            npk_l, _, _ = cute.arch.grid_dim()
            nhv = ld(mKbor, Int64(npk_l) * Int64(N) + p64)
            heavy = gwl < 2 * nhv
            iw = isel(heavy, gwl // 2, gwl - nhv)
            ks = isel(heavy, gwl - 2 * (gwl // 2), Int32(0))
            krow = isel(heavy, Int32(2), Int32(1))
        if iw < nrc:
            iw = ld(mKbor, p64 * nrc64 + Int64(iw))
    i = rbase + iw
    N64 = Int64(N)
    NR64 = Int64(NR)
    far = lc * 2.0
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    m0 = ld(mPar, Int64(3))
    rc0 = Float32(1.0) / c0
    tc0 = ld(mDDpar, p64 * Int64(6) + Int64(0))
    ta0 = ld(mDDpar, p64 * Int64(6) + Int64(1))
    tb0 = ld(mDDpar, p64 * Int64(6) + Int64(2))
    cm_dl = Float32(CM_DELTA)
    cm_em = cute.math.exp2(
        m0 * Float32(LOG2E)
    )  # e^m: the pair-bias floor (singleton rows test it locally)
    cm_npk, _, _ = cute.arch.grid_dim()
    cm_h1 = (
        Int64(cm_npk) * Int64(HL_) * Int64(nrc) * Int64(PC) * Int64(4)
    )  # rec1 / rec2 plane 2 (P HL nrc PC 4)
    _cm_hw = (
        Int64(cm_npk) * Int64(nrc) * Int64(C) * Int64(HL_) * Int64(2)
    )  # wst plane 2 (P nrc C HL 2)
    pa0 = Float32(0.0)
    pa1 = Float32(0.0)
    pa2 = Float32(0.0)
    hp = lane // 16
    qq = lane - hp * 16
    rsh = qq // 4
    a4 = (qq - rsh * 4) * 4
    bb3 = (lane >> 3) & 1
    bb2 = (lane >> 2) & 1
    sln_ = lane & (SB - 1)
    gkb0 = (mGk.iterator + (p64 * sgk_p + Int64(hp) * sgk_h + Int64(16 * rsh + a4))).toint()
    # dd_gk / g2_gk (P, N, HL, NB) fp32 element index of the lane's (pack, column 0, head parity, channels):
    # + column * HL NB per slot, + 2 mh NB per head
    dgb0 = (p64 * Int64(N) * Int64(HL_) + Int64(hp)) * Int64(NB_) + Int64(16 * rsh + a4)
    gksn = sgk_n * Int64(2)
    gksh = sgk_h * Int64(4)
    if iw < nrc:
        row = p64 * NR64 + Int64(i)
        wrow = p64 * nrc64 + Int64(iw)
        row_nb = row * Int64(HL_ * NB_)
        row_cd = row * Int64(HL_ * CD_)
        rowc = row * Int64(C)
        gqob0 = row_nb + Int64(hp * NB_ + 16 * rsh + a4)
        rrow = (p64 * Int64(HL_) * nrc64 + Int64(iw)) * Int64(PC)
        r2b0 = (mRec2.iterator + rrow * Int64(4)).toint()
        _r1b0 = (mRec1.iterator + rrow * Int64(4)).toint()
        rbb0 = (mRecB.iterator + rrow * Int64(4)).toint()
        rhb4 = nrc64 * Int64(PC) * Int64(16)
        rhb2 = nrc64 * Int64(PC) * Int64(16)
        wsb0 = (mWst.iterator + wrow * Int64(HL_) * Int64(C) * Int64(4)).toint()
        ncand = Int32(0)
        if cutlass.const_expr(HL_ <= 12):
            ncand = ld(mNc, wrow)
        hm_lane = fsel(
            lane < HL_, ld(mHm, row * Int64(H_) + Int64(cutlass.min(lane, HL_ - 1))), 0.0
        )
        hm_bits = cute.arch.vote_ballot_sync(lane < HL_ and hm_lane != Float32(0.0))
        stage_row = ncand > 0 if cutlass.const_expr(HL_ <= 12) else True
        if stage_row:
            for m in cutlass.range_constexpr(HL_ * NB_ // 128):
                idx = 4 * (lane + 32 * m)
                hh = idx // NB_
                bb = idx - hh * NB_
                cute.autovec_copy(
                    cute.make_tensor(
                        sptr(
                            mGq,
                            p64 * sgq_p + Int64(i) * sgq_n + Int64(hh) * sgq_h + Int64(bb),
                            BFloat16,
                            8,
                        ),
                        cute.make_layout(4),
                    ),
                    cute.make_tensor(
                        sptr(s_gq, wi * (HL_ * NB_) + idx, BFloat16, 8), cute.make_layout(4)
                    ),
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        sptr(mDDgq, row_nb + Int64(idx), Float32, 16), cute.make_layout(4)
                    ),
                    cute.make_tensor(
                        sptr(s_dgq, wi * (HL_ * NB_) + idx, Float32, 16), cute.make_layout(4)
                    ),
                )
            # branch-free (clamped in-row indices): every lane's dD loads are in flight together
            ddv = []
            for m in cutlass.range_constexpr((HL_ * 20 + 31) // 32):
                idx = lane + 32 * m
                hh = idx // 20
                cc = idx - hh * 20
                ddv.append(
                    ld(
                        mDD,
                        row_cd + Int64(cutlass.min(hh, HL_ - 1) * CD_ + cutlass.min(cc, NCH - 1)),
                    )
                )
            for m in cutlass.range_constexpr((HL_ * 20 + 31) // 32):
                idx = lane + 32 * m
                hh = idx // 20
                cc = idx - hh * 20
                hmh = cute.arch.shuffle_sync(hm_lane, cutlass.min(hh, HL_ - 1))
                if idx < HL_ * 20:
                    s_dd[idx, wi] = fsel(cc < NCH, ddv[m] * hmh, 0.0)
        if cutlass.const_expr(HL_ > 12):
            ncand = ld(mNc, wrow)
        # The direct gate pre-clears the whole row.  The HL=16 fallback gate does not, so retain the unique-writer
        # clear here for that compile-time geometry while phase D overwrites every candidate slot.
        if cutlass.const_expr(not GATE_DIRECT):
            if krow == 1:
                z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                z4.fill(0.0)
                for mz in cutlass.range(0, (C * 3) // 128):
                    cute.autovec_copy(
                        z4,
                        cute.make_tensor(
                            sptr(mG2nd, rowc * Int64(3) + Int64(128 * mz + 4 * lane), Float32, 16),
                            cute.make_layout(4),
                        ),
                    )
            else:
                for mz in cutlass.range(0, C // (32 * krow)):
                    lz = ks * (C // krow) + 32 * mz + lane
                    dz = ld(mDist, rowc + Int64(lz))
                    if not (dz < far and dz < c0):
                        for c in cutlass.range_constexpr(3):
                            st(mG2nd, (rowc + Int64(lz)) * Int64(3) + Int64(c), Float32(0.0))
        cute.arch.sync_warp()
        wrowc = wrow * Int64(C)
        # TODO-VERIFY(varhead): 8 MH + LB_DDM row accumulators per lane (56 at HL = 12, 74 at HL = 16) on top of the
        # gk lookahead -- k_lbwd2 register pressure / spills at HL = 16
        gqacc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
        gkacc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
        ddacc = cute.make_rmem_tensor(cute.make_layout(DD_N), Float32)
        gqacc.fill(0.0)
        gkacc.fill(0.0)
        ddacc.fill(0.0)
        kcur = Int32(-1)
        jcur = Int32(0)
        singleton_pairs = ncand == ld(mNpair, wrow)
        # The outer endpoints are pair starts by construction.  Only a two-warp row's midpoint needs the
        # cooperative scan; this preserves the exact compacted-slot interval and every downstream reduction order.
        s_lo = Int32(0)
        s_hi = ncand
        if krow > 1:
            smid = gate_pair_start(mCmp, wrowc, ncand // krow, ncand, lane)
            s_lo = isel(ks == 0, 0, smid)
            s_hi = isel(ks == 0, smid, ncand)
        pkn = Int32(0)
        if ncand > 0:
            pkn = ld(mCmp, wrowc + Int64(s_lo + sln_ if s_lo + sln_ < ncand else Int32(0)))
        # Everything above depends only on inputs plus gate/window outputs.  The first slot batch's geometry is also
        # input-only; delay the dependency wait until immediately before its first attention-produced rec2 read.
        for cb in cutlass.range(s_lo, s_hi, SB):
            ce = cb + sln_
            lv = ce < s_hi
            pk = pkn
            cen = ce + SB
            pkn = ld(mCmp, wrowc + Int64(cen if cen < ncand else Int32(0)))
            lv_ = pk & Int32(0xFFFF)
            kp = pk >> 16
            lc_ = lv_ if lv else Int32(0)
            so = rowc + Int64(lc_)
            dist = Float32(0.0)
            col = Int32(0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            tx = Float32(0.0)
            ty = Float32(0.0)
            tz = Float32(0.0)
            # ---------------- phase B: lane = slot
            lns = False
            if lv:
                dist = ld(mDist, so)
                col = ld(mCol, so)
                rx = ld(mDisp, so * Int64(3))
                ry = ld(mDisp, so * Int64(3) + Int64(1))
                rz = ld(mDisp, so * Int64(3) + Int64(2))
                lns = dist > Float32(0.0)
                if lns:
                    tx = ld(mDDnd, so * Int64(3))
                    ty = ld(mDDnd, so * Int64(3) + Int64(1))
                    tz = ld(mDDnd, so * Int64(3) + Int64(2))
            R, d, dsafe, env, envp, ec, ea, eb, inside, xg, sh, shp, U, Y, V, F = slot_geom2(
                rx,
                ry,
                rz,
                tx,
                ty,
                tz,
                dist,
                lns,
                lc,
                c0,
                a0,
                b0,
                tc0,
                ta0,
                tb0,
                m0,
                cub,
                rc0,
                want_params,
                fast_sqrt=(HL_ <= 12),
            )
            inw = lv and env.v > Float32(0.0)
            cm_tD, cm_tpD = cut_taper_dual(
                d, Dl(c0, tc0), cm_dl
            )  # the image's taper and slope (duals)
            # sum_h t_h sat(s_h) + [images at T] dS_h cap(x_h) / ties: times t' into d and -c0
            cm_ev = Float32(0.0)
            cm_et = Float32(0.0)
            _gkb = p64 * sgk_p + Int64(col) * sgk_n
            _dgkb = (p64 * N64 + Int64(col)) * Int64(HL_ * NB_)
            kpc = kp if lv else Int32(0)
            if cutlass.const_expr(LB_ESTASH):
                for r in cutlass.range_constexpr(4):
                    s_st[2 * r, sln_, wi] = sh[r].v
                    s_st[2 * r + 1, sln_, wi] = sh[r].t
                    s_st[LB_SHP + 2 * r, sln_, wi] = shp[r].v
                    s_st[LB_SHP + 2 * r + 1, sln_, wi] = shp[r].t
                for a in cutlass.range_constexpr(16):
                    s_st[8 + 2 * a, sln_, wi] = Y[a].v
                    s_st[8 + 2 * a + 1, sln_, wi] = Y[a].t
            if cb == s_lo:
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            # Issue all heads' rec2 loads together while the slot-phase register file is free, then park the
            # records in the dpre/cpi stash cells that each head consumes before overwriting.
            if cutlass.const_expr(LB_R2B):
                r2a = cute.make_rmem_tensor(cute.make_layout((4, LB_R2H)), Float32)
                r2ad = r2b0 + Int64(kpc) * Int64(16)
                x2ad = r2ad + cm_h1 * Int64(
                    4
                )  # the same pair's rec2 second-plane record (x, x', F, F'), bytes
                for hb in cutlass.range_constexpr(HL_ // LB_R2H):
                    for hs in cutlass.range_constexpr(LB_R2H):
                        h = LB_R2H * hb + hs
                        r2h = ld_f4a(r2ad, mRec2.memspace)
                        r2ad = r2ad + rhb4
                        for e in cutlass.range_constexpr(4):
                            r2a[e, hs] = r2h[e]
                    for hs in cutlass.range_constexpr(LB_R2H):
                        h = LB_R2H * hb + hs
                        s_st[LB_DPRE + 2 * h, sln_, wi] = r2a[0, hs]
                        s_st[LB_DPRE + 2 * h + 1, sln_, wi] = r2a[1, hs]
                        s_st[LB_CPI + 2 * h, sln_, wi] = r2a[2, hs]
                        s_st[LB_CPI + 2 * h + 1, sln_, wi] = r2a[3, hs]
                if cutlass.const_expr(LB_X2B):
                    for h in cutlass.range_constexpr(HL_):
                        x2h = ld_f2a(x2ad, mRec2.memspace)
                        x2ad = x2ad + rhb4
                        s_st[LB2_X2 + 2 * h, sln_, wi] = x2h[0]
                        s_st[LB2_X2 + 2 * h + 1, sln_, wi] = x2h[1]
            # monomials stashed now (phase C) and folded into dD . f per head: F leaves the register file early
            for c in cutlass.range_constexpr(NCH):
                s_st[40 + 2 * c, sln_, wi] = F[c].v
                s_st[40 + 2 * c + 1, sln_, wi] = F[c].t
            dxv = Float32(0.0)
            dxt = Float32(0.0)
            acc_df = cute.make_rmem_tensor(
                cute.make_layout(2 * NCH), Float32
            )  # sum_h cpi_h F (dual)
            acc_df.fill(0.0)
            cbits = ld(mCmb, wrowc + Int64(ce if lv else Int32(0)))
            slot_singleton = singleton_pairs or ((cbits & (Int32(1) << HL_)) != Int32(0))
            # A mixed row can still contain a 32-slot batch made entirely of one-image pair runs.  Promote that
            # exact per-slot marker to a warp-uniform fast path; inactive tail lanes are neutral participants.
            batch_singleton = cute.arch.vote_all_sync((not lv) or slot_singleton)
            rbad = rbb0 + Int64(kpc) * Int64(16)
            wsad = wsb0 + Int64(ce if lv else Int32(0)) * Int64(16)
            # warp-uniform split: a batch whose pairs all have ONE image needs neither the rec1
            # second-plane record nor the multi-image share algebra per head (one global load per head)
            if batch_singleton:
                # Roll heads in pairs to shorten the instruction stream while preserving ascending head/FMA order.
                for hpair in cutlass.range(HL_ // LB_SROLL, unroll=1):
                    for hsub in cutlass.range_constexpr(LB_SROLL):
                        h = LB_SROLL * hpair + hsub
                        hl = ((hm_bits >> h) & Int32(1)) != Int32(0)
                        ok = inw and hl
                        cm_head_gate = ((cbits >> h) & Int32(1)) != Int32(0)
                        ro = (
                            (((p64 * Int64(HL_) + Int64(h)) * nrc64 + Int64(iw)) * Int64(PC))
                            + Int64(kpc)
                        ) * Int64(4)
                        r2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        if cutlass.const_expr(LB_R2B):
                            r2[0] = s_st[LB_DPRE + 2 * h, sln_, wi]
                            r2[1] = s_st[LB_DPRE + 2 * h + 1, sln_, wi]
                            r2[2] = s_st[LB_CPI + 2 * h, sln_, wi]
                            r2[3] = s_st[LB_CPI + 2 * h + 1, sln_, wi]
                        else:
                            r2g = ld_f4(mRec2, ro)
                            for e in cutlass.range_constexpr(4):
                                r2[e] = r2g[e]
                        P_ = Dl(fsel(ok, r2[0], 0.0), fsel(ok, r2[1], 0.0))
                        DS = Dl(fsel(ok, r2[2], 0.0), fsel(ok, r2[3], 0.0))
                        if cutlass.const_expr(LB_R2B):
                            cm_w4 = ld_f4a(
                                wsad, mWst.memspace
                            )  # (w, w', sat(s), sat(s)') of the (slot, head)
                        else:
                            cm_w4 = ld_f4(
                                mWst,
                                (
                                    (wrow * Int64(HL_) + Int64(h)) * Int64(C)
                                    + Int64(ce if lv else Int32(0))
                                )
                                * Int64(4),
                            )
                        # one-image pair: T / T' are this image's own taper dual (the gate computed the same t(d)), no tie,
                        # floor = w < e^m from the stored weight -- no rec1 second-plane load
                        cm_q4 = (cm_tD.v, cm_tD.t, cm_w4[1], fsel(cm_w4[0] >= cm_em, 1.0, -1.0))
                        cm_nf = fsel(
                            cm_q4[3] > Float32(0.0), 1.0, 0.0
                        )  # the floor drops the bias path (dS) of the image
                        tv = (
                            DS.v * cm_nf
                        )  # a one-image pair: the image cotangent is dS (0 where the floor binds)
                        tt = DS.t * cm_nf
                        cpv = P_.v
                        cpt = P_.t
                        t = Dl(fsel(ok, tv, 0.0), fsel(ok, tt, 0.0))
                        cm_y = Dl(
                            fsel(ok, cm_w4[2], 0.0), fsel(ok, cm_w4[3], 0.0)
                        )  # sat(s) dual (fsel: 0 x stale = NaN)
                        dpre = (
                            t * cm_tD * cm_satp_dual(cm_y, cm_head_gate)
                        )  # the gate enters as t(d) sat(s)
                        cm_ty = t * cm_y
                        cm_ev = cm_ev + cm_ty.v
                        cm_et = cm_et + cm_ty.t
                        if cutlass.const_expr(LB_X2B):
                            # Branch-free ramp term: HL<=12 rec2 stores cap(x) and its tangent directly, so the head loop
                            # avoids repeating the cap-tail transcendental chain.
                            cm_atT = ok and cm_tpD.v != Float32(0.0)
                            cm_c2 = (
                                s_st[LB2_X2 + 2 * h, sln_, wi],
                                s_st[LB2_X2 + 2 * h + 1, sln_, wi],
                            )
                            cm_ev = cm_ev + fsel(cm_atT, DS.v * cm_c2[0], 0.0)
                            cm_et = cm_et + fsel(cm_atT, DS.t * cm_c2[0] + DS.v * cm_c2[1], 0.0)
                        else:
                            # HL 16: keep the unrolled head loop straight-line and overlap this direct record load.
                            cm_atT = ok and cm_tpD.v != Float32(0.0)
                            cm_x2 = ld_f2(mRec2, cm_h1 + ro)  # (cap(x), cap'(x) x')
                            cm_ev = cm_ev + fsel(cm_atT, DS.v * cm_x2[0], 0.0)
                            cm_et = cm_et + fsel(cm_atT, DS.t * cm_x2[0] + DS.v * cm_x2[1], 0.0)
                        dxv = dxv + t.v
                        dxt = dxt + t.t
                        cpi = Dl(fsel(ok, cpv, 0.0), fsel(ok, cpt, 0.0))
                        s_st[LB_DPRE + 2 * h, sln_, wi] = dpre.v
                        s_st[LB_DPRE + 2 * h + 1, sln_, wi] = dpre.t
                        s_st[LB_CPI + 2 * h, sln_, wi] = cpi.v
                        s_st[LB_CPI + 2 * h + 1, sln_, wi] = cpi.t
                        for c in cutlass.range_constexpr(NCH):
                            ddc = s_dd[h * 20 + c, wi]
                            acc_df[2 * c], acc_df[2 * c + 1] = hfma2(
                                (cpi.v, cpi.t), (ddc, ddc), (acc_df[2 * c], acc_df[2 * c + 1])
                            )
                        if cutlass.const_expr(LB_R2B):
                            rbad = rbad + rhb2
                            wsad = wsad + Int64(C) * Int64(16)
            else:
                # T, T' and the tie count depend only on the pair geometry, not on the head.  Fetch the common
                # record once per slot instead of once per head.
                cm_ro = (((p64 * Int64(HL_)) * nrc64 + Int64(iw)) * Int64(PC) + Int64(kpc)) * Int64(
                    4
                )
                if cutlass.const_expr(GATE_DIRECT):
                    cm_ro = ((p64 * nrc64 + Int64(iw)) * Int64(PC) + Int64(kpc)) * Int64(4)
                cm_q4 = ld_f4(mRec1, cm_h1 + cm_ro)
                # The multi-image share algebra has a larger live set than the singleton path; retain two-head rolls.
                for hpair in cutlass.range(HL_ // 2, unroll=1):
                    for hsub in cutlass.range_constexpr(2):
                        h = 2 * hpair + hsub
                        hl = ((hm_bits >> h) & Int32(1)) != Int32(0)
                        ok = inw and hl
                        cm_head_gate = ((cbits >> h) & Int32(1)) != Int32(0)
                        ro = (
                            (((p64 * Int64(HL_) + Int64(h)) * nrc64 + Int64(iw)) * Int64(PC))
                            + Int64(kpc)
                        ) * Int64(4)
                        r2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        if cutlass.const_expr(LB_R2B):
                            r2[0] = s_st[LB_DPRE + 2 * h, sln_, wi]
                            r2[1] = s_st[LB_DPRE + 2 * h + 1, sln_, wi]
                            r2[2] = s_st[LB_CPI + 2 * h, sln_, wi]
                            r2[3] = s_st[LB_CPI + 2 * h + 1, sln_, wi]
                        else:
                            r2g = ld_f4(mRec2, ro)
                            for e in cutlass.range_constexpr(4):
                                r2[e] = r2g[e]
                        P_ = Dl(fsel(ok, r2[0], 0.0), fsel(ok, r2[1], 0.0))
                        DS = Dl(fsel(ok, r2[2], 0.0), fsel(ok, r2[3], 0.0))
                        if cutlass.const_expr(LB_R2B):
                            cm_w4 = ld_f4a(
                                wsad, mWst.memspace
                            )  # (w, w', sat(s), sat(s)') of the (slot, head)
                        else:
                            cm_w4 = ld_f4(
                                mWst,
                                (
                                    (wrow * Int64(HL_) + Int64(h)) * Int64(C)
                                    + Int64(ce if lv else Int32(0))
                                )
                                * Int64(4),
                            )
                        rb = ld_f4a(rbad, mRecB.memspace)  # (A, signed 1/W, e', true log-W tangent)
                        # A singleton pair in a mixed row has an intentionally zero recb record; derive its floor state
                        # from w.  Multi-image pairs encode the floor in the reciprocal's sign.
                        cm_nf = fsel(
                            slot_singleton,
                            fsel(cm_w4[0] >= cm_em, 1.0, 0.0),
                            fsel(rb[1] > Float32(0.0), 1.0, 0.0),
                        )
                        tv = (
                            DS.v * cm_nf
                        )  # a one-image pair: the image cotangent is dS (0 where the floor binds)
                        tt = DS.t * cm_nf
                        cpv = P_.v
                        cpt = P_.t
                        if cutlass.const_expr(LB_X2B):
                            # branch-free (the head loop stays straight-line code): a one-image slot of a mixed row runs
                            # the share algebra on its initialized zero recb record too and SELECTS the singleton result
                            fd2 = (Float32(0.0), Float32(0.0))
                            for c in cutlass.range_constexpr(NCH):
                                ddc = s_dd[h * 20 + c, wi]
                                fd2 = hfma2(
                                    (s_st[40 + 2 * c, sln_, wi], s_st[40 + 2 * c + 1, sln_, wi]),
                                    (ddc, ddc),
                                    fd2,
                                )
                            Fd_ = Dl(fd2[0], fd2[1])
                            wv = fsel(ok, cm_w4[0], 0.0)
                            wt = fsel(ok, cm_w4[1], 0.0)
                            rW = fsel(ok, cute.arch.fmax(rb[1], -rb[1]), 0.0)
                            bt = fsel(ok, rb[3], 0.0)
                            A = Dl(fsel(ok, rb[0], 0.0), fsel(ok, rb[2], 0.0))
                            pi_ = Dl(wv * rW, (wt - wv * bt) * rW)
                            tg = pi_ * (DS * cm_nf + P_ * (Fd_ - A))
                            cg = pi_ * P_
                            tv = fsel(slot_singleton, tv, tg.v)
                            tt = fsel(slot_singleton, tt, tg.t)
                            cpv = fsel(slot_singleton, cpv, cg.v)
                            cpt = fsel(slot_singleton, cpt, cg.t)
                        else:
                            # HL 16: records exist for every pair of a non-singleton row; select the singleton result.
                            fd2 = (Float32(0.0), Float32(0.0))
                            for c in cutlass.range_constexpr(NCH):
                                ddc = s_dd[h * 20 + c, wi]
                                fd2 = hfma2(
                                    (s_st[40 + 2 * c, sln_, wi], s_st[40 + 2 * c + 1, sln_, wi]),
                                    (ddc, ddc),
                                    fd2,
                                )
                            Fd_ = Dl(fd2[0], fd2[1])
                            wv = fsel(ok, cm_w4[0], 0.0)
                            wt = fsel(ok, cm_w4[1], 0.0)
                            rW = fsel(ok, cute.arch.fmax(rb[1], -rb[1]), 0.0)
                            bt = fsel(ok, rb[3], 0.0)
                            A = Dl(fsel(ok, rb[0], 0.0), fsel(ok, rb[2], 0.0))
                            pi_ = Dl(wv * rW, (wt - wv * bt) * rW)
                            tg = pi_ * (DS * cm_nf + P_ * (Fd_ - A))
                            cg = pi_ * P_
                            tv = fsel(slot_singleton, tv, tg.v)
                            tt = fsel(slot_singleton, tt, tg.t)
                            cpv = fsel(slot_singleton, cpv, cg.v)
                            cpt = fsel(slot_singleton, cpt, cg.t)
                        t = Dl(fsel(ok, tv, 0.0), fsel(ok, tt, 0.0))
                        cm_y = Dl(
                            fsel(ok, cm_w4[2], 0.0), fsel(ok, cm_w4[3], 0.0)
                        )  # sat(s) dual (fsel: 0 x stale = NaN)
                        dpre = (
                            t * cm_tD * cm_satp_dual(cm_y, cm_head_gate)
                        )  # the gate enters as t(d) sat(s)
                        cm_ty = t * cm_y
                        cm_ev = cm_ev + cm_ty.v
                        cm_et = cm_et + cm_ty.t
                        if cutlass.const_expr(LB_X2B):
                            # Branch-free ramp-image-at-T term from staged (cap, cap-dot): straight-line head loop.
                            cm_atT = ok and cm_tpD.v != Float32(0.0) and cm_tD.v == cm_q4[0]
                            cm_c2 = (
                                s_st[LB2_X2 + 2 * h, sln_, wi],
                                s_st[LB2_X2 + 2 * h + 1, sln_, wi],
                            )
                            cm_rn = frcp(cute.arch.fmax(cm_q4[2], Float32(1.0)))
                            cm_ev = cm_ev + fsel(cm_atT, DS.v * cm_c2[0] * cm_rn, 0.0)
                            cm_et = cm_et + fsel(
                                cm_atT, (DS.t * cm_c2[0] + DS.v * cm_c2[1]) * cm_rn, 0.0
                            )
                        else:
                            # HL 16: direct load with branch-free tie/ramp selection.
                            cm_atT = ok and cm_tpD.v != Float32(0.0) and cm_tD.v == cm_q4[0]
                            cm_x2 = ld_f2(mRec2, cm_h1 + ro)  # (cap(x), cap'(x) x')
                            cm_rn = frcp(cute.arch.fmax(cm_q4[2], Float32(1.0)))
                            cm_ev = cm_ev + fsel(cm_atT, DS.v * cm_x2[0] * cm_rn, 0.0)
                            cm_et = cm_et + fsel(
                                cm_atT, (DS.t * cm_x2[0] + DS.v * cm_x2[1]) * cm_rn, 0.0
                            )
                        dxv = dxv + t.v
                        dxt = dxt + t.t
                        cpi = Dl(fsel(ok, cpv, 0.0), fsel(ok, cpt, 0.0))
                        s_st[LB_DPRE + 2 * h, sln_, wi] = dpre.v
                        s_st[LB_DPRE + 2 * h + 1, sln_, wi] = dpre.t
                        s_st[LB_CPI + 2 * h, sln_, wi] = cpi.v
                        s_st[LB_CPI + 2 * h + 1, sln_, wi] = cpi.t
                        for c in cutlass.range_constexpr(NCH):
                            ddc = s_dd[h * 20 + c, wi]
                            acc_df[2 * c], acc_df[2 * c + 1] = hfma2(
                                (cpi.v, cpi.t), (ddc, ddc), (acc_df[2 * c], acc_df[2 * c + 1])
                            )
                        if cutlass.const_expr(LB_R2B):
                            rbad = rbad + rhb2
                            wsad = wsad + Int64(C) * Int64(16)
            dx = Dl(dxv, dxt)
            dfv = [Dl(acc_df[2 * c], acc_df[2 * c + 1]) for c in range(NCH)]
            denv = dx * (-m0)
            cm_ext = Dl(cm_ev, cm_et)
            d_d = denv * envp + cm_tpD * cm_ext
            gm = mono_grad_dot(dfv, V[0], V[1], V[2], cub)
            # the basis-dependent part of the geometry gradient needs dH / dHp (phase C): stash the rest (rh / U /
            # dsafe are recomputed in phase D from the slot displacement)
            for c in cutlass.range_constexpr(3):
                s_st[LB2_GM + 2 * c, sln_, wi] = gm[c].v
                s_st[LB2_GM + 2 * c + 1, sln_, wi] = gm[c].t
            s_st[LB2_DD, sln_, wi] = d_d.v
            s_st[LB2_DD + 1, sln_, wi] = d_d.t
            if cutlass.const_expr(not LB_ESTASH):
                for r in cutlass.range_constexpr(4):
                    s_st[LB_SHP + 2 * r, sln_, wi] = shp[r].v
                    s_st[LB_SHP + 2 * r + 1, sln_, wi] = shp[r].t
            gw = lns and inw
            s_si[3, sln_, wi] = isel(gw, 1, 0)
            pok = inw and lane < SB
            pa0 = pa0 + fsel(pok, (denv * ec - cm_tpD * cm_ext).t, 0.0)
            if cutlass.const_expr(want_params):
                pa1 = pa1 + fsel(pok, (denv * ea).t, 0.0)
                pa2 = pa2 + fsel(pok, (denv * eb).t, 0.0)
            if cutlass.const_expr(not LB_ESTASH):
                for r in cutlass.range_constexpr(4):
                    s_st[2 * r, sln_, wi] = sh[r].v
                    s_st[2 * r + 1, sln_, wi] = sh[r].t
                for a in cutlass.range_constexpr(16):
                    s_st[8 + 2 * a, sln_, wi] = Y[a].v
                    s_st[8 + 2 * a + 1, sln_, wi] = Y[a].t
            s_si[0, sln_, wi] = isel(inw, 1, 0)
            s_si[1, sln_, wi] = col
            s_si[2, sln_, wi] = kpc
            s_si[4, sln_, wi] = lc_
            cute.arch.sync_warp()
            # ---------------- phase C: lanes = (head parity, 4 basis channels) / (head, channel) for g2_dD
            nb = cutlass.min(s_hi - cb, SB)
            if cutlass.const_expr(LB_PAIR):
                # two slots per iteration (A = sl, B = sl + 1): their load / FMA / butterfly chains are independent and
                # interleave (the serial slot walk is latency bound).  Both slots' gk / dd_gk rows are issued first; a B
                # past the batch end is the clamped slot A with exact-zero weights and no stash store.  B's g2_gk
                # contribution is held apart until the pair order is resolved at the end of the iteration (same runs,
                # same deposits as the one-slot walk).  Non-in-window slots carry exact-zero dpre / cpi from phase B.
                gkA = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
                gtA = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gkB = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
                gtB = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gkaccB = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                for sl in cutlass.range(0, nb, 2):
                    hasb = sl + 1 < nb
                    slb = cutlass.min(sl + 1, nb - 1)
                    jA = s_si[1, sl, wi]
                    jB = s_si[1, slb, wi]
                    for mh in cutlass.range_constexpr(MH):
                        hh = 2 * mh + hp
                        ld_bf4_packed(
                            mGk,
                            p64 * sgk_p
                            + Int64(jA) * sgk_n
                            + Int64(hh) * sgk_h
                            + Int64(16 * rsh + a4),
                            gkA[None, mh],
                        )
                        tA4 = ld_f4(
                            mDDgk,
                            ((p64 * N64 + Int64(jA)) * Int64(HL_) + Int64(hh)) * Int64(NB_)
                            + Int64(16 * rsh + a4),
                        )
                        ld_bf4_packed(
                            mGk,
                            p64 * sgk_p
                            + Int64(jB) * sgk_n
                            + Int64(hh) * sgk_h
                            + Int64(16 * rsh + a4),
                            gkB[None, mh],
                        )
                        tB4 = ld_f4(
                            mDDgk,
                            ((p64 * N64 + Int64(jB)) * Int64(HL_) + Int64(hh)) * Int64(NB_)
                            + Int64(16 * rsh + a4),
                        )
                        for e in cutlass.range_constexpr(4):
                            gtA[e, mh] = tA4[e]
                            gtB[e, mh] = tB4[e]
                    inwA = s_si[0, sl, wi] != 0
                    inwB = hasb and s_si[0, slb, wi] != 0
                    kkA = s_si[2, sl, wi]
                    kkB = s_si[2, slb, wi]
                    if inwA and kkA != kcur:
                        if kcur >= 0:
                            lbc_flush(mG2gk, gkacc, p64, N64, jcur, hp, rsh, a4)
                        gkacc.fill(0.0)
                        kcur = kkA
                        jcur = jA
                    gkaccB.fill(0.0)
                    x2A = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    x2B = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    lbc_pair(
                        s_st,
                        s_gq,
                        s_dgq,
                        gkA,
                        gtA,
                        gkB,
                        gtB,
                        gqacc,
                        gkacc,
                        gkaccB,
                        ddacc,
                        x2A,
                        x2B,
                        sl,
                        slb,
                        hasb,
                        wi,
                        lane,
                        hp,
                        rsh,
                        a4,
                        bb3,
                        bb2,
                    )
                    cute.arch.sync_warp()
                    # quantity q = 2 hp + b3 (dH.v, dH.t, dHp.v, dHp.t) for channels a4 + 2 b2 + {0, 1}; the slots'
                    # F / dpre / cpi stash regions are dead now
                    for k2 in cutlass.range_constexpr(2):
                        s_st[40 + (2 * hp + bb3) * 16 + a4 + 2 * bb2 + k2, sl, wi] = x2A[k2]
                    if hasb:
                        for k2 in cutlass.range_constexpr(2):
                            s_st[40 + (2 * hp + bb3) * 16 + a4 + 2 * bb2 + k2, slb, wi] = x2B[k2]
                        if inwB:
                            if kkB != kcur:
                                if kcur >= 0:
                                    lbc_flush(mG2gk, gkacc, p64, N64, jcur, hp, rsh, a4)
                                for mh in cutlass.range_constexpr(MH):
                                    for e in cutlass.range_constexpr(4):
                                        gkacc[e, mh] = gkaccB[e, mh]
                                kcur = kkB
                                jcur = jB
                            else:
                                for mh in cutlass.range_constexpr(MH):
                                    for e in cutlass.range_constexpr(4):
                                        gkacc[e, mh] = gkacc[e, mh] + gkaccB[e, mh]
            else:
                # the next slot's gk / dd_gk rows are loaded one slot ahead (independent of the current slot's math)
                # TODO-VERIFY(varhead): 16 MH lookahead floats per lane (96 at HL = 12, 128 at HL = 16) -- check spills
                # gk (bf16) is held packed (2 words per 4 channels): half the lookahead registers
                gkn = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
                gtn = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gkc = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
                gtc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                j0n = s_si[1, 0, wi]
                for mh in cutlass.range_constexpr(MH):
                    hh = 2 * mh + hp
                    if cutlass.const_expr(LB_GLA):
                        ld_bf4_packed(
                            mGk,
                            p64 * sgk_p
                            + Int64(j0n) * sgk_n
                            + Int64(hh) * sgk_h
                            + Int64(16 * rsh + a4),
                            gkn[None, mh],
                        )
                    if cutlass.const_expr(LB_TLA):
                        t4 = ld_f4(
                            mDDgk,
                            ((p64 * N64 + Int64(j0n)) * Int64(HL_) + Int64(hh)) * Int64(NB_)
                            + Int64(16 * rsh + a4),
                        )
                        for e in cutlass.range_constexpr(4):
                            gtn[e, mh] = t4[e]
                # These row slices do not depend on the slot: load once for the entire batch.
                cqw = cute.make_rmem_tensor(cute.make_layout((2, MH)), Int32)
                cqa = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                for mh in cutlass.range_constexpr(MH):
                    hh = 2 * mh + hp
                    ld_bf4_packed(s_gq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4, cqw[None, mh])
                    t4q = ld_f4(s_dgq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
                    for e in cutlass.range_constexpr(4):
                        cqa[e, mh] = t4q[e]
                for sl in cutlass.range(nb):
                    if cutlass.const_expr(not LB_SB1):
                        for mh in cutlass.range_constexpr(MH):
                            if cutlass.const_expr(LB_GLA):
                                for e in cutlass.range_constexpr(2):
                                    gkc[e, mh] = gkn[e, mh]
                            if cutlass.const_expr(LB_TLA):
                                for e in cutlass.range_constexpr(4):
                                    gtc[e, mh] = gtn[e, mh]
                    # LB_SB1: the next slot's row addresses (its loads are issued head by head inside the math)
                    hasn = sl + 1 < nb
                    jc1 = s_si[1, sl, wi]
                    jn1 = s_si[1, cutlass.min(sl + 1, nb - 1), wi]
                    reloadn = hasn and jn1 != jc1
                    gkan = gkb0 + Int64(jn1) * gksn
                    dgan = dgb0 + Int64(jn1) * Int64(HL_ * NB_)
                    if cutlass.const_expr(not LB_TLA):
                        # no dd_gk lookahead (register budget): the current slot's row (L1-resident within a pair's run)
                        jc_ = s_si[1, sl, wi]
                        for mh in cutlass.range_constexpr(MH):
                            hh = 2 * mh + hp
                            t4c = ld_f4(
                                mDDgk,
                                ((p64 * N64 + Int64(jc_)) * Int64(HL_) + Int64(hh)) * Int64(NB_)
                                + Int64(16 * rsh + a4),
                            )
                            for e in cutlass.range_constexpr(4):
                                gtc[e, mh] = t4c[e]
                    if cutlass.const_expr(not LB_GLA):
                        # no gk lookahead (register budget): the current slot's packed gk row
                        jg_ = s_si[1, sl, wi]
                        for mh in cutlass.range_constexpr(MH):
                            hh = 2 * mh + hp
                            ld_bf4_packed(
                                mGk,
                                p64 * sgk_p
                                + Int64(jg_) * sgk_n
                                + Int64(hh) * sgk_h
                                + Int64(16 * rsh + a4),
                                gkc[None, mh],
                            )
                    if cutlass.const_expr(not LB_SB1):
                        if sl + 1 < nb:
                            jn = s_si[1, sl + 1, wi]
                            for mh in cutlass.range_constexpr(MH):
                                hh = 2 * mh + hp
                                if cutlass.const_expr(LB_GLA):
                                    ld_bf4_packed(
                                        mGk,
                                        p64 * sgk_p
                                        + Int64(jn) * sgk_n
                                        + Int64(hh) * sgk_h
                                        + Int64(16 * rsh + a4),
                                        gkn[None, mh],
                                    )
                                if cutlass.const_expr(LB_TLA):
                                    t4n = ld_f4(
                                        mDDgk,
                                        ((p64 * N64 + Int64(jn)) * Int64(HL_) + Int64(hh))
                                        * Int64(NB_)
                                        + Int64(16 * rsh + a4),
                                    )
                                    for e in cutlass.range_constexpr(4):
                                        gtn[e, mh] = t4n[e]
                    if s_si[0, sl, wi] != 0:
                        kk = s_si[2, sl, wi]
                        jj = s_si[1, sl, wi]
                        if cutlass.const_expr(LB_GKDIRECT):
                            gkacc.fill(0.0)
                        elif cutlass.const_expr(LB_GKBF):
                            newrun = kk != kcur
                            if newrun and kcur >= 0:
                                for mh in cutlass.range_constexpr(MH):
                                    hh = 2 * mh + hp
                                    go_ = (
                                        dgb0 + Int64(jcur) * Int64(HL_ * NB_) + Int64(2 * mh * NB_)
                                    )
                                    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    for e in cutlass.range_constexpr(4):
                                        v4[e] = gkacc[e, mh]
                                    cute.arch.atomic_add(sptr(mG2gk, go_, Float32, 16), v4.load())
                            # a new pair run restarts the g2_gk run sums: branch-free (x 0 / x 1, packed) so the
                            # accumulators keep their registers across the flush (no phi copies)
                            keep = fsel(newrun, 0.0, 1.0)
                            for mh in cutlass.range_constexpr(MH):
                                for e2 in cutlass.range_constexpr(2):
                                    gkacc[2 * e2, mh], gkacc[2 * e2 + 1, mh] = hmul2(
                                        (keep, keep), (gkacc[2 * e2, mh], gkacc[2 * e2 + 1, mh])
                                    )
                            kcur = isel(newrun, kk, kcur)
                            jcur = isel(newrun, jj, jcur)
                        else:
                            if kk != kcur:
                                if kcur >= 0:
                                    for mh in cutlass.range_constexpr(MH):
                                        hh = 2 * mh + hp
                                        go_ = (
                                            dgb0
                                            + Int64(jcur) * Int64(HL_ * NB_)
                                            + Int64(2 * mh * NB_)
                                        )
                                        v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                        for e in cutlass.range_constexpr(4):
                                            v4[e] = gkacc[e, mh]
                                        cute.arch.atomic_add(
                                            sptr(mG2gk, go_, Float32, 16), v4.load()
                                        )
                                gkacc.fill(0.0)
                                kcur = kk
                                jcur = jj
                        shv = Dl(s_st[2 * rsh, sl, wi], s_st[2 * rsh + 1, sl, wi])
                        zv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        zt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        zv.fill(0.0)
                        zt.fill(0.0)
                        # Build the lane's four dual basis channels once, using two fp32 lanes per instruction.
                        phv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        pht4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e2 in cutlass.range_constexpr(2):
                            y0 = a4 + 2 * e2
                            yv2 = (s_st[8 + 2 * y0, sl, wi], s_st[8 + 2 * y0 + 2, sl, wi])
                            yt2 = (s_st[8 + 2 * y0 + 1, sl, wi], s_st[8 + 2 * y0 + 3, sl, wi])
                            phv4[2 * e2], phv4[2 * e2 + 1] = hmul2((shv.v, shv.v), yv2)
                            pht4[2 * e2], pht4[2 * e2 + 1] = hfma2(
                                (shv.t, shv.t), yv2, hmul2((shv.v, shv.v), yt2)
                            )
                        for mh in cutlass.range_constexpr(MH):
                            hh = 2 * mh + hp
                            dpv = s_st[LB_DPRE + 2 * hh, sl, wi]
                            dpt = s_st[LB_DPRE + 2 * hh + 1, sl, wi]
                            cq4 = unpack_bf4(cqw[0, mh], cqw[1, mh])
                            cqt4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for e in cutlass.range_constexpr(4):
                                cqt4[e] = cqa[e, mh]
                            gtm = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            if cutlass.const_expr(LB_SB1):
                                gk4 = unpack_bf4(gkn[0, mh], gkn[1, mh])
                                for e in cutlass.range_constexpr(4):
                                    gtm[e] = gtn[e, mh]
                            else:
                                gk4 = unpack_bf4(gkc[0, mh], gkc[1, mh])
                                for e in cutlass.range_constexpr(4):
                                    gtm[e] = gtc[e, mh]
                            dv2 = (dpv, dpv)
                            dt2 = (dpt, dpt)
                            for e2 in cutlass.range_constexpr(2):
                                e0 = 2 * e2
                                e1 = e0 + 1
                                ph2 = (phv4[e0], phv4[e1])
                                pt2 = (pht4[e0], pht4[e1])
                                gkv2 = (gk4[e0], gk4[e1])
                                gkt2 = (gtm[e0], gtm[e1])
                                gqv2 = (cq4[e0], cq4[e1])
                                gqt2 = (cqt4[e0], cqt4[e1])
                                uv2 = hmul2(dv2, ph2)
                                ut2 = hfma2(dt2, ph2, hmul2(dv2, pt2))
                                gqacc[e0, mh], gqacc[e1, mh] = hfma2(
                                    gkv2, ut2, hfma2(gkt2, uv2, (gqacc[e0, mh], gqacc[e1, mh]))
                                )
                                gkacc[e0, mh], gkacc[e1, mh] = hfma2(
                                    gqv2, ut2, hfma2(gqt2, uv2, (gkacc[e0, mh], gkacc[e1, mh]))
                                )
                                gg2 = hmul2(gqv2, gkv2)
                                zv[e0], zv[e1] = hfma2(dv2, gg2, (zv[e0], zv[e1]))
                                gm2 = hfma2(gqt2, gkv2, hmul2(gqv2, gkt2))
                                zt[e0], zt[e1] = hfma2(dt2, gg2, hfma2(dv2, gm2, (zt[e0], zt[e1])))
                            if cutlass.const_expr(LB_SB1):
                                # This head is fully consumed: refill its registers for the next slot now.
                                if reloadn:
                                    ld_bf4_packed_at(mGk, gkan + Int64(mh) * gksh, gkn[None, mh])
                                    t4n = ld_f4(mDDgk, dgan + Int64(2 * mh * NB_))
                                    for e in cutlass.range_constexpr(4):
                                        gtn[e, mh] = t4n[e]
                        if cutlass.const_expr(LB_GKDIRECT):
                            # Deposit the HL16 slot partial immediately, ending gkacc's live range before the epilogue
                            # so the next-slot gk/dd_gk lookahead remains register-resident.
                            for mh in cutlass.range_constexpr(MH):
                                go_ = dgb0 + Int64(jj) * Int64(HL_ * NB_) + Int64(2 * mh * NB_)
                                v4g = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for e in cutlass.range_constexpr(4):
                                    v4g[e] = gkacc[e, mh]
                                cute.arch.atomic_add(sptr(mG2gk, go_, Float32, 16), v4g.load())
                        dd_slot(s_st, ddacc, sl, True, wi, lane)
                        # dH[a] = sum_h dpre_h sum_r sh_r G_h[16 r + a], dHp[a] (shell derivatives): lane-local partial
                        # over the lane's MH heads and shell, transpose-butterfly reduced over (head parity, shell)
                        shpv = s_st[LB_SHP + 2 * rsh, sl, wi]
                        shpt = s_st[LB_SHP + 2 * rsh + 1, sl, wi]
                        v16 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        for e in cutlass.range_constexpr(4):
                            if cutlass.const_expr(LB_GKBF):
                                v16[e], v16[8 + e] = hmul2((zv[e], zv[e]), (shv.v, shpv))
                                v16[4 + e], v16[12 + e] = hfma2(
                                    (zt[e], zt[e]),
                                    (shv.v, shpv),
                                    hmul2((zv[e], zv[e]), (shv.t, shpt)),
                                )
                            else:
                                v16[e] = shv.v * zv[e]
                                v16[4 + e] = shv.t * zv[e] + shv.v * zt[e]
                                v16[8 + e] = shpv * zv[e]
                                v16[12 + e] = shpt * zv[e] + shpv * zt[e]  # vh:not-head
                        x8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        for k8 in cutlass.range_constexpr(8):
                            mine = fsel(hp != 0, v16[8 + k8], v16[k8])
                            oth = fsel(hp != 0, v16[k8], v16[8 + k8])
                            x8[k8] = mine + cute.arch.shuffle_sync_bfly(oth, offset=16)
                        x4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for k4 in cutlass.range_constexpr(4):
                            mine = fsel(bb3 != 0, x8[4 + k4], x8[k4])
                            oth = fsel(bb3 != 0, x8[k4], x8[4 + k4])
                            x4[k4] = mine + cute.arch.shuffle_sync_bfly(oth, offset=8)
                        x2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        for k2 in cutlass.range_constexpr(2):
                            mine = fsel(bb2 != 0, x4[2 + k2], x4[k2])
                            oth = fsel(bb2 != 0, x4[k2], x4[2 + k2])
                            x2[k2] = mine + cute.arch.shuffle_sync_bfly(oth, offset=4)
                        cute.arch.sync_warp()
                        # quantity q = 2 hp + b3 (dH.v, dH.t, dHp.v, dHp.t) for channels a4 + 2 b2 + {0, 1}; the slot's
                        # F / dpre / cpi stash region is dead now
                        for k2 in cutlass.range_constexpr(2):
                            s_st[40 + (2 * hp + bb3) * 16 + a4 + 2 * bb2 + k2, sl, wi] = x2[k2]
                    else:
                        if cutlass.const_expr(LB_SB1):
                            # a slot outside the envelope: no math, the lookahead still advances
                            if reloadn:
                                for mh in cutlass.range_constexpr(MH):
                                    ld_bf4_packed_at(mGk, gkan + Int64(mh) * gksh, gkn[None, mh])
                                    t4n = ld_f4(mDDgk, dgan + Int64(2 * mh * NB_))
                                    for e in cutlass.range_constexpr(4):
                                        gtn[e, mh] = t4n[e]
            cute.arch.sync_warp()
            # ---------------- phase D: lane = slot, the basis-dependent part of the geometry gradient
            if lane < nb:
                if s_si[3, lane, wi] != 0:
                    # Consume dHp and Y directly from the stash before bringing dH and the geometry duals live.
                    # The ascending accumulation is unchanged, but two 16-dual arrays no longer overlap phase D.
                    dd_ = Dl(s_st[LB2_DD, lane, wi], s_st[LB2_DD + 1, lane, wi])
                    for a in cutlass.range_constexpr(16):
                        dHpa = Dl(s_st[72 + a, lane, wi], s_st[88 + a, lane, wi])
                        Ya = Dl(s_st[8 + 2 * a, lane, wi], s_st[8 + 2 * a + 1, lane, wi])
                        dd_ = dd_ + dHpa * Ya
                    # live non-self slot: recompute d / dsafe / rh / U exactly as slot_geom2 does (lns branch)
                    sod = rowc + Int64(s_si[4, lane, wi])
                    qx = ld(mDisp, sod * Int64(3))
                    qy = ld(mDisp, sod * Int64(3) + Int64(1))
                    qz = ld(mDisp, sod * Int64(3) + Int64(2))
                    ux = ld(mDDnd, sod * Int64(3))
                    uy = ld(mDDnd, sod * Int64(3) + Int64(1))
                    uz = ld(mDDnd, sod * Int64(3) + Int64(2))
                    Rd = [Dl(qx, ux), Dl(qy, uy), Dl(qz, uz)]
                    qdn = ld(mDist, sod)
                    dsf = Dl(qdn, (qx * ux + qy * uy + qz * uz) * frcp(qdn))
                    rdsd = frcp(dsf.v)
                    idsd = Dl(rdsd, -(dsf.t * rdsd) * rdsd)
                    rhd = [Rd[c] * idsd for c in range(3)]
                    qbig = dsf.v > Float32(1e-6)
                    dcl = dsel(qbig, dsf, 1e-6)
                    rdc = fsel(qbig, rdsd, frcp(Float32(1e-6)))
                    idc = Dl(rdc, -(dcl.t * rdc) * rdc)
                    Ud = [-(Rd[c] * idc) for c in range(3)]
                    gmd = [
                        Dl(s_st[LB2_GM + 2 * c, lane, wi], s_st[LB2_GM + 2 * c + 1, lane, wi])
                        for c in range(3)
                    ]
                    dHd = [Dl(s_st[40 + a, lane, wi], s_st[56 + a, lane, wi]) for a in range(16)]
                    du = sh_grad_dot(dHd, Ud[0], Ud[1], Ud[2])
                    rdu = rhd[0] * du[0] + rhd[1] * du[1] + rhd[2] * du[2]
                    for c in cutlass.range_constexpr(3):
                        dr = rhd[c] * dd_ - (du[c] - rhd[c] * rdu) * idsd - gmd[c]
                        st(mG2nd, sod * Int64(3) + Int64(c), dr.t)
                else:
                    sz = rowc + Int64(s_si[4, lane, wi])
                    for c in cutlass.range_constexpr(3):
                        st(mG2nd, sz * Int64(3) + Int64(c), Float32(0.0))
            cute.arch.sync_warp()
        if kcur >= 0:
            for mh in cutlass.range_constexpr(MH):
                hh = 2 * mh + hp
                go_ = dgb0 + Int64(jcur) * Int64(HL_ * NB_) + Int64(2 * mh * NB_)
                v4f = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for e in cutlass.range_constexpr(4):
                    v4f[e] = gkacc[e, mh]
                cute.arch.atomic_add(sptr(mG2gk, go_, Float32, 16), v4f.load())
        if krow == 1:
            # One helper warp owns the whole row, so its register totals are final.  Store them directly; the shared
            # park/reload below is only needed when two helper warps split a row.
            for mh in cutlass.range_constexpr(MH):
                go_ = gqob0 + Int64(2 * mh * NB_)
                cute.autovec_copy(
                    gqacc[None, mh],
                    cute.make_tensor(sptr(mG2gq, go_, Float32, 16), cute.make_layout(4)),
                )
            hbd = lane // DD_NCB
            h0d = DD_BH * hbd
            c0d = DD_BC * (lane - hbd * DD_NCB)
            if cutlass.const_expr(DD_BC == 4):
                for bh in cutlass.range_constexpr(DD_BH):
                    hh = h0d + bh
                    if hh < HL_:
                        vd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for bc in cutlass.range_constexpr(4):
                            vd4[bc] = fsel(c0d + bc < NCH, ddacc[bh * 4 + bc], 0.0)
                        cute.autovec_copy(
                            vd4,
                            cute.make_tensor(
                                sptr(mG2dD, row_cd + Int64(hh * CD_ + c0d), Float32, 16),
                                cute.make_layout(4),
                            ),
                        )
                if lane < HL_:
                    zd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    zd4.fill(0.0)
                    cute.autovec_copy(
                        zd4,
                        cute.make_tensor(
                            sptr(mG2dD, row_cd + Int64(lane * CD_ + 20), Float32, 16),
                            cute.make_layout(4),
                        ),
                    )
            else:
                for bh in cutlass.range_constexpr(DD_BH):
                    for bc in cutlass.range_constexpr(DD_BC):
                        hh = h0d + bh
                        cc = c0d + bc
                        if hh < HL_ and cc < NCH:
                            st(mG2dD, row_cd + Int64(hh * CD_ + cc), ddacc[bh * DD_BC + bc])
                for m in cutlass.range_constexpr(LB_ZPM):
                    fidx = lane + 32 * m
                    if fidx < HL_ * (CD_ - NCH):
                        hh = fidx // (CD_ - NCH)
                        cc = fidx - hh * (CD_ - NCH) + NCH
                        st(mG2dD, row_cd + Int64(hh * CD_ + cc), Float32(0.0))
        else:
            # Park this helper warp's row partials in its dead slot stash. The first helper merges the pair in warp
            # order after the unconditional CTA barrier, preserving deterministic g2_gq / g2_dD stores.
            for mh in cutlass.range_constexpr(MH):
                for e in cutlass.range_constexpr(4):
                    s_st[4 * mh + e, lane, wi] = gqacc[e, mh]
            for k in cutlass.range_constexpr(DD_N):
                s_st[4 * MH + k, lane, wi] = ddacc[k]
    pa0 = cute.arch.warp_reduction_sum(pa0)
    if lane == 0:
        s_pa[0, wi] = pa0
    if cutlass.const_expr(want_params):
        pa1 = cute.arch.warp_reduction_sum(pa1)
        pa2 = cute.arch.warp_reduction_sum(pa2)
        if lane == 0:
            s_pa[1, wi] = pa1
            s_pa[2, wi] = pa2
    cute.arch.barrier()
    if iw < nrc and ks == 0 and krow > 1:
        row = p64 * NR64 + Int64(i)
        row_cd = row * Int64(HL_ * CD_)
        gqob0 = row * Int64(HL_ * NB_) + Int64(hp * NB_ + 16 * rsh + a4)
        gqacc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
        ddacc = cute.make_rmem_tensor(cute.make_layout(DD_N), Float32)
        wj = isel(krow > 1, wi + 1, wi)
        w2 = fsel(krow > 1, 1.0, 0.0)
        for mh in cutlass.range_constexpr(MH):
            for e in cutlass.range_constexpr(4):
                gqacc[e, mh] = s_st[4 * mh + e, lane, wi] + w2 * s_st[4 * mh + e, lane, wj]
        for k in cutlass.range_constexpr(DD_N):
            ddacc[k] = s_st[4 * MH + k, lane, wi] + w2 * s_st[4 * MH + k, lane, wj]
        for mh in cutlass.range_constexpr(MH):
            go_ = gqob0 + Int64(2 * mh * NB_)
            cute.autovec_copy(
                gqacc[None, mh],
                cute.make_tensor(sptr(mG2gq, go_, Float32, 16), cute.make_layout(4)),
            )
        hbd = lane // DD_NCB
        h0d = DD_BH * hbd
        c0d = DD_BC * (lane - hbd * DD_NCB)
        if cutlass.const_expr(DD_BC == 4):
            for bh in cutlass.range_constexpr(DD_BH):
                hh = h0d + bh
                if hh < HL_:
                    vd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    for bc in cutlass.range_constexpr(4):
                        vd4[bc] = fsel(c0d + bc < NCH, ddacc[bh * 4 + bc], 0.0)
                    cute.autovec_copy(
                        vd4,
                        cute.make_tensor(
                            sptr(mG2dD, row_cd + Int64(hh * CD_ + c0d), Float32, 16),
                            cute.make_layout(4),
                        ),
                    )
            if lane < HL_:
                zd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                zd4.fill(0.0)
                cute.autovec_copy(
                    zd4,
                    cute.make_tensor(
                        sptr(mG2dD, row_cd + Int64(lane * CD_ + 20), Float32, 16),
                        cute.make_layout(4),
                    ),
                )
        else:
            for bh in cutlass.range_constexpr(DD_BH):
                for bc in cutlass.range_constexpr(DD_BC):
                    hh = h0d + bh
                    cc = c0d + bc
                    if hh < HL_ and cc < NCH:
                        st(mG2dD, row_cd + Int64(hh * CD_ + cc), ddacc[bh * DD_BC + bc])
            for m in cutlass.range_constexpr(LB_ZPM):
                fidx = lane + 32 * m
                if fidx < HL_ * (CD_ - NCH):
                    hh = fidx // (CD_ - NCH)
                    cc = fidx - hh * (CD_ - NCH) + NCH
                    st(mG2dD, row_cd + Int64(hh * CD_ + cc), Float32(0.0))
    if tidx == 0:
        pav = s_pa[0, 0] + s_pa[0, 1] + s_pa[0, 2] + s_pa[0, 3]
        cute.arch.atomic_add(mG2par.iterator + p64 * Int64(6), pav)
    if cutlass.const_expr(want_params):
        if tidx > 0 and tidx < 3:
            pav = s_pa[tidx, 0] + s_pa[tidx, 1] + s_pa[tidx, 2] + s_pa[tidx, 3]
            cute.arch.atomic_add(mG2par.iterator + (p64 * Int64(6) + Int64(tidx)), pav)
    # In a merged call this launch is already stream-ordered after every dense-position atomic.  Reuse its resident
    # CTAs for the once-rounded fp64 -> fp32 store and avoid a separate tiny tail kernel.  Split calls leave this off
    # because their dense attention intentionally follows list backward.
    if finalize_pos != Int32(0):
        # every finalizing thread waits for the predecessor grid itself: a CTA whose rows hold no candidate slot never
        # reaches the slot loop's wait, and its slice of the fp64 accumulator must be complete before the rounding
        cute.arch.griddepcontrol_wait()
        _, nby_, _ = cute.arch.grid_dim()
        for t_ in cutlass.range(bx * 128 + tidx, N * 3, nby_ * 128):
            o_ = p64 * Int64(N) * Int64(3) + Int64(t_)
            st(mG2pos, o_, Float32(ld(mG2pos64, o_)))
    cute.arch.griddepcontrol_wait()  # PDL transitivity (install patch): every CTA joins the programmatic predecessor at the very end


# ----------------------------------------------------------------------------------------------- fp64 g2_pos accumulator
POS64_THREADS = 256


@cute.kernel
def k_pos64_store(mAmask: cute.Tensor, mG2pos64: cute.Tensor, mG2pos: cute.Tensor, N: Int32):
    """Round the completed fp64 accumulator once to fp32 and explicitly zero padding atoms."""
    # PDL launch: the dependency wait (the dense launch, which completes after list backward) precedes every read
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    bx, p, _ = cute.arch.block_idx()
    j = bx * POS64_THREADS + tidx
    if j < N:
        p64 = Int64(p)
        N64 = Int64(N)
        j64 = Int64(j)
        live = ld(mAmask, p64 * N64 + j64) != Int32(0)
        ob = (p64 * N64 + j64) * Int64(3)
        for d in cutlass.range_constexpr(3):
            val = Float32(ld(mG2pos64, ob + Int64(d)))
            st(mG2pos, ob + Int64(d), fsel(live, val, Float32(0.0)))


# ----------------------------------------------------------------------------------------------- varhead smem budget
def _vh_smem_bytes(allocs):
    """Bytes of a SmemAllocator sequence [(bytes, byte_alignment), ...] from offset 0 (pure Python)."""
    off = 0
    for nbytes, align in allocs:
        off = -(-off // align) * align + nbytes
    return off


_VH_SMEM_LIMIT = 232448
if not (BM2 * LDR * 4 >= 2 * MAXB + 3):
    raise AssertionError("k_attnL32: the min / max tables alias the raw score tile")
_VH_F32, _VH_I32, _VH_BF16 = 4, 4, 2
# Launched attention kernels are k_attnL32 / k_attn4_32; retain the old entries for their still-defined kernels.
# k_gwc = k_gw2's smem (the bf16 cotangent-copy branch allocates none).  Strided layouts count their cosize.
_VH_SMEM_BYTES = {
    "k_gwc": _vh_smem_bytes(
        [
            (0, 16),  # gq is register-resident
            (HL_ * NB_ * 4 * _VH_F32, 16),  # s_dgq
            (((GST + 1) * SBG * 4 - 1) * _VH_F32, 16),  # s_st
            (3 * SBG * 4 * _VH_I32, 16),  # s_si
            (2 * SBG * 4 * _VH_F32, 16),  # s_tp (smooth: t, t' per slot)
            (((2 * HL_ + 1) * SBG * 4 - 1) * _VH_F32, 16),
        ]
    ),  # s_ys (smooth: sat(s) duals)
    "k_attnL": _vh_smem_bytes(
        [(BM * LDB * _VH_BF16, 128)] * 3
        + [(2 * BN * LDB * _VH_BF16, 128)] * 4
        + [(BM * LDE * _VH_BF16, 128)] * 6
        + [
            (BM * LDR * 4 * _VH_F32, 16),
            (BM * 4 * _VH_F32, 16),
            (MAXT * 4 * _VH_I32, 16),
            (BM * _VH_I32, 16),
            (MAXT * _VH_I32, 16),
            ((MAXT + 4) * _VH_I32, 16),
        ]
    ),
    "k_attnL32": _vh_smem_bytes(
        [(BM2 * LDB * _VH_BF16, 128)] * 3
        + [(BN * DH_ * _VH_BF16, 128)] * (6 if LIST_DDV_LO2 else 5)
        + [(BM2 * LDE * _VH_BF16, 128)] * 14
        + [
            (BM2 * 4 * _VH_F32, 16),
            (4 * _VH_I32, 16),
            (BM2 * _VH_I32, 16),
            (PMAP_N, 16),
            (BM2 * _VH_I32, 16),
        ]
    ),
    "k_attn4": _vh_smem_bytes(
        [(BM * LDB * _VH_BF16, 128)] * 3
        + [(2 * BN * LDB * _VH_BF16, 128)] * 4
        + [(BM * LDE * _VH_BF16, 128)] * 4
        + [(8 * _VH_BF16, 128)] * 2
        + [(_VH_F32, 16)] * 4
        + [(_VH_I32, 16)]
        + [(BM * 8 * _VH_F32, 16)] * 2
        + [(2 * BN * _VH_I32, 16)] * 2
        + [(6 * BN * _VH_F32, 16)] * 2
        + [
            ((BM + BN) * 4 * 4 * _VH_F32, 16),
            (MAXT * 4 * _VH_I32, 16),
            (BM * _VH_I32, 16),
            (BM * _VH_I32, 16),
            (MAXT * _VH_I32, 16),
            ((MAXT + 4) * _VH_I32, 16),
        ]
    ),
    "k_attn4_32": _vh_smem_bytes(
        [(BM2 * LDB * _VH_BF16, 128)] * 3
        + [(BN * LDB * _VH_BF16, 128)] * 6
        + [(BM2 * LDE * _VH_BF16, 128)] * 7
        + [(_VH_F32, 16)] * 4
        + [(_VH_I32, 16)]
        + [(BM2 * 8 * _VH_F32, 16)] * 2
        + [(2 * BN * _VH_I32, 16)] * 2
        + [(6 * BN * _VH_F32, 16)] * 2
        + [
            ((BM2 + BN) * 4 * 4 * _VH_F32, 16),
            (3 * (NTH2 // 32) * _VH_F32, 16),
            (_VH_I32, 16),
            (_VH_I32, 16),
            (_VH_I32, 16),
            ((MAXT + 4) * _VH_I32, 16),
        ]
    ),
    "k_lbwd2": _vh_smem_bytes(
        [
            (HL_ * NB_ * 4 * _VH_BF16, 16),
            (HL_ * NB_ * 4 * _VH_F32, 16),  # s_gq (bf16), s_dgq
            (HL_ * 20 * 4 * _VH_F32, 16),  # s_dd
            (((SPS2 + 1) * SB * 4 - 1) * _VH_F32, 16),  # s_st
            (5 * SB * 4 * _VH_I32, 16),
            (3 * 4 * _VH_F32, 16),
        ]
    ),  # s_si, s_pa
}
if not (all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values())):
    raise AssertionError(("varhead: static smem over budget", _VH_SMEM_BYTES))
if not (2 * (_VH_SMEM_BYTES["k_attnL32"] + 1024) <= 233472):
    raise AssertionError("k_attnL32 two-CTA SMEM budget")
if not (2 * (_VH_SMEM_BYTES["k_attn4_32"] + 1024) <= 233472):
    raise AssertionError("k_attn4_32 two-CTA SMEM budget")
# k_lbwd2 holds 2 CTAs / SM at every supported geometry (bf16 s_gq, slim stash; 1 KB reserved per CTA + alignment)
if not (2 * (_VH_SMEM_BYTES["k_lbwd2"] + 1024 + 512) <= 233472):
    raise AssertionError(("k_lbwd2 2 CTAs / SM", _VH_SMEM_BYTES["k_lbwd2"]))
# TODO-VERIFY(varhead): k_lbwd2 holds 2 CTAs / SM up to HL = 12 (111664 B at HL = 12) but only 1 at HL = 16
# (129328 B): 4 warps per SM -- check its time at (32, 16); the fp32 s_gq / s_dgq copies (2048 HL B) and the
# (SPS2 + 1) x 32-slot stash are the HL-dependent parts.


# ----------------------------------------------------------------------------------------------- host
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
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mDD: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDDgq: cute.Tensor,
    mDDgk: cute.Tensor,
    mDDpar: cute.Tensor,
    mDDnd: cute.Tensor,
    mDDpos: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2gq: cute.Tensor,
    mG2gk: cute.Tensor,
    mG2par: cute.Tensor,
    mG2nd: cute.Tensor,
    mG2pos: cute.Tensor,
    mG2go: cute.Tensor,
    mG2dD: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPst: cute.Tensor,
    mRec1: cute.Tensor,
    mRecB: cute.Tensor,
    mRec2: cute.Tensor,
    mWst: cute.Tensor,
    mCmp: cute.Tensor,
    mNc: cute.Tensor,
    mCmb: cute.Tensor,
    mKdb: cute.Tensor,
    mVdb: cute.Tensor,
    mBlk: cute.Tensor,
    mKblk: cute.Tensor,
    mKbor: cute.Tensor,
    mWin: cute.Tensor,
    mWinD: cute.Tensor,
    mG2pos64: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    rb: Int32,
    nrc: Int32,
    do_cvt: Int32,
    PC: Int32,
    C: Int32,
    gk: Int32,
    lbk: Int32,
    split: Int32,
    rows_one_wave: Int32,
    lb_var_min_ctas: Int32,
    scale: Float32,
    lc: Float32,
    cub: Float32,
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
    stream: cuda.CUstream,
    want_params: cutlass.Constexpr[bool],
):
    """One ROW CHUNK [rb, rb + nrc) of the call's NR rows (every pack), N columns; the first chunk (rb == 0,
    do_cvt == 1) also zero-inits the column-sized reduction targets and converts dd_k / dd_v to bf16.  Four
    stream-ordered launches, no PDL (rule 23: every stage starts after its predecessor completed)."""
    nrbg = (nrc * gk + 3) // 4
    flat = N <= CVT_FLAT_N_MAX
    hgrp = isel(flat, H_, 1)
    segcols = isel(flat, N, cutlass.min(N, CVT_COL_SEG))
    nseg = isel(flat, 1, (N + CVT_COL_SEG - 1) // CVT_COL_SEG)
    n8unit = hgrp * segcols * (DH_ // 8)
    # Low-pack calls need enough conversion CTAs to fill the chip; large-pack calls favor fewer, longer CTAs so the
    # conversion prefix does not occupy extra waves ahead of the gate.  The chunk boundary does not change conversion
    # arithmetic: every element is independently rounded to the same bf16 planes.
    nchunk = isel(P * nrc <= rows_one_wave, (n8unit + 4095) // 4096, (n8unit + 8191) // 8192)
    nunits = ((H_ + hgrp - 1) // hgrp) * nseg
    ncv = nunits * nchunk * do_cvt + (Int32(1) - do_cvt)
    nbx = (
        (nrc + BM2 - 1) // BM2 + BLK_EXTRA
    )  # bounded sample-aligned row blocks; blk_scan keeps the exact tile fallback
    k_gwc(
        mGq,
        mGk,
        mDDgq,
        mDDgk,
        mDisp,
        mDist,
        mCol,
        mDDnd,
        mPar,
        mDDpar,
        mHm,
        mDD,
        mNpair,
        mPcol,
        mPst,
        mWst,
        mCmp,
        mNc,
        mCmb,
        mRec1,
        mRecB,
        mG2k,
        mG2v,
        mG2nd,
        mG2gk,
        mG2pos,
        mG2pos64,
        mG2par,
        N,
        NR,
        row0,
        rb,
        nrc,
        PC,
        C,
        lc,
        cub,
        sgq_p,
        sgq_n,
        sgq_h,
        sgk_p,
        sgk_n,
        sgk_h,
        mDk,
        mDv,
        mKdb,
        mVdb,
        nrbg,
        ncv,
        nchunk,
        hgrp,
        nseg,
        segcols,
        mSid,
        mBlk,
        nbx,
        do_cvt,
        mKblk,
        mKbor,
        gk,
    ).launch(grid=(nrbg + ncv, P, 1), block=(GW_THREADS, 1, 1), stream=stream, use_pdl=False)
    ndx = (nrc + BM2 - 1) // BM2
    k_win(
        mAmask,
        mSid,
        mNpair,
        mPcol,
        mBlk,
        mWin,
        mHm,
        mWinD,
        N,
        NR,
        nrc,
        row0,
        rb,
        PC,
        mPos,
        mPar,
        mNc,
        mKbor,
        mDist,
        mCol,
        C,
        lc,
        rows_one_wave,
        lb_var_min_ctas,
    ).launch(grid=(nbx, P, 3 if LB_SORT else 2), block=(NTH2, 1, 1), stream=stream, use_pdl=True)
    dfirst = isel(P * nrc > rows_one_wave, Int32(1), Int32(0))
    lbg = isel(lbk == LB_VAR, Int32(2), lbk)
    if split != 0:
        # On a sufficiently full list grid, keep each phase homogeneous: list attention feeds list backward,
        # then dense attention fills the backward tail.  PDL overlaps only grid setup/prologues; stream order
        # remains the correctness dependency and both attention launches use k_attnM's identical bodies.
        if nbx * P <= LPT_NPB:
            # globally longest-first list deal (k_attnG's histogram / rank search over list items only)
            k_attnG(
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDDpos,
                mPar,
                mDDpar,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                mG2pos64,
                mG2par,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                ndx,
                mWin,
                mWinD,
                want_params,
                True,
            ).launch(
                grid=(nbx, HL_, P),
                block=(NTH2, 1, 1),
                stream=stream,
                min_blocks_per_mp=ATT_MINB,
                use_pdl=True,
            )
        else:
            k_attnM_list(
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDDpos,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                mWin,
            ).launch(
                grid=(nbx, HL_, P),
                block=(NTH2, 1, 1),
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=2,
            )
        k_lbwd2(
            mGq,
            mGk,
            mDDgq,
            mDDgk,
            mDisp,
            mDist,
            mCol,
            mDDnd,
            mPar,
            mDDpar,
            mHm,
            mDD,
            mNpair,
            mPst,
            mRec1,
            mRecB,
            mRec2,
            mG2gq,
            mG2gk,
            mG2nd,
            mG2par,
            mG2dD,
            mCmp,
            mWst,
            mNc,
            mCmb,
            N,
            NR,
            rb,
            nrc,
            PC,
            C,
            lc,
            cub,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            mKbor,
            lbk,
            mG2pos64,
            mG2pos,
            Int32(0),
            want_params,
        ).launch(grid=(P, (nrc * lbg + 3) // 4, 1), block=(128, 1, 1), stream=stream, use_pdl=True)
        k_attnM_dense(
            mQ,
            mK,
            mV,
            mGo,
            mDq,
            mDv,
            mKdb,
            mVdb,
            mLse,
            mHm,
            mAmask,
            mSid,
            mPos,
            mDDpos,
            mPar,
            mDDpar,
            mNpair,
            mPcol,
            mBlk,
            mKblk,
            mKbor,
            mRec1,
            mRec2,
            mG2q,
            mG2k,
            mG2v,
            mG2go,
            mG2pos64,
            mG2par,
            N,
            NR,
            row0,
            rb,
            nrc,
            PC,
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
            ndx,
            mWin,
            mWinD,
            dfirst,
            2,
            want_params,
        ).launch(
            grid=(nbx, H_ - HL_, P),
            block=(NTH2, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
        )
    else:
        if nbx * P <= LPT_NPB:
            k_attnG(
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDDpos,
                mPar,
                mDDpar,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                mG2pos64,
                mG2par,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                ndx,
                mWin,
                mWinD,
                want_params,
                False,
            ).launch(
                grid=(nbx, H_, P),
                block=(NTH2, 1, 1),
                stream=stream,
                min_blocks_per_mp=ATT_MINB,
                use_pdl=True,
            )
        elif dfirst != Int32(0):
            k_attnM(
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDDpos,
                mPar,
                mDDpar,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                mG2pos64,
                mG2par,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                ndx,
                mWin,
                mWinD,
                dfirst,
                3,
                want_params,
            ).launch(grid=(nbx, H_, P), block=(NTH2, 1, 1), stream=stream, use_pdl=True)
        else:
            k_attnM(
                mQ,
                mK,
                mV,
                mGo,
                mDq,
                mDv,
                mKdb,
                mVdb,
                mLse,
                mHm,
                mAmask,
                mSid,
                mPos,
                mDDpos,
                mPar,
                mDDpar,
                mNpair,
                mPcol,
                mBlk,
                mKblk,
                mKbor,
                mRec1,
                mRec2,
                mG2q,
                mG2k,
                mG2v,
                mG2go,
                mG2pos64,
                mG2par,
                N,
                NR,
                row0,
                rb,
                nrc,
                PC,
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
                ndx,
                mWin,
                mWinD,
                dfirst,
                0,
                want_params,
            ).launch(grid=(nbx, H_, P), block=(NTH2, 1, 1), stream=stream, use_pdl=True)
        k_lbwd2(
            mGq,
            mGk,
            mDDgq,
            mDDgk,
            mDisp,
            mDist,
            mCol,
            mDDnd,
            mPar,
            mDDpar,
            mHm,
            mDD,
            mNpair,
            mPst,
            mRec1,
            mRecB,
            mRec2,
            mG2gq,
            mG2gk,
            mG2nd,
            mG2par,
            mG2dD,
            mCmp,
            mWst,
            mNc,
            mCmb,
            N,
            NR,
            rb,
            nrc,
            PC,
            C,
            lc,
            cub,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            mKbor,
            lbk,
            mG2pos64,
            mG2pos,
            isel(rb + nrc == NR, Int32(1), Int32(0)),
            want_params,
        ).launch(grid=(P, (nrc * lbg + 3) // 4, 1), block=(128, 1, 1), stream=stream, use_pdl=True)
    if split != 0 and rb + nrc == NR:
        k_pos64_store(mAmask, mG2pos64, mG2pos, N).launch(
            grid=((N + POS64_THREADS - 1) // POS64_THREADS, P, 1),
            block=(POS64_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )


# ----------------------------------------------------------------------------------------------- python entry
_COMPILED = {}
_DTS = [
    BFloat16,
    BFloat16,
    BFloat16,
    Float32,
    Float32,
    Int32,
    BFloat16,
    BFloat16,
    Float32,
    Int32,
    Int32,
    Float32,
    Float32,
    Float32,
    BFloat16,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int32,
    Int32,
    Int32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int32,
    Int32,
    Int32,
    BFloat16,
    BFloat16,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Float64,
]


def _fake(dtype, align=4):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _get_compiled(want_params):
    want_params = bool(want_params)
    fn = _COMPILED.get(want_params)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, 8 if d is Float64 else 4) for d in _DTS]
        fn = cute.compile(
            host,
            *fakes,
            *([Int32(1)] * 14),
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            *([Int64(8)] * 18),
            make_fake_stream(),
            want_params,
            options="--enable-tvm-ffi",
        )
        _COMPILED[want_params] = fn
    return fn


_MAXE = (1 << 31) - 1
# per-call workspace bound (bytes): the pair records / per-image stash of ONE ROW CHUNK (all packs); the rows of a call
# are processed in chunks of nrc rows so that the workspace never scales with NR x min(N, C) beyond this bound
# (every chunk re-launches the four stages: keep the bound large enough that production calls run in one chunk)
WS_BUDGET = (
    20 << 30
)  # 20 GiB: the P58 x H32 and P4 x N4100 rows run in ONE row chunk (4 launches, no padded tail chunk)


def _flat(t):
    return t.as_strided((min(t.numel(), _MAXE),), (1,))


def _strided(t):
    st_ = t.stride()
    if st_[-1] != 1:
        raise ValueError("last dim must be unit-stride")
    # a size-1 dim's stride is never used, so it is exempt
    if any((s_ % 8) != 0 or s_ < 0 for sz, s_ in zip(t.shape[:-1], st_[:-1]) if sz > 1) or (
        t.data_ptr() & 15
    ):
        raise ValueError(
            "strided bf16 operands need 16-byte aligned rows (strides multiple of 8 elements)"
        )
    span = 1 + sum((sz - 1) * s_ for sz, s_ in zip(t.shape, st_)) if t.numel() else 1
    return t.as_strided((min(span, _MAXE),), (1,)), st_[:-1]


def _contig(t):
    if not t.is_contiguous():
        raise ValueError("expected a contiguous tensor")
    return _flat(t)


def _check(name, t, dtype, shape):
    if tuple(t.shape) != tuple(shape) or t.dtype != dtype:
        raise ValueError(f"{name}: expected {dtype} {tuple(shape)}, got {t.dtype} {tuple(t.shape)}")


@_varhead_entry
def _run_one(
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
    dd_q,
    dd_k,
    dd_v,
    dd_gq,
    dd_gk,
    dd_params,
    dd_nbr_disp,
    dd_pos,
    g2_q,
    g2_k,
    g2_v,
    g2_gq,
    g2_gk,
    g2_params,
    g2_nbr_disp,
    g2_pos,
    g2_go,
    g2_dD,
):
    P, H, NR, Dh = (int(x) for x in q.shape)
    N = int(k.shape[2])
    C = varhead_check_c(nbr_dist.shape[2])
    r0 = int(row0)
    if H != H_ or Dh != DH_ or gq.shape[2] != HL_ or gq.shape[3] != NB_ or dD.shape[3] != CD_:
        raise ValueError("fixed-axis shape mismatch")
    if r0 < 0 or r0 + NR > N:
        raise ValueError(f"rows [{r0}, {r0 + NR}) outside the {N} columns")
    f32, i32 = torch.float32, torch.int32
    _check("k", k, torch.bfloat16, (P, H, N, Dh))
    _check("v", v, torch.bfloat16, (P, H, N, Dh))
    _check("gk", gk, torch.bfloat16, (P, N, HL_, NB_))
    _check("go", go, torch.bfloat16, (P, NR, H, Dh))
    for name, t, shp in (
        ("nbr_disp", nbr_disp, (P, NR, C, 3)),
        ("nbr_dist", nbr_dist, (P, NR, C)),
        ("pos", pos, (P, N, 3)),
        ("head_mask", head_mask, (P, NR, H)),
        ("lse", lse, (P, H, NR)),
        ("dD", dD, (P, NR, HL_, CD_)),
        ("dd_q", dd_q, (P, H, NR, Dh)),
        ("dd_k", dd_k, (P, H, N, Dh)),
        ("dd_v", dd_v, (P, H, N, Dh)),
        ("dd_gq", dd_gq, (P, NR, HL_, NB_)),
        ("dd_gk", dd_gk, (P, N, HL_, NB_)),
        ("dd_params", dd_params, (P, 2, 3)),
        ("dd_nbr_disp", dd_nbr_disp, (P, NR, C, 3)),
        ("dd_pos", dd_pos, (P, N, 3)),
        ("g2_q", g2_q, (P, H, NR, Dh)),
        ("g2_k", g2_k, (P, H, N, Dh)),
        ("g2_v", g2_v, (P, H, N, Dh)),
        ("g2_gq", g2_gq, (P, NR, HL_, NB_)),
        ("g2_gk", g2_gk, (P, N, HL_, NB_)),
        ("g2_params", g2_params, (P, 2, 3)),
        ("g2_nbr_disp", g2_nbr_disp, (P, NR, C, 3)),
        ("g2_pos", g2_pos, (P, N, 3)),
        ("g2_go", g2_go, (P, NR, H, Dh)),
        ("g2_dD", g2_dD, (P, NR, HL_, CD_)),
    ):
        _check(name, t, f32, shp)
    for name, t, shp in (
        ("nbr_col", nbr_col, (P, NR, C)),
        ("amask", amask, (P, N)),
        ("sid", sid, (P, N)),
    ):
        _check(name, t, i32, shp)
    if P == 0 or N == 0 or NR == 0:
        return
    dev = q.device
    num_sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    rows_one_wave = num_sms * 8
    lb_var_min_ctas = (num_sms * 14) // 5
    attn_split_min_ctas = lb_var_min_ctas
    PC = min(N, C)
    if params.numel() != 8 or params.dtype != f32:
        raise ValueError("params: expected the untailed (2, 4) fp32 table")
    # workspace bytes per row of a chunk (all packs share the chunk's row range); smooth: rec1 / rec2 / wst carry a
    # second plane each
    b_row = 4 * (HL_ * PC * 20 + C * HL_ * 4 + 2 * C + PC + 2)
    nrc = NR
    # rows per pack of one chunk: the byte budget, and every doubled workspace (rec1 / rec2: 8 HL PC, wst: 4 C HL
    # floats per row) below 2^31 - 1 elements
    rows_cap = min(WS_BUDGET // b_row, _MAXE // max(8 * HL_ * PC, 4 * C * HL_)) // P
    if NR > rows_cap:
        nrc = max(32, min(NR, (rows_cap // 32) * 32))
    npair = torch.empty(P * nrc, dtype=i32, device=dev)
    pcol = torch.empty(P * nrc * PC, dtype=i32, device=dev)
    pst = torch.empty(16, dtype=i32, device=dev)
    # second planes (smooth): rec1 (T, T', true log-W tangent, +-ties), rec2 (x, x', F, F'), wst (sat(s) duals); the
    # kernels place plane 2 at P HL nrc PC 4 / P nrc C HL 2 elements (the geometry, not the tensor size)
    rec1 = torch.empty(2 * P * HL_ * nrc * PC * 4, dtype=f32, device=dev)
    recb = torch.empty(P * HL_ * nrc * PC * 4, dtype=f32, device=dev)
    rec2 = torch.empty(2 * P * HL_ * nrc * PC * 4, dtype=f32, device=dev)
    wst = torch.empty(2 * P * nrc * C * HL_ * 2, dtype=f32, device=dev)
    if max(rec1.numel(), rec2.numel(), wst.numel()) > _MAXE:
        raise RuntimeError(
            "list_attention_double_backward: a doubled workspace passes 2^31 - 1 elements (WS_BUDGET keeps a "
            "row chunk below it; a call this large needs a smaller budget)"
        )
    cmp = torch.empty(P * nrc * C, dtype=i32, device=dev)
    nc = torch.empty(P * nrc, dtype=i32, device=dev)
    cmb = torch.empty(P * nrc * C, dtype=i32, device=dev)
    kdb = torch.empty(P * H_ * N * DH_, dtype=torch.bfloat16, device=dev)
    vdb = torch.empty(
        3 * P * H_ * N * DH_, dtype=torch.bfloat16, device=dev
    )  # dd_v: bf16 hi + two residual planes
    blk = torch.empty(P * (nrc + 2), dtype=i32, device=dev)
    kblk = torch.empty(P * (N + 2), dtype=i32, device=dev)
    kbor = torch.empty(P * N + P, dtype=i32, device=dev)
    # list key windows per (pack, row block): MAXB + 1 entries each (k_win -> list CTAs)
    win = torch.empty(P * ((nrc + BM2 - 1) // BM2 + BLK_EXTRA) * (MAXB + 1), dtype=i32, device=dev)
    wind = torch.empty(P * ((nrc + BM2 - 1) // BM2 + BLK_EXTRA) * (MAXT + 1), dtype=i32, device=dev)
    g2pos64 = torch.empty(P * N * 3, dtype=torch.float64, device=dev)
    fq, (sq_p, sq_h, sq_n) = _strided(q)
    fk, (sk_p, sk_h, sk_n) = _strided(k)
    fv, (sv_p, sv_h, sv_n) = _strided(v)
    fgo, (sgo_p, sgo_n, sgo_h) = _strided(go)
    fgq, (sgq_p, sgq_n, sgq_h) = _strided(gq)
    fgk, (sgk_p, sgk_n, sgk_h) = _strided(gk)
    c = _contig
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    fn = _get_compiled(bool(want_params))
    tens = (
        fq,
        fk,
        fv,
        c(nbr_disp),
        c(nbr_dist),
        c(nbr_col),
        fgq,
        fgk,
        c(pos),
        c(amask),
        c(sid),
        c(params),
        c(head_mask),
        c(lse),
        fgo,
        c(dD),
        c(dd_q),
        c(dd_k),
        c(dd_v),
        c(dd_gq),
        c(dd_gk),
        c(dd_params),
        c(dd_nbr_disp),
        c(dd_pos),
        c(g2_q),
        c(g2_k),
        c(g2_v),
        c(g2_gq),
        c(g2_gk),
        c(g2_params),
        c(g2_nbr_disp),
        c(g2_pos),
        c(g2_go),
        c(g2_dD),
        npair,
        pcol,
        pst,
        rec1,
        recb,
        rec2,
        wst,
        cmp,
        nc,
        cmb,
        _flat(kdb),
        _flat(vdb),
        blk,
        kblk,
        kbor,
        win,
        wind,
        g2pos64,
    )
    strides = (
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
    )
    for rb in range(0, NR, nrc):
        rows = P * min(nrc, NR - rb)
        # gate warps per row: 4 while the rows fit about two gate waves (latency), else 2 (throughput); the warp
        # slices are pair-aligned, so every pair's arithmetic and record are the same at either count
        gk = (4 if rows <= rows_one_wave else 2) if GATE_DIRECT else 1
        if not (4 % gk == 0):
            raise AssertionError("a row's gate warps must share one 4-warp CTA (named row barrier)")
        lbk = 2 if rows <= rows_one_wave else 1
        if lbk == 2 and LB_SORT and nrc <= ORD_CAP and P * ((nrc * 2 + 3) // 4) >= lb_var_min_ctas:
            lbk = LB_VAR
        nrc_ = min(nrc, NR - rb)
        nbx_ = (nrc_ + BM2 - 1) // BM2 + BLK_EXTRA
        # Split only the filled low-pack regime: P3 gains from homogeneous waves, whereas P16 already
        # saturates the merged grid and pays for the extra launch.
        split = 1 if nbx_ * HL_ * P >= attn_split_min_ctas and rows <= rows_one_wave else 0
        fn(
            *tens,
            P,
            N,
            NR,
            r0,
            rb,
            nrc_,
            1 if rb == 0 and not GATE_TAIL_CVT else 0,
            PC,
            C,
            gk,
            lbk,
            split,
            rows_one_wave,
            lb_var_min_ctas,
            float(scale),
            float(list_cutoff),
            float(dv_cubic_scale),
            *strides,
            stream,
        )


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
    dd_q,
    dd_k,
    dd_v,
    dd_gq,
    dd_gk,
    dd_params,
    dd_nbr_disp,
    dd_pos,
    gen_code,
    g2_v,
    g2_gq,
    g2_gk,
    g2_go,
    g2_dD,
    g2_params,
    g2_nbr_disp,
    g2_pos,
    g2_q,
    g2_k,
):
    """Problem DPS order; ``gen_code`` is a generator audit input, not an arithmetic operand."""
    return _run_one(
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
        dd_q,
        dd_k,
        dd_v,
        dd_gq,
        dd_gk,
        dd_params,
        dd_nbr_disp,
        dd_pos,
        g2_q,
        g2_k,
        g2_v,
        g2_gq,
        g2_gk,
        g2_params,
        g2_nbr_disp,
        g2_pos,
        g2_go,
        g2_dD,
    )
