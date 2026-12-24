# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List attention double backward (the VJP of the full backward) in CuTe DSL at six_term precision for sm_100.

The double backward is the Hessian-vector product of the first-order loss L1 = <go, o> + <dD, D>: every second-order
output is the TANGENT of the corresponding first-order quantity when the primal inputs move along the second cotangents
(dd_q, dd_k, dd_v, dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos), and g2_go / g2_dD are the tangents of hm o / hm D.
The kernels therefore evaluate the first-order backward on DUAL numbers (value, tangent) -- forward mode over the
reverse pass -- in fp32, and keep the tangent parts.  Oracle semantics kept exactly: the pair value enters dD . g as
bf16 (straight-through tangent), and dd_q / dd_k / dd_v reach the graph through the bf16 casts of dq / dk / dv (the
oracle's autograd rounds the cotangent of a bf16 tensor to bf16), so they are rounded to bf16 on load (bf16 keeps the
fp32 exponent range: no scaling issue at any cotangent magnitude).

Launches (stream ordered, no cross-CTA waits; workspaces written by an earlier launch before they are read):
  zero      zero-init of the reduction targets (g2_gk, g2_pos, g2_params) and of g2_nbr_disp.
  gate      warp per row: the row's image list grouped into pairs (consecutive slots of one column); lane per pair:
            per list head the dual pair statistics W = sum w (value, tangent), bias tangent, e = dD.g and its tangent.
  attn      CTA per (head, pack), 32x32 tiles: sweep 1 = row statistics (sum p Sdot, Delta, Delta dot), sweep 2 =
            p, pdot, dS, dSdot per pair -> g2_q / g2_go (rows), g2_k / g2_v (columns, owned by the CTA), list pair
            records (p, pdot, dS, dSdot), dense-group geometry (g2_pos, g2_params[1]).
  list bwd  warp per row: lane per slot -- the slot's dual geometry, per head the gate weight, t_L and its tangent,
            the geometry gradient's tangent (g2_nbr_disp), g2_params[0]; lanes over basis channels -- g2_gq (row) and
            g2_gk (column vector reductions), g2_dD.
"""

# --- smooth attention cutoff (varhead re-exec support, not cutoff code) -------------------------------------------------
# _varhead_module re-executes this file for H != 24 at CALL time, when the registry no longer has kernel/ on sys.path:
# the sibling import below then failed (H 8 / 32). Put this file's directory on sys.path for the two
# imports (only if absent; removed again right after).
import os as _cm_vh_os  # noqa: E401, E402
import sys as _cm_vh_sys

_cm_vh_dir = _cm_vh_os.path.dirname(_cm_vh_os.path.abspath(__file__))
_cm_vh_cdir = _cm_vh_os.path.join(
    _cm_vh_os.path.dirname(_cm_vh_os.path.dirname(_cm_vh_dir)),
    "common",
    _cm_vh_os.path.basename(_cm_vh_dir),
)  # contract.py lives in _kernels/common/<op>/
_cm_vh_add = _cm_vh_dir not in _cm_vh_sys.path
if _cm_vh_add:
    _cm_vh_sys.path.insert(0, _cm_vh_dir)
    _cm_vh_sys.path.insert(0, _cm_vh_cdir)
# --- end smooth attention cutoff (varhead re-exec support) -------------------------------------------------------------
from contract import LIST_OUT_ARGS_DBL_BWD as _OUT_ARGS  # noqa: E402, F401
from contract import LIST_PACK_ARGS_DBL_BWD as _PACK_ARGS  # noqa: E402, F401
from contract import check_list_dbl_bwd_rect as _contract_check_list_dbl_bwd  # noqa: E402
from contract import pack_chunk as _pack_chunk  # noqa: E402, F401
from contract import run_in_pack_chunks as _run_in_pack_chunks  # noqa: E402, F401

# --- smooth attention cutoff (varhead re-exec support, not cutoff code) -------------------------------------------------
if _cm_vh_add and _cm_vh_dir in _cm_vh_sys.path:
    _cm_vh_sys.path.remove(_cm_vh_dir)
    if _cm_vh_cdir in _cm_vh_sys.path:
        _cm_vh_sys.path.remove(_cm_vh_cdir)
# --- end smooth attention cutoff (varhead re-exec support) -------------------------------------------------------------
# ------------------------------------------------------------------------- varhead geometry (VARHEAD_DESIGN.md)
# (H_, HL_) are compile-time constants of THIS module instance.  A plain import gives the original (24, 12).
# `run` derives (H, HL) from q.shape[1] / gq.shape[2]; for any other geometry it forwards the call to a private copy
# of this file exec'd with `_VARHEAD_GEOMETRY` preset (`_varhead_module`), so every @cute.jit / @cute.kernel body,
# every derived constant and the compile cache of that copy see the other geometry.  Several geometries can live
# in one process (teacher + student); each copy compiles and caches its own kernels.
import functools as _vh_functools  # noqa: E402
import hashlib as _vh_hashlib  # noqa: E402
import importlib.util as _vh_ilu  # noqa: E402
import os as _vh_os  # noqa: E402
import sys as _vh_sys  # noqa: E402
import threading as _vh_threading  # noqa: E402

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import torch  # noqa: E402
from cutlass import BFloat16, Float32, Int32, Int64  # noqa: E402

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


VARHEAD_C_DEFAULT = 1024
VARHEAD_C_GRANULE = 256  # the zero-fill tails (C * 3 // 128 rows of g2_nbr_disp) and the slot batches want C % 256 == 0


def varhead_check_c(C):
    """The list capacity C (slots per row) is the module's third key: multiples of 256 in [256, 1024]."""
    C = int(C)
    if C % VARHEAD_C_GRANULE != 0 or not (VARHEAD_C_GRANULE <= C <= VARHEAD_C_DEFAULT):
        raise ValueError(
            f"varhead: list capacity C must be a multiple of {VARHEAD_C_GRANULE} in "
            f"[{VARHEAD_C_GRANULE}, {VARHEAD_C_DEFAULT}], got C={C}"
        )
    return C


_VARHEAD_GEOMETRY = globals().get("_VARHEAD_GEOMETRY", (24, 12))
H_, HL_ = varhead_check(_VARHEAD_GEOMETRY[0], _VARHEAD_GEOMETRY[1])
VH_C = varhead_check_c(_VARHEAD_GEOMETRY[2] if len(_VARHEAD_GEOMETRY) > 2 else VARHEAD_C_DEFAULT)
_VH_LOCK = _vh_threading.Lock()


def _varhead_module(H, HL, C=VARHEAD_C_DEFAULT):
    """The module instance compiled for (H, HL): a private exec of this file, registered in sys.modules under a
    name unique to (this file's absolute path, H, HL) so every importer of this file shares one instance."""
    path = _vh_os.path.abspath(__file__)
    stem = _vh_os.path.splitext(_vh_os.path.basename(path))[0]
    tag = _vh_hashlib.sha1(path.encode()).hexdigest()[:10]  # noqa: S324
    name = f"_varhead_{stem}_{tag}_h{H}_hl{HL}" + ("" if C == VARHEAD_C_DEFAULT else f"_c{C}")
    with _VH_LOCK:
        mod = _vh_sys.modules.get(name)
        if mod is None:
            spec = _vh_ilu.spec_from_file_location(name, path)
            mod = _vh_ilu.module_from_spec(spec)
            mod._VARHEAD_GEOMETRY = (H, HL, C)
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
            raise ValueError("varhead: nbr_dist must be (P, N, C)")
        C = varhead_check_c(
            nd.shape[2]
        )  # the list capacity: the list tensors' last dim (shape-derived)
        if (H, HL, C) == (H_, HL_, VH_C):
            return fn(*args, **kwargs)
        return getattr(_varhead_module(H, HL, C), fn.__name__)(*args, **kwargs)

    return wrapper


# ----------------------------------------------------------------------------------------------- end varhead
DH_ = 128
C_ = VH_C  # list capacity: the module's third key (default 1024)
CD_ = 24  # vh:not-head
NB_ = 64
NCH = 19
HARD = -1.0e4
CLAMP = 10.0

# --- soft radial-gate saturation -------------------------------
# RAD_CLAMP_SOFT_KNEE: the soft knee a of the radial-gate saturation (the only clamp of this kernel).
RAD_CLAMP_SOFT_KNEE = 9.0
_GC_A = 9.0  # knee a
_GC_W = 1.0  # c - a
_GC_K = -2.0 * 1.4426950408889634 / _GC_W  # -2 log2(e) / (c - a): exp(-2u) = exp2(_GC_K (|x| - a))


def gate_soft_vg(x):
    """(soft(x), d soft / dx), fp32 (trace-time): one exp2 and one MUFU reciprocal for both."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K), approx=True, ftz=True)
    ep = Float32(1.0) + e
    rep_ = cute.arch.rcp_approx(ep)
    y = Float32(_GC_A) + Float32(_GC_W) * ((Float32(1.0) - e) * rep_)
    g = Float32(4.0) * e * (rep_ * rep_)
    inside = ax <= Float32(_GC_A)
    return fsel(inside, x, fsel(x >= Float32(0.0), y, -y)), fsel(inside, 1.0, g)


# --- end soft radial-gate saturation ---------------------------------------------------------------------------------
# --- smooth attention cutoff ------------------------------------
# The taper t(d) (width delta = params[8], a RUNTIME value the host appends to params:
# cm_params_tail) and the logit cap (knee 8, width 2, limit 10) are the only attention-cutoff contract of this file.
# the marker cutoff_mode's loader checks (note_bundle_loaded / bundle_implements)
ATTN_CUTOFF_SMOOTH = True
CM_DELTA_IDX = 8  # params[8] = delta (the params tail)
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = (
    -2.0 * 1.4426950408889634 / _CM_W
)  # exp(-2 v) = exp2(_CM_K (|x| - knee)), v = (|x| - knee) / width


_CM_TAILS = {}  # (device, delta) -> the device tail [delta, 0 x 7] (cm_params_tail)


def _cm_capturing(t):
    """Whether a CUDA graph capture is underway on the current stream (``t``'s device)."""
    return t.is_cuda and torch.cuda.is_current_stream_capturing()


def cm_params_tail(params):
    """``params`` (2, 4) fp32 -> a fresh flat 16-float buffer ``[params (8), delta, 0 x 7]``: the kernels read the
    RUNTIME taper width at ``params[8]``. ``delta`` = the process attn_cutoff_delta, read on every call.
    CUDA-graph safe: the tail ``[delta, 0 x 7]`` is a device tensor cached per (device, delta), written ONCE outside
    capture; the per-call work is one device-side cat (no host -> device copy, no sync). A delta first seen DURING a
    capture builds an uncached tail with a fill kernel (delta a kernel argument: capture-safe, not cached -- it would
    live in the graph's private pool). Either way a captured graph keeps the delta it was captured with."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    dl = float(_cutoff_mode.attn_cutoff_delta())
    if not dl > 0.0:
        raise ValueError(f"attn_cutoff_delta must be > 0, got {dl}")
    key = (params.device, dl)
    tail = _CM_TAILS.get(key)
    if tail is None:
        tail = torch.zeros(8, dtype=torch.float32, device=params.device)
        tail[:1].fill_(dl)
        if not _cm_capturing(params):
            _CM_TAILS[key] = tail
    return torch.cat((params.reshape(-1).to(torch.float32), tail))


def cut_taper_dual(d, c, rdl):
    """Duals of the taper and its slope at the dual distance d / cutoff c (Dl, trace-time): (t, t'), with tangents
    t' (d.t - c.t) and t'' (d.t - c.t); t'' = -6 (1 - 2 u) / delta^2 inside the ramp, 0 outside (t is C1).  rdl =
    1 / delta (the caller's per-CTA reciprocal of the runtime taper width)."""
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
    """(cap(x), cap'(x), cap''(x)), fp32 (trace-time): cap'' = 0 inside the knee, -sign(x) sech^2 tanh beyond."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K), approx=True, ftz=True)
    ep = Float32(1.0) + e
    rep_ = cute.arch.rcp_approx(
        ep
    )  # one MUFU reciprocal (ep in [1, e^8]) instead of two IEEE divisions
    th = (Float32(1.0) - e) * rep_
    y = Float32(_CM_KNEE) + Float32(_CM_W) * th
    g = Float32(4.0) * e * (rep_ * rep_)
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


def cm_dense_geom(rx, ry, rz, tx, ty, tz, c1, a1, b1, tc1, ta1, tb1, rc1):
    """The dense pair's dual distance and envelope (the dense bias / sweep-1 geometry)."""
    d2 = rx * rx + ry * ry + rz * rz
    dz = d2 > Float32(1e-12)
    d2c = cute.arch.fmax(d2, Float32(1e-30))
    rdn = cute.math.rsqrt(d2c, approx=True, ftz=True)  # one MUFU rsqrt: 1 / d and d = d^2 / d
    dn = sqrt_nr(d2c, rdn)
    d = Dl(fsel(dz, dn, 0.0), fsel(dz, (rx * tx + ry * ty + rz * tz) * rdn, 0.0))
    dsafe = dsel(dz, d, 1.0)
    env, envp, ec, ea, eb, inside = env_dual_fast(
        d, Dl(c1, tc1), Dl(a1, ta1), Dl(b1, tb1), dsafe, rc1, fsel(dz, rdn, 1.0)
    )
    return d, dz, rdn, dsafe, env, envp, ec, ea, eb


@cute.jit
def cm_dense_S(
    valid, S0, Sd0, scale, rx, ry, rz, tx, ty, tz, c1, a1, b1, tc1, ta1, tb1, m1, rc1, dl
):
    """Smooth dense sweep-0 score (dual): t(d) cap(x) + m (1 - env) inside c1, HARD beyond (t = 0 there)."""
    d, dz, rdn, dsafe, env, envp, ec, ea, eb = cm_dense_geom(
        rx, ry, rz, tx, ty, tz, c1, a1, b1, tc1, ta1, tb1, rc1
    )
    eok = valid and env.v > Float32(0.0)
    bias = (1.0 - env) * m1
    tD, _tp = cut_taper_dual(d, Dl(c1, tc1), dl)
    x = S0 * scale
    xd = Sd0 * scale
    cc, cp, _cpp = cut_cap3(x)
    S = fsel(eok, tD.v * cc + bias.v, HARD)
    Sd = fsel(eok, tD.t * cc + tD.v * cp * xd + bias.t, 0.0)
    return S, Sd


@cute.jit
def cm_dense_sweep1(
    valid,
    S0: Float32,
    Sd0: Float32,
    dP0: Float32,
    dPd0: Float32,
    lse: Float32,
    rzn: Float32,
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
):
    """The dense sweep 1 under the smooth contract: z = t cap(x) + m (1 - env); the geometry / c1 cotangents gain
    dS t'(d) cap(x); the returned (ds, dsd) are the q.k-path cotangent dS t cap'(x) and its tangent (they only feed
    the dK / dQ piece products)."""
    d, dz, rdn, dsafe, env, envp, ec, ea, eb = cm_dense_geom(
        rx, ry, rz, tx, ty, tz, c1, a1, b1, tc1, ta1, tb1, rc1
    )
    eok = valid and env.v > Float32(0.0)
    bias = (1.0 - env) * m1
    tD, tpD = cut_taper_dual(d, Dl(c1, tc1), dlt)
    x = S0 * scale
    xd = Sd0 * scale
    cc, cp, cpp = cut_cap3(x)
    S = fsel(eok, tD.v * cc + bias.v, HARD)
    Sd = fsel(eok, tD.t * cc + tD.v * cp * xd + bias.t, 0.0)
    pv = fsel(valid, fexp(S - lse) * rzn, 0.0)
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
    pc2 = fsel(eok, (denv * ec - tcap).t, 0.0)
    pa2 = fsel(eok, (denv * ea).t, 0.0)
    pb2 = fsel(eok, (denv * eb).t, 0.0)
    F = tD.v * cp
    Ft = tD.t * cp + tD.v * cpp * xd
    return pv, pd, ds * F, dsd * F + ds * Ft, gx2, gy2, gz2, pc2, pa2, pb2


# --- end smooth attention cutoff -------------------------------------------------------------------------------------
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
BT = 32  # attention tile (rows = cols)
LDS = 132  # padded smem row stride of a (32, 128) operand tile
MAXT = 384  # max tiles per pack (N <= 12288)
BLK_EXTRA = 2
MAXB = MAXT + BLK_EXTRA  # launch-visible blocks; overflow falls back exactly to fixed 32-row tiles

# ---- varhead derived constants (pure Python of H_ / HL_; VARHEAD_DESIGN.md).  At (24, 12) every value is the
# original literal.
# The gate (k_gw2) and list-backward (k_lbwd2) basis phases split the warp as hp = lane // 16 (head parity) x 4 shells
# x 4 harmonic groups: a lane owns the list heads hh = 2 mh + hp, mh < MH, of its parity.
MH = HL_ // 2  # list heads per head parity (6 at HL = 12)
# k_gw2 phase (b): the second transpose-butterfly stage (offset 4) halves the MH heads, so the writer lanes own K3
K3 = MH // 2  # list heads per writer lane after the butterfly (3 at HL = 12)
assert HL_ % 4 == 0 and K3 >= 1, (  # noqa: S101
    "varhead: the gate butterfly halves the per-parity heads (HL % 4 == 0)"
)
assert 2 * HL_ <= 32, (  # noqa: S101
    "varhead: k_gw2 phase (c) maps lanes to (list head, channel half): 2 * HL <= 32"
)
# Phase (c) uses every lane at the small geometries: G_LPH lanes cooperatively own one head's 19 channels.
G_LPH = {4: 8, 8: 4, 12: 2, 16: 2}[HL_]
G_NU = (NCH + G_LPH - 1) // G_LPH
G_LSH = {2: 1, 4: 2, 8: 3}[G_LPH]
assert G_LPH * HL_ <= 32  # noqa: S101
# k_gwc launch bound: 3 CTAs / SM was tuned for HL = 12, where the gate's one-slot gk / dd_gk
# lookahead holds 16 MH = 96 floats per lane; at HL = 16 it holds 128, so the bound drops to 2 CTAs / SM
# (spill-free at these bounds with the packed-bf16 gk lookahead)
GATE_DIRECT = True
# k_gw2_direct slot loops (phases b / c) unrolled by 2 where the register file has room (HL = 4); 0 = no unroll
G_UNR = 2 if HL_ <= 8 else 0  # vh:geom-threshold
GW_MIN_BLOCKS = {4: 5, 8: 4, 12: 4, 16: 3}[
    HL_
]  # vh:geom-threshold (HL = 12: the 59 KB stash allows 3 CTAs / SM: no tighter register cap)
# k_lbwd2: 3 CTAs / SM where the stash and the register file allow it (HL = 4: 72 KB smem)
LB2_MIN_BLOCKS = 3 if HL_ <= 4 else 2  # vh:geom-threshold
# warps (rows) per CTA of the warp-per-row kernels k_gwc / k_lbwd2: one, so a CTA's registers / stash are released as
# soon as ITS row is done (four rows per CTA held every slot until the CTA's longest row finished: per-row live-slot
# counts vary); the register caps stay those of the 4-warp CTAs (min blocks x 4)
GW_WPC = 1
LB_WPC = 4
LB_GQG = HL_ == 16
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
def isel(c, a, b):
    return Int32(a) if c else Int32(b)


def fexp(x):
    return cute.math.exp2(x * LOG2E, approx=True, ftz=True)


def flog(x):
    return cute.math.log2(x, approx=True, ftz=True) * LN2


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


def D0():
    return Dl(Float32(0.0), Float32(0.0))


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


def sqrt_nr(x, y):
    """sqrt(x) from y = rsqrt.approx(x): d = x y and one Newton step on the residual x - d^2 (fma): the
    correctly-rounded-class distance without the IEEE sqrt's special-case branch (an approximate d biases the
    pair sums of the parameter gradients)."""
    d = x * y
    return d + (Float32(0.5) * y) * (x - d * d)


def dlog_fast(a):
    return Dl(cute.math.log2(a.v, approx=True, ftz=True) * LN2, a.t * frcp(a.v))


def env_dual_fast(d, c, a, b, dsafe, rc, rds):
    """env_dual with MUFU log2 / exp2 / rcp and the precomputed reciprocals rc = 1 / c, rds = 1 / dsafe (the caller's
    rsqrt of the squared distance; 1 where dsafe = 1)."""
    xv = d.v * rc
    x = Dl(xv, (d.t - xv * c.t) * rc)
    inside = x.v < Float32(1.0)
    big = x.v > Float32(1e-30)
    xs = Dl(
        fsel(inside, cute.arch.fmax(x.v, Float32(1e-30)), 0.5),
        fsel(inside, fsel(big, x.t, 0.0), 0.0),
    )
    # d log x = x' / x with 1 / x = c / d (x' is 0 unless 0 < x < 1, where dsafe = d)
    lx = Dl(cute.math.log2(xs.v, approx=True, ftz=True) * LN2, xs.t * (c.v * rds))
    t = dexp(a * lx)
    inner = 1.0 - t
    ipos = inner.v > Float32(0.0)
    li = dlog_fast(dsel(ipos, inner, 1.0))
    ipm1 = dexp((b - 1.0) * li)
    ipm1 = dsel(ipos, ipm1, 0.0)
    env = ipm1 * inner
    tim = t * ipm1
    ba = b * a
    num = ba * tim
    qv = num.v * rds
    envp = Dl(-qv, -(num.t - qv * dsafe.t) * rds)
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
        inside,
    )


# ----------------------------------------------------------------------------------------------- zero init


# ----------------------------------------------------------------------------------------------- slot geometry


def slot_geom2(rx, ry, rz, tx, ty, tz, dist, lns, lc, c0, a0, b0, tc0, ta0, tb0, m0, cub, rc0):
    """slot_geom with MUFU transcendentals and reciprocals (rc0 = 1 / c0) instead of fp32 divisions."""
    R = [Dl(rx, tx), Dl(ry, ty), Dl(rz, tz)]
    rr = rx * rx + ry * ry + rz * rz
    rrc = cute.arch.fmax(rr, Float32(1e-30))
    rdn_ = cute.math.rsqrt(rrc, approx=True, ftz=True)  # one MUFU rsqrt: 1 / d and d = d^2 / d
    dn = sqrt_nr(rrc, rdn_)
    dv = fsel(lns, dn, dist)
    dt = fsel(lns, (rx * tx + ry * ty + rz * tz) * rdn_, 0.0)
    d = Dl(dv, dt)
    dsafe = dsel(lns, d, 1.0)
    env, envp, ec, ea, eb, inside = env_dual_fast(
        d, Dl(c0, tc0), Dl(a0, ta0), Dl(b0, tb0), dsafe, rc0, fsel(lns, rdn_, 1.0)
    )
    xg = (1.0 - env) * m0
    isig = 8.0 * frcp(lc)
    sh = []
    shp = []
    z0 = (d - lc * 0.125) * isig
    s_ = dexp(z0 * z0 * (-0.5))
    ratio = dexp(2.0 * z0 - 2.0)
    for r in range(4):
        zz = z0 - 2.0 * r
        sh.append(s_)
        shp.append(-(zz * isig) * s_)
        s_ = s_ * ratio
        ratio = ratio * Float32(0.01831563888873418)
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
SBG = 16  # gate kernel: slots per stash batch (lanes 16..31 mirror 0..15; smaller stash -> 3 CTAs / SM)
GST = (
    80 + 2 * HL_
)  # gate stash floats per slot: sh 0..7, Y 8..39, F 40..77, xg 78..79, w 80..80 + 2 HL - 1 (104 at HL = 12)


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
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    R0: Int32,
    ZC: Int32,
    PC: Int32,
    lc: Float32,
    cub: Float32,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    p: Int32,
    i: Int32,
):
    """warp per row (pack p, row i: from the caller).  Scan: the row's pairs (runs of consecutive live slots of one column) and the compaction of the
    live slots inside the envelope cutoff ((pair << 16) | slot).  Per batch of 32 compacted slots: (a) lane per slot:
    the dual slot geometry -> stash; (b) slot loop, lanes over (head parity, shell, 4 harmonics): the dual gate
    logits of all HL_ list heads from coalesced gk / dd_gk row loads (transpose-butterfly reduction over the basis),
    w = exp(m (1 - env) + clamp(s)); (c) slot loop, lane = list head: w -> slot workspace, clamp flags, and the pair
    statistics W = sum w, e = dD . bf16(g), A = dD . g (+ tangents) -> pair record when the pair ends (pairs without
    an in-cutoff slot get the empty record)."""
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_gq = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * NB_, GW_WPC), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_dgq = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * NB_, GW_WPC), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_st = smem.allocate_tensor(
        Float32,
        cute.make_layout((GST, SBG, GW_WPC), stride=(1, GST + 1, (GST + 1) * SBG)),
        byte_alignment=16,
    )
    s_si = smem.allocate_tensor(
        Int32, cute.make_layout((3, SBG, GW_WPC), stride=(1, 3, 3 * SBG)), byte_alignment=16
    )
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    far = lc * 2.0
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    m0 = ld(mPar, Int64(3))
    rc0 = frcp(c0)
    tc0 = ld(mDDpar, p64 * Int64(6) + Int64(0))
    ta0 = ld(mDDpar, p64 * Int64(6) + Int64(1))
    tb0 = ld(mDDpar, p64 * Int64(6) + Int64(2))
    s_tp = smem.allocate_tensor(
        Float32, cute.make_layout((2, SBG, GW_WPC), stride=(1, 2, 2 * SBG)), byte_alignment=16
    )
    s_ys = smem.allocate_tensor(
        Float32,
        cute.make_layout((2 * HL_, SBG, GW_WPC), stride=(1, 2 * HL_ + 1, (2 * HL_ + 1) * SBG)),
        byte_alignment=16,
    )  # per slot: (sat(s), tangent) of every list head
    cm_T = cute.make_rmem_tensor(
        cute.make_layout(3), Float32
    )  # the open pair: T, sum of T tangents at T, # at T
    cm_dl = frcp(ld(mPar, Int64(CM_DELTA_IDX)))  # 1 / delta (cut_taper_dual)
    cm_em = cute.math.exp2(m0 * Float32(LOG2E))  # e^m: the pair-bias floor
    cm_h1 = Int64(cute.size(mRec1)) // Int64(2)
    cm_hw = Int64(cute.size(mWst)) // Int64(2)
    cm_rec1 = mRec1
    cm_wst = mWst
    hp = lane // 16
    qq = lane - hp * 16
    rsh = qq // 4
    a4 = (qq - rsh * 4) * 4
    b3 = (lane >> 3) & 1
    b2 = (lane >> 2) & 1
    sln_ = lane & (SBG - 1)
    if i < NR:
        row = p64 * NR64 + Int64(i)
        for m in cutlass.range_constexpr(HL_ * NB_ // 32):
            idx = lane + 32 * m
            hh = idx // NB_
            bb = idx - hh * NB_
            gqo = p64 * sgq_p + Int64(i) * sgq_n + Int64(hh) * sgq_h + Int64(bb)
            s_gq[idx, wi] = ld(mGq, gqo)
            s_dgq[idx, wi] = ld(mDDgq, row * Int64(HL_ * NB_) + Int64(idx))
        # zero-init of the row's slices of the reduction targets (g2_k / g2_v of every head, g2_gk, g2_pos) and of
        # g2_nbr_disp (later launches accumulate / write the live entries); this kernel is latency bound, the
        # 16-byte stores ride on idle bandwidth
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        # rectangular calls: the COLUMN partials (g2_k / g2_v / g2_gk / g2_pos over all N columns) are zeroed by the
        # first row chunk only, row warp i taking the columns i, i + NR, i + 2 NR, ... (square: exactly column i)
        if ZC != 0:
            for jz in cutlass.range(i, N, NR):
                cz = p64 * N64 + Int64(jz)
                for hz in cutlass.range_constexpr(H_):
                    oz = ((p64 * Int64(H_) + Int64(hz)) * N64 + Int64(jz)) * Int64(DH_) + Int64(
                        4 * lane
                    )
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
                                mG2gk,
                                cz * Int64(HL_ * NB_) + Int64(128 * mz + 4 * lane),
                                Float32,
                                16,
                            ),
                            cute.make_layout(4),
                        ),
                    )
                if lane < 3:
                    st(mG2pos, cz * Int64(3) + Int64(lane), Float32(0.0))
            if i == 0 and lane < 6:
                st(mG2par, p64 * Int64(6) + Int64(lane), Float32(0.0))
        hpart = lane & (G_LPH - 1)
        hactive = lane < G_LPH * HL_
        hcl = cutlass.min(lane // G_LPH, HL_ - 1)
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
        rowc = row * Int64(C_)
        prow = row * Int64(PC)
        npair = Int32(0)
        prevc = Int32(-1)
        prevh = Int32(0)
        done = Int32(0)
        ncand = Int32(0)
        pbase = Int32(-1)
        cb = Int32(0)
        while cb < C_ and done == 0:
            l = cb + lane  # noqa: E741
            dist = ld(mDist, rowc + Int64(l))
            col = ld(mCol, rowc + Int64(l))
            lv = dist < far
            lb = cute.arch.vote_ballot_sync(lv)
            # compaction of the live slots inside the envelope cutoff (every other w is exactly 0)
            cand = lv and dist < c0
            if cand:
                # phase (a)'s slot inputs -> L2 now (a cache hint: the batches read them much later)
                cute.arch.prefetch(
                    sptr(mDisp, (rowc + Int64(l)) * Int64(3), Float32, 4).to_llvm_ptr(),
                    cache_level="L2",
                )
                cute.arch.prefetch(
                    sptr(mDDnd, (rowc + Int64(l)) * Int64(3), Float32, 4).to_llvm_ptr(),
                    cache_level="L2",
                )
            ballc = cute.arch.vote_ballot_sync(cand)
            ch = isel(cand, 1, 0)
            pv = cute.arch.shuffle_sync_up(col, 1)
            ph = cute.arch.shuffle_sync_up(ch, 1)
            pv = isel(lane == 0, prevc, pv)
            ph = isel(lane == 0, prevh, ph)
            for dsh in cutlass.range_constexpr(5):
                qv = cute.arch.shuffle_sync_up(pv, 1 << dsh)
                qh = cute.arch.shuffle_sync_up(ph, 1 << dsh)
                take = (ph == 0) and (lane >= (1 << dsh))
                pv = isel(take, qv, pv)
                ph = isel(take, qh, ph)
            stt = cand and ((ph == 0) or (col != pv))
            ball = cute.arch.vote_ballot_sync(stt)
            rank = cute.arch.popc(ball & ((Int32(1) << lane) - Int32(1)))
            if stt:
                st(mPcol, prow + Int64(npair + rank), col)
            kp0 = pbase + cute.arch.popc(ball & ((Int32(2) << lane) - Int32(1)))
            pbase = pbase + cute.arch.popc(ball)
            npair = npair + cute.arch.popc(ball)
            iv = isel(cand, col, pv)
            ih = isel(cand, 1, ph)
            prevc = cute.arch.shuffle_sync(iv, 31)
            prevh = cute.arch.shuffle_sync(ih, 31)
            posc = ncand + cute.arch.popc(ballc & ((Int32(1) << lane) - Int32(1)))
            if cand:
                st(mCmp, rowc + Int64(posc), (kp0 << 16) | l)
            ncand = ncand + cute.arch.popc(ballc)
            if lb != Int32(-1):
                done = Int32(1)
            cb = cb + Int32(32)
        list_live = cute.arch.vote_ballot_sync(hactive and hmh != Float32(0.0))
        if lane == 0:
            st(mNpair, row, npair)
            # Match k_lbwd2's exact dead-row skip so the small-regime sorter never prioritizes a row with no live
            # list head merely because its geometric image list is long.
            st(mNc, row, isel(list_live != Int32(0), ncand, 0))
        cute.arch.sync_warp()
        singleton_pairs = ncand == npair
        # pair accumulators (lane = list head)
        kcur = Int32(-1)
        aWv = Float32(0.0)
        aWt = Float32(0.0)
        aEv = Float32(0.0)
        aEt = Float32(0.0)
        cm_T[0] = Float32(-1.0)
        cm_T[1] = Float32(0.0)
        cm_T[2] = Float32(0.0)
        for cb2 in cutlass.range(0, ncand, SBG):
            # ---------------- (a) lane = slot (lanes 16..31 mirror 0..15): dual geometry -> stash
            ce2 = cb2 + sln_
            lv2 = ce2 < ncand
            pk2 = ld(mCmp, rowc + Int64(ce2 if lv2 else Int32(0)))
            l2 = pk2 & Int32(0xFFFF)
            kp2 = pk2 >> 16
            lc_ = l2 if lv2 else Int32(0)
            so = rowc + Int64(lc_)
            dist2 = ld(mDist, so)
            col2 = ld(mCol, so)
            lns = lv2 and dist2 > Float32(0.0)
            rx = ld(mDisp, so * Int64(3))
            ry = ld(mDisp, so * Int64(3) + Int64(1))
            rz = ld(mDisp, so * Int64(3) + Int64(2))
            tx = fsel(lns, ld(mDDnd, so * Int64(3)), 0.0)
            ty = fsel(lns, ld(mDDnd, so * Int64(3) + Int64(1)), 0.0)
            tz = fsel(lns, ld(mDDnd, so * Int64(3) + Int64(2)), 0.0)
            R, d, dsafe, env, envp, ec, ea, eb, inside, xg, sh, shp, U, Y, V, F = slot_geom2(
                rx, ry, rz, tx, ty, tz, dist2, lns, lc, c0, a0, b0, tc0, ta0, tb0, m0, cub, rc0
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
            s_si[0, sln_, wi] = isel(inw, 1, 0)
            s_si[1, sln_, wi] = col2
            s_si[2, sln_, wi] = kp2
            cute.arch.sync_warp()
            nb = cutlass.min(ncand - cb2, SBG)
            # ---------------- (b) slot loop, lanes over basis channels: gate logits of the HL_ list heads
            # the gk / dd_gk rows of the slot's column are loaded one slot ahead (gkn / gtn), so a slot's gate dot does
            # not wait on its own gathers
            gkn = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
            gtn = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
            jn0 = s_si[1, 0, wi]
            for mh in cutlass.range_constexpr(MH):
                hh = 2 * mh + hp
                ld_f4_into(
                    mGk,
                    p64 * sgk_p + Int64(jn0) * sgk_n + Int64(hh) * sgk_h + Int64(16 * rsh + a4),
                    gkn[None, mh],
                )
                ld_f4_into(
                    mDDgk,
                    ((p64 * N64 + Int64(jn0)) * Int64(HL_) + Int64(hh)) * Int64(NB_)
                    + Int64(16 * rsh + a4),
                    gtn[None, mh],
                )
            for sl in cutlass.range(nb, unroll=G_UNR):
                gkc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gtc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                for mh in cutlass.range_constexpr(MH):
                    for e in cutlass.range_constexpr(4):
                        gkc[e, mh] = gkn[e, mh]
                        gtc[e, mh] = gtn[e, mh]
                if sl + 1 < nb:
                    jn_ = s_si[1, sl + 1, wi]
                    for mh in cutlass.range_constexpr(MH):
                        hh = 2 * mh + hp
                        ld_f4_into(
                            mGk,
                            p64 * sgk_p
                            + Int64(jn_) * sgk_n
                            + Int64(hh) * sgk_h
                            + Int64(16 * rsh + a4),
                            gkn[None, mh],
                        )
                        ld_f4_into(
                            mDDgk,
                            ((p64 * N64 + Int64(jn_)) * Int64(HL_) + Int64(hh)) * Int64(NB_)
                            + Int64(16 * rsh + a4),
                            gtn[None, mh],
                        )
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
                    gk4 = gkc[None, mh]
                    gt4 = gtc[None, mh]
                    q4 = ld_f4(s_gq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
                    qt4 = ld_f4(s_dgq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
                    pv2 = (Float32(0.0), Float32(0.0))
                    pt2 = (Float32(0.0), Float32(0.0))
                    for e2 in cutlass.range_constexpr(2):
                        e0 = 2 * e2
                        e1 = e0 + 1
                        q2 = (q4[e0], q4[e1])
                        gk2 = (gk4[e0], gk4[e1])
                        yv2 = (yv[e0], yv[e1])
                        gv2 = cute.arch.mul_packed_f32x2(q2, gk2)
                        gt2 = cute.arch.fma_packed_f32x2(
                            (qt4[e0], qt4[e1]),
                            gk2,
                            cute.arch.mul_packed_f32x2(q2, (gt4[e0], gt4[e1])),
                        )
                        pv2 = cute.arch.fma_packed_f32x2(gv2, yv2, pv2)
                        pt2 = cute.arch.fma_packed_f32x2(
                            gt2, yv2, cute.arch.fma_packed_f32x2(gv2, (yt[e0], yt[e1]), pt2)
                        )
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
                for k3 in cutlass.range_constexpr(K3):
                    r3[k3] = r3[k3] + cute.arch.shuffle_sync_bfly(r3[k3], offset=2)
                    r3[k3] = r3[k3] + cute.arch.shuffle_sync_bfly(r3[k3], offset=1)
                tt3 = cute.make_rmem_tensor(cute.make_layout(K3), Float32)
                for k3 in cutlass.range_constexpr(K3):
                    tt3[k3] = cute.arch.shuffle_sync_bfly(r3[k3], offset=8)
                # every quad of the b3 = 0 lanes holds its K3 heads' logits in all four lanes: the lane with
                # lane & 3 = k3 parks head k3's RAW logit (value, tangent) in s_ys; the gate epilogue (soft knee,
                # taper, exp, clamp bit) runs once per batch below with every lane busy instead of 12 per slot
                kq = lane & 3
                if b3 == 0 and kq < K3:
                    prv = r3[0]
                    prt = tt3[0]
                    for k3 in cutlass.range_constexpr(1, K3):
                        prv = fsel(kq == k3, r3[k3], prv)
                        prt = fsel(kq == k3, tt3[k3], prt)
                    hw = 2 * (K3 * b2 + kq) + hp
                    s_ys[2 * hw, sl, wi] = prv
                    s_ys[2 * hw + 1, sl, wi] = prt
            cute.arch.sync_warp()
            # ---------------- (b') gate epilogue, lane = (slot, head half): HL / 2 heads per lane, same per-element
            # arithmetic as before (bitwise-identical s / w / clamp bits), one coalesced clamp-bit store per batch
            sle = lane & (SBG - 1)
            hhf = lane >> 4
            cmbl = Int32(0)
            if sle < nb:
                xgd = Dl(s_st[78, sle, wi], s_st[79, sle, wi])
                inws = s_si[0, sle, wi] != 0
                tpd = Dl(s_tp[0, sle, wi], s_tp[1, sle, wi])
                for kh in cutlass.range_constexpr(HL_ // 2):
                    hw = hhf * (HL_ // 2) + kh
                    prv = s_ys[2 * hw, sle, wi]
                    prt = s_ys[2 * hw + 1, sle, wi]
                    cmk = prv >= Float32(-CLAMP) and prv <= Float32(CLAMP)
                    s_ = Dl(
                        cute.arch.fmin(cute.arch.fmax(prv, Float32(-CLAMP)), Float32(CLAMP)),
                        fsel(cmk, prt, 0.0),
                    )
                    if cutlass.const_expr(RAD_CLAMP_SOFT_KNEE is not None):  # soft knee
                        sv_, sg_ = gate_soft_vg(prv)
                        s_ = Dl(sv_, sg_ * prt)
                        cmk = prv >= Float32(-_GC_A) and prv <= Float32(
                            _GC_A
                        )  # bit = inside the knee
                    w = dexp(xgd + tpd * s_)  # the gate tapered per image
                    s_ys[2 * hw, sle, wi] = s_.v
                    s_ys[2 * hw + 1, sle, wi] = s_.t
                    s_st[80 + 2 * hw, sle, wi] = fsel(inws, w.v, 0.0)
                    s_st[80 + 2 * hw + 1, sle, wi] = fsel(inws, w.t, 0.0)
                    cmbl = cmbl | isel(cmk, Int32(1) << hw, Int32(0))
            cmbl = cmbl | cute.arch.shuffle_sync_bfly(cmbl, offset=16)
            if lane < nb:
                st(mCmb, rowc + Int64(cb2 + lane), cmbl)
            cute.arch.sync_warp()
            # ---------------- (c) slot loop, lane = list head: slot workspace + pair statistics -> pair records
            for sl2 in cutlass.range(nb, unroll=G_UNR):
                kps = s_si[2, sl2, wi]
                if kps != kcur:
                    if kcur >= 0:
                        has = aWv > Float32(0.0)
                        Ws = fsel(has, aWv, 1.0)
                        rWs = frcp(Ws)
                        A_ = aEv * rWs
                        et_ = (aEt - A_ * aWt) * rWs
                        # er_ = sum_c dD_c (sum_L w_L F_L,c) / W = A_: the same contraction summed in the other order
                        # (fp32 order only) -- the per-channel moment accumulator is gone (10 fewer live registers)
                        er_ = A_
                        if hactive and hpart == 0:
                            rix = (
                                ((p64 * Int64(HL_) + Int64(hcl)) * NR64 + Int64(i)) * Int64(PC)
                            ) + Int64(kcur)
                            ro = rix * Int64(4)
                            # record[0 / 1] for the attention: the floored bias max(W, e^m) and its tangent (0 where the floor binds);
                            # second plane: T, T's tangent, the TRUE log-W tangent (the image shares), +-(# images at T) (- = floor)
                            cm_flr = aWv < cm_em
                            cm_nT = cute.arch.fmax(cm_T[2], Float32(1.0))
                            wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            wr4[0] = fsel(
                                has, cute.arch.fmax(aWv, cm_em), 0.0
                            )  # no in-window image: masked
                            wr4[1] = fsel(cm_flr, 0.0, fsel(has, aWt * rWs, 0.0))
                            wr4[2] = fsel(has, er_, 0.0)
                            wr4[3] = fsel(has, et_, 0.0)
                            cute.autovec_copy(
                                wr4,
                                cute.make_tensor(sptr(mRec1, ro, Float32, 16), cute.make_layout(4)),
                            )
                            wq4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            wq4[0] = fsel(has, cm_T[0], 0.0)
                            wq4[1] = cm_T[1] * frcp(cm_nT)
                            wq4[2] = fsel(has, aWt * rWs, 0.0)
                            wq4[3] = fsel(cm_flr, -cm_nT, cm_nT)
                            cute.autovec_copy(
                                wq4,
                                cute.make_tensor(
                                    sptr(cm_rec1, cm_h1 + ro, Float32, 16), cute.make_layout(4)
                                ),
                            )
                            if not singleton_pairs:
                                wr2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                wr2[0] = fsel(has, A_, 0.0)
                                wr2[1] = fsel(has, rWs, 0.0)
                                cute.autovec_copy(
                                    wr2,
                                    cute.make_tensor(
                                        sptr(mRecB, rix * Int64(2), Float32, 8), cute.make_layout(2)
                                    ),
                                )
                    kcur = kps
                    aWv = Float32(0.0)
                    aWt = Float32(0.0)
                    aEv = Float32(0.0)
                    aEt = Float32(0.0)
                    cm_T[0] = Float32(-1.0)
                    cm_T[1] = Float32(0.0)
                    cm_T[2] = Float32(0.0)
                wv = s_st[80 + 2 * hcl, sl2, wi]
                wt = s_st[80 + 2 * hcl + 1, sl2, wi]
                fdv = Float32(0.0)
                fdt = Float32(0.0)
                for u in cutlass.range_constexpr(G_NU):
                    c = G_LPH * u + hpart
                    if c < NCH:
                        fv = s_st[40 + 2 * c, sl2, wi]
                        fdv = fdv + fv * ddr[u]
                        fdt = fdt + s_st[40 + 2 * c + 1, sl2, wi] * ddr[u]
                for rs_ in cutlass.range_constexpr(G_LSH):
                    fdv = fdv + cute.arch.shuffle_sync_bfly(fdv, offset=1 << rs_)
                    fdt = fdt + cute.arch.shuffle_sync_bfly(fdt, offset=1 << rs_)
                aWv = aWv + wv
                aWt = aWt + wt
                aEv = aEv + wv * fdv
                aEt = aEt + wt * fdv + wv * fdt
                cm_ti = s_tp[0, sl2, wi]
                if s_si[0, sl2, wi] != 0:  # in-window images only
                    if cm_ti > cm_T[0]:
                        cm_T[0] = cm_ti
                        cm_T[1] = s_tp[1, sl2, wi]
                        cm_T[2] = Float32(1.0)
                    elif (
                        cm_ti == cm_T[0]
                    ):  # an exact tie: T's tangent is the mean over the tied images (amin's split)
                        cm_T[1] = cm_T[1] + s_tp[1, sl2, wi]
                        cm_T[2] = cm_T[2] + Float32(1.0)
            cute.arch.sync_warp()
            ce3 = cb2 + lane
            if (
                lane < nb
            ):  # every slot's saturated gates (dual) -> mWst's second plane (k_lbwd2: t' sat, sat')
                for hh in cutlass.range_constexpr(HL_):
                    cm_rwo = ((row * Int64(HL_) + Int64(hh)) * Int64(C_) + Int64(ce3)) * Int64(2)
                    ys2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ys2[0] = s_ys[2 * hh, lane, wi]
                    ys2[1] = s_ys[2 * hh + 1, lane, wi]
                    cute.autovec_copy(
                        ys2,
                        cute.make_tensor(
                            sptr(cm_wst, cm_hw + cm_rwo, Float32, 8), cute.make_layout(2)
                        ),
                    )
            if not singleton_pairs and lane < nb:
                for hh in cutlass.range_constexpr(HL_):
                    rwo = ((row * Int64(HL_) + Int64(hh)) * Int64(C_) + Int64(ce3)) * Int64(2)
                    rw2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    rw2[0] = s_st[80 + 2 * hh, lane, wi]
                    rw2[1] = s_st[80 + 2 * hh + 1, lane, wi]
                    cute.autovec_copy(
                        rw2, cute.make_tensor(sptr(mWst, rwo, Float32, 8), cute.make_layout(2))
                    )
            if cutlass.const_expr(RAD_CLAMP_SOFT_KNEE is not None):  # soft knee
                if singleton_pairs and lane < nb:  # soft: k_lbwd2 reads w for the derivative
                    for hh in cutlass.range_constexpr(HL_):
                        rwo = ((row * Int64(HL_) + Int64(hh)) * Int64(C_) + Int64(ce3)) * Int64(2)
                        rw2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        rw2[0] = s_st[80 + 2 * hh, lane, wi]
                        rw2[1] = s_st[80 + 2 * hh + 1, lane, wi]
                        cute.autovec_copy(
                            rw2, cute.make_tensor(sptr(mWst, rwo, Float32, 8), cute.make_layout(2))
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
                rix = (((p64 * Int64(HL_) + Int64(hcl)) * NR64 + Int64(i)) * Int64(PC)) + Int64(
                    kcur
                )
                ro = rix * Int64(4)
                # record[0 / 1] for the attention: the floored bias max(W, e^m) and its tangent (0 where the floor binds);
                # second plane: T, T's tangent, the TRUE log-W tangent (the image shares), +-(# images at T) (- = floor)
                cm_flr = aWv < cm_em
                cm_nT = cute.arch.fmax(cm_T[2], Float32(1.0))
                wr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                wr4[0] = fsel(has, cute.arch.fmax(aWv, cm_em), 0.0)  # no in-window image: masked
                wr4[1] = fsel(cm_flr, 0.0, fsel(has, aWt * rWs, 0.0))
                wr4[2] = fsel(has, er_, 0.0)
                wr4[3] = fsel(has, et_, 0.0)
                cute.autovec_copy(
                    wr4, cute.make_tensor(sptr(mRec1, ro, Float32, 16), cute.make_layout(4))
                )
                wq4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                wq4[0] = fsel(has, cm_T[0], 0.0)
                wq4[1] = cm_T[1] * frcp(cm_nT)
                wq4[2] = fsel(has, aWt * rWs, 0.0)
                wq4[3] = fsel(cm_flr, -cm_nT, cm_nT)
                cute.autovec_copy(
                    wq4,
                    cute.make_tensor(sptr(cm_rec1, cm_h1 + ro, Float32, 16), cute.make_layout(4)),
                )
                if not singleton_pairs:
                    wr2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    wr2[0] = fsel(has, A_, 0.0)
                    wr2[1] = fsel(has, rWs, 0.0)
                    cute.autovec_copy(
                        wr2,
                        cute.make_tensor(
                            sptr(mRecB, rix * Int64(2), Float32, 8), cute.make_layout(2)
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
    mG2par: cute.Tensor,
    N: Int32,
    NR: Int32,
    NRS: Int32,
    R0: Int32,
    ZC: Int32,
    PC: Int32,
    lc: Float32,
    cub: Float32,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    nrb: Int32,
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    mBor: cute.Tensor,
    gridx: Int32,
    mAmask: cute.Tensor,
    mBm: cute.Tensor,
    mG2q: cute.Tensor,
    mG2go: cute.Tensor,
    mBord: cute.Tensor,
    alpt: cutlass.Constexpr[int],
    mPermG: cute.Tensor,
    glpt: cutlass.Constexpr[int],
):
    """the gate (CTAs bx < nrb of every pack) and the row-block scan of k_attnL32 (CTA bx == nrb) in one launch; the
    branch is CTA-uniform (no CTA barriers in either).  dd_q / dd_k / dd_v are read as fp32 by the attention kernels
    and split on chip (no bf16 cotangent copies)."""
    tidx, _, _ = cute.arch.thread_idx()
    b0_, b1_, _ = cute.arch.block_idx()
    # glpt (compile time, small problems): grid (pack, rank group) over the rows in live-slot order (k_gatecost +
    # k_rowsort) -- the longest rows of every pack first; else grid (row group, pack)
    if cutlass.const_expr(glpt != 0):
        p = b0_
        bx = b1_
    else:
        bx = b0_
        p = b1_
    ri_ = bx * GW_WPC + cute.arch.warp_idx()
    i = ri_
    if cutlass.const_expr(glpt != 0):
        i = cutlass.min(ri_, NR)
        if ri_ < NR:
            i = ld(mPermG, Int64(p) * Int64(NR) + Int64(ri_))
    if bx < nrb:
        # Attention CTAs whose compact row block has no live row for a head return before loading operands.  Write the
        # corresponding row/head outputs here so every logical output element is still explicitly produced.
        lane = cute.arch.lane_idx()
        if i < NR:
            p64 = Int64(p)
            N64 = Int64(N)
            ao = p64 * Int64(NR) + Int64(i)
            co = p64 * N64 + Int64(R0 + i)
            am = ld(mAmask, co)
            sd = ld(mSid, co)
            hv = ld(mHm, ao * Int64(H_) + Int64(cutlass.min(lane, H_ - 1)))
            lm = cute.arch.vote_ballot_sync(
                lane < H_ and am != 0 and sd >= 0 and hv != Float32(0.0)
            )
            z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            z4.fill(0.0)
            for hz in cutlass.range_constexpr(H_):
                if ((lm >> hz) & 1) == 0:
                    cute.autovec_copy(
                        z4,
                        cute.make_tensor(
                            sptr(
                                mG2q,
                                ((p64 * Int64(H_) + Int64(hz)) * Int64(NRS) + Int64(i)) * Int64(DH_)
                                + Int64(4 * lane),
                                Float32,
                                16,
                            ),
                            cute.make_layout(4),
                        ),
                    )
                    cute.autovec_copy(
                        z4,
                        cute.make_tensor(
                            sptr(
                                mG2go,
                                (ao * Int64(H_) + Int64(hz)) * Int64(DH_) + Int64(4 * lane),
                                Float32,
                                16,
                            ),
                            cute.make_layout(4),
                        ),
                    )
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
            mG2par,
            N,
            NR,
            R0,
            ZC,
            PC,
            lc,
            cub,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            p,
            i,
        )
    else:
        # the row blocks of k_attnL32 (one warp per pack; warp-collective only, no CTA barrier)
        if tidx < 32:
            blk_scan(mSid, mBlk, mBor, Int64(p), NR, N, R0, gridx, cute.arch.lane_idx())
            cute.arch.sync_warp()
            blk_live_heads(mSid, mAmask, mHm, mBor, mBm, Int64(p), NR, N, R0, cute.arch.lane_idx())
            if cutlass.const_expr(alpt != 0):
                cute.arch.sync_warp()
                blk_order(mSid, mBlk, mBord, Int64(p), NR, N, R0, gridx, cute.arch.lane_idx())


# ----------------------------------------------------------------------------------------------- attention
# ----------------------------------------------------------------------------------------------- attention (mma.sync)


@cute.jit
def sptr(t: cute.Tensor, off, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(dtype, (t.iterator + off).toint(), t.memspace, assumed_align=align)


@cute.jit
def ld_f4_into(t: cute.Tensor, off, dst: cute.Tensor):
    """4 fp32 (16-byte aligned) -> dst (a 4-element register slice: the gk row lookahead)."""
    cute.autovec_copy(cute.make_tensor(sptr(t, off, Float32, 16), cute.make_layout(4)), dst)


def gk4_of(g: cute.Tensor, mh):
    """the 4 fp32 gk channels of head slot mh of a (4, MH) lookahead tensor."""
    return (g[0, mh], g[1, mh], g[2, mh], g[3, mh])


@cute.jit
def ld_f4(t: cute.Tensor, off):
    f = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.autovec_copy(cute.make_tensor(sptr(t, off, Float32, 16), cute.make_layout(4)), f)
    return f


@cute.jit
def ld_f2(t: cute.Tensor, off):
    f = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cute.autovec_copy(cute.make_tensor(sptr(t, off, Float32, 8), cute.make_layout(2)), f)
    return f


# ----------------------------------------------------------------------------------------------- bf16 operand copies


# ----------------------------------------------------------------------------------------------- attention (64 x 32)
BM = 64  # query rows per CTA (16 warps)
BN = 32  # key columns per tile
NTH4 = 512


# ----------------------------------------------------------------------------------------------- list attention (pair-sparse)
LDR = BN + 1  # fp32 smem row stride of a raw (64, 32) score tile


@cute.jit
def gptr(base, off, t: cute.Tensor, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    """typed pointer base + off (base: a pointer into t's memory)."""
    return cute.make_ptr(dtype, (base + off).toint(), t.memspace, assumed_align=align)


@cute.jit
def win_fetch3(pcb, rcb, mRec, hoff, cur, npr, scl, r16, r16b, PC, wi, lane):
    """win_fetch2 + the same records' second plane (hoff floats past the first) into the second register block: the pair walk's plane-2
    reads leave the dependent chain (one tile of lead time)."""
    for rq in cutlass.range_constexpr(4):
        sr = 4 * wi + rq
        k_ = cur[rq] + lane
        scl[rq] = Int32(1 << 30)
        for z in cutlass.range_constexpr(4):
            r16[z, rq] = Float32(0.0)
            r16b[z, rq] = Float32(0.0)
        if k_ < npr[rq]:
            o_ = sr * PC + k_
            scl[rq] = (pcb + o_).load()
            cute.autovec_copy(
                cute.make_tensor(gptr(rcb, o_ * 4, mRec, Float32, 16), cute.make_layout(4)),
                r16[None, rq],
            )
            cute.autovec_copy(
                cute.make_tensor(
                    gptr(rcb, hoff + Int64(o_ * 4), mRec, Float32, 16), cute.make_layout(4)
                ),
                r16b[None, rq],
            )


# ----------------------------------------------------------------------------------------------- list attention, 32-row tiles

XPH = 4  # columns per chunk of the column-drain transpose (per-warp smem region: XPH x 32 fp32; 4 KB per CTA)


@cute.jit
def drain_cols_sm(
    rC: cute.Tensor,
    sXp: cute.Tensor,
    wi,
    lane,
    colr,
    tcnt,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    grp,
    kvw,
    sck: Float32,
):
    """the tile's column partial (lane l = head dim kvw + l, rC[c] = column c) -> fp32 f32x4 atomics into g2_k (group
    0) / g2_v (group 1) through the warp's own smem transpose, XPH columns at a time: lane l writes column c of the
    half to [c][l], then loads four consecutive head dims 4 (l % 8) .. + 3 of column 4 m + l // 8 (one 16-byte load
    and one f32x4 atomic per four values; colr: lane c holds the tile's column c, tcnt the tile's column count)."""
    wb = wi * (XPH * 32)
    r8 = lane // 8
    q4 = (lane - 8 * r8) * 4
    for hf in cutlass.range_constexpr(BN // XPH):
        cute.arch.sync_warp()
        for c2 in cutlass.range_constexpr(XPH // 2):
            c = 2 * c2
            x0, x1 = cute.arch.mul_packed_f32x2(
                (rC[hf * XPH + c], rC[hf * XPH + c + 1]), (sck, sck)
            )
            sXp[wb + c * 32 + lane] = x0
            sXp[wb + (c + 1) * 32 + lane] = x1
        cute.arch.sync_warp()
        for m in cutlass.range_constexpr(XPH // 4):
            cl_ = 4 * m + r8
            cq = hf * XPH + cl_
            v4 = ld_f4(sXp, wb + cl_ * 32 + q4)
            cz = cute.arch.shuffle_sync(colr, cq)
            if cq < tcnt:
                o = kvw + Int64(cz) * Int64(DH_) + Int64(q4)
                if grp == 0:
                    cute.arch.atomic_add(sptr(mG2k, o, Float32, 16), v4.load())
                else:
                    cute.arch.atomic_add(sptr(mG2v, o, Float32, 16), v4.load())


def _ar20_src():
    """trace-time map of warp_allreduce20: the lane holding the full sum of each of the 20 values after its five
    halving stages (20 -> 10 -> 5 -> 3 (pad 6) -> 2 (pad 4) -> 1)."""
    src = {}
    for L in range(32):
        b = [(L >> k) & 1 for k in range(5)]
        d = b[0] + 2 * b[1]
        if d >= 3:
            continue
        c = d + 3 * b[2]
        if c >= 5:
            continue
        a = c + 5 * b[3] + 10 * b[4]
        src.setdefault(a, L)
    assert sorted(src) == list(range(20))  # noqa: S101
    return [src[a] for a in range(20)]


_AR20_SRC = _ar20_src()


def warp_allreduce20(st, lane):
    """the warp sums of the 20 values st[0..19] (flat order of st) into every lane: a recursive-halving reduce-scatter
    (each stage exchanges half of the lane's values with its butterfly partner and adds) and a 20-shuffle all-gather --
    ~40 shuffles instead of 100 (fp32 sums; only the association order differs from a butterfly per value).  Trace-time
    helper (Python lists and loops, unrolled into the caller)."""
    w = [st[k] for k in range(20)]
    for off, half in ((16, 10), (8, 5), (4, 3), (2, 2), (1, 1)):
        while len(w) < 2 * half:
            w.append(Float32(0.0))
        up = (lane & off) != 0
        nw = []
        for k in range(half):
            snd = fsel(up, w[k], w[k + half])
            kp = fsel(up, w[k + half], w[k])
            nw.append(kp + cute.arch.shuffle_sync_bfly(snd, offset=off))
        w = nw
    v = w[0]
    for a in range(20):
        st[a] = cute.arch.shuffle_sync(v, _AR20_SRC[a])


@cute.jit
def blk_scan(
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    mBor: cute.Tensor,
    p64,
    NR: Int32,
    N: Int32,
    R0: Int32,
    gridx: Int32,
    lane,
):
    """One warp: the ROW BLOCKS of pack p over the call's rows [0, NR) (row r = column atom R0 + r) -- maximal runs of
    at most 32 consecutive rows of one sid (sid EQUALITY only: raw labels in any order; padding rows form sid -1 runs)
    -> mBlk[p] = [nblk, start_0, ..., start_{nblk-1}, NR], mBor[p, r] = block of row r.  Every row lies in exactly one
    block, blocks are ascending and contiguous.  When the count exceeds the launch grid the fixed 32-row tiles are used
    instead (same exactness)."""
    NR64 = Int64(NR)
    cb64 = p64 * Int64(N) + Int64(R0)
    base = p64 * (NR64 + Int64(2))
    nblk = Int32(0)
    psid = Int32(-2)
    prs = Int32(-1)
    lmle = (Int32(2) << lane) - Int32(1)
    for cb in cutlass.range(0, NR, 32):
        n = cb + lane
        inb = n < NR
        s = ld(mSid, cb64 + Int64(cutlass.min(n, NR - 1)))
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
        if isblk:
            st(mBlk, base + Int64(1 + bid), n)
        if inb:
            st(mBor, p64 * NR64 + Int64(n), bid)
        nblk = nblk + cute.arch.popc(ball)
        psid = cute.arch.shuffle_sync(s, 31)
        prs = cute.arch.shuffle_sync(rs, 31)
    if nblk > gridx:
        nblk = (NR + 31) // 32
        for cb in cutlass.range(0, NR, 32):
            n = cb + lane
            if n < NR:
                st(mBor, p64 * NR64 + Int64(n), n // 32)
        for b in cutlass.range(lane, nblk, 32):
            st(mBlk, base + Int64(1 + b), b * 32)
    # Merge adjacent sample/chunk blocks when their combined row span stays within the 32-row attention tile.  The
    # merged CTA visits the union of the constituent key ranges; sid and pair masks continue to reject cross-sample
    # entries, so this only removes duplicated row setup and stores.
    cute.arch.sync_warp()
    if lane == 0:
        old_nblk = nblk
        new_bid = Int32(0)
        group_start = ld(mBlk, base + Int64(1))
        for b in cutlass.range(old_nblk):
            bs = ld(mBlk, base + Int64(1 + b))
            be = NR
            if b + 1 < old_nblk:
                be = ld(mBlk, base + Int64(2 + b))
            if b > 0 and be - group_start > Int32(32):
                new_bid = new_bid + Int32(1)
                group_start = bs
                st(mBlk, base + Int64(1 + new_bid), bs)
            for rn in cutlass.range(bs, be):
                st(mBor, p64 * NR64 + Int64(rn), new_bid)
        nblk = new_bid + Int32(1)
    if lane == 0:
        st(mBlk, base, nblk)
        st(mBlk, base + Int64(1 + nblk), NR)


@cute.jit
def blk_order(
    mSid: cute.Tensor,
    mBlk: cute.Tensor,
    mBord: cute.Tensor,
    p64,
    NR: Int32,
    N: Int32,
    R0: Int32,
    gridx: Int32,
    lane,
):
    """One warp: mBord[p, r] = the row block of rank r in descending cost (scheduling only: any permutation is
    exact).  Cost of a block = the blocks sharing its first or last row's sample label (sid EQUALITY, no label order):
    its sample's key work up to merged blocks.  Ranks past the block count map to themselves (dead CTAs).  Packs with
    more than 32 blocks keep the identity order."""
    NR64 = Int64(NR)
    cb64 = p64 * Int64(N) + Int64(R0)
    base = p64 * (NR64 + Int64(2))
    nb = ld(mBlk, base)
    if nb <= Int32(32):
        b = lane
        ok = b < nb
        bc = cutlass.min(b, nb - 1)
        i0 = ld(mBlk, base + Int64(1 + bc))
        i1 = ld(mBlk, base + Int64(2 + bc))
        s0 = ld(mSid, cb64 + Int64(i0))
        s1 = ld(mSid, cb64 + Int64(cutlass.max(i1 - 1, i0)))
        live = ok and (s0 >= Int32(0) or s1 >= Int32(0))
        cost = Int32(0)
        for c in cutlass.range(nb):
            c0 = cute.arch.shuffle_sync(s0, c)
            c1 = cute.arch.shuffle_sync(s1, c)
            sh_ = (c0 >= Int32(0) and (c0 == s0 or c0 == s1)) or (
                c1 >= Int32(0) and (c1 == s0 or c1 == s1)
            )
            cost = cost + isel(sh_, 1, 0)
        cost = isel(live, cost, Int32(0))
        rank = Int32(0)
        for c in cutlass.range(nb):
            cc = cute.arch.shuffle_sync(cost, c)
            rank = rank + isel(cc > cost or (cc == cost and c < b), 1, 0)
        if ok:
            st(mBord, base + Int64(rank), b)
        for r in cutlass.range(nb + lane, gridx, 32):
            st(mBord, base + Int64(r), r)
    else:
        for r in cutlass.range(lane, gridx, 32):
            st(mBord, base + Int64(r), r)


@cute.jit
def blk_live_heads(
    mSid: cute.Tensor,
    mAmask: cute.Tensor,
    mHm: cute.Tensor,
    mBor: cute.Tensor,
    mBm: cute.Tensor,
    p64,
    NR: Int32,
    N: Int32,
    R0: Int32,
    lane,
):
    """Bit h is set exactly when compact block b contains a live row for head h."""
    NR64 = Int64(NR)
    cb64 = p64 * Int64(N) + Int64(R0)
    base = p64 * (NR64 + Int64(2))
    for b in cutlass.range(lane, NR + 2, 32):
        st(mBm, base + Int64(b), Int32(0))
    cute.arch.sync_warp()
    for cb in cutlass.range(0, NR, 32):
        n = cb + lane
        if n < NR:
            ro = p64 * NR64 + Int64(n)
            am = ld(mAmask, cb64 + Int64(n))
            sd = ld(mSid, cb64 + Int64(n))
            bid = ld(mBor, ro)
            mask = Int32(0)
            if am != 0 and sd >= 0:
                for hq in cutlass.range_constexpr(H_ // 4):
                    h4 = ld_f4(mHm, ro * Int64(H_) + Int64(4 * hq))
                    for e in cutlass.range_constexpr(4):
                        mask = mask | (isel(h4[e] != Float32(0.0), 1, 0) << (4 * hq + e))
            if mask != 0:
                cute.arch.atomic_or(mBm.iterator + (base + Int64(bid)), mask)


BR_WARPS = 8
UBW = 1024  # k_blockrange union bitmap words per chunk (32768 columns)


@cute.kernel
def k_blockrange(
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mBr: cute.Tensor,
    mBm: cute.Tensor,
    mSid: cute.Tensor,
    mAmask: cute.Tensor,
    mPos: cute.Tensor,
    mHm: cute.Tensor,
    mPar: cute.Tensor,
    mTil: cute.Tensor,
    mDTil: cute.Tensor,
    mDcnt: cute.Tensor,
    NR: Int32,
    N: Int32,
    R0: Int32,
    PC: Int32,
):
    """Per row block: (a) the LIST key tiles, GATHERED: the ascending union of the block's pair columns (built through
    a chunked smem bitmap of the block's column range), 32 columns per tile, so every pair column lies in exactly one
    tile and every tile column carries a pair (mTil[(p, first row) * PC + u], union size U in mBr[., 1]; U <= the
    block's pair count <= rows x PC entries); (b) when the block has a live DENSE head, the DENSE key range [a, b) = the column run of the
    sample of its first live row through the run of its last live row (sid EQUALITY scans outward from the block's own
    columns: samples are contiguous column runs, labels are never ordered), and for ranges of more than 8 tiles the
    GATHERED close columns of [a, b) (within the dense cutoff of a live row of the block, exact) in mDTil from the
    block's first row's region (count in mDcnt; -1 = the contiguous fallback).  mBr[p, blk] = (lo, hi, a, b)."""
    bx, p, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    p64 = Int64(p)
    NR64 = Int64(NR)
    cb64 = p64 * Int64(N) + Int64(R0)
    base = p64 * (NR64 + Int64(2))
    nb = ld(mBlk, base)
    smem = cutlass.utils.SmemAllocator()
    s_lo = smem.allocate_tensor(Int32, cute.make_layout(BR_WARPS), byte_alignment=16)
    s_hi = smem.allocate_tensor(Int32, cute.make_layout(BR_WARPS), byte_alignment=16)
    s_x = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    s_rb = smem.allocate_tensor(Float32, cute.make_layout(6), byte_alignment=16)
    s_rpos = smem.allocate_tensor(
        Float32, cute.make_layout((32, 3), stride=(3, 1)), byte_alignment=16
    )
    s_rsid = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    s_rlive = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    s_bits = smem.allocate_tensor(
        Int32, cute.make_layout(BR_WARPS), byte_alignment=16
    )  # 1024 close-column bits
    s_ubm = smem.allocate_tensor(
        Int32, cute.make_layout(UBW), byte_alignment=16
    )  # union bitmap chunk
    s_uwt = smem.allocate_tensor(Int32, cute.make_layout(BR_WARPS), byte_alignment=16)
    s_ux = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    if bx < nb:
        bs = ld(mBlk, base + Int64(1 + bx))
        be = ld(mBlk, base + Int64(2 + bx))
        bo = (base + Int64(bx)) * Int64(4)
        # (a) LIST key tiles, gathered: the ascending union of the block's pair columns (every row's pair list is
        # ascending), 32 columns per tile -> mTil[(p, first row) * PC + u], count U in mBr[., 1] (U <= the block's
        # pair count <= rows x PC).  Built through a 32768-column bitmap per chunk of the block's column range.
        tlb = (p64 * NR64 + Int64(bs)) * Int64(PC)
        ublen = be - bs
        if tidx < 32:
            okl = tidx < ublen
            rowl = p64 * NR64 + Int64(bs + cutlass.min(tidx, ublen - 1))
            npl = isel(okl, ld(mNpair, rowl), Int32(0))
            cmn = Int32(0x7FFFFFFF)
            cmx = Int32(-1)
            if npl > 0:
                cmn = ld(mPcol, rowl * Int64(PC))
                cmx = ld(mPcol, rowl * Int64(PC) + Int64(npl - 1))
            for sh in cutlass.range_constexpr(5):
                cmn = cutlass.min(cmn, cute.arch.shuffle_sync_bfly(cmn, offset=1 << sh))
                cmx = cutlass.max(cmx, cute.arch.shuffle_sync_bfly(cmx, offset=1 << sh))
            if tidx == 0:
                s_ux[0] = cmn
                s_ux[1] = cmx
        cute.arch.barrier()
        ucmx = s_ux[1]
        uc0 = s_ux[0]
        utot = Int32(0)
        while uc0 <= ucmx:
            for zi in cutlass.range(tidx, UBW, 32 * BR_WARPS):
                s_ubm[zi] = Int32(0)
            cute.arch.barrier()
            for rr in cutlass.range_constexpr(32 // BR_WARPS):
                ur = wi + BR_WARPS * rr
                if ur < ublen:
                    urow = p64 * NR64 + Int64(bs + ur)
                    unp = ld(mNpair, urow)
                    for uk in cutlass.range(lane, unp, 32):
                        uo = ld(mPcol, urow * Int64(PC) + Int64(uk)) - uc0
                        if uo >= 0 and uo < UBW * 32:
                            cute.arch.atomic_or(
                                s_ubm.iterator + (uo >> 5), Int32(1) << (uo & Int32(31))
                            )
            cute.arch.barrier()
            uw = cute.make_rmem_tensor(cute.make_layout(UBW // (32 * BR_WARPS)), Int32)
            ucnt = Int32(0)
            for q in cutlass.range_constexpr(UBW // (32 * BR_WARPS)):
                uw[q] = s_ubm[(UBW // (32 * BR_WARPS)) * tidx + q]
                ucnt = ucnt + cute.arch.popc(uw[q])
            uinc = ucnt
            for d in cutlass.range_constexpr(5):
                uov = cute.arch.shuffle_sync_up(uinc, 1 << d)
                uinc = uinc + isel(lane >= (1 << d), uov, Int32(0))
            if lane == 31:
                s_uwt[wi] = uinc
            cute.arch.barrier()
            wpre = Int32(0)
            ctot = Int32(0)
            for w_ in cutlass.range_constexpr(BR_WARPS):
                uv_ = s_uwt[w_]
                wpre = wpre + isel(w_ < wi, uv_, Int32(0))
                ctot = ctot + uv_
            upos = utot + wpre + uinc - ucnt
            for q in cutlass.range_constexpr(UBW // (32 * BR_WARPS)):
                wv = uw[q]
                ucb = uc0 + ((UBW // (32 * BR_WARPS)) * tidx + q) * 32
                while wv != Int32(0):
                    lb_ = wv & (Int32(0) - wv)
                    st(mTil, tlb + Int64(upos), ucb + cute.arch.popc(lb_ - Int32(1)))
                    upos = upos + 1
                    wv = wv ^ lb_
            utot = utot + ctot
            uc0 = uc0 + UBW * 32
            cute.arch.barrier()
        ushared = utot <= Int32(UBW)
        if ushared:
            for ui in cutlass.range(tidx, utot, 32 * BR_WARPS):
                s_ubm[ui] = ld(mTil, tlb + Int64(ui))
        cute.arch.barrier()
        # Replace each pair column in-place with its rank in this block's gathered union.  List heads and both
        # attention sweeps reuse the rank, avoiding repeated warp lower-bound searches.
        for rr in cutlass.range_constexpr(32 // BR_WARPS):
            ur = wi + BR_WARPS * rr
            if ur < ublen:
                urow = p64 * NR64 + Int64(bs + ur)
                unp = ld(mNpair, urow)
                for uk in cutlass.range(lane, unp, 32):
                    ux = ld(mPcol, urow * Int64(PC) + Int64(uk))
                    ulo = Int32(0)
                    uhi = utot
                    for _ in cutlass.range_constexpr(15):
                        if ulo < uhi:
                            um = (ulo + uhi) // Int32(2)
                            uv = Int32(0)
                            if ushared:
                                uv = s_ubm[um]
                            else:
                                uv = ld(mTil, tlb + Int64(um))
                            less = uv < ux
                            uhi = isel(less, uhi, um)
                            ulo = isel(less, um + 1, ulo)
                    st(mPcol, urow * Int64(PC) + Int64(uk), ulo)
        cute.arch.barrier()
        if wi == 0:
            blo = Int32(0)
            bhi = utot
            # The union of rows with any live dense head.  A per-block table is shared by all dense heads, so this
            # union is conservative for every head; raw labels are used only by equality in the outward run scans.
            rr = bs + lane
            okr = rr < be
            co = cb64 + Int64(cutlass.min(rr, be - 1))
            ro = p64 * NR64 + Int64(cutlass.min(rr, be - 1))
            dlr = okr and not okr
            if okr and ld(mAmask, co) != 0 and ld(mSid, co) >= 0:
                for hq in cutlass.range_constexpr(HL_ // 4):
                    h4 = ld_f4(mHm, ro * Int64(H_) + Int64(HL_ + 4 * hq))
                    for e in cutlass.range_constexpr(4):
                        dlr = dlr or h4[e] != Float32(0.0)
            bl = cute.arch.vote_ballot_sync(dlr)
            fr = isel(dlr, lane, Int32(32))
            lr = isel(dlr, lane, Int32(-1))
            BIGF = Float32(3.0e38)
            px = ld(mPos, co * Int64(3))
            py = ld(mPos, co * Int64(3) + Int64(1))
            pz = ld(mPos, co * Int64(3) + Int64(2))
            s_rpos[lane, 0] = px
            s_rpos[lane, 1] = py
            s_rpos[lane, 2] = pz
            s_rsid[lane] = ld(mSid, co)
            s_rlive[lane] = isel(dlr, 1, 0)
            r0x = fsel(dlr, px, BIGF)
            r0y = fsel(dlr, py, BIGF)
            r0z = fsel(dlr, pz, BIGF)
            r1x = fsel(dlr, px, -BIGF)
            r1y = fsel(dlr, py, -BIGF)
            r1z = fsel(dlr, pz, -BIGF)
            for sh in cutlass.range_constexpr(5):
                fr = cutlass.min(fr, cute.arch.shuffle_sync_bfly(fr, offset=1 << sh))
                lr = cutlass.max(lr, cute.arch.shuffle_sync_bfly(lr, offset=1 << sh))
                r0x = cute.arch.fmin(r0x, cute.arch.shuffle_sync_bfly(r0x, offset=1 << sh))
                r0y = cute.arch.fmin(r0y, cute.arch.shuffle_sync_bfly(r0y, offset=1 << sh))
                r0z = cute.arch.fmin(r0z, cute.arch.shuffle_sync_bfly(r0z, offset=1 << sh))
                r1x = cute.arch.fmax(r1x, cute.arch.shuffle_sync_bfly(r1x, offset=1 << sh))
                r1y = cute.arch.fmax(r1y, cute.arch.shuffle_sync_bfly(r1y, offset=1 << sh))
                r1z = cute.arch.fmax(r1z, cute.arch.shuffle_sync_bfly(r1z, offset=1 << sh))
            if lane == 0:
                st(mBr, bo, blo)
                st(mBr, bo + Int64(1), bhi)
                s_x[0] = isel(bl != Int32(0), 1, 0)
                s_x[1] = R0 + bs + cutlass.max(fr, Int32(0))
                s_x[2] = R0 + bs + cutlass.max(lr, Int32(0))
                s_rb[0] = r0x
                s_rb[1] = r0y
                s_rb[2] = r0z
                s_rb[3] = r1x
                s_rb[4] = r1y
                s_rb[5] = r1z
        cute.arch.barrier()
        dlive = s_x[0] != Int32(0)
        da = Int32(0)
        db = Int32(0)
        if dlive:
            # backward scan: a = first column of the run holding column cf (CTA-wide, 1024 columns per step)
            cf = s_x[1]
            cl = s_x[2]
            sf = ld(mSid, p64 * Int64(N) + Int64(cf))
            sl = ld(mSid, p64 * Int64(N) + Int64(cl))
            found = Int32(0)
            step = Int32(0)
            da = Int32(0)
            while found == Int32(0):
                off = step * (32 * BR_WARPS) + tidx + 1
                c = cf - off
                mis = c < 0
                if c >= 0:
                    mis = ld(mSid, p64 * Int64(N) + Int64(c)) != sf
                bw = cute.arch.vote_ballot_sync(mis)
                if lane == 0:
                    s_lo[wi] = isel(
                        bw != Int32(0),
                        step * (32 * BR_WARPS)
                        + wi * 32
                        + cute.arch.popc((bw & (Int32(0) - bw)) - Int32(1))
                        + 1,
                        Int32(0x7FFFFFFF),
                    )
                cute.arch.barrier()
                mo = isel(lane < BR_WARPS, s_lo[cutlass.min(lane, BR_WARPS - 1)], Int32(0x7FFFFFFF))
                for sh in cutlass.range_constexpr(5):
                    mo = cutlass.min(mo, cute.arch.shuffle_sync_bfly(mo, offset=1 << sh))
                if mo != Int32(0x7FFFFFFF):
                    found = Int32(1)
                    da = cf - mo + 1
                step = step + 1
                cute.arch.barrier()
            # forward scan: b = first column after cl outside its run
            found = Int32(0)
            step = Int32(0)
            db = N
            while found == Int32(0):
                off = step * (32 * BR_WARPS) + tidx + 1
                c = cl + off
                mis = c >= N
                if c < N:
                    mis = ld(mSid, p64 * Int64(N) + Int64(c)) != sl
                bw = cute.arch.vote_ballot_sync(mis)
                if lane == 0:
                    s_hi[wi] = isel(
                        bw != Int32(0),
                        step * (32 * BR_WARPS)
                        + wi * 32
                        + cute.arch.popc((bw & (Int32(0) - bw)) - Int32(1))
                        + 1,
                        Int32(0x7FFFFFFF),
                    )
                cute.arch.barrier()
                mo = isel(lane < BR_WARPS, s_hi[cutlass.min(lane, BR_WARPS - 1)], Int32(0x7FFFFFFF))
                for sh in cutlass.range_constexpr(5):
                    mo = cutlass.min(mo, cute.arch.shuffle_sync_bfly(mo, offset=1 << sh))
                if mo != Int32(0x7FFFFFFF):
                    found = Int32(1)
                    db = cl + mo
                step = step + 1
                cute.arch.barrier()
        # Precompact dense 32-column starts once per row block only when the range is long enough to amortize this pass.
        # Short ranges (<= 8 tiles) and ranges beyond the PC-start capacity record -1 and take the dense kernel's exact,
        # uncapped inline path.  Within each 32-tile batch, warp leaders form a stable warp-prefix so output starts remain
        # ascending and deterministic.
        dcount = Int32(0)
        raw_tiles = (db - da + Int32(31)) // Int32(32)
        dbo = base + Int64(bx)
        # the block's dense column list: from its first row's PC-slot region, capacity rows x PC columns
        dtl = (p64 * NR64 + Int64(bs)) * Int64(PC)
        dcap = (be - bs) * PC
        if dlive:
            if raw_tiles > Int32(8) and raw_tiles <= PC:
                if tidx == 0:
                    s_x[3] = Int32(0)
                    s_x[4] = da
                cute.arch.barrier()
                ccut = ld(mPar, Int64(4)) * Float32(1.001) + Float32(1.0e-3)
                ccut2 = ccut * ccut
                BIGF = Float32(3.0e38)
                use_exact = raw_tiles > Int32(16)
                for tb in cutlass.range(0, raw_tiles, BR_WARPS):
                    ti = tb + wi
                    j0 = da + Int32(32) * ti
                    jc = j0 + lane
                    tvl = ti < raw_tiles and jc < db and jc < N
                    co = p64 * Int64(N) + Int64(cutlass.min(jc, N - 1))
                    tvl = tvl and ld(mAmask, co) != 0
                    qx = ld(mPos, co * Int64(3))
                    qy = ld(mPos, co * Int64(3) + Int64(1))
                    qz = ld(mPos, co * Int64(3) + Int64(2))
                    qsid = ld(mSid, co)
                    q0x = fsel(tvl, qx, BIGF)
                    q0y = fsel(tvl, qy, BIGF)
                    q0z = fsel(tvl, qz, BIGF)
                    q1x = fsel(tvl, qx, -BIGF)
                    q1y = fsel(tvl, qy, -BIGF)
                    q1z = fsel(tvl, qz, -BIGF)
                    for sh in cutlass.range_constexpr(5):
                        q0x = cute.arch.fmin(q0x, cute.arch.shuffle_sync_bfly(q0x, offset=1 << sh))
                        q0y = cute.arch.fmin(q0y, cute.arch.shuffle_sync_bfly(q0y, offset=1 << sh))
                        q0z = cute.arch.fmin(q0z, cute.arch.shuffle_sync_bfly(q0z, offset=1 << sh))
                        q1x = cute.arch.fmax(q1x, cute.arch.shuffle_sync_bfly(q1x, offset=1 << sh))
                        q1y = cute.arch.fmax(q1y, cute.arch.shuffle_sync_bfly(q1y, offset=1 << sh))
                        q1z = cute.arch.fmax(q1z, cute.arch.shuffle_sync_bfly(q1z, offset=1 << sh))
                    gx = cute.arch.fmax(cute.arch.fmax(q0x - s_rb[3], s_rb[0] - q1x), Float32(0.0))
                    gy = cute.arch.fmax(cute.arch.fmax(q0y - s_rb[4], s_rb[1] - q1y), Float32(0.0))
                    gz = cute.arch.fmax(cute.arch.fmax(q0z - s_rb[5], s_rb[2] - q1z), Float32(0.0))
                    gx = cute.arch.fmin(gx, Float32(1.0e18))
                    gy = cute.arch.fmin(gy, Float32(1.0e18))
                    gz = cute.arch.fmin(gz, Float32(1.0e18))
                    keep = ti < raw_tiles and gx * gx + gy * gy + gz * gz <= ccut2
                    if use_exact:
                        any_pair = tvl and not tvl
                        if keep:
                            for rr_ in cutlass.range_constexpr(32):
                                dx_ = s_rpos[rr_, 0] - qx
                                dy_ = s_rpos[rr_, 1] - qy
                                dz_ = s_rpos[rr_, 2] - qz
                                same_ = s_rlive[rr_] != Int32(0) and s_rsid[rr_] == qsid
                                any_pair = any_pair or (
                                    tvl and same_ and dx_ * dx_ + dy_ * dy_ + dz_ * dz_ <= ccut2
                                )
                        bits = cute.arch.vote_ballot_sync(any_pair)
                        if lane == 0:
                            s_bits[wi] = bits
                        cute.arch.barrier()
                        # gathered close columns, ascending (warp = 32-column window of the batch, lane = column)
                        cbase = s_x[3]
                        wpre = Int32(0)
                        btot = Int32(0)
                        for w_ in cutlass.range_constexpr(BR_WARPS):
                            cw_ = cute.arch.popc(s_bits[w_])
                            wpre = wpre + isel(w_ < wi, cw_, Int32(0))
                            btot = btot + cw_
                        if any_pair:
                            opos = (
                                cbase
                                + wpre
                                + cute.arch.popc(bits & ((Int32(1) << lane) - Int32(1)))
                            )
                            if opos < dcap:
                                st(mDTil, dtl + Int64(opos), jc)
                        cute.arch.barrier()
                        if tidx == 0:
                            s_x[3] = cbase + btot
                    else:
                        # every column of a kept window (a superset of its close columns), ascending
                        cnw = isel(
                            keep, cutlass.max(cutlass.min(Int32(32), db - j0), Int32(0)), Int32(0)
                        )
                        if lane == 0:
                            s_lo[wi] = cnw
                        cute.arch.barrier()
                        cbase = s_x[3]
                        wpre = Int32(0)
                        btot = Int32(0)
                        for w_ in cutlass.range_constexpr(BR_WARPS):
                            cw_ = s_lo[w_]
                            wpre = wpre + isel(w_ < wi, cw_, Int32(0))
                            btot = btot + cw_
                        if lane < cnw:
                            opos = cbase + wpre + lane
                            if opos < dcap:
                                st(mDTil, dtl + Int64(opos), jc)
                        cute.arch.barrier()
                        if tidx == 0:
                            s_x[3] = cbase + btot
                cute.arch.barrier()
                dcount = s_x[3]
                if dcount > dcap:
                    dcount = Int32(-1)
            else:
                dcount = Int32(-1)
        if tidx == 0:
            st(mBr, bo + Int64(2), da)
            st(mBr, bo + Int64(3), db)
            st(mDcnt, dbo, dcount)


BM2 = 32  # query rows per CTA of k_attnL32 (8 warps, 2 CTAs / SM: single-stage key buffers)
NTH2 = 256
RWS = 12  # k_attn4_32 per-row statistics slots
DCACHE = 8  # dense sweep-0 score fragments cached in TMEM columns 256..511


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
                    Float32,
                    16,
                ),
                cute.make_layout(8),
            ),
            rqd[None, e],
        )


# ----------------------------------------------------------------------------------------------- bf16x6 operand arithmetic
# Every tensor-core product is bf16x6 (rule 24): each fp32 operand element x is split ON CHIP into three bf16 pieces
# x = hi + mid + lo (hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid); the residuals are exact in fp32), and
# A B = sum of the six piece products of order >= 2^-16 relative, small terms first.  The pieces live in three bf16
# smem tiles per operand (split once per tile load / elementwise store, reused by every MMA of the tile).  Every
# bounded run of piece MMAs goes into a fresh partial accumulator that is promoted into the fp32 main accumulator by
# an fp32 (round-to-nearest) add: per 32-wide k slice of the score MMAs, per key tile of the row-output MMAs, and per
# tile of the column-output MMAs (whose partials are promoted by the fp32 atomic add into g2_k / g2_v).
NPX3 = 2  # bf16 pieces per fp32 operand on the MMA paths (hi, mid)
X3_SMALL = (
    (1, 0),
    (0, 1),
)  # bf16x3 small terms (A piece, B piece): mid.hi, hi.mid (hi.hi separately)


def alloc3(smem, dtype, layout, align):
    """two smem tiles of one layout: the (hi, mid) bf16 pieces of one operand tile (bf16x3: no lo piece, None)."""
    return (
        smem.allocate_tensor(dtype, layout, byte_alignment=align),
        smem.allocate_tensor(dtype, layout, byte_alignment=align),
        None,
    )


def view3(s3, layout, off=0):
    """the same view (layout, element offset) of each piece tile."""
    return (
        cute.make_tensor(s3[0].iterator + off, layout),
        cute.make_tensor(s3[1].iterator + off, layout),
        None,
    )


@cute.jit
def bf_widen8(h: cute.Tensor, shape_like: cute.Tensor):
    hw = cute.recast_tensor(h, Int32)
    u = cute.make_rmem_tensor_like(shape_like, Int32)
    for i in cutlass.range_constexpr(cute.size(hw)):
        u[2 * i] = hw[i] << 16
        u[2 * i + 1] = hw[i] & Int32(-65536)
    return cute.recast_tensor(u, Float32)


@cute.jit
def split_vec4(f: cute.Tensor):
    x = f.load()
    h = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
    h.store(x.to(BFloat16))
    r1 = x - bf_widen8(h, f).load()
    m = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
    m.store(r1.to(BFloat16))
    return h, m  # bf16x3: no lo piece


@cute.jit
def split_st8(f: cute.Tensor, sh: cute.Tensor, sm: cute.Tensor, sl: cute.Tensor, off):
    """8 fp32 (register tensor) -> bf16 hi / mid (bf16x3: mid = bf16 of the hi residual; sl unused, no lo piece) ->
    one 16-byte store per piece tile at element offset off."""
    v = f.load()
    hv = v.to(BFloat16)
    hb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    hb.store(hv)
    r1 = v - bf_widen8(hb, f).load()
    mv = r1.to(BFloat16)
    mb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    mb.store(mv)
    b = hb
    cute.autovec_copy(b, cute.make_tensor(sptr(sh, off, BFloat16, 16), cute.make_layout(8)))
    b2 = mb
    cute.autovec_copy(b2, cute.make_tensor(sptr(sm, off, BFloat16, 16), cute.make_layout(8)))


def acc_add(acc, part):
    """promotion: acc += part (fp32, round to nearest; packed f32x2 adds: two independent IEEE adds each)."""
    n = cute.size(acc)
    for e2 in range(n // 2):
        e0 = 2 * e2
        acc[e0], acc[e0 + 1] = cute.arch.add_packed_f32x2(
            (acc[e0], acc[e0 + 1]), (part[e0], part[e0 + 1])
        )
    if n % 2 == 1:
        acc[n - 1] = acc[n - 1] + part[n - 1]


def mma5x6(tm, thr, aS, aSd, aP, aPd, Q3, Qd3, Go3, K3, Kd3, V3, Vd3, cpA, cpB):
    """S = Q K^T, Sd = Qd K^T + Q Kd^T, P = Go V^T, Pd = Go Vd^T in bf16x3 (hi.hi + hi.mid + mid.hi) over DH (accumulators zero on entry).
    The two small piece products of the five GEMMs go into small partials (fresh per 64 k), hi.hi into its own
    partials (k 0..63 in the zero accumulators, k 64..127 fresh): no small term is ever added into a large
    accumulator (the scores feed exp: their absolute error is p's relative error); every promotion is an fp32
    round-to-nearest add."""
    A_ops = (Q3, Qd3, Go3)
    B_ops = (K3, Kd3, V3, Vd3)
    rA = []
    cA = []
    vA = []
    for x in A_ops:
        rr = []
        cc = []
        vv = []
        for i in range(NPX3):
            r = tm.make_fragment_A(thr.partition_A(x[i]))
            rr.append(r)
            cc.append(cpA.partition_S(x[i]))
            vv.append(cpA.retile(r))
        rA.append(rr)
        cA.append(cc)
        vA.append(vv)
    rB = []
    cB = []
    vB = []
    for x in B_ops:
        rr = []
        cc = []
        vv = []
        for i in range(NPX3):
            r = tm.make_fragment_B(thr.partition_B(x[i]))
            rr.append(r)
            cc.append(cpB.partition_S(x[i]))
            vv.append(cpB.retile(r))
        rB.append(rr)
        cB.append(cc)
        vB.append(vv)
    nk = cute.size(cA[0][0].shape[2])
    accs = (aS, aSd, aP, aPd)
    small = [cute.make_rmem_tensor_like(a) for a in accs]
    big = [cute.make_rmem_tensor_like(a) for a in accs]

    def load(kb):
        for o in range(3):
            for i in range(NPX3):
                cute.copy(cpA, cA[o][i][None, None, kb], vA[o][i][None, None, kb])
        for o in range(4):
            for i in range(NPX3):
                cute.copy(cpB, cB[o][i][None, None, kb], vB[o][i][None, None, kb])

    def gemm5(parts, a, b, kb):
        cute.gemm(tm, parts[0], rA[0][a][None, None, kb], rB[0][b][None, None, kb], parts[0])
        cute.gemm(tm, parts[1], rA[1][a][None, None, kb], rB[0][b][None, None, kb], parts[1])
        cute.gemm(tm, parts[2], rA[2][a][None, None, kb], rB[2][b][None, None, kb], parts[2])
        cute.gemm(tm, parts[3], rA[2][a][None, None, kb], rB[3][b][None, None, kb], parts[3])
        cute.gemm(tm, parts[1], rA[0][a][None, None, kb], rB[1][b][None, None, kb], parts[1])

    load(0)
    for kb in range(nk):
        if kb % 4 == 0:
            for pt in small:
                pt.fill(0.0)
        if kb == 4:
            for pt in big:
                pt.fill(0.0)
        if kb < nk - 1:
            load(kb + 1)
        for a, b in X3_SMALL:
            gemm5(small, a, b, kb)
        # hi.hi: k 0..63 straight into the (zero on entry) accumulators, k 64..127 into a fresh partial
        gemm5(accs if kb < 4 else big, 0, 0, kb)
        if kb % 4 == 3 or kb == nk - 1:
            for ac, pt in zip(accs, small):
                acc_add(ac, pt)
        if kb == nk - 1 and nk > 4:
            for ac, pt in zip(accs, big):
                acc_add(ac, pt)


@cute.jit
def fetch_rows(
    mQ,
    mGo,
    fq: cute.Tensor,
    fg: cute.Tensor,
    p64,
    h64,
    N,
    i0,
    tidx,
    sq_p,
    sq_h,
    sq_n,
    sgo_p,
    sgo_n,
    sgo_h,
):
    """the row tiles of q / go (fp32, strided: 16-byte vector loads along the unit-stride dim) -> registers."""
    for e in cutlass.range_constexpr(BM2 * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        ri = cutlass.min(i0 + r, N - 1)
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mQ, p64 * sq_p + h64 * sq_h + Int64(ri) * sq_n + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fq[None, e],
        )
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mGo, p64 * sgo_p + Int64(ri) * sgo_n + h64 * sgo_h + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fg[None, e],
        )


@cute.jit
def fetch_kdk_g(
    mK,
    mDk,
    fk: cute.Tensor,
    fkd: cute.Tensor,
    p64,
    N64,
    h64,
    mTil,
    tlb,
    nU,
    t,
    tidx,
    sk_p,
    sk_h,
    sk_n,
):
    """fetch_kdk of gathered key tile t: row r of the tile is column mTil[tlb + 32 t + r] (the last column repeated
    past the tile's count)."""
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        rj = ld(mTil, tlb + Int64(cutlass.min(32 * t + r, nU - 1)))
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mK, p64 * sk_p + h64 * sk_h + Int64(rj) * sk_n + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fk[None, e],
        )
        wo = ((p64 * Int64(H_) + h64) * N64 + Int64(rj)) * Int64(DH_) + Int64(seg)
        cute.autovec_copy(
            cute.make_tensor(sptr(mDk, wo, Float32, 16), cute.make_layout(8)), fkd[None, e]
        )


@cute.jit
def fetch_vdv_g(
    mV,
    mDv,
    fv: cute.Tensor,
    fvd: cute.Tensor,
    p64,
    N64,
    h64,
    mTil,
    tlb,
    nU,
    t,
    tidx,
    sv_p,
    sv_h,
    sv_n,
):
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        rj = ld(mTil, tlb + Int64(cutlass.min(32 * t + r, nU - 1)))
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mV, p64 * sv_p + h64 * sv_h + Int64(rj) * sv_n + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fv[None, e],
        )
        wo = ((p64 * Int64(H_) + h64) * N64 + Int64(rj)) * Int64(DH_) + Int64(seg)
        cute.autovec_copy(
            cute.make_tensor(sptr(mDv, wo, Float32, 16), cute.make_layout(8)), fvd[None, e]
        )


def frag8():
    """register staging of one thread's 2 x 8 fp32 of a 32-row operand tile."""
    return cute.make_rmem_tensor(cute.make_layout((8, BN * 16 // NTH2), stride=(1, 8)), Float32)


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
    NR64,
    NRS64,
    cb64,
    h64,
    NR,
    i0,
    blen,
    tidx,
    lane,
):
    """load_row_infoL2 for a row BLOCK [i0, i0 + blen) of the call's rows (amask / sid at the rows' COLUMN atoms
    cb64 + r): rows past the block length are inactive; the block's head-live flag (any live row) through a warp
    ballot (the whole last warp takes this branch)."""
    if tidx >= NTH2 - BM2:
        rr = tidx - (NTH2 - BM2)
        ri = i0 + rr
        inb = rr < blen
        ric = cutlass.min(ri, NR - 1)
        rao = p64 * NR64 + Int64(ric)
        am = ld(mAmask, cb64 + Int64(ric))
        sd = ld(mSid, cb64 + Int64(ric))
        hm = ld(mHm, rao * Int64(H_) + h64)
        rlse = ld(mLse, (p64 * Int64(H_) + h64) * NRS64 + Int64(ric))
        np_ = ld(mNpair, rao)
        rok = inb and am != 0 and sd >= 0 and hm != Float32(0.0)
        sRow[rr, 0] = fsel(inb, rlse, 0.0)
        sRow[rr, 1] = fsel(rok, 1.0, 0.0)
        sRow[rr, 2] = fsel(inb, Float32(sd), -1.0)
        sNp[rr] = isel(rok, np_, 0)
        bl = cute.arch.vote_ballot_sync(rok)
        if lane == 0:
            sAct[0] = bl


# ----------------------------------------------------------------------------------------------- list attention, UMMA outputs
# k_attnL32u: k_attnL32 with sweep 1's output products on the 5th-gen tensor cores (tcgen05, single-thread issue,
# fp32 TMEM accumulators).  The row / key operand piece tiles use the UMMA-canonical 128-byte-swizzled layout of the
# MN-major (128 head-dim x 32 rows) operand: element (row r, head-dim c) at 2048 (c / 64) + 64 r + (c mod 64), the
# 16-byte chunks XOR-swizzled by r mod 8 -- the same bytes the sweep-0 ldmatrix views read as (rows x head-dim)
# K-major tiles.  The elementwise piece tiles (32 x 32) use the 64-byte swizzle, read as K-major B (row outputs) and
# as MN-major B (column outputs).  Every output product is the transposed one: g2_q^T = K^T dSd^T + Kd^T dS^T,
# g2_go^T = V^T Pd^T + Vd^T P^T (M = head dim, N = rows), g2_k^T = Q^T dSd + Qd^T dS, g2_v^T = Go^T Pd (N = keys);
# six piece products per product (small terms first), one fresh TMEM partial per key tile, promoted into the fp32
# register accumulators (rows) or by the fp32 atomic add (columns).
import cutlass.pipeline as _cpipe  # noqa: E402
import cutlass.utils as _cutils  # noqa: E402
import cutlass.utils.blackwell_helpers as _sm100  # noqa: E402
from cutlass.cute.nvgpu import OperandMajorMode as _OMM  # noqa: E402
from cutlass.cute.nvgpu import tcgen05 as _tc5  # noqa: E402

OPT_E = BM2 * DH_  # bf16 elements of one swizzled operand piece tile
ELT_E = BM2 * BN  # bf16 elements of one swizzled elementwise piece tile
LELU = max(
    8 * ELT_E, BM2 * LDR * 4 * 2
)  # elementwise piece tiles / raw score tile (fp32 x 4 interleaved)


def ofs_op(r, seg):
    """element offset of (row r, head-dim column seg (multiple of 8)) in a swizzled operand piece tile."""
    return (seg >> 6) * 2048 + r * 64 + ((((seg & 63) >> 3) ^ (r & 7)) << 3)


def ofs_el(r, c):
    """element offset of (row r, key column c) in a swizzled (64-byte) elementwise piece tile."""
    return r * BN + ((((c >> 3) ^ ((r >> 1) & 3)) << 3) | (c & 7))


@cute.jit
def store_rows_sw(fq: cute.Tensor, fg: cute.Tensor, sQh, sQm, sQl, sGoh, sGom, sGol, tidx):
    for e in cutlass.range_constexpr(BM2 * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        o = ofs_op(r, seg)
        split_st8(fq[None, e], sQh, sQm, sQl, o)
        split_st8(fg[None, e], sGoh, sGom, sGol, o)


@cute.jit
def store_qd_sw(rqd, sQdh, sQdm, sQdl, tidx):
    for e in cutlass.range_constexpr(BM2 * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        split_st8(rqd[None, e], sQdh, sQdm, sQdl, ofs_op(r, seg))


@cute.jit
def store_keys_sw(
    fk: cute.Tensor,
    fv: cute.Tensor,
    fkd: cute.Tensor,
    fvd: cute.Tensor,
    sKh,
    sKm,
    sKl,
    sVh,
    sVm,
    sVl,
    sKdh,
    sKdm,
    sKdl,
    sVdh,
    sVdm,
    sVdl,
    tidx,
):
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        do_ = ofs_op(r, seg)
        split_st8(fk[None, e], sKh, sKm, sKl, do_)
        split_st8(fv[None, e], sVh, sVm, sVl, do_)
        split_st8(fkd[None, e], sKdh, sKdm, sKdl, do_)
        split_st8(fvd[None, e], sVdh, sVdm, sVdl, do_)


def umma_x6n(tm64, tm32, acc64, acc32, A3, B64, B3, first):
    """bf16x3 (hi.hi + hi.mid + mid.hi; mid = bf16 of the hi residual) of A B into TMEM, two 32-column groups g0 | g1:
    per 16-deep k block one N = 64 instruction A_hi [B_hi | B_mid] (g0 hi.hi, g1 hi.mid) and one N = 32 instruction
    A_mid B_hi into g1 (acc32 = the g1 view): the small terms never enter the hi.hi accumulator; the drain sums
    g1 + g0 in fp32 (round to nearest).  B64: the stacked (hi, mid) piece fragment (N = 64), B3: single pieces."""
    for kb in range(2):
        tm64.set(_tc5.Field.ACCUMULATE, not (first and kb == 0))
        cute.gemm(tm64, acc64, A3[0][None, None, kb, 0], B64[None, None, kb, 0], acc64)
        tm32.set(_tc5.Field.ACCUMULATE, True)
        cute.gemm(tm32, acc32, A3[1][None, None, kb, 0], B3[0][None, None, kb, 0], acc32)


class _ILLayout:
    """(swizzle, layout) pair as used by the fragment builders: x.inner / x.outer."""

    def __init__(self, inner, outer):
        self.inner = inner
        self.outer = outer


def il_layout_a(la, T):
    """the MN-major (head dim 128 x 32 rows) A-operand layout of make_smem_layout_a ((((64, 2), 16), 1, 2, 1) :
    (((1, 2048), 64), 0, 1024, 0) elements) for a piece sub-tile of an interleaved region of T sub-tiles per head-dim
    half: the second head-dim half sits T * 2048 elements on (LBO), everything else is the plain tile's."""
    return _ILLayout(
        la.inner,
        cute.make_layout((((64, 2), 16), 1, 2, 1), stride=(((1, T * 2048), 64), 0, 1024, 0)),
    )


def ofs_il(r, seg, T):
    """element offset of (row r, head-dim column seg (multiple of 8)) in an interleaved operand region of T piece
    sub-tiles per head-dim half (k_attnL32u): head dims 0-63 of every sub-tile first, then 64-127; sub-tile t at
    + t * 2048 elements, 128-byte swizzled 32-row tiles as ofs_op."""
    return (seg >> 6) * (T * 2048) + r * 64 + ((((seg & 63) >> 3) ^ (r & 7)) << 3)


@cute.jit
def split_st8_il(f: cute.Tensor, s: cute.Tensor, oh, om):
    """8 fp32 -> bf16 hi / mid (bf16x3) -> 16-byte stores at element offsets oh / om of s; returns the pieces."""
    v = f.load()
    hb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    hb.store(v.to(BFloat16))
    r1 = v - bf_widen8(hb, f).load()
    mb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    mb.store(r1.to(BFloat16))
    cute.autovec_copy(hb, cute.make_tensor(sptr(s, oh, BFloat16, 16), cute.make_layout(8)))
    cute.autovec_copy(mb, cute.make_tensor(sptr(s, om, BFloat16, 16), cute.make_layout(8)))
    return hb, mb


@cute.jit
def store_rows_il(
    fq: cute.Tensor, fg: cute.Tensor, rqd: cute.Tensor, sX: cute.Tensor, sY: cute.Tensor, tidx
):
    """row operands into the interleaved row regions: X = (q hi, q mid, dd_q hi, dd_q mid), Y = (go hi, go mid, q hi,
    q mid) per head-dim half."""
    for e in cutlass.range_constexpr(BM2 * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        o = ofs_il(r, seg, 4)
        hb, mb = split_st8_il(fq[None, e], sX, o, o + 2048)
        cute.autovec_copy(
            hb, cute.make_tensor(sptr(sY, o + 4096, BFloat16, 16), cute.make_layout(8))
        )
        cute.autovec_copy(
            mb, cute.make_tensor(sptr(sY, o + 6144, BFloat16, 16), cute.make_layout(8))
        )
        split_st8_il(rqd[None, e], sX, o + 4096, o + 6144)
        split_st8_il(fg[None, e], sY, o, o + 2048)


@cute.jit
def store_keys_il(
    fk: cute.Tensor, fv: cute.Tensor, fkd: cute.Tensor, fvd: cute.Tensor, sKV: cute.Tensor, tidx
):
    """key operands into the interleaved key region: (k, dd_k, v, dd_v) x (hi, mid) per head-dim half."""
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        o = ofs_il(r, seg, 8)
        split_st8_il(fk[None, e], sKV, o, o + 2048)
        split_st8_il(fkd[None, e], sKV, o + 4096, o + 6144)
        split_st8_il(fv[None, e], sKV, o + 8192, o + 10240)
        split_st8_il(fvd[None, e], sKV, o + 12288, o + 14336)


def umma_s0(tm, D, A2, B2, first):
    """D (TMEM) += A B^T over K = 128 on tcgen05: A2 / B2 = the operand fragments of head dims 0-63 / 64-127 (four
    16-deep instructions each); first: D starts fresh."""
    n = 0
    for kc in range(2):
        for kb in range(4):
            tm.set(_tc5.Field.ACCUMULATE, not (first and n == 0))
            cute.gemm(tm, D, A2[kc][None, None, kb, 0], B2[kc][None, None, kb, 0], D)
            n += 1


@cute.kernel
def k_attnL32u(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mBlk: cute.Tensor,
    mBor: cute.Tensor,
    mRec1: cute.Tensor,
    mRec2: cute.Tensor,
    mBm: cute.Tensor,
    mBr: cute.Tensor,
    mTil: cute.Tensor,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    NR: Int32,
    N: Int32,
    NRS: Int32,
    R0: Int32,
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
    mBord: cute.Tensor,
    alpt: cutlass.Constexpr[int],
):
    """LIST heads (as k_attnL32): CTA per (row BLOCK of <= 32 rows, head, pack), 8 warps, 1 CTA / SM.  Sweep 0 (score
    MMAs, mma.sync bf16x6 through ldmatrix of the swizzled piece tiles) and the pair-sparse softmax walks are those of
    k_attnL32; sweep 1's output products run on tcgen05 (see the section comment): warp 0 issues them after the pair
    walk, a tcgen05.commit arrives on an mbarrier, warps 0-3 / 4-7 drain the row partials (g2_q / g2_go, 128 lanes =
    head dim, 32 columns = rows) and the column partials (g2_k / g2_v) from TMEM."""
    # PDL secondary of the dense kernel: it reads only inputs and the gate / block passes (complete before the dense kernel started) until
    # its griddepcontrol_wait (before the first global write, sweep 0), and writes the list heads' outputs (disjoint from the dense heads');
    # k_lbwd2 after it waits for this grid before reading its pair records
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    b0_, b1_, b2_ = cute.arch.block_idx()
    _, g1_, g2_ = cute.arch.grid_dim()
    # alpt (compile time): grid (head, pack, rank) -- every pack's heaviest row blocks first; else (row block, head, pack)
    if cutlass.const_expr(alpt != 0):
        hx = b0_
        pz = b1_
        npk = g1_
    else:
        hx = b1_
        pz = b2_
        npk = g2_
    p = npk - 1 - pz
    bz = b0_
    if cutlass.const_expr(alpt != 0):
        bz = ld(mBord, Int64(p) * (Int64(NR) + Int64(2)) + Int64(b2_))
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    h = hx
    smem = cutlass.utils.SmemAllocator()
    opl = cute.make_layout(OPT_E)  # noqa: F841
    # interleaved operand regions (head dims 0-63 of every piece sub-tile, then 64-127): the sweep-0 tcgen05 operands
    # are contiguous row stacks -- X = (q, dd_q) x (hi, mid) and Y = (go, q) x (hi, mid) as M = 128, the key pieces
    # (k | dd_k, v, dd_v) x (hi, mid) as N = 64 / 192 -- and sweep 1 reads the same sub-tiles MN-major
    sX = smem.allocate_tensor(BFloat16, cute.make_layout(4 * OPT_E), byte_alignment=1024)
    sY = smem.allocate_tensor(BFloat16, cute.make_layout(4 * OPT_E), byte_alignment=1024)
    sKV = smem.allocate_tensor(BFloat16, cute.make_layout(8 * OPT_E), byte_alignment=1024)
    # the 12 elementwise piece tiles (sweep 1) and the raw score tile (sweep 0) share one region
    sEl = smem.allocate_tensor(BFloat16, cute.make_layout(LELU), byte_alignment=1024)
    ell = cute.make_layout(ELT_E)

    def el3(k):
        return (
            cute.make_tensor(sEl.iterator + (2 * k) * ELT_E, ell),
            cute.make_tensor(sEl.iterator + (2 * k + 1) * ELT_E, ell),
            None,
        )

    sP3 = el3(0)
    sPd3 = el3(1)
    sDS3 = el3(2)
    sDSd3 = el3(3)
    # sweep-0 raw scores (S, Sd, P, Pd) as two fp32 planes: A = the hi-row products (hi.hi + hi.mid), B = the mid-row
    # products (mid.hi); a score is A + B.  Plane A overlays the elementwise region (free during sweep 0)
    spl = cute.make_layout((4, BM2, LDR), stride=(BM2 * LDR, LDR, 1))
    sPA = cute.make_tensor(sptr(sEl, 0, Float32, 16), spl)
    sRow = smem.allocate_tensor(
        Float32, cute.make_layout((BM2, 4), stride=(4, 1)), byte_alignment=16
    )
    sAct = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    sNp = smem.allocate_tensor(Int32, cute.make_layout(BM2), byte_alignment=16)
    sMb = smem.allocate_tensor(Int64, cute.make_layout(4), byte_alignment=16)
    sPB = smem.allocate_tensor(Float32, spl, byte_alignment=16)
    sXp = smem.allocate_tensor(
        Float32, cute.make_layout((NTH2 // 32) * XPH * 32), byte_alignment=16
    )  # drain transpose
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    NRS64 = Int64(NRS)
    cb64 = p64 * N64 + Int64(R0)
    h64 = Int64(h)
    mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    tmR = cute.make_tiled_mma(mma_op, (2, 4, 1))  # (32, 32) score tiles (sweep 0)
    thrR = tmR.get_slice(tidx)
    ldA = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
    )
    ldB = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16
    )
    cpAkR = cute.make_tiled_copy_A(ldA, tmR).get_slice(tidx)  # noqa: F841
    cpBkR = cute.make_tiled_copy_B(ldB, tmR).get_slice(tidx)  # noqa: F841
    cS = thrR.partition_C(cute.make_identity_tensor((BM2, BN)))
    NE = cute.size(cS)  # noqa: F841
    # sweep-0 ldmatrix views of the swizzled operand piece tiles (rows x head dim, K-major)
    opv = cute.make_composed_layout(  # noqa: F841
        cute.make_swizzle(3, 3, 3),
        0,
        cute.make_layout((BM2, (64, DH_ // 64)), stride=(64, (1, 2048))),
    )
    # sweep-1 tcgen05 MMAs: rows (A = key operand, MN-major; B = elementwise, K-major), columns (A = row operand,
    # MN-major; B = elementwise, MN-major); M = head dim 128, N = 32, K = 32 (two 16-deep instructions)
    opUR = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.K,
    )
    opUC = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.MN,
    )
    tmUR = cute.make_tiled_mma(opUR)
    tmUC = cute.make_tiled_mma(opUC)
    laU = _sm100.make_smem_layout_a(tmUR, (DH_, BN, BM2), BFloat16, 1)
    lbK = _sm100.make_smem_layout_b(tmUR, (DH_, BN, BM2), BFloat16, 1)
    lbM = _sm100.make_smem_layout_b(tmUC, (DH_, BN, BM2), BFloat16, 1)

    def fragA3(tm, s3):
        return [
            tm.make_fragment_A(cute.make_tensor(cute.recast_ptr(x.iterator, laU.inner), laU.outer))
            for x in s3
            if x is not None
        ]

    def fragB3(tm, lb, s3):
        return [
            tm.make_fragment_B(cute.make_tensor(cute.recast_ptr(x.iterator, lb.inner), lb.outer))
            for x in s3
            if x is not None
        ]

    laU8 = il_layout_a(laU, 8)
    laU4 = il_layout_a(laU, 4)

    def fragIL(tm, x, off, la):
        return tm.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(x.iterator + off, la.inner), la.outer)
        )

    uK = [fragIL(tmUR, sKV, 0, laU8), fragIL(tmUR, sKV, 2048, laU8)]
    uKd = [fragIL(tmUR, sKV, 4096, laU8), fragIL(tmUR, sKV, 6144, laU8)]
    uV = [fragIL(tmUR, sKV, 8192, laU8), fragIL(tmUR, sKV, 10240, laU8)]
    uVd = [fragIL(tmUR, sKV, 12288, laU8), fragIL(tmUR, sKV, 14336, laU8)]
    uQ = [fragIL(tmUC, sX, 0, laU4), fragIL(tmUC, sX, 2048, laU4)]
    uQd = [fragIL(tmUC, sX, 4096, laU4), fragIL(tmUC, sX, 6144, laU4)]
    uGo = [fragIL(tmUC, sY, 0, laU4), fragIL(tmUC, sY, 2048, laU4)]
    opUR6 = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, 2 * BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.K,
    )
    opUC6 = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, 2 * BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.MN,
    )
    tmUR6 = cute.make_tiled_mma(opUR6)
    tmUC6 = cute.make_tiled_mma(opUC6)
    lbK6 = _sm100.make_smem_layout_b(tmUR6, (DH_, 2 * BN, BM2), BFloat16, 1)
    # MN-major N = 64 B: two stacked 64-byte-swizzled piece tiles (the automatic atom choice would be the 128-byte one)
    lbM6 = _tc5.tile_to_mma_shape(
        _tc5.make_smem_layout_atom(_tc5.SmemLayoutAtomKind.MN_SW64, BFloat16),
        cute.append(tmUC6.partition_shape_B(cute.dice((DH_, 2 * BN, BM2), (None, 1, 1))), 1),
        (2, 1, 3),
    )

    def fragB6(tm, lb, s3):
        # the (hi, mid) piece tiles are contiguous: one N = 64 operand
        return tm.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(s3[0].iterator, lb.inner), lb.outer)
        )

    b6P_K = fragB6(tmUR6, lbK6, sP3)
    b6Pd_K = fragB6(tmUR6, lbK6, sPd3)
    b6DS_K = fragB6(tmUR6, lbK6, sDS3)
    b6DSd_K = fragB6(tmUR6, lbK6, sDSd3)
    b6Pd_M = fragB6(tmUC6, lbM6, sPd3)
    b6DS_M = fragB6(tmUC6, lbM6, sDS3)
    b6DSd_M = fragB6(tmUC6, lbM6, sDSd3)
    # sweep-0 score products on tcgen05, K-major operands, K = 128 as two 64-wide halves (+8192 / +16384 elements):
    # chain 1 X (q hi, q mid, dd_q hi, dd_q mid rows; M = 128) x (k hi | k mid; N = 64); chain 2 Y (go hi, go mid,
    # q hi, q mid; M = 128) x (dd_k hi | dd_k mid | v hi | v mid | dd_v hi | dd_v mid; N = 192)
    opS1 = _tc5.MmaF16BF16Op(
        BFloat16, Float32, (128, 64, 16), _tc5.CtaGroup.ONE, _tc5.OperandSource.SMEM, _OMM.K, _OMM.K
    )
    opS2 = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (128, 192, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.K,
        _OMM.K,
    )
    tmS1 = cute.make_tiled_mma(opS1)
    tmS2 = cute.make_tiled_mma(opS2)
    laS1 = _sm100.make_smem_layout_a(tmS1, (128, 64, 64), BFloat16, 1)
    lbS1 = _sm100.make_smem_layout_b(tmS1, (128, 64, 64), BFloat16, 1)
    laS2 = _sm100.make_smem_layout_a(tmS2, (128, 192, 64), BFloat16, 1)
    lbS2 = _sm100.make_smem_layout_b(tmS2, (128, 192, 64), BFloat16, 1)
    accS1 = tmS1.make_fragment_C(tmS1.partition_shape_C((128, 64))).layout
    accS2 = tmS2.make_fragment_C(tmS2.partition_shape_C((128, 192))).layout

    bP_K = fragB3(tmUR, lbK, sP3)
    bPd_K = fragB3(tmUR, lbK, sPd3)
    bDS_K = fragB3(tmUR, lbK, sDS3)
    bDSd_K = fragB3(tmUR, lbK, sDSd3)
    bPd_M = fragB3(tmUC, lbM, sPd3)
    bDS_M = fragB3(tmUC, lbM, sDS3)
    bDSd_M = fragB3(tmUC, lbM, sDSd3)
    bbase = p64 * (NR64 + Int64(2))
    nb = ld(mBlk, bbase)
    bmk = ld(mBm, bbase + Int64(cutlass.min(bz, NR + 1)))
    # the block's row range and column count, issued with (not after) the liveness loads: a live block has bz < nb <= NR,
    # where the clamps are no-ops; a dead CTA's clamped loads stay in bounds and are unused
    i0s_ = ld(mBlk, bbase + Int64(cutlass.min(1 + bz, NR + 1)))
    i1s_ = ld(mBlk, bbase + Int64(cutlass.min(2 + bz, NR + 1)))
    nUs_ = ld(mBr, (bbase + Int64(cutlass.min(bz, NR + 1))) * Int64(4) + Int64(1))
    accL = tmUR.make_fragment_C(tmUR.partition_shape_C((DH_, BN))).layout
    accL6 = tmUR6.make_fragment_C(tmUR6.partition_shape_C((DH_, 2 * BN))).layout
    if bz < nb and ((bmk >> h) & 1) != 0:
        # TMEM: four (128 x 32) fp32 partials -- g2_q^T, g2_go^T (rows), g2_k^T, g2_v^T (columns)
        tmem = _cutils.TmemAllocator(
            barrier_for_retrieve=_cpipe.NamedBarrier(barrier_id=1, num_threads=NTH2)
        )
        tmem.allocate(16 * BN)
        tmem.wait_for_alloc()
        tptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()
        # four partials of two 32-column groups each: g2_q^T, g2_go^T, g2_k^T, g2_v^T at TMEM columns 0 / 64 / 128 / 192
        tAq = cute.make_tensor(tptr, accL)
        tAo = cute.make_tensor(tptr + 2 * BN, accL)
        tAk = cute.make_tensor(tptr + 4 * BN, accL)
        tAv = cute.make_tensor(tptr + 6 * BN, accL)
        tAq6 = cute.make_tensor(tptr, accL6)
        tAo6 = cute.make_tensor(tptr + 2 * BN, accL6)
        tAk6 = cute.make_tensor(tptr + 4 * BN, accL6)
        tAv6 = cute.make_tensor(tptr + 6 * BN, accL6)
        tAq1 = cute.make_tensor(tptr + BN, accL)
        tAo1 = cute.make_tensor(tptr + 3 * BN, accL)
        tAk1 = cute.make_tensor(tptr + 5 * BN, accL)
        tAv1 = cute.make_tensor(tptr + 7 * BN, accL)
        tld = _tc5.make_tmem_copy(
            cute.make_copy_atom(_tc5.Ld32x32bOp(_tc5.Repetition.x32), Float32), tAq
        )
        thrT = tld.get_slice(tidx % 128)
        grp = tidx // 128
        tSq = thrT.partition_S(tAq)
        tSo = thrT.partition_S(tAo)
        tSk = thrT.partition_S(tAk)
        tSv = thrT.partition_S(tAv)
        tSq1 = thrT.partition_S(tAq1)
        tSo1 = thrT.partition_S(tAo1)
        tSk1 = thrT.partition_S(tAk1)
        tSv1 = thrT.partition_S(tAv1)
        tDf = thrT.partition_D(cute.make_identity_tensor(tAq.shape))
        # sweep-0 score accumulators at TMEM columns 256 + 32 j: S hi-piece keys, S mid-piece keys, Sd x2, P x2, Pd x2
        tD1 = cute.make_tensor(tptr + 8 * BN, accS1)
        tD2 = cute.make_tensor(tptr + 10 * BN, accS2)
        # 32-column views: 0 / 1 chain 1 (k hi / k mid columns), 2-7 chain 2 (dd_k hi, dd_k mid, v hi, v mid, dd_v hi,
        # dd_v mid columns)
        tSD0 = [thrT.partition_S(cute.make_tensor(tptr + (8 + j) * BN, accL)) for j in range(8)]
        if tidx == 0:
            cute.arch.mbarrier_init(sMb.iterator, 1)
            cute.arch.mbarrier_init(sMb.iterator + 1, 1)
            cute.arch.mbarrier_init(sMb.iterator + 2, 1)
        cute.arch.mbarrier_init_fence()
        i0 = i0s_
        blen = i1s_ - i0
        # list key tiles: the block's greedy 32-column windows over its pair columns (k_blockrange)
        nU = nUs_
        nJ = (nU + 31) // 32
        tlb = (p64 * NR64 + Int64(i0)) * Int64(PC)
        rqd = cute.make_rmem_tensor(cute.make_layout((8, BM2 * 16 // NTH2), stride=(1, 8)), Float32)
        fetch_qd2(mDq, rqd, p64, NRS64, h64, NR, i0, tidx)
        fq0 = frag8()
        fg0 = frag8()
        fetch_rows(mQ, mGo, fq0, fg0, p64, h64, NR, i0, tidx, sq_p, sq_h, sq_n, sgo_p, sgo_n, sgo_h)
        ifk = frag8()
        ifkd = frag8()
        ifv = frag8()
        ifvd = frag8()
        if nJ > 0:
            fetch_kdk_g(
                mK, mDk, ifk, ifkd, p64, N64, h64, mTil, tlb, nU, Int32(0), tidx, sk_p, sk_h, sk_n
            )
            fetch_vdv_g(
                mV, mDv, ifv, ifvd, p64, N64, h64, mTil, tlb, nU, Int32(0), tidx, sv_p, sv_h, sv_n
            )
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
            NR64,
            NRS64,
            cb64,
            h64,
            NR,
            i0,
            blen,
            tidx,
            lane,
        )
        cute.arch.barrier()
        ract = sAct[0] != Int32(0)
        # rows of this thread's group: g2_q (warps 0-3) / g2_go (warps 4-7), head-dim lane tidx mod 128
        accR = cute.make_rmem_tensor(cute.make_layout(BM2), Float32)
        accR.fill(0.0)
        if ract:
            store_rows_il(fq0, fg0, rqd, sX, sY, tidx)
            npr = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            lse4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for rq in cutlass.range_constexpr(4):
                sr = 4 * wi + rq
                snpf = sNp[sr]
                npr[rq] = snpf
                lse4[rq] = sRow[sr, 0]
            psb = mPcol.iterator + (p64 * NR64 + Int64(i0)) * Int64(PC)
            rb1 = mRec1.iterator + (
                ((p64 * Int64(HL_) + h64) * NR64 + Int64(i0)) * Int64(PC)
            ) * Int64(4)
            rb2 = mRec2.iterator + (
                ((p64 * Int64(HL_) + h64) * NR64 + Int64(i0)) * Int64(PC)
            ) * Int64(4)
            cm_rec1 = mRec1  # noqa: F841
            cm_rec2 = mRec2
            cm_h1 = Int64(cute.size(mRec1)) // Int64(2)
            cm_h2 = Int64(cute.size(mRec2)) // Int64(2)
            cm_rbi = (((p64 * Int64(HL_) + h64) * NR64 + Int64(i0)) * Int64(PC)) * Int64(
                4
            )  # the row block's records
            cur = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            scl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            r16 = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            r16b = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            for rq in cutlass.range_constexpr(4):
                cur[rq] = Int32(0)
            win_fetch3(psb, rb1, mRec1, cm_h1, cur, npr, scl, r16, r16b, PC, wi, lane)
            cute.arch.barrier()
            if nJ > 0:
                store_keys_il(ifk, ifv, ifkd, ifvd, sKV, tidx)
            st4 = cute.make_rmem_tensor(cute.make_layout((5, 4)), Float32)
            rz4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            rz4.fill(0.0)
            rs = cute.make_rmem_tensor(cute.make_layout((3, 4)), Float32)
            prv = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            # sweep 0's cursors at the start of its last key tile: sweep 1 walks that tile first (its keys are still
            # the stored operand stage), then tiles 0 .. nJ - 2
            cl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            cl.fill(0)
            st4.fill(0.0)
            rs.fill(0.0)
            for rq in cutlass.range_constexpr(4):
                prv[rq] = Int32(-1)
            mph = Int32(0)
            ph0 = Int32(0)
            # PDL wait for the dense grid (k_attn4_32), placed before this kernel's first global write (rec2, sweep 0): until here only inputs and
            # the part-0 passes are read, so the setup above still overlaps the dense grid's tail.  The wait also makes this grid's completion
            # imply the dense grid's, which k_lbwd2's own wait (on this grid only) and the next stream-ordered consumer rely on.
            cute.arch.griddepcontrol_wait()
            for sweep in cutlass.range_constexpr(2):
                if cutlass.const_expr(sweep == 1):
                    cute.arch.barrier()
                    z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    z8.fill(0.0)
                    for zi in cutlass.range(tidx, LELU // 8, NTH2):
                        cute.autovec_copy(
                            z8,
                            cute.make_tensor(sptr(sEl, zi * 8, BFloat16, 16), cute.make_layout(8)),
                        )
                    cute.arch.barrier()
                for s_ in cutlass.range(nJ):
                    tt = s_
                    if cutlass.const_expr(sweep == 1):
                        tt = isel(s_ == 0, nJ - 1, s_ - 1)
                    # gathered key tile tt: lane c holds its column c (the last one repeated past the count)
                    tcnt = cutlass.min(nU - 32 * tt, Int32(32))
                    colr = ld(mTil, tlb + Int64(32 * tt + cutlass.min(lane, tcnt - 1)))
                    j0 = cute.arch.shuffle_sync(colr, 0)  # noqa: F841
                    jend = cute.arch.shuffle_sync(colr, tcnt - 1) + 1  # noqa: F841
                    nxt = tt + 1
                    jnext = Int32(0)  # noqa: F841
                    if cutlass.const_expr(sweep == 0):
                        for rq in cutlass.range_constexpr(4):
                            cl[rq] = cur[rq]
                        # generic-proxy smem writes (row / key piece tiles) -> visible to the tensor cores' async proxy
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.barrier()
                        if wi == 0:
                            # bf16x3 scores: S = Q K^T, Sd = Qd K^T + Q Kd^T, P = Go V^T, Pd = Go Vd^T; per product a
                            # hi-piece-key accumulator (hi.hi, mid.hi lanes) and a mid-piece-key one (hi.mid lanes)
                            zX = [
                                tmS1.make_fragment_A(
                                    cute.make_tensor(
                                        cute.recast_ptr(sX.iterator + 8192 * kc, laS1.inner),
                                        laS1.outer,
                                    )
                                )
                                for kc in range(2)
                            ]
                            zY = [
                                tmS2.make_fragment_A(
                                    cute.make_tensor(
                                        cute.recast_ptr(sY.iterator + 8192 * kc, laS2.inner),
                                        laS2.outer,
                                    )
                                )
                                for kc in range(2)
                            ]
                            zB1 = [
                                tmS1.make_fragment_B(
                                    cute.make_tensor(
                                        cute.recast_ptr(sKV.iterator + 16384 * kc, lbS1.inner),
                                        lbS1.outer,
                                    )
                                )
                                for kc in range(2)
                            ]
                            zB2 = [
                                tmS2.make_fragment_B(
                                    cute.make_tensor(
                                        cute.recast_ptr(
                                            sKV.iterator + 16384 * kc + 4096, lbS2.inner
                                        ),
                                        lbS2.outer,
                                    )
                                )
                                for kc in range(2)
                            ]
                            umma_s0(tmS1, tD1, zX, zB1, True)
                            umma_s0(tmS2, tD2, zY, zB2, True)
                            with cute.arch.elect_one():
                                _tc5.commit(sMb.iterator + 2)
                        # the next tile's K / dd_k and V / dd_v loads in flight during the score MMAs
                        sfk = frag8()
                        sfkd = frag8()
                        sfv = frag8()
                        sfvd = frag8()
                        if nxt < nJ and nxt != tt:
                            fetch_kdk_g(
                                mK,
                                mDk,
                                sfk,
                                sfkd,
                                p64,
                                N64,
                                h64,
                                mTil,
                                tlb,
                                nU,
                                nxt,
                                tidx,
                                sk_p,
                                sk_h,
                                sk_n,
                            )
                            fetch_vdv_g(
                                mV,
                                mDv,
                                sfv,
                                sfvd,
                                p64,
                                N64,
                                h64,
                                mTil,
                                tlb,
                                nU,
                                nxt,
                                tidx,
                                sv_p,
                                sv_h,
                                sv_n,
                            )
                        cute.arch.mbarrier_wait(sMb.iterator + 2, ph0)
                        ph0 = ph0 ^ Int32(1)
                        # drain: warps of TMEM lane quadrant 0 (hi rows) sum hi.hi + hi.mid into plane A, quadrant 2
                        # (mid rows) store mid.hi into plane B; warp group 0 S / Sd, group 1 P / Pd; row = lane
                        q4_ = wi % 4
                        # drain (lane = row r of the quadrant's stacked operand; score = plane A + plane B):
                        #   q0 (q hi | go hi): A.S = k hi + k mid columns; A.P = v hi + v mid; A.Pd = dd_v hi + dd_v mid
                        #   q1 (q mid | go mid): B.S = k hi; B.P = v hi; B.Pd = dd_v hi
                        #   q2 (dd_q hi | q hi): A.Sd = k hi + k mid (chain 1) + dd_k hi + dd_k mid (chain 2)
                        #   q3 (dd_q mid | q mid): B.Sd = k hi (chain 1) + dd_k hi (chain 2)
                        r0_ = cute.make_rmem_tensor(tDf.shape, Float32)
                        r1_ = cute.make_rmem_tensor(tDf.shape, Float32)
                        if q4_ == 0:
                            if grp == 0:
                                cute.copy(tld, tSD0[0], r0_)
                                cute.copy(tld, tSD0[1], r1_)
                                cute.arch.fence_view_async_tmem_load()
                                for c2 in cutlass.range_constexpr(BN):
                                    sPA[0, lane, c2] = r0_[c2] + r1_[c2]
                            else:
                                for f2 in cutlass.range_constexpr(2):
                                    cute.copy(tld, tSD0[4 + 2 * f2], r0_)
                                    cute.copy(tld, tSD0[5 + 2 * f2], r1_)
                                    cute.arch.fence_view_async_tmem_load()
                                    for c2 in cutlass.range_constexpr(BN):
                                        sPA[2 + f2, lane, c2] = r0_[c2] + r1_[c2]
                        elif q4_ == 1:
                            if grp == 0:
                                cute.copy(tld, tSD0[0], r0_)
                                cute.arch.fence_view_async_tmem_load()
                                for c2 in cutlass.range_constexpr(BN):
                                    sPB[0, lane, c2] = r0_[c2]
                            else:
                                for f2 in cutlass.range_constexpr(2):
                                    cute.copy(tld, tSD0[4 + 2 * f2], r0_)
                                    cute.arch.fence_view_async_tmem_load()
                                    for c2 in cutlass.range_constexpr(BN):
                                        sPB[2 + f2, lane, c2] = r0_[c2]
                        elif q4_ == 2:
                            if grp == 0:
                                r2_ = cute.make_rmem_tensor(tDf.shape, Float32)
                                r3_ = cute.make_rmem_tensor(tDf.shape, Float32)
                                cute.copy(tld, tSD0[0], r0_)
                                cute.copy(tld, tSD0[1], r1_)
                                cute.copy(tld, tSD0[2], r2_)
                                cute.copy(tld, tSD0[3], r3_)
                                cute.arch.fence_view_async_tmem_load()
                                for c2 in cutlass.range_constexpr(BN):
                                    sPA[1, lane, c2] = (r0_[c2] + r1_[c2]) + (r2_[c2] + r3_[c2])
                        else:
                            if grp == 0:
                                cute.copy(tld, tSD0[0], r0_)
                                cute.copy(tld, tSD0[2], r1_)
                                cute.arch.fence_view_async_tmem_load()
                                for c2 in cutlass.range_constexpr(BN):
                                    sPB[1, lane, c2] = r0_[c2] + r1_[c2]
                        cute.arch.barrier()
                        if nxt < nJ and nxt != tt:
                            store_keys_il(sfk, sfv, sfkd, sfvd, sKV, tidx)
                        for rq in cutlass.range_constexpr(4):
                            sr = 4 * wi + rq
                            scol = scl[rq]
                            cons = scol < 32 * (tt + 1)
                            if cons and scol >= 32 * tt:
                                c_ = scol - 32 * tt
                                sW = r16[0, rq]
                                shs = sW > Float32(0.0)
                                bv = fsel(shs, flog(fsel(shs, sW, 1.0)), HARD)
                                rw = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for k4 in cutlass.range_constexpr(4):
                                    rw[k4] = sPA[k4, sr, c_] + sPB[k4, sr, c_]
                                dP = rw[2] + r16[2, rq]
                                dPd = rw[3] + r16[3, rq]
                                # z = T cap(x) + b (b: the gate's floored pair bias), its tangent T' cap + T cap' x' + b'
                                cm_o = cm_rbi + Int64(sr * PC + cur[rq] + lane) * Int64(4)
                                cm_Tv = r16b[0, rq]
                                cm_Tt = r16b[1, rq]
                                cm_x = rw[0] * scale
                                cm_xd = rw[1] * scale
                                cm_c, cm_cp, cm_cpp = cut_cap3(cm_x)
                                S = cm_Tv * cm_c + bv
                                Sd = cm_Tt * cm_c + cm_Tv * cm_cp * cm_xd + r16[1, rq]
                                # second plane: cap(x), cap'(x) x' (k_lbwd2's ramp-image term) and F = T cap'(x), its
                                # tangent F' (sweep 1's q.k-path factor): the cap is evaluated once per pair
                                cm_s4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                cm_s4[0] = cm_c
                                cm_s4[1] = cm_cp * cm_xd
                                cm_s4[2] = cm_Tv * cm_cp
                                cm_s4[3] = cm_Tt * cm_cp + cm_Tv * cm_cpp * cm_xd
                                cute.autovec_copy(
                                    cm_s4,
                                    cute.make_tensor(
                                        sptr(cm_rec2, cm_h2 + cm_o, Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                )
                                pv = fexp(S - lse4[rq])
                                st4[0, rq] = st4[0, rq] + pv * Sd
                                st4[1, rq] = st4[1, rq] + pv * dP
                                st4[2, rq] = st4[2, rq] + pv * Sd * dP
                                st4[3, rq] = st4[3, rq] + pv * dPd
                                st4[4, rq] = st4[4, rq] + pv
                                w40 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                w40[0] = (
                                    pv  # exp(S - lse): sweep 1 rescales it by 1 / Z (no second exp)
                                )
                                w40[1] = Sd
                                w40[2] = dP
                                w40[3] = dPd
                                cute.autovec_copy(
                                    w40,
                                    cute.make_tensor(
                                        gptr(
                                            rb2, (sr * PC + cur[rq] + lane) * 4, mRec2, Float32, 16
                                        ),
                                        cute.make_layout(4),
                                    ),
                                )
                            bc = cute.arch.vote_ballot_sync(cons)
                            cur[rq] = cur[rq] + cute.arch.popc(bc)
                        if tt + 1 < nJ:
                            win_fetch3(
                                psb, rb1, mRec1, cm_h1, cur, npr, scl, r16, r16b, PC, wi, lane
                            )
                    else:
                        # the row's warp: clear the previous tile's entries of the piece tiles (the previous tile's
                        # MMAs completed: every thread waited on their commit), then this key tile's pairs
                        for rq in cutlass.range_constexpr(4):
                            sr = 4 * wi + rq
                            pc_ = prv[rq]
                            if pc_ >= 0:
                                zb = BFloat16(0.0)
                                oz = ofs_el(sr, pc_)
                                for i3 in cutlass.range_constexpr(NPX3):
                                    sP3[i3][oz] = zb
                                    sPd3[i3][oz] = zb
                                    sDS3[i3][oz] = zb
                                    sDSd3[i3][oz] = zb
                        cute.arch.sync_warp()
                        for rq in cutlass.range_constexpr(4):
                            sr = 4 * wi + rq
                            prv[rq] = Int32(-1)
                            scol = scl[rq]
                            cons = scol < 32 * (tt + 1)
                            if cons and scol >= 32 * tt:
                                c_ = scol - 32 * tt
                                Sd = r16[1, rq]
                                dP = r16[2, rq]
                                dPd = r16[3, rq]
                                pv = r16[0, rq] * rz4[rq]  # sweep 0 stored exp(S - lse)
                                pd = pv * (Sd - rs[0, rq])
                                ds = pv * (dP - rs[1, rq])
                                dsd = pd * (dP - rs[1, rq]) + pv * (dPd - rs[2, rq])
                                w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                w4[0] = pv
                                w4[1] = pd
                                w4[2] = ds
                                w4[3] = dsd
                                vh, vm = split_vec4(w4)
                                oe = ofs_el(sr, c_)
                                sP3[0][oe] = vh[0]
                                sP3[1][oe] = vm[0]
                                sPd3[0][oe] = vh[1]
                                sPd3[1][oe] = vm[1]
                                prv[rq] = c_
                                cute.autovec_copy(
                                    w4,
                                    cute.make_tensor(
                                        gptr(
                                            rb2, (sr * PC + cur[rq] + lane) * 4, mRec2, Float32, 16
                                        ),
                                        cute.make_layout(4),
                                    ),
                                )
                                # the q.k-path cotangent: dS T cap'(x) (and its tangent) into the dS piece tiles; the record keeps dS = dL/dz
                                cm_F = r16b[
                                    2, rq
                                ]  # T cap'(x) and its tangent (sweep 0's second plane)
                                cm_Ft = r16b[3, rq]
                                cm_w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                cm_w4[0] = pv
                                cm_w4[1] = pd
                                cm_w4[2] = ds * cm_F
                                cm_w4[3] = dsd * cm_F + ds * cm_Ft
                                cm_vh, cm_vm = split_vec4(cm_w4)
                                sDS3[0][oe] = cm_vh[2]
                                sDS3[1][oe] = cm_vm[2]
                                sDSd3[0][oe] = cm_vh[3]
                                sDSd3[1][oe] = cm_vm[3]
                            bc = cute.arch.vote_ballot_sync(cons)
                            cur[rq] = cur[rq] + cute.arch.popc(bc)
                        if s_ + 1 < nJ:
                            if s_ == 0:
                                for rq in cutlass.range_constexpr(4):
                                    cur[rq] = Int32(0)
                            win_fetch3(
                                psb, rb2, mRec2, cm_h2, cur, npr, scl, r16, r16b, PC, wi, lane
                            )
                        # generic-proxy smem writes (piece tiles, keys) -> visible to the tensor cores' async proxy
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.barrier()
                        if wi == 0:
                            # column products first (their drain is the atomics), committed on mbarrier 0; the row
                            # products after them, committed on mbarrier 1 -- the column drain overlaps the row MMAs
                            umma_x6n(tmUC6, tmUC, tAk6, tAk1, uQ, b6DSd_M, bDSd_M, True)
                            umma_x6n(tmUC6, tmUC, tAk6, tAk1, uQd, b6DS_M, bDS_M, False)
                            umma_x6n(tmUC6, tmUC, tAv6, tAv1, uGo, b6Pd_M, bPd_M, True)
                            with cute.arch.elect_one():
                                _tc5.commit(sMb.iterator)
                            umma_x6n(tmUR6, tmUR, tAq6, tAq1, uK, b6DSd_K, bDSd_K, True)
                            umma_x6n(tmUR6, tmUR, tAq6, tAq1, uKd, b6DS_K, bDS_K, False)
                            umma_x6n(tmUR6, tmUR, tAo6, tAo1, uV, b6Pd_K, bPd_K, True)
                            umma_x6n(tmUR6, tmUR, tAo6, tAo1, uVd, b6P_K, bP_K, False)
                            with cute.arch.elect_one():
                                _tc5.commit(sMb.iterator + 1)
                        # the next key tile's K / dd_k and V / dd_v loads in flight while the tensor cores run and the
                        # partials drain
                        nfk = frag8()
                        nfkd = frag8()
                        nfv = frag8()
                        nfvd = frag8()
                        if s_ + 1 < nJ:
                            tn_ = isel(s_ == 0, Int32(0), tt + 1)
                            fetch_kdk_g(
                                mK,
                                mDk,
                                nfk,
                                nfkd,
                                p64,
                                N64,
                                h64,
                                mTil,
                                tlb,
                                nU,
                                tn_,
                                tidx,
                                sk_p,
                                sk_h,
                                sk_n,
                            )
                            fetch_vdv_g(
                                mV,
                                mDv,
                                nfv,
                                nfvd,
                                p64,
                                N64,
                                h64,
                                mTil,
                                tlb,
                                nU,
                                tn_,
                                tidx,
                                sv_p,
                                sv_h,
                                sv_n,
                            )
                        cute.arch.mbarrier_wait(sMb.iterator, mph)
                        rC = cute.make_rmem_tensor(tDf.shape, Float32)
                        rC1 = cute.make_rmem_tensor(tDf.shape, Float32)
                        if grp == 0:
                            cute.copy(tld, tSk, rC)
                            cute.copy(tld, tSk1, rC1)
                        else:
                            cute.copy(tld, tSv, rC)
                            cute.copy(tld, tSv1, rC1)
                        cute.arch.fence_view_async_tmem_load()
                        for e2 in cutlass.range_constexpr(BM2 // 2):
                            e0 = 2 * e2
                            rC[e0], rC[e0 + 1] = cute.arch.add_packed_f32x2(
                                (rC1[e0], rC1[e0 + 1]), (rC[e0], rC[e0 + 1])
                            )
                        # columns: the tile's partial promoted by the fp32 atomic add; the tile's columns (gathered):
                        # column c of the tile is lane c's colr.  A per-warp smem transpose gives each lane four
                        # consecutive head dimensions of one column: eight aligned f32x4 atomics per lane
                        sckv = fsel(grp == 0, scale, 1.0)
                        kvw_ = (p64 * Int64(H_) + h64) * N64 * Int64(DH_) + Int64(32 * (wi % 4))
                        drain_cols_sm(rC, sXp, wi, lane, colr, tcnt, mG2k, mG2v, grp, kvw_, sckv)
                        # row products: committed on mbarrier 1
                        cute.arch.mbarrier_wait(sMb.iterator + 1, mph)
                        mph = mph ^ Int32(1)
                        # column groups: g1 (x mid pieces) + g0 (x hi pieces), fp32 round to nearest; rows first
                        rP = cute.make_rmem_tensor(tDf.shape, Float32)
                        rP1 = cute.make_rmem_tensor(tDf.shape, Float32)
                        if grp == 0:
                            cute.copy(tld, tSq, rP)
                            cute.copy(tld, tSq1, rP1)
                        else:
                            cute.copy(tld, tSo, rP)
                            cute.copy(tld, tSo1, rP1)
                        cute.arch.fence_view_async_tmem_load()
                        for e2 in cutlass.range_constexpr(BM2 // 2):
                            e0 = 2 * e2
                            s0, s1 = cute.arch.add_packed_f32x2(
                                (rP1[e0], rP1[e0 + 1]), (rP[e0], rP[e0 + 1])
                            )
                            accR[e0], accR[e0 + 1] = cute.arch.add_packed_f32x2(
                                (accR[e0], accR[e0 + 1]), (s0, s1)
                            )
                        if s_ + 1 < nJ:
                            store_keys_il(nfk, nfv, nfkd, nfvd, sKV, tidx)
                if cutlass.const_expr(sweep == 0):
                    cute.arch.sync_warp()
                    for rq in cutlass.range_constexpr(4):
                        cur[rq] = cl[rq]
                    win_fetch3(psb, rb2, mRec2, cm_h2, cur, npr, scl, r16, r16b, PC, wi, lane)
                    warp_allreduce20(st4, lane)
                    for rq in cutlass.range_constexpr(4):
                        z_ = st4[4, rq]
                        rz_ = fsel(z_ > Float32(0.0), frcp(fsel(z_ > Float32(0.0), z_, 1.0)), 0.0)
                        rz4[rq] = rz_
                        rs[0, rq] = st4[0, rq] * rz_
                        rs[1, rq] = st4[1, rq] * rz_
                        rs[2, rq] = st4[2, rq] * rz_ - rs[0, rq] * rs[1, rq] + st4[3, rq] * rz_
        # Hoist the 64-bit base; the unrolled row offsets then become immediate adds.
        dh2 = tidx % 128
        if grp == 0:
            qb_ = mG2q.iterator + (
                ((p64 * Int64(H_) + h64) * NRS64 + Int64(i0)) * Int64(DH_) + Int64(dh2)
            )
            for r in cutlass.range_constexpr(BM2):
                if r < blen:
                    (qb_ + r * DH_).store(accR[r] * scale)
        else:
            gb_ = mG2go.iterator + (
                ((p64 * NR64 + Int64(i0)) * Int64(H_) + h64) * Int64(DH_) + Int64(dh2)
            )
            for r in cutlass.range_constexpr(BM2):
                if r < blen:
                    (gb_ + r * (H_ * DH_)).store(accR[r])
        cute.arch.barrier()
        tmem.free(tptr)
    # PDL transitivity: unconditional tail wait, after every global write of this thread: the grid completes only
    # after its predecessor, whichever guarded / role-specific waits above ran (free: those threads' predecessor has completed).
    cute.arch.griddepcontrol_wait()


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
    NR64,
    NRS64,
    cb64,
    h64,
    NR,
    i0,
    blen,
    tidx,
):
    """row info of the dense row block [i0, i0 + blen) (BM2 rows / NTH2 threads; rows past the block are inactive);
    amask / sid / pos / dd_pos at the rows' COLUMN atoms cb64 + r."""
    rr = tidx - (NTH2 - BM2)
    if rr >= 0:
        ri = i0 + rr
        inb = rr < blen
        ric = cutlass.min(ri, NR - 1)
        rao = cb64 + Int64(ric)
        am = ld(mAmask, rao)
        sd = ld(mSid, rao)
        hm = ld(mHm, (p64 * NR64 + Int64(ric)) * Int64(H_) + h64)
        rlse = ld(mLse, (p64 * Int64(H_) + h64) * NRS64 + Int64(ric))
        rpx = ld(mPos, rao * Int64(3))
        rpy = ld(mPos, rao * Int64(3) + Int64(1))
        rpz = ld(mPos, rao * Int64(3) + Int64(2))
        rdx = ld(mDpos, rao * Int64(3))
        rdy = ld(mDpos, rao * Int64(3) + Int64(1))
        rdz = ld(mDpos, rao * Int64(3) + Int64(2))
        rok = inb and am != 0 and sd >= 0 and hm != Float32(0.0)
        sRow[rr, 0] = fsel(inb, rlse, 0.0)
        sRow[rr, 1] = fsel(rok, 1.0, 0.0)
        sRow[rr, 2] = fsel(inb, Float32(sd), -1.0)
        sRow[rr, 3] = Float32(0.0)
        sRow[rr, 4] = Float32(0.0)
        sRow[rr, 5] = Float32(0.0)
        sRow[rr, 6] = Float32(0.0)
        sRow[rr, 7] = Float32(0.0)
        sRow[rr, 8] = Float32(0.0)
        sRow[rr, 9] = Float32(0.0)
        sRowg[rr, 0] = fsel(inb, rpx, 0.0)
        sRowg[rr, 1] = fsel(inb, rpy, 0.0)
        sRowg[rr, 2] = fsel(inb, rpz, 0.0)
        sRowg[rr, 3] = fsel(inb, rdx, 0.0)
        sRowg[rr, 4] = fsel(inb, rdy, 0.0)
        sRowg[rr, 5] = fsel(inb, rdz, 0.0)


@cute.jit
def store_kdk_sw(fk: cute.Tensor, fkd: cute.Tensor, sKh, sKm, sKl, sKdh, sKdm, sKdl, tidx):
    """fetched k / dd_k tiles -> bf16 pieces in the swizzled (UMMA-canonical) operand piece tiles."""
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        do_ = ofs_op(r, seg)
        split_st8(fk[None, e], sKh, sKm, sKl, do_)
        split_st8(fkd[None, e], sKdh, sKdm, sKdl, do_)


@cute.jit
def dcol(mDTil, dtl, nU, ka, kb, dcompact, t, c):
    """column of slot c of dense key tile t: the block's gathered close-column list when compacted (k_blockrange),
    else the contiguous window [ka + 32 t, ka + 32 t + 32) of its column range; clamped to a real column past the
    tile's count (such slots are invalidated through their column info)."""
    v = cutlass.max(cutlass.min(ka + 32 * t + c, kb - 1), Int32(0))
    if dcompact and nU > Int32(0):
        v = ld(mDTil, dtl + Int64(cutlass.max(cutlass.min(32 * t + c, nU - 1), Int32(0))))
    return v


@cute.jit
def dcol_s(mDTil, dtl, sDi: cute.Tensor, t, c):
    """dcol with the block's parameters from smem: sDi = (compacted, ka, kb, nU)."""
    v = cutlass.max(cutlass.min(sDi[1] + 32 * t + c, sDi[2] - 1), Int32(0))
    nU = sDi[3]
    if sDi[0] != Int32(0) and nU > Int32(0):
        v = ld(mDTil, dtl + Int64(cutlass.max(cutlass.min(32 * t + c, nU - 1), Int32(0))))
    return v


@cute.jit
def dtile_cnt_s(sDi: cute.Tensor, t):
    n = sDi[2] - sDi[1] - 32 * t
    if sDi[0] != Int32(0):
        n = sDi[3] - 32 * t
    return cutlass.min(n, Int32(32))


@cute.jit
def dtile_cnt(nU, ka, kb, dcompact, t):
    n = kb - ka - 32 * t
    if dcompact:
        n = nU - 32 * t
    return cutlass.min(n, Int32(32))


@cute.jit
def issue_cols4_d(
    cpi, cpf, mAmask, mSid, mPos, mDpos, sCI, sCS, sCP, sCD, stg, p64, N64, csrc, tc_, tidx
):
    """issue_cols4 of a dense key tile given its columns (csrc: lane c holds column c, read by warp-wide shuffles)
    and its count tc_; slots past the count get amask 0 / sid -2."""
    cs_ = Int32(0)
    if tidx < BN:
        cs_ = tidx
    elif tidx < 4 * BN:
        cs_ = (tidx - BN) // 3
    colx = cute.arch.shuffle_sync(csrc, cutlass.min(cs_, Int32(BN - 1)))
    if tidx < BN:
        if tidx < tc_:
            ao = p64 * N64 + Int64(colx)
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
        tq = tidx - BN
        if cs_ < tc_:
            go_ = (p64 * N64 + Int64(colx)) * Int64(3) + Int64(tq - 3 * cs_)
            cute.copy(
                cpf,
                cute.make_tensor(mPos.iterator + go_, cute.make_layout(1)),
                cute.make_tensor(sCP.iterator + (stg * 3 * BN + tq), cute.make_layout(1)),
            )
            cute.copy(
                cpf,
                cute.make_tensor(mDpos.iterator + go_, cute.make_layout(1)),
                cute.make_tensor(sCD.iterator + (stg * 3 * BN + tq), cute.make_layout(1)),
            )
        else:
            sCP[stg * 3 * BN + tq] = Float32(0.0)
            sCD[stg * 3 * BN + tq] = Float32(0.0)


@cute.jit
def fetch_keys_d(
    mK,
    mV,
    mDk,
    mDv,
    fk: cute.Tensor,
    fv: cute.Tensor,
    fkd: cute.Tensor,
    fvd: cute.Tensor,
    p64,
    N64,
    h64,
    csrc,
    tidx,
    sk_p,
    sk_h,
    sk_n,
    sv_p,
    sv_h,
    sv_n,
):
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        rj = cute.arch.shuffle_sync(csrc, r)
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mK, p64 * sk_p + h64 * sk_h + Int64(rj) * sk_n + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fk[None, e],
        )
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mV, p64 * sv_p + h64 * sv_h + Int64(rj) * sv_n + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fv[None, e],
        )
        wo = ((p64 * Int64(H_) + h64) * N64 + Int64(rj)) * Int64(DH_) + Int64(seg)
        cute.autovec_copy(
            cute.make_tensor(sptr(mDk, wo, Float32, 16), cute.make_layout(8)), fkd[None, e]
        )
        cute.autovec_copy(
            cute.make_tensor(sptr(mDv, wo, Float32, 16), cute.make_layout(8)), fvd[None, e]
        )


@cute.jit
def fetch_kdk_d(
    mK, mDk, fk: cute.Tensor, fkd: cute.Tensor, p64, N64, h64, csrc, tidx, sk_p, sk_h, sk_n
):
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        rj = cute.arch.shuffle_sync(csrc, r)
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mK, p64 * sk_p + h64 * sk_h + Int64(rj) * sk_n + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fk[None, e],
        )
        wo = ((p64 * Int64(H_) + h64) * N64 + Int64(rj)) * Int64(DH_) + Int64(seg)
        cute.autovec_copy(
            cute.make_tensor(sptr(mDk, wo, Float32, 16), cute.make_layout(8)), fkd[None, e]
        )


@cute.jit
def load_vdv_d(
    mV, mDv, sVh, sVm, sVl, sVdh, sVdm, sVdl, p64, N64, h64, csrc, tidx, sv_p, sv_h, sv_n
):
    for e in cutlass.range_constexpr(BN * 16 // NTH2):
        ch = tidx + NTH2 * e
        r = ch // 16
        seg = (ch - r * 16) * 8
        rj = cute.arch.shuffle_sync(csrc, r)
        fv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        fvd = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        cute.autovec_copy(
            cute.make_tensor(
                sptr(mV, p64 * sv_p + h64 * sv_h + Int64(rj) * sv_n + Int64(seg), Float32, 16),
                cute.make_layout(8),
            ),
            fv,
        )
        wo = ((p64 * Int64(H_) + h64) * N64 + Int64(rj)) * Int64(DH_) + Int64(seg)
        cute.autovec_copy(cute.make_tensor(sptr(mDv, wo, Float32, 16), cute.make_layout(8)), fvd)
        do_ = ofs_op(r, seg)
        split_st8(fv, sVh, sVm, sVl, do_)
        split_st8(fvd, sVdh, sVdm, sVdl, do_)


@cute.kernel
def k_attn4_32(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mDpos: cute.Tensor,
    mPar: cute.Tensor,
    mDDpar: cute.Tensor,
    mBlk: cute.Tensor,
    mBm: cute.Tensor,
    mBr: cute.Tensor,
    mDTil: cute.Tensor,
    mDcnt: cute.Tensor,
    mScr: cute.Tensor,
    SCAP: Int32,
    SLOTS: Int32,
    mG2q: cute.Tensor,
    mG2k: cute.Tensor,
    mG2v: cute.Tensor,
    mG2go: cute.Tensor,
    mG2pos: cute.Tensor,
    mG2par: cute.Tensor,
    NR: Int32,
    N: Int32,
    NRS: Int32,
    R0: Int32,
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
    mBord: cute.Tensor,
    alpt: cutlass.Constexpr[int],
):
    """DENSE heads: CTA per (row BLOCK of <= 32 rows, dense head, pack), 8 warps, 1 CTA / SM; the row and key blocks are
    blk_scan's sample-aligned runs (as k_attnL32), so a block of a sample that fits one block visits only that block.  Every operand tile (q, dd_q,
    go rows; k, dd_k, v, dd_v keys; p, pdot, dS, dSdot elementwise) is held as its three bf16 pieces (split on chip from
    the fp32 values) and every product is bf16x6 with promoted partials (mma5x6 / mma_x6).  The overlapping 32-column key
    tiles are listed once; sweep 0: row statistics; sweep 1: p, pdot, dS, dSdot -> g2_q / g2_go (rows), g2_k / g2_v
    (fp32 vector atomics), dense geometry."""
    # the list kernel launched after this one (PDL) depends on none of its outputs: let it fill the SMs of this grid's tail
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    b0_, b1_, b2_ = cute.arch.block_idx()
    # alpt (compile time): grid (head, pack, rank) -- every pack's heaviest row blocks first; else (row block, head, pack)
    if cutlass.const_expr(alpt != 0):
        hx = b0_
        p = b1_
    else:
        hx = b1_
        p = b2_
    bz = b0_
    if cutlass.const_expr(alpt != 0):
        bz = ld(mBord, Int64(p) * (Int64(NR) + Int64(2)) + Int64(b2_))
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    h = hx + HL_
    smem = cutlass.utils.SmemAllocator()
    # every operand / elementwise tile as its three bf16 pieces in the swizzled UMMA-canonical layouts of k_attnL32u
    # (ldmatrix views for the score MMAs, tcgen05 descriptors for the output MMAs)
    opl = cute.make_layout(OPT_E)
    sQ3 = alloc3(smem, BFloat16, opl, 1024)
    sQd3 = alloc3(smem, BFloat16, opl, 1024)
    sGo3 = alloc3(smem, BFloat16, opl, 1024)
    sK3 = alloc3(smem, BFloat16, opl, 1024)
    sKd3 = alloc3(smem, BFloat16, opl, 1024)
    sV3 = alloc3(smem, BFloat16, opl, 1024)
    sVd3 = alloc3(smem, BFloat16, opl, 1024)
    sEl = smem.allocate_tensor(BFloat16, cute.make_layout(8 * ELT_E), byte_alignment=1024)
    ell = cute.make_layout(ELT_E)

    def el3(k):
        return (
            cute.make_tensor(sEl.iterator + (2 * k) * ELT_E, ell),
            cute.make_tensor(sEl.iterator + (2 * k + 1) * ELT_E, ell),
            None,
        )

    sP3 = el3(0)
    sPd3 = el3(1)
    sDS3 = el3(2)
    sDSd3 = el3(3)
    # row slots: 0 lse, 1 live, 2 sid, 3 sum p Sd, 4 Delta, 5 Delta dot, 6 sum p Sd dP, 7 sum p dPd, 8 Z, 9 1 / Z
    sRow = smem.allocate_tensor(
        Float32, cute.make_layout((BM2, RWS), stride=(RWS, 1)), byte_alignment=16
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
    sPa = smem.allocate_tensor(
        Float32, cute.make_layout((3, NTH2 // 32), stride=(NTH2 // 32, 1)), byte_alignment=16
    )
    sMb = smem.allocate_tensor(Int64, cute.make_layout(2), byte_alignment=16)
    # Keep the row block's compacted flag, column bounds and gathered count in smem across the dense tile loop.
    sDi = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    # sweep-1 score staging: tiles past the TMEM cache read their sweep-0 fragments back from the CTA's per-SM scratch
    # slot (cp.async, one tile ahead; each thread stages only its own 16 floats)
    sScr = smem.allocate_tensor(Float32, cute.make_layout(16 * NTH2), byte_alignment=16)
    sXp = smem.allocate_tensor(
        Float32, cute.make_layout((NTH2 // 32) * XPH * 32), byte_alignment=16
    )  # drain transpose
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    NRS64 = Int64(NRS)
    cb64 = p64 * N64 + Int64(R0)
    h64 = Int64(h)
    g = 1
    cP = ld(mPar, Int64(4 * g + 0))
    aPar = ld(mPar, Int64(4 * g + 1))
    bP = ld(mPar, Int64(4 * g + 2))
    mP = ld(mPar, Int64(4 * g + 3))
    rcP = frcp(cP)
    tcP = ld(mDDpar, p64 * Int64(6) + Int64(3 * g + 0))
    cm_dlP = frcp(ld(mPar, Int64(CM_DELTA_IDX)))  # 1 / delta (cut_taper_dual)
    taP = ld(mDDpar, p64 * Int64(6) + Int64(3 * g + 1))
    tbP = ld(mDDpar, p64 * Int64(6) + Int64(3 * g + 2))
    big = Int32(1 << 30)  # noqa: F841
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
    cpBnR = cute.make_tiled_copy_B(ldBT, tmR).get_slice(tidx)  # noqa: F841
    cpAmC = cute.make_tiled_copy_A(ldAT, tmC).get_slice(tidx)  # noqa: F841
    cpBnC = cute.make_tiled_copy_B(ldBT, tmC).get_slice(tidx)  # noqa: F841
    cpi = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Int32, num_bits_per_copy=32)
    cpf = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
    cpf4 = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=128)
    # per-SM score scratch slot: one CTA of this kernel per SM (its ~210 KB of shared memory admits no second one), so
    # the slot of the SM a CTA runs on is the CTA's own while it runs (stream order separates launches); an SM id past
    # the allocated slots falls back to recomputing the score MMAs
    smid_ = cute.arch.smid()
    scr_ok = smid_ < SLOTS
    scr_base = Int64(cutlass.min(smid_, SLOTS - 1)) * Int64(SCAP) * Int64(16 * NTH2)
    cS = thrR.partition_C(cute.make_identity_tensor((BM2, BN)))
    cO = thrR.partition_C(cute.make_identity_tensor((BM2, DH_)))
    NE = cute.size(cS)
    NO = cute.size(cO)  # noqa: F841
    cOCh = thrC.partition_C(cute.make_identity_tensor((BN, 64)))
    NOCH = cute.size(cOCh)  # noqa: F841
    opv = cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3),
        0,
        cute.make_layout((BM2, (64, DH_ // 64)), stride=(64, (1, 2048))),
    )
    vQ = view3(sQ3, opv)
    vQd = view3(sQd3, opv)
    vGo = view3(sGo3, opv)
    vK = view3(sK3, opv)
    vKd = view3(sKd3, opv)
    vV = view3(sV3, opv)
    vVd = view3(sVd3, opv)
    # sweep 1's output products on tcgen05 (as k_attnL32u): rows (A = key operand, MN-major; B = elementwise,
    # K-major), columns (A = row operand, MN-major; B = elementwise, MN-major); M = head dim 128, N = 32, K = 32
    opUR = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.K,
    )
    opUC = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.MN,
    )
    tmUR = cute.make_tiled_mma(opUR)
    tmUC = cute.make_tiled_mma(opUC)
    laU = _sm100.make_smem_layout_a(tmUR, (DH_, BN, BM2), BFloat16, 1)
    lbK = _sm100.make_smem_layout_b(tmUR, (DH_, BN, BM2), BFloat16, 1)
    lbM = _sm100.make_smem_layout_b(tmUC, (DH_, BN, BM2), BFloat16, 1)

    def fragA3(tm, s3):
        return [
            tm.make_fragment_A(cute.make_tensor(cute.recast_ptr(x.iterator, laU.inner), laU.outer))
            for x in s3
            if x is not None
        ]

    def fragB3(tm, lb, s3):
        return [
            tm.make_fragment_B(cute.make_tensor(cute.recast_ptr(x.iterator, lb.inner), lb.outer))
            for x in s3
            if x is not None
        ]

    uK = fragA3(tmUR, sK3)
    uKd = fragA3(tmUR, sKd3)
    uV = fragA3(tmUR, sV3)
    uVd = fragA3(tmUR, sVd3)
    uQ = fragA3(tmUC, sQ3)
    uQd = fragA3(tmUC, sQd3)
    uGo = fragA3(tmUC, sGo3)
    opUR6 = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, 2 * BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.K,
    )
    opUC6 = _tc5.MmaF16BF16Op(
        BFloat16,
        Float32,
        (DH_, 2 * BN, 16),
        _tc5.CtaGroup.ONE,
        _tc5.OperandSource.SMEM,
        _OMM.MN,
        _OMM.MN,
    )
    tmUR6 = cute.make_tiled_mma(opUR6)
    tmUC6 = cute.make_tiled_mma(opUC6)
    lbK6 = _sm100.make_smem_layout_b(tmUR6, (DH_, 2 * BN, BM2), BFloat16, 1)
    lbM6 = _tc5.tile_to_mma_shape(
        _tc5.make_smem_layout_atom(_tc5.SmemLayoutAtomKind.MN_SW64, BFloat16),
        cute.append(tmUC6.partition_shape_B(cute.dice((DH_, 2 * BN, BM2), (None, 1, 1))), 1),
        (2, 1, 3),
    )

    def fragB6(tm, lb, s3):
        return tm.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(s3[0].iterator, lb.inner), lb.outer)
        )

    b6P_K = fragB6(tmUR6, lbK6, sP3)
    b6Pd_K = fragB6(tmUR6, lbK6, sPd3)
    b6DS_K = fragB6(tmUR6, lbK6, sDS3)
    b6DSd_K = fragB6(tmUR6, lbK6, sDSd3)
    b6Pd_M = fragB6(tmUC6, lbM6, sPd3)
    b6DS_M = fragB6(tmUC6, lbM6, sDS3)
    b6DSd_M = fragB6(tmUC6, lbM6, sDSd3)
    bP_K = fragB3(tmUR, lbK, sP3)
    bPd_K = fragB3(tmUR, lbK, sPd3)
    bDS_K = fragB3(tmUR, lbK, sDS3)
    bDSd_K = fragB3(tmUR, lbK, sDSd3)
    bPd_M = fragB3(tmUC, lbM, sPd3)
    bDS_M = fragB3(tmUC, lbM, sDS3)
    bDSd_M = fragB3(tmUC, lbM, sDSd3)
    bbase = p64 * (NR64 + Int64(2))
    nb = ld(mBlk, bbase)
    bmk = ld(mBm, bbase + Int64(cutlass.min(bz, NR + 1)))
    # the block's row range, key range and compacted count, issued with (not after) the liveness loads: a live block has
    # bz < nb <= NR, where the clamps are no-ops; a dead CTA's clamped loads stay in bounds and are unused
    bzc_ = cutlass.min(bz, NR + 1)
    i0s_ = ld(mBlk, bbase + Int64(cutlass.min(1 + bz, NR + 1)))
    i1s_ = ld(mBlk, bbase + Int64(cutlass.min(2 + bz, NR + 1)))
    kas_ = ld(mBr, (bbase + Int64(bzc_)) * Int64(4) + Int64(2))
    kbs_ = ld(mBr, (bbase + Int64(bzc_)) * Int64(4) + Int64(3))
    dcs_ = ld(mDcnt, bbase + Int64(bzc_))
    accL = tmUR.make_fragment_C(tmUR.partition_shape_C((DH_, BN))).layout
    accL6 = tmUR6.make_fragment_C(tmUR6.partition_shape_C((DH_, 2 * BN))).layout
    if bz < nb and ((bmk >> h) & 1) != 0:
        # TMEM: four (128 x 32) fp32 partials of two 32-column groups each -- g2_q^T, g2_go^T, g2_k^T, g2_v^T
        tmem = _cutils.TmemAllocator(
            barrier_for_retrieve=_cpipe.NamedBarrier(barrier_id=1, num_threads=NTH2)
        )
        tmem.allocate(16 * BN)
        tmem.wait_for_alloc()
        tptr = tmem.retrieve_ptr(Float32)
        tmem.relinquish_alloc_permit()
        tAq = cute.make_tensor(tptr, accL)
        tAo = cute.make_tensor(tptr + 2 * BN, accL)
        tAk = cute.make_tensor(tptr + 4 * BN, accL)
        tAv = cute.make_tensor(tptr + 6 * BN, accL)
        tAq6 = cute.make_tensor(tptr, accL6)
        tAo6 = cute.make_tensor(tptr + 2 * BN, accL6)
        tAk6 = cute.make_tensor(tptr + 4 * BN, accL6)
        tAv6 = cute.make_tensor(tptr + 6 * BN, accL6)
        tAq1 = cute.make_tensor(tptr + BN, accL)
        tAo1 = cute.make_tensor(tptr + 3 * BN, accL)
        tAk1 = cute.make_tensor(tptr + 5 * BN, accL)
        tAv1 = cute.make_tensor(tptr + 7 * BN, accL)
        tld = _tc5.make_tmem_copy(
            cute.make_copy_atom(_tc5.Ld32x32bOp(_tc5.Repetition.x32), Float32), tAq
        )
        thrT = tld.get_slice(tidx % 128)
        grp = tidx // 128
        tSq = thrT.partition_S(tAq)
        tSo = thrT.partition_S(tAo)
        tSk = thrT.partition_S(tAk)
        tSv = thrT.partition_S(tAv)
        tSq1 = thrT.partition_S(tAq1)
        tSo1 = thrT.partition_S(tAo1)
        tSk1 = thrT.partition_S(tAk1)
        tSv1 = thrT.partition_S(tAv1)
        tDf = thrT.partition_D(cute.make_identity_tensor(tAq.shape))
        # sweep-0 score fragments of the first DCACHE key tiles, kept for sweep 1 in TMEM columns 256 .. 511: tile slot
        # 32 columns, warp group g's 16 (lane = tidx mod 128, each thread its own 16 fp32: S, Sd, P, Pd x 4 elements)
        opC16 = _tc5.MmaF16BF16Op(
            BFloat16,
            Float32,
            (DH_, 16, 16),
            _tc5.CtaGroup.ONE,
            _tc5.OperandSource.SMEM,
            _OMM.MN,
            _OMM.K,
        )
        tmC16 = cute.make_tiled_mma(opC16)
        accL16 = tmC16.make_fragment_C(tmC16.partition_shape_C((DH_, 16))).layout
        tC16 = cute.make_tensor(tptr + 8 * BN, accL16)
        tst16 = _tc5.make_tmem_copy(
            cute.make_copy_atom(_tc5.St32x32bOp(_tc5.Repetition.x16), Float32), tC16
        )
        tld16 = _tc5.make_tmem_copy(
            cute.make_copy_atom(_tc5.Ld32x32bOp(_tc5.Repetition.x16), Float32), tC16
        )
        thrS16 = tst16.get_slice(tidx % 128)
        thrL16 = tld16.get_slice(tidx % 128)
        rS16shape = thrS16.partition_S(tC16).shape
        rL16shape = thrL16.partition_D(cute.make_identity_tensor(tC16.shape)).shape
        if tidx == 0:
            cute.arch.mbarrier_init(sMb.iterator, 1)
            cute.arch.mbarrier_init(sMb.iterator + 1, 1)
        cute.arch.mbarrier_init_fence()
        bbase = p64 * (NR64 + Int64(2))
        nb = ld(mBlk, bbase)
        bmk = ld(mBm, bbase + Int64(cutlass.min(bz, NR + 1)))
        # row BLOCK bz of the pack; CTAs past the block count have no rows (every row lies in exactly one block): CTA-uniform
        i0 = i0s_
        blen = i1s_ - i0
        # dense key tiles: 32-column windows over the block's sample column range [ka, kb) (k_blockrange)
        ka = kas_
        kb = kbs_
        dcnt = dcs_
        dcompact = dcnt >= Int32(0)
        # compacted: the block's gathered close columns (count nU) from its first row's list region
        dtl = (p64 * NR64 + Int64(i0)) * Int64(PC)
        nU = cutlass.max(dcnt, Int32(0))
        nJ = (nU + 31) // 32
        if not dcompact:
            nJ = (kb - ka + 31) // 32
        # tile columns, two tiles deep in registers (lane c = column c): colA = this tile's, colB = the next one's;
        # the tile after that is loaded one iteration ahead, so no column fetch waits on its own load
        if tidx == 0:
            sDi[0] = isel(dcompact, Int32(1), Int32(0))
            sDi[1] = ka
            sDi[2] = kb
            sDi[3] = nU
        colA = dcol(mDTil, dtl, nU, ka, kb, dcompact, Int32(0), lane)
        colB = dcol(
            mDTil,
            dtl,
            nU,
            ka,
            kb,
            dcompact,
            cutlass.min(Int32(1), cutlass.max(nJ - 1, Int32(0))),
            lane,
        )
        # row-tile liveness, evaluated identically by every warp (lane = row) -> CTA-uniform without a barrier: a tile
        # without a live row of this head (every dense head is masked on periodic samples) skips the operand fetch and
        # the key-tile scan, and only writes its zero outputs
        ra_ = i0 + lane
        rac_ = cutlass.min(ra_, NR - 1)
        am_ = ld(mAmask, cb64 + Int64(rac_))
        sd_ = ld(mSid, cb64 + Int64(rac_))
        hm_ = ld(mHm, (p64 * NR64 + Int64(rac_)) * Int64(H_) + h64)
        live_ = cute.arch.vote_any_sync(
            lane < blen and am_ != 0 and sd_ >= 0 and hm_ != Float32(0.0)
        ) and nJ > Int32(0)
        # Publish the row fragments before fetching the first key tile. This halves
        # the peak initial staging lifetime from 112 to 64 fp32 values per thread.
        rqd = frag8()
        fq = frag8()
        fg = frag8()
        if live_:
            fetch_qd2(mDq, rqd, p64, NRS64, h64, NR, i0, tidx)
            fetch_rows(
                mQ, mGo, fq, fg, p64, h64, NR, i0, tidx, sq_p, sq_h, sq_n, sgo_p, sgo_n, sgo_h
            )
            store_rows_sw(fq, fg, sQ3[0], sQ3[1], sQ3[2], sGo3[0], sGo3[1], sGo3[2], tidx)
            store_qd_sw(rqd, sQd3[0], sQd3[1], sQd3[2], tidx)
        fk = frag8()
        fv = frag8()
        fkd = frag8()
        fvd = frag8()
        if live_:
            fetch_keys_d(
                mK,
                mV,
                mDk,
                mDv,
                fk,
                fv,
                fkd,
                fvd,
                p64,
                N64,
                h64,
                colA,
                tidx,
                sk_p,
                sk_h,
                sk_n,
                sv_p,
                sv_h,
                sv_n,
            )
            store_keys_sw(
                fk,
                fv,
                fkd,
                fvd,
                sK3[0],
                sK3[1],
                sK3[2],
                sV3[0],
                sV3[1],
                sV3[2],
                sKd3[0],
                sKd3[1],
                sKd3[2],
                sVd3[0],
                sVd3[1],
                sVd3[2],
                tidx,
            )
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
                NR64,
                NRS64,
                cb64,
                h64,
                NR,
                i0,
                blen,
                tidx,
            )
        else:
            # Keep the dead-row path fully initialized before the common barrier/read sites below.
            if tidx < BM2:
                sRow[tidx, 1] = Float32(0.0)
        cute.arch.barrier()
        # the row block bz (live_: a warp vote over the same 32 rows in every warp + block-uniform loads)
        ract = live_
        paracc0 = Float32(0.0)
        paracc1 = Float32(0.0)
        paracc2 = Float32(0.0)
        # rows of this thread's group: g2_q (warps 0-3) / g2_go (warps 4-7), head-dim lane tidx mod 128
        accR = cute.make_rmem_tensor(cute.make_layout(BM2), Float32)
        accR.fill(0.0)
        gposr = Float32(0.0)
        lane_row_active = False
        for ae in cutlass.range_constexpr(NE):
            lane_row_active = lane_row_active or sRow[cS[ae][0], 1] != Float32(0.0)
        row_warp_active = cute.arch.vote_any_sync(lane_row_active)
        if ract:
            issue_cols4_d(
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
                0,
                p64,
                N64,
                colA,
                dtile_cnt(nU, ka, kb, dcompact, Int32(0)),
                tidx,
            )
            cute.arch.barrier()
            cute.arch.cp_async_commit_group()
            nfk = frag8()
            nfkd = frag8()
            mph = Int32(0)
            # the row block's live-row bounding box (lane = row; every warp computes it identically)
            BIGF = Float32(3.0e38)
            rlv = sRow[lane, 1] != Float32(0.0)
            rq0 = fsel(rlv, sRowg[lane, 0], BIGF)
            rq1 = fsel(rlv, sRowg[lane, 1], BIGF)
            rq2 = fsel(rlv, sRowg[lane, 2], BIGF)
            rq3 = fsel(rlv, sRowg[lane, 0], -BIGF)
            rq4 = fsel(rlv, sRowg[lane, 1], -BIGF)
            rq5 = fsel(rlv, sRowg[lane, 2], -BIGF)
            for sh_ in cutlass.range_constexpr(5):
                rq0 = cute.arch.fmin(rq0, cute.arch.shuffle_sync_bfly(rq0, offset=1 << sh_))
                rq1 = cute.arch.fmin(rq1, cute.arch.shuffle_sync_bfly(rq1, offset=1 << sh_))
                rq2 = cute.arch.fmin(rq2, cute.arch.shuffle_sync_bfly(rq2, offset=1 << sh_))
                rq3 = cute.arch.fmax(rq3, cute.arch.shuffle_sync_bfly(rq3, offset=1 << sh_))
                rq4 = cute.arch.fmax(rq4, cute.arch.shuffle_sync_bfly(rq4, offset=1 << sh_))
                rq5 = cute.arch.fmax(rq5, cute.arch.shuffle_sync_bfly(rq5, offset=1 << sh_))
            ccut = cP * Float32(1.001) + Float32(1.0e-3)
            ccut2 = ccut * ccut
            for sweep in cutlass.range_constexpr(2):
                a1 = cute.make_rmem_tensor(cute.make_layout((5, 4)), Float32)
                a1.fill(0.0)
                for tt in cutlass.range(nJ):
                    it = tt + sweep * nJ
                    stg = it & 1
                    # The tile's columns: lane c of every warp holds column c; long-lived bounds stay in smem.
                    dtl_ = (p64 * NR64 + Int64(i0)) * Int64(PC)
                    colr = colA
                    t2_ = tt + 2
                    if t2_ >= nJ:
                        t2_ = t2_ - nJ
                    colC = dcol_s(
                        mDTil, dtl_, sDi, cutlass.min(t2_, cutlass.max(nJ - 1, Int32(0))), lane
                    )
                    # barrier A: this tile's operands (stored one tile ago) and column info are visible, and every warp
                    # is done with the previous tile (its operand stage and element tiles are free)
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    dcmp_ = sDi[0] != Int32(0)
                    cch = dcmp_ and scr_ok and tt >= Int32(DCACHE) and tt - Int32(DCACHE) < SCAP
                    # next tile -> the other stage; sweep 1's first tile is prefetched by sweep 0's last iteration
                    nxt = tt + 1
                    if cutlass.const_expr(sweep == 0):
                        if nxt == nJ:
                            nxt = Int32(0)
                    # column info: 2 stages (the next tile's now); keys: one stage, stored after this tile's last reader
                    if nxt < nJ:
                        issue_cols4_d(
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
                            colB,
                            dtile_cnt_s(sDi, nxt),
                            tidx,
                        )
                    cute.arch.cp_async_commit_group()
                    cb_ = stg * BN
                    cg_ = stg * (3 * BN)
                    # Exact fallback tile skip.  Compacted starts already passed this identical predicate in
                    # k_blockrange, so they avoid these reductions and, critically, were never loaded when rejected.
                    # live-column box is farther than the dense cutoff c1 from the row block's live-row box, every pair
                    # of the tile is hard-masked (env1 = 0 -> bias -1e4 -> p = 0, no gradient through c1 / alpha /
                    # beta) and contributes exactly zero; only the key pipeline advances
                    tskip = dcmp_ != dcmp_
                    if not dcmp_:
                        tvl = sCI[cb_ + lane] != Int32(0)
                        tq0 = fsel(tvl, sCP[cg_ + 3 * lane + 0], BIGF)
                        tq1 = fsel(tvl, sCP[cg_ + 3 * lane + 1], BIGF)
                        tq2 = fsel(tvl, sCP[cg_ + 3 * lane + 2], BIGF)
                        tq3 = fsel(tvl, sCP[cg_ + 3 * lane + 0], -BIGF)
                        tq4 = fsel(tvl, sCP[cg_ + 3 * lane + 1], -BIGF)
                        tq5 = fsel(tvl, sCP[cg_ + 3 * lane + 2], -BIGF)
                        for sh_ in cutlass.range_constexpr(5):
                            tq0 = cute.arch.fmin(
                                tq0, cute.arch.shuffle_sync_bfly(tq0, offset=1 << sh_)
                            )
                            tq1 = cute.arch.fmin(
                                tq1, cute.arch.shuffle_sync_bfly(tq1, offset=1 << sh_)
                            )
                            tq2 = cute.arch.fmin(
                                tq2, cute.arch.shuffle_sync_bfly(tq2, offset=1 << sh_)
                            )
                            tq3 = cute.arch.fmax(
                                tq3, cute.arch.shuffle_sync_bfly(tq3, offset=1 << sh_)
                            )
                            tq4 = cute.arch.fmax(
                                tq4, cute.arch.shuffle_sync_bfly(tq4, offset=1 << sh_)
                            )
                            tq5 = cute.arch.fmax(
                                tq5, cute.arch.shuffle_sync_bfly(tq5, offset=1 << sh_)
                            )
                        gpx = cute.arch.fmax(cute.arch.fmax(tq0 - rq3, rq0 - tq3), Float32(0.0))
                        gpy = cute.arch.fmax(cute.arch.fmax(tq1 - rq4, rq1 - tq4), Float32(0.0))
                        gpz = cute.arch.fmax(cute.arch.fmax(tq2 - rq5, rq2 - tq5), Float32(0.0))
                        gpx = cute.arch.fmin(gpx, Float32(1.0e18))
                        gpy = cute.arch.fmin(gpy, Float32(1.0e18))
                        gpz = cute.arch.fmin(gpz, Float32(1.0e18))
                        tskip = gpx * gpx + gpy * gpy + gpz * gpz > ccut2
                    if not tskip:
                        aS = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aSd = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aP = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aPd = cute.make_rmem_tensor(thrR.partition_shape_C((BM2, BN)), Float32)
                        aS.fill(0.0)
                        aSd.fill(0.0)
                        aP.fill(0.0)
                        aPd.fill(0.0)
                        if cutlass.const_expr(sweep == 0):
                            if row_warp_active:
                                mma5x6(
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
                                    cpAkR,
                                    cpBkR,
                                )
                            if tt < DCACHE:
                                rk = cute.make_rmem_tensor(rS16shape, Float32)
                                for e in cutlass.range_constexpr(NE):
                                    rk[e] = aS[e]
                                    rk[NE + e] = aSd[e]
                                    rk[2 * NE + e] = aP[e]
                                    rk[3 * NE + e] = aPd[e]
                                tCs = cute.make_tensor(tptr + (8 * BN + 32 * tt + 16 * grp), accL16)
                                cute.copy(tst16, rk, thrS16.partition_D(tCs))
                                cute.arch.fence_view_async_tmem_store()
                            elif cch:
                                so_ = scr_base + Int64(tt - Int32(DCACHE)) * Int64(16 * NTH2)
                                for v4 in cutlass.range_constexpr(4):
                                    w4s = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    for e in cutlass.range_constexpr(NE):
                                        if cutlass.const_expr(v4 == 0):
                                            w4s[e] = aS[e]
                                        elif cutlass.const_expr(v4 == 1):
                                            w4s[e] = aSd[e]
                                        elif cutlass.const_expr(v4 == 2):
                                            w4s[e] = aP[e]
                                        else:
                                            w4s[e] = aPd[e]
                                    cute.autovec_copy(
                                        w4s,
                                        cute.make_tensor(
                                            sptr(
                                                mScr,
                                                so_ + Int64((v4 * NTH2 + tidx) * 4),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                    )
                        else:
                            if tt < DCACHE:
                                rk = cute.make_rmem_tensor(rL16shape, Float32)
                                tCs = cute.make_tensor(tptr + (8 * BN + 32 * tt + 16 * grp), accL16)
                                cute.copy(tld16, thrL16.partition_S(tCs), rk)
                                cute.arch.fence_view_async_tmem_load()
                                for e in cutlass.range_constexpr(NE):
                                    aS[e] = rk[e]
                                    aSd[e] = rk[NE + e]
                                    aP[e] = rk[2 * NE + e]
                                    aPd[e] = rk[3 * NE + e]
                            elif cch:
                                # Materialize this score fragment only at its point of use, after the tile-start wait.
                                rsc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                                for v4 in cutlass.range_constexpr(4):
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            sptr(sScr, (v4 * NTH2 + tidx) * 4, Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                        cute.make_tensor(
                                            rsc.iterator + 4 * v4, cute.make_layout(4)
                                        ),
                                    )
                                for e in cutlass.range_constexpr(NE):
                                    aS[e] = rsc[e]
                                    aSd[e] = rsc[NE + e]
                                    aP[e] = rsc[2 * NE + e]
                                    aPd[e] = rsc[3 * NE + e]
                            elif row_warp_active:
                                mma5x6(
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
                                    cpAkR,
                                    cpBkR,
                                )
                            # Reuse the same smem slot for the next tile after this tile's score fragment is consumed.
                            cn_ = tt + 1
                            if (
                                dcmp_
                                and scr_ok
                                and cn_ < nJ
                                and cn_ >= Int32(DCACHE)
                                and cn_ - Int32(DCACHE) < SCAP
                            ):
                                so_ = scr_base + Int64(cn_ - Int32(DCACHE)) * Int64(16 * NTH2)
                                for v4 in cutlass.range_constexpr(4):
                                    cute.copy(
                                        cpf4,
                                        cute.make_tensor(
                                            sptr(
                                                mScr,
                                                so_ + Int64((v4 * NTH2 + tidx) * 4),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        cute.make_tensor(
                                            sptr(sScr, (v4 * NTH2 + tidx) * 4, Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                    )
                            cute.arch.cp_async_commit_group()
                        if cutlass.const_expr(sweep == 0):
                            # every warp is done with the key stage (sweep 0 reads it only in the score MMAs) -> the next
                            # tile's keys (sweep 1's first tile after the last one; none when it is this tile) are stored
                            # before the element work
                            cute.arch.barrier()
                            if nxt < nJ and nxt != tt:
                                fetch_kdk_d(
                                    mK, mDk, nfk, nfkd, p64, N64, h64, colB, tidx, sk_p, sk_h, sk_n
                                )
                        # Exact dense liveness below guards arithmetic only; synchronization remains CTA-uniform.
                        gacc = cute.make_rmem_tensor(cute.make_layout((3, 4)), Float32)
                        gacc.fill(0.0)
                        # Build the thread's four validity predicates, then guard the geometry with one
                        # warp-uniform branch.  Inside it the four MUFU/FMA chains can interleave.
                        vl = []
                        anyv = False
                        for e in cutlass.range_constexpr(NE):
                            r_ = cS[e][0]
                            c_ = cS[e][1]
                            csd_ = sCS[cb_ + c_]
                            v_ = (
                                sRow[r_, 1] != Float32(0.0)
                                and sCI[cb_ + c_] != Int32(0)
                                and csd_ >= Int32(0)
                                and sRow[r_, 2] == Float32(csd_)
                            )
                            vl.append(v_)
                            anyv = anyv or v_
                        wany = cute.arch.vote_any_sync(anyv)
                        if cutlass.const_expr(sweep == 0):
                            if wany:
                                for e in cutlass.range_constexpr(NE):
                                    r_ = cS[e][0]
                                    c_ = cS[e][1]
                                    S, Sd = cm_dense_S(
                                        vl[e],
                                        aS[e],
                                        aSd[e],
                                        scale,
                                        sRowg[r_, 0] - sCP[cg_ + 3 * c_ + 0],
                                        sRowg[r_, 1] - sCP[cg_ + 3 * c_ + 1],
                                        sRowg[r_, 2] - sCP[cg_ + 3 * c_ + 2],
                                        sRowg[r_, 3] - sCD[cg_ + 3 * c_ + 0],
                                        sRowg[r_, 4] - sCD[cg_ + 3 * c_ + 1],
                                        sRowg[r_, 5] - sCD[cg_ + 3 * c_ + 2],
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
                                    pv = fsel(vl[e], fexp(S - sRow[r_, 0]), 0.0)
                                    a1[0, e] = a1[0, e] + pv * Sd
                                    a1[1, e] = a1[1, e] + pv * dP
                                    a1[2, e] = a1[2, e] + pv * Sd * dP
                                    a1[3, e] = a1[3, e] + pv * dPd
                                    a1[4, e] = a1[4, e] + pv
                            if nxt < nJ and nxt != tt:
                                store_kdk_sw(
                                    nfk,
                                    nfkd,
                                    sK3[0],
                                    sK3[1],
                                    sK3[2],
                                    sKd3[0],
                                    sKd3[1],
                                    sKd3[2],
                                    tidx,
                                )
                                load_vdv_d(
                                    mV,
                                    mDv,
                                    sV3[0],
                                    sV3[1],
                                    sV3[2],
                                    sVd3[0],
                                    sVd3[1],
                                    sVd3[2],
                                    p64,
                                    N64,
                                    h64,
                                    colB,
                                    tidx,
                                    sv_p,
                                    sv_h,
                                    sv_n,
                                )
                        else:
                            # Only the four tensor-core operands must survive until the piece-tile stores below.
                            # Fold the geometry and parameter outputs into their accumulators immediately instead of
                            # retaining another 6 x 4 fp32 result fragment for the rest of the iteration.
                            res = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                            res.fill(0.0)
                            if wany:
                                for e in cutlass.range_constexpr(NE):
                                    r_ = cS[e][0]
                                    c_ = cS[e][1]
                                    pv, pd, ds, dsd, gx2, gy2, gz2, pc2, pa2, pb2 = cm_dense_sweep1(
                                        vl[e],
                                        aS[e],
                                        aSd[e],
                                        aP[e],
                                        aPd[e],
                                        sRow[r_, 0],
                                        sRow[r_, 9],
                                        sRow[r_, 3],
                                        sRow[r_, 4],
                                        sRow[r_, 5],
                                        sRowg[r_, 0] - sCP[cg_ + 3 * c_ + 0],
                                        sRowg[r_, 1] - sCP[cg_ + 3 * c_ + 1],
                                        sRowg[r_, 2] - sCP[cg_ + 3 * c_ + 2],
                                        sRowg[r_, 3] - sCD[cg_ + 3 * c_ + 0],
                                        sRowg[r_, 4] - sCD[cg_ + 3 * c_ + 1],
                                        sRowg[r_, 5] - sCD[cg_ + 3 * c_ + 2],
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
                                    )
                                    res[0, e] = pv
                                    res[1, e] = pd
                                    res[2, e] = ds
                                    res[3, e] = dsd
                                    gacc[0, e] = gx2
                                    gacc[1, e] = gy2
                                    gacc[2, e] = gz2
                                    paracc0 = paracc0 + pc2
                                    paracc1 = paracc1 + pa2
                                    paracc2 = paracc2 + pb2
                            for q_ in cutlass.range_constexpr(4):
                                vh, vm = split_vec4(res[q_, None])
                                # Fragment pairs (0,1)/(2,3) are adjacent columns of one row: store each bf16 pair.
                                for e2 in cutlass.range_constexpr(NE // 2):
                                    e = 2 * e2
                                    r_ = cS[e][0]
                                    c_ = cS[e][1]
                                    if cutlass.const_expr(q_ == 0):
                                        dst_ = sP3
                                    elif cutlass.const_expr(q_ == 1):
                                        dst_ = sPd3
                                    elif cutlass.const_expr(q_ == 2):
                                        dst_ = sDS3
                                    else:
                                        dst_ = sDSd3
                                    oe_ = ofs_el(r_, c_)
                                    for i3 in cutlass.range_constexpr(NPX3):
                                        src_ = vh
                                        if cutlass.const_expr(i3 == 1):
                                            src_ = vm
                                        bpr_ = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                                        bpr_[0] = src_[e]
                                        bpr_[1] = src_[e + 1]
                                        cute.autovec_copy(
                                            bpr_,
                                            cute.make_tensor(
                                                sptr(dst_[i3], oe_, BFloat16, 4),
                                                cute.make_layout(2),
                                            ),
                                        )
                        if cutlass.const_expr(sweep == 1):
                            # elements (0, 1) / (2, 3) share a row, (0, 2) / (1, 3) share a column (m16n8 C fragment):
                            # rows reduced over the quad (lanes ^1, ^2), columns over the 8 row groups (lanes ^4, ^8, ^16);
                            # one plain store per (row | column, dim) and warp into the warp's partial slot
                            wn_ = cS[0][1] // 8
                            wm_ = cS[0][0] // 16
                            for cdim in cutlass.range_constexpr(3):
                                for q2 in cutlass.range_constexpr(2):
                                    rv_ = gacc[cdim, 2 * q2] + gacc[cdim, 2 * q2 + 1]
                                    rv_ = rv_ + cute.arch.shuffle_sync_bfly(rv_, offset=1)
                                    rv_ = rv_ + cute.arch.shuffle_sync_bfly(rv_, offset=2)
                                    cv_ = gacc[cdim, q2] + gacc[cdim, q2 + 2]
                                    cv_ = cv_ + cute.arch.shuffle_sync_bfly(cv_, offset=4)
                                    cv_ = cv_ + cute.arch.shuffle_sync_bfly(cv_, offset=8)
                                    cv_ = cv_ + cute.arch.shuffle_sync_bfly(cv_, offset=16)
                                    if (lane & 3) == 0:
                                        sGeo[cS[2 * q2][0], cdim, wn_] = rv_
                                    if lane < 4:
                                        sGeo[BM2 + cS[q2][1], cdim, wm_] = -cv_
                            # generic-proxy smem writes (piece tiles, keys) -> visible to the tensor cores' async proxy
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.barrier()
                            # Row atoms have the same query row across all key tiles: keep their partial in a register
                            # and emit once at the end. Column atoms still emit once per key tile.
                            if tidx < BM2 * 3:
                                gsl = tidx // 3
                                gcd = tidx - gsl * 3
                                gposr = (
                                    gposr
                                    + sGeo[gsl, gcd, 0]
                                    + sGeo[gsl, gcd, 1]
                                    + sGeo[gsl, gcd, 2]
                                    + sGeo[gsl, gcd, 3]
                                )
                            colg = cute.arch.shuffle_sync(
                                colr,
                                cutlass.max(cutlass.min(tidx // 3 - BM2, Int32(BN - 1)), Int32(0)),
                            )
                            if tidx >= BM2 * 3 and tidx < (BM2 + BN) * 3:
                                gsl = tidx // 3
                                gcd = tidx - gsl * 3
                                gat = colg
                                if gsl - BM2 < dtile_cnt_s(sDi, tt):
                                    gsum = sGeo[gsl, gcd, 0] + sGeo[gsl, gcd, 1]
                                    if gsum != Float32(0.0):
                                        cute.arch.atomic_add(
                                            mG2pos.iterator
                                            + ((p64 * N64 + Int64(gat)) * Int64(3) + Int64(gcd)),
                                            gsum,
                                        )
                            # output products on tcgen05 (warp 0): column products first (their drain is the atomics),
                            # committed on mbarrier 0; the row products after them on mbarrier 1 -- the column drain overlaps
                            # the row MMAs; each key tile's partials are fresh and promoted by fp32 adds / atomics
                            if wi == 0:
                                umma_x6n(tmUC6, tmUC, tAk6, tAk1, uQ, b6DSd_M, bDSd_M, True)
                                umma_x6n(tmUC6, tmUC, tAk6, tAk1, uQd, b6DS_M, bDS_M, False)
                                umma_x6n(tmUC6, tmUC, tAv6, tAv1, uGo, b6Pd_M, bPd_M, True)
                                with cute.arch.elect_one():
                                    _tc5.commit(sMb.iterator)
                                umma_x6n(tmUR6, tmUR, tAq6, tAq1, uK, b6DSd_K, bDSd_K, True)
                                umma_x6n(tmUR6, tmUR, tAq6, tAq1, uKd, b6DS_K, bDS_K, False)
                                umma_x6n(tmUR6, tmUR, tAo6, tAo1, uV, b6Pd_K, bPd_K, True)
                                umma_x6n(tmUR6, tmUR, tAo6, tAo1, uVd, b6P_K, bP_K, False)
                                with cute.arch.elect_one():
                                    _tc5.commit(sMb.iterator + 1)
                            # Start the next tile's K / dd_k fetch as soon as both tcgen05 groups are committed.  The
                            # register-only fetch overlaps the column wait/drain and the following row wait; its SMEM
                            # store remains after both waits, when this tile's operand stage is no longer live.
                            if tt + 1 < nJ:
                                fetch_kdk_d(
                                    mK, mDk, nfk, nfkd, p64, N64, h64, colB, tidx, sk_p, sk_h, sk_n
                                )
                            cute.arch.mbarrier_wait(sMb.iterator, mph)
                            rC = cute.make_rmem_tensor(tDf.shape, Float32)
                            rC1 = cute.make_rmem_tensor(tDf.shape, Float32)
                            if grp == 0:
                                cute.copy(tld, tSk, rC)
                                cute.copy(tld, tSk1, rC1)
                            else:
                                cute.copy(tld, tSv, rC)
                                cute.copy(tld, tSv1, rC1)
                            cute.arch.fence_view_async_tmem_load()
                            for e2 in cutlass.range_constexpr(BN // 2):
                                e0 = 2 * e2
                                rC[e0], rC[e0 + 1] = cute.arch.add_packed_f32x2(
                                    (rC1[e0], rC1[e0 + 1]), (rC[e0], rC[e0 + 1])
                                )
                            # A per-warp smem transpose makes each lane own four consecutive head dimensions of one
                            # column, reducing the drain to eight aligned f32x4 atomics per thread.
                            sck_ = fsel(grp == 0, scale, 1.0)
                            tcnt_ = dtile_cnt_s(sDi, tt)
                            kvw_ = (p64 * Int64(H_) + h64) * N64 * Int64(DH_) + Int64(32 * (wi % 4))
                            drain_cols_sm(
                                rC, sXp, wi, lane, colr, tcnt_, mG2k, mG2v, grp, kvw_, sck_
                            )
                            # rows: g2_q += scale (dSd K + dS Kd), g2_go += Pd V + P Vd (committed on mbarrier 1)
                            cute.arch.mbarrier_wait(sMb.iterator + 1, mph)
                            mph = mph ^ Int32(1)
                            rP = cute.make_rmem_tensor(tDf.shape, Float32)
                            rP1 = cute.make_rmem_tensor(tDf.shape, Float32)
                            if grp == 0:
                                cute.copy(tld, tSq, rP)
                                cute.copy(tld, tSq1, rP1)
                            else:
                                cute.copy(tld, tSo, rP)
                                cute.copy(tld, tSo1, rP1)
                            cute.arch.fence_view_async_tmem_load()
                            for e2 in cutlass.range_constexpr(BM2 // 2):
                                e0 = 2 * e2
                                s0, s1 = cute.arch.add_packed_f32x2(
                                    (rP1[e0], rP1[e0 + 1]), (rP[e0], rP[e0 + 1])
                                )
                                accR[e0], accR[e0 + 1] = cute.arch.add_packed_f32x2(
                                    (accR[e0], accR[e0 + 1]), (s0, s1)
                                )
                            # every output MMA of this tile completed (this thread waited on both commits) -> the next
                            # tile's keys
                            if tt + 1 < nJ:
                                store_kdk_sw(
                                    nfk,
                                    nfkd,
                                    sK3[0],
                                    sK3[1],
                                    sK3[2],
                                    sKd3[0],
                                    sKd3[1],
                                    sKd3[2],
                                    tidx,
                                )
                                load_vdv_d(
                                    mV,
                                    mDv,
                                    sV3[0],
                                    sV3[1],
                                    sV3[2],
                                    sVd3[0],
                                    sVd3[1],
                                    sVd3[2],
                                    p64,
                                    N64,
                                    h64,
                                    colB,
                                    tidx,
                                    sv_p,
                                    sv_h,
                                    sv_n,
                                )
                    else:
                        # skipped tile: advance the key pipeline exactly as the tile's last reader would
                        if cutlass.const_expr(sweep == 0):
                            if nxt < nJ and nxt != tt:
                                fetch_kdk_d(
                                    mK, mDk, nfk, nfkd, p64, N64, h64, colB, tidx, sk_p, sk_h, sk_n
                                )
                                store_kdk_sw(
                                    nfk,
                                    nfkd,
                                    sK3[0],
                                    sK3[1],
                                    sK3[2],
                                    sKd3[0],
                                    sKd3[1],
                                    sKd3[2],
                                    tidx,
                                )
                                load_vdv_d(
                                    mV,
                                    mDv,
                                    sV3[0],
                                    sV3[1],
                                    sV3[2],
                                    sVd3[0],
                                    sVd3[1],
                                    sVd3[2],
                                    p64,
                                    N64,
                                    h64,
                                    colB,
                                    tidx,
                                    sv_p,
                                    sv_h,
                                    sv_n,
                                )
                        else:
                            if tt + 1 < nJ:
                                fetch_kdk_d(
                                    mK, mDk, nfk, nfkd, p64, N64, h64, colB, tidx, sk_p, sk_h, sk_n
                                )
                                store_kdk_sw(
                                    nfk,
                                    nfkd,
                                    sK3[0],
                                    sK3[1],
                                    sK3[2],
                                    sKd3[0],
                                    sKd3[1],
                                    sKd3[2],
                                    tidx,
                                )
                                load_vdv_d(
                                    mV,
                                    mDv,
                                    sV3[0],
                                    sV3[1],
                                    sV3[2],
                                    sVd3[0],
                                    sVd3[1],
                                    sVd3[2],
                                    p64,
                                    N64,
                                    h64,
                                    colB,
                                    tidx,
                                    sv_p,
                                    sv_h,
                                    sv_n,
                                )
                    # rotate the tile-column registers (sweep 1's first tile follows sweep 0's last: tile indices wrap)
                    colA = colB
                    colB = colC
                if cutlass.const_expr(sweep == 0):
                    for q2 in cutlass.range_constexpr(2):
                        r3 = cS[2 * q2][0]
                        for sk in cutlass.range_constexpr(5):
                            sv = a1[sk, 2 * q2] + a1[sk, 2 * q2 + 1]
                            sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=1)
                            sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=2)
                            if (lane & 3) == 0:
                                so = (3, 4, 6, 7, 8)[sk]
                                cute.arch.atomic_add(sRow.iterator + (r3 * RWS + so), sv)
                    cute.arch.barrier()
                    if tidx < BM2:
                        # the softmax of THIS kernel's logits: p = exp(S - lse) / Z with Z = sum_j exp(S - lse) (= 1 up to
                        # the fp32-class error of the recomputed scores against the exact lse) -- the row is normalised
                        # consistently, as an fp32 forward would; the statistics are those of the normalised p
                        z_ = sRow[tidx, 8]
                        rz_ = fsel(z_ > Float32(0.0), frcp(fsel(z_ > Float32(0.0), z_, 1.0)), 0.0)
                        s1_ = sRow[tidx, 3] * rz_
                        s2_ = sRow[tidx, 4] * rz_
                        sRow[tidx, 3] = s1_
                        sRow[tidx, 4] = s2_
                        sRow[tidx, 5] = sRow[tidx, 6] * rz_ - s1_ * s2_ + sRow[tidx, 7] * rz_
                        sRow[tidx, 9] = rz_
                    # sweep 1's barrier A orders these statistics before their readers.
                    cute.arch.fence_acq_rel_cta()
            cute.arch.cp_async_wait_group(0)
            if tidx < BM2 * 3:
                if tidx // 3 < blen and gposr != Float32(0.0):
                    cute.arch.atomic_add(
                        mG2pos.iterator
                        + (
                            (cb64 + Int64(i0 + tidx // 3)) * Int64(3)
                            + Int64(tidx - (tidx // 3) * 3)
                        ),
                        gposr,
                    )
        # Hoist the 64-bit base; the unrolled row offsets then become immediate adds.
        dh2 = tidx % 128
        if grp == 0:
            qb_ = mG2q.iterator + (
                ((p64 * Int64(H_) + h64) * NRS64 + Int64(i0)) * Int64(DH_) + Int64(dh2)
            )
            for r in cutlass.range_constexpr(BM2):
                if r < blen:
                    (qb_ + r * DH_).store(accR[r] * scale)
        else:
            gb_ = mG2go.iterator + (
                ((p64 * NR64 + Int64(i0)) * Int64(H_) + h64) * Int64(DH_) + Int64(dh2)
            )
            for r in cutlass.range_constexpr(BM2):
                if r < blen:
                    (gb_ + r * (H_ * DH_)).store(accR[r])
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
        cute.arch.barrier()
        tmem.free(tptr)
    cute.arch.griddepcontrol_wait()  # tail wait: every CTA waits before exit (PDL chain closure, test_pdl_tail_wait.py)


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
assert LB_SHP >= LB_DH_END, "varhead: k_lbwd2 dH region overlaps the slot's geometry stash"  # noqa: S101
# k_lbwd2 dd_gk one-slot register lookahead (dropped at HL = 16 where it spills)
LB_TLA = HL_ <= 12  # vh:geom-threshold
LB_GLA = HL_ <= 8  # vh:geom-threshold  HL12 reloads L1-hot gk to reduce list-walk live registers
LB_PAIR = HL_ <= 8  # vh:geom-threshold  interleave two independent phase-C slot chains at HL4/8
LB_HMW = max(16, HL_)  # per-warp head-mask row (16 at HL = 12)
assert LB_HMW <= 32, "varhead: the head mask is loaded lane per head"  # noqa: S101
LB_DDM = (HL_ * NCH + 31) // 32  # g2_dD (head, channel) lane passes (8 at HL = 12)
LB_ZPM = (HL_ * (CD_ - NCH) + 31) // 32  # g2_dD zero-pad lane passes (2 at HL = 12)
SPS = LB_CPI + 2 * HL_ + 2  # per-slot stash floats (k_lbwd, not launched; 128 at HL = 12)


# k_lbwd2 stash after the per-head blocks: shp (8), d_d (2), gm (6); rh / U / dsafe are recomputed in phase D from the
# slot displacement (global, L1-resident) instead of stashed -- 14 floats / slot less, so HL = 16 holds 2 CTAs / SM
LB2_DD = LB_SHP + 8
LB2_GM = LB_SHP + 10
SPS2 = LB_SHP + 16  # list-backward stash floats per slot (see k_lbwd2; 142 at HL = 12)
assert (SPS2 + 1) % 2 == 1, "k_lbwd2 stash row stride must stay odd (bank stagger)"  # noqa: S101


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
        phv4[2 * e2], phv4[2 * e2 + 1] = cute.arch.mul_packed_f32x2((shv.v, shv.v), yv2)
        pht4[2 * e2], pht4[2 * e2 + 1] = cute.arch.fma_packed_f32x2(
            (shv.t, shv.t), yv2, cute.arch.mul_packed_f32x2((shv.v, shv.v), yt2)
        )
    for mh in range(MH):
        hh = 2 * mh + hp
        dpv = s_st[LB_DPRE + 2 * hh, sl, wi]
        dpt = s_st[LB_DPRE + 2 * hh + 1, sl, wi]
        if okx is not True:
            dpv = fsel(okx, dpv, 0.0)
            dpt = fsel(okx, dpt, 0.0)
        cq4 = ld_f4(s_gq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
        cqt4 = ld_f4(s_dgq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
        gk4 = gk4_of(gk, mh)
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
            uv2 = cute.arch.mul_packed_f32x2(dv2, ph2)
            ut2 = cute.arch.fma_packed_f32x2(dt2, ph2, cute.arch.mul_packed_f32x2(dv2, pt2))
            gqacc[e0, mh], gqacc[e1, mh] = cute.arch.fma_packed_f32x2(
                gkv2, ut2, cute.arch.fma_packed_f32x2(gkt2, uv2, (gqacc[e0, mh], gqacc[e1, mh]))
            )
            gkacc[e0, mh], gkacc[e1, mh] = cute.arch.fma_packed_f32x2(
                gqv2, ut2, cute.arch.fma_packed_f32x2(gqt2, uv2, (gkacc[e0, mh], gkacc[e1, mh]))
            )
            gg2 = cute.arch.mul_packed_f32x2(gqv2, gkv2)
            zv[e0], zv[e1] = cute.arch.fma_packed_f32x2(dv2, gg2, (zv[e0], zv[e1]))
            gm2 = cute.arch.fma_packed_f32x2(gqt2, gkv2, cute.arch.mul_packed_f32x2(gqv2, gkt2))
            zt[e0], zt[e1] = cute.arch.fma_packed_f32x2(
                dt2, gg2, cute.arch.fma_packed_f32x2(dv2, gm2, (zt[e0], zt[e1]))
            )
    for m in range(LB_DDM):
        fidx = lane + 32 * m
        hh = fidx // NCH
        cc = fidx - hh * NCH
        hhc = cutlass.min(hh, HL_ - 1)
        cpv = s_st[LB_CPI + 2 * hhc, sl, wi]
        cpt = s_st[LB_CPI + 2 * hhc + 1, sl, wi]
        if okx is not True:
            cpv = fsel(okx, cpv, 0.0)
            cpt = fsel(okx, cpt, 0.0)
        fv = s_st[40 + 2 * cc, sl, wi]
        ft = s_st[40 + 2 * cc + 1, sl, wi]
        ddacc[m] = ddacc[m] + fsel(hh < HL_, cpt * fv + cpv * ft, 0.0)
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
    NR: Int32,
    N: Int32,
    PC: Int32,
    lc: Float32,
    cub: Float32,
    sgq_p: Int64,
    sgq_n: Int64,
    sgq_h: Int64,
    sgk_p: Int64,
    sgk_n: Int64,
    sgk_h: Int64,
    mPerm: cute.Tensor,
    lpt: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    b0, b1, _ = cute.arch.block_idx()
    # Small pack sets have only a few CTA waves and are bounded by their longest serial rows.  In that regime the
    # exact counting sort below launches (pack, row rank), longest rows first; larger pack sets retain row-major order
    # and the L2-friendly pack order left by k_attnL32u.
    # lpt 2 (larger pack sets): the same per-pack length order on the row-major grid (nrl, P) -- the four rows of a
    # CTA have near-equal slot counts (its closing barrier no longer waits on one long row) and the CTAs keep the
    # pack-major, L2-friendly order
    p = isel(lpt == 1, b0, b1)
    bx = isel(lpt == 1, b1, b0)
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    gql = (
        cute.make_layout((4, LB_WPC), stride=(1, 4))
        if cutlass.const_expr(LB_GQG)
        else cute.make_layout((HL_ * NB_, LB_WPC), stride=(1, HL_ * NB_))
    )
    s_gq = smem.allocate_tensor(Float32, gql, byte_alignment=16)
    s_dgq = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * NB_, LB_WPC), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * 20, LB_WPC), stride=(1, HL_ * 20)), byte_alignment=16
    )
    s_st = smem.allocate_tensor(
        Float32,
        cute.make_layout((SPS2, SB, LB_WPC), stride=(1, SPS2 + 1, (SPS2 + 1) * SB)),
        byte_alignment=16,
    )
    s_si = smem.allocate_tensor(
        Int32, cute.make_layout((5, SB, LB_WPC), stride=(1, 5, 5 * SB)), byte_alignment=16
    )
    s_pa = smem.allocate_tensor(
        Float32, cute.make_layout((3, LB_WPC), stride=(LB_WPC, 1)), byte_alignment=16
    )
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    ri = bx * LB_WPC + wi
    i = cutlass.min(ri, NR)
    if lpt != 0 and ri < NR:
        i = ld(mPerm, p64 * NR64 + Int64(ri))
    gqrow = p64 * sgq_p + Int64(cutlass.min(i, NR - 1)) * sgq_n
    far = lc * 2.0  # noqa: F841
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    m0 = ld(mPar, Int64(3))
    rc0 = frcp(c0)
    tc0 = ld(mDDpar, p64 * Int64(6) + Int64(0))
    ta0 = ld(mDDpar, p64 * Int64(6) + Int64(1))
    tb0 = ld(mDDpar, p64 * Int64(6) + Int64(2))
    cm_dl = frcp(ld(mPar, Int64(CM_DELTA_IDX)))  # 1 / delta (cut_taper_dual)
    cm_h1 = Int64(cute.size(mRec1)) // Int64(2)
    cm_h2 = Int64(cute.size(mRec2)) // Int64(2)
    cm_hw = Int64(cute.size(mWst)) // Int64(2)
    cm_rec1 = mRec1
    cm_rec2 = mRec2
    cm_wst = mWst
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
    if i < NR:
        row = p64 * NR64 + Int64(i)
        hm_lane = fsel(
            lane < HL_, ld(mHm, row * Int64(H_) + Int64(cutlass.min(lane, HL_ - 1))), 0.0
        )
        hm_bits = cute.arch.vote_ballot_sync(lane < HL_ and hm_lane != Float32(0.0))
        if hm_bits != Int32(0):
            if cutlass.const_expr(HL_ == 16):
                for m in cutlass.range_constexpr(HL_ * NB_ // 128):
                    idx = 4 * (lane + 32 * m)
                    hh = idx // NB_
                    bb = idx - hh * NB_
                    cute.autovec_copy(
                        cute.make_tensor(
                            sptr(mDDgq, row * Int64(HL_ * NB_) + Int64(idx), Float32, 16),
                            cute.make_layout(4),
                        ),
                        cute.make_tensor(
                            sptr(s_dgq, wi * (HL_ * NB_) + idx, Float32, 16), cute.make_layout(4)
                        ),
                    )
            else:
                for m in cutlass.range_constexpr(HL_ * NB_ // 32):
                    idx = lane + 32 * m
                    hh = idx // NB_
                    bb = idx - hh * NB_
                    s_gq[idx, wi] = ld(
                        mGq, p64 * sgq_p + Int64(i) * sgq_n + Int64(hh) * sgq_h + Int64(bb)
                    )
                    s_dgq[idx, wi] = ld(mDDgq, row * Int64(HL_ * NB_) + Int64(idx))
            for m in cutlass.range_constexpr((HL_ * 20 + 31) // 32):
                idx = lane + 32 * m
                hh = idx // 20
                hmh = cute.arch.shuffle_sync(hm_lane, cutlass.min(hh, HL_ - 1))
                if idx < HL_ * 20:
                    cc = idx - hh * 20
                    v_ = Float32(0.0)
                    if cc < NCH:
                        v_ = ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(cc)) * hmh
                    s_dd[idx, wi] = v_
        # Zero the whole displacement-gradient row here; later warp phases overwrite each live non-self slot.
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        for mz in cutlass.range_constexpr(C_ * 3 // 128):
            cute.autovec_copy(
                z4,
                cute.make_tensor(
                    sptr(mG2nd, row * Int64(C_ * 3) + Int64(128 * mz + 4 * lane), Float32, 16),
                    cute.make_layout(4),
                ),
            )
        cute.arch.sync_warp()
        rowc = row * Int64(C_)
        # TODO-VERIFY(varhead): 8 MH + LB_DDM row accumulators per lane (56 at HL = 12, 74 at HL = 16) on top of the
        # gk lookahead -- k_lbwd2 register pressure / spills at HL = 16
        gqacc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
        gkacc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
        ddacc = cute.make_rmem_tensor(cute.make_layout(LB_DDM), Float32)
        gqacc.fill(0.0)
        gkacc.fill(0.0)
        ddacc.fill(0.0)
        kcur = Int32(-1)
        jcur = Int32(0)
        ncand = isel(hm_bits != Int32(0), ld(mNc, row), Int32(0))
        singleton_pairs = ncand == ld(mNpair, row)
        # every batch's slot inputs (displacements, tangents) and per-head records of the phase-B head loop (rec2 and
        # its second plane, rec1's and wst's second planes; rec1 / wst for multi-image pairs) -> L2 up front: they were
        # written / last read by earlier launches and mostly left L2 (cache hints only: no registers, no ordering)
        for cbp in cutlass.range(0, ncand, SB):
            cep = cbp + sln_
            if cep < ncand:
                pkp = ld(mCmp, rowc + Int64(cep))
                kpp = pkp >> 16
                sop = rowc + Int64(pkp & Int32(0xFFFF))
                cute.arch.prefetch(
                    sptr(mDisp, sop * Int64(3), Float32, 4).to_llvm_ptr(), cache_level="L2"
                )
                cute.arch.prefetch(
                    sptr(mDDnd, sop * Int64(3), Float32, 4).to_llvm_ptr(), cache_level="L2"
                )
                for h in cutlass.range_constexpr(HL_):
                    rof = (
                        (((p64 * Int64(HL_) + Int64(h)) * NR64 + Int64(i)) * Int64(PC)) + Int64(kpp)
                    ) * Int64(4)
                    wof = ((row * Int64(HL_) + Int64(h)) * Int64(C_) + Int64(cep)) * Int64(2)
                    cute.arch.prefetch(
                        sptr(mRec2, rof, Float32, 16).to_llvm_ptr(), cache_level="L2"
                    )
                    cute.arch.prefetch(
                        sptr(cm_rec2, cm_h2 + rof, Float32, 16).to_llvm_ptr(), cache_level="L2"
                    )
                    cute.arch.prefetch(
                        sptr(cm_rec1, cm_h1 + rof, Float32, 16).to_llvm_ptr(), cache_level="L2"
                    )
                    cute.arch.prefetch(
                        sptr(cm_wst, cm_hw + wof, Float32, 8).to_llvm_ptr(), cache_level="L2"
                    )
                    if not singleton_pairs:
                        cute.arch.prefetch(
                            sptr(mRec1, rof, Float32, 16).to_llvm_ptr(), cache_level="L2"
                        )
                        cute.arch.prefetch(
                            sptr(mWst, wof, Float32, 8).to_llvm_ptr(), cache_level="L2"
                        )
        # the list attention's pair records (rec2 and its second plane) are read from here on (PDL)
        cute.arch.griddepcontrol_wait()
        for cb in cutlass.range(0, ncand, SB):
            ce = cb + sln_
            lv = ce < ncand
            pk = ld(mCmp, rowc + Int64(ce if lv else Int32(0)))
            l = pk & Int32(0xFFFF)  # noqa: E741
            kp = pk >> 16
            lc_ = l if lv else Int32(0)
            so = rowc + Int64(lc_)
            dist = ld(mDist, so)
            col = ld(mCol, so)
            # ---------------- phase B: lane = slot
            lns = lv and dist > Float32(0.0)
            rx = ld(mDisp, so * Int64(3))
            ry = ld(mDisp, so * Int64(3) + Int64(1))
            rz = ld(mDisp, so * Int64(3) + Int64(2))
            tx = fsel(lns, ld(mDDnd, so * Int64(3)), 0.0)
            ty = fsel(lns, ld(mDDnd, so * Int64(3) + Int64(1)), 0.0)
            tz = fsel(lns, ld(mDDnd, so * Int64(3) + Int64(2)), 0.0)
            R, d, dsafe, env, envp, ec, ea, eb, inside, xg, sh, shp, U, Y, V, F = slot_geom2(
                rx, ry, rz, tx, ty, tz, dist, lns, lc, c0, a0, b0, tc0, ta0, tb0, m0, cub, rc0
            )
            inw = lv and env.v > Float32(0.0)
            cm_tD, cm_tpD = cut_taper_dual(
                d, Dl(c0, tc0), cm_dl
            )  # the image's taper and slope (duals)
            cm_ext = (
                D0()
            )  # sum_h ds_h sat(s_h) + [images at T] dS_h cap(x_h) / ties: times t' into d and -c0
            gkb = p64 * sgk_p + Int64(col) * sgk_n  # noqa: F841
            dgkb = (p64 * N64 + Int64(col)) * Int64(HL_ * NB_)  # noqa: F841
            kpc = kp if lv else Int32(0)
            # monomials stashed now (phase C) and folded into dD . f per head: F leaves the register file early
            for c in cutlass.range_constexpr(NCH):
                s_st[40 + 2 * c, sln_, wi] = F[c].v
                s_st[40 + 2 * c + 1, sln_, wi] = F[c].t
            # the basis (sh / Y / shp) and the slot's flags / indices are stashed before the head loop as well:
            # none of them is touched by it, so their 48 + 5 values leave the register file across the 12 heads
            for r in cutlass.range_constexpr(4):
                s_st[2 * r, sln_, wi] = sh[r].v
                s_st[2 * r + 1, sln_, wi] = sh[r].t
            for a in cutlass.range_constexpr(16):
                s_st[8 + 2 * a, sln_, wi] = Y[a].v
                s_st[8 + 2 * a + 1, sln_, wi] = Y[a].t
            for r in cutlass.range_constexpr(4):
                s_st[LB_SHP + 2 * r, sln_, wi] = shp[r].v
                s_st[LB_SHP + 2 * r + 1, sln_, wi] = shp[r].t
            gw = lns and inw
            s_si[0, sln_, wi] = isel(inw, 1, 0)
            s_si[1, sln_, wi] = col
            s_si[2, sln_, wi] = kpc
            s_si[3, sln_, wi] = isel(gw, 1, 0)
            s_si[4, sln_, wi] = lc_
            dx = D0()
            dfv = [D0() for _ in range(NCH)]
            cbits = ld(mCmb, rowc + Int64(ce if lv else Int32(0)))
            for h in cutlass.range_constexpr(HL_):
                hl = ((hm_bits >> h) & Int32(1)) != Int32(0)
                ok = inw and hl
                cm_head_gate = ((cbits >> h) & Int32(1)) != Int32(0)
                ro = (
                    (((p64 * Int64(HL_) + Int64(h)) * NR64 + Int64(i)) * Int64(PC)) + Int64(kpc)
                ) * Int64(4)
                r2 = ld_f4(mRec2, ro)
                # the head's second-plane records in three vector loads issued together: rec1 (T, -, true log-W
                # tangent, ties), rec2 (x, x'), the slot's sat(s) duals
                cm_c1 = ld_f4(cm_rec1, cm_h1 + ro)
                cm_c2 = ld_f2(cm_rec2, cm_h2 + ro)
                cm_yo = cm_hw + (
                    (row * Int64(HL_) + Int64(h)) * Int64(C_) + Int64(ce if lv else Int32(0))
                ) * Int64(2)
                cm_cy = ld_f2(cm_wst, cm_yo)
                P_ = Dl(fsel(ok, r2[0], 0.0), fsel(ok, r2[1], 0.0))
                DS = Dl(fsel(ok, r2[2], 0.0), fsel(ok, r2[3], 0.0))
                tv = DS.v
                tt = DS.t
                cpv = P_.v
                cpt = P_.t
                if not singleton_pairs:
                    Fd_ = D0()
                    for c in cutlass.range_constexpr(NCH):
                        Fd_ = Fd_ + F[c] * s_dd[h * 20 + c, wi]
                    rix = (((p64 * Int64(HL_) + Int64(h)) * NR64 + Int64(i)) * Int64(PC)) + Int64(
                        kpc
                    )
                    cec = ce if lv else Int32(0)
                    w2 = ld_f2(
                        mWst, ((row * Int64(HL_) + Int64(h)) * Int64(C_) + Int64(cec)) * Int64(2)
                    )
                    r1 = ld_f4(mRec1, ro)
                    rb = ld_f2(mRecB, rix * Int64(2))
                    wv = fsel(ok, w2[0], 0.0)
                    wt = fsel(ok, w2[1], 0.0)
                    rW = fsel(ok, rb[1], 0.0)
                    bt = fsel(ok, r1[1], 0.0)  # noqa: F841
                    A = Dl(fsel(ok, rb[0], 0.0), fsel(ok, r1[3], 0.0))
                    # the floor drops the bias path; the share's tangent uses the TRUE log-W tangent (record[1] is the floored one)
                    cm_nf = fsel(cm_c1[3] > Float32(0.0), 1.0, 0.0)
                    pi_ = Dl(wv * rW, (wt - wv * fsel(ok, cm_c1[2], 0.0)) * rW)
                    tg = pi_ * (DS * cm_nf + P_ * (Fd_ - A))
                    cg = pi_ * P_
                    tv = tg.v
                    tt = tg.t
                    cpv = cg.v
                    cpt = cg.t
                t = Dl(fsel(ok, tv, 0.0), fsel(ok, tt, 0.0))
                cm_nfs = fsel(cm_c1[3] > Float32(0.0), 1.0, 0.0)
                t = dsel(
                    singleton_pairs, t * cm_nfs, t
                )  # a singleton pair's image cotangent is dS: 0 where the floor binds
                cm_y = Dl(fsel(ok, cm_cy[0], 0.0), fsel(ok, cm_cy[1], 0.0))  # (0 x stale = NaN)
                dpre = (
                    t * cm_tD * cm_satp_dual(cm_y, cm_head_gate)
                )  # the gate enters as t(d) sat(s)
                cm_ext = cm_ext + t * cm_y
                cm_nT = cute.arch.fmax(cute.arch.fmax(cm_c1[3], -cm_c1[3]), Float32(1.0))
                cm_at = (
                    ok and (cm_tpD.v != Float32(0.0)) and (cm_tD.v == cm_c1[0])
                )  # a ramp image at the pair's T
                # the record's second plane holds (cap(x), cap'(x) x') of the pair (k_attnL32u sweep 0)
                cm_cx = Dl(fsel(cm_at, cm_c2[0], 0.0), fsel(cm_at, cm_c2[1], 0.0))
                cm_ext = cm_ext + dsel(cm_at, (DS * cm_cx) * cute.arch.rcp_approx(cm_nT), 0.0)
                dx = dx + t
                cpi = Dl(fsel(ok, cpv, 0.0), fsel(ok, cpt, 0.0))
                s_st[LB_DPRE + 2 * h, sln_, wi] = dpre.v
                s_st[LB_DPRE + 2 * h + 1, sln_, wi] = dpre.t
                s_st[LB_CPI + 2 * h, sln_, wi] = cpi.v
                s_st[LB_CPI + 2 * h + 1, sln_, wi] = cpi.t
                for c in cutlass.range_constexpr(NCH):
                    dfv[c] = dfv[c] + cpi * s_dd[h * 20 + c, wi]
            denv = dx * (-m0)
            d_d = denv * envp
            d_d = d_d + cm_tpD * cm_ext
            gm = mono_grad_dot(dfv, V[0], V[1], V[2], cub)
            # the basis-dependent part of the geometry gradient needs dH / dHp (phase C): stash the rest (rh / U /
            # dsafe are recomputed in phase D from the slot displacement)
            for c in cutlass.range_constexpr(3):
                s_st[LB2_GM + 2 * c, sln_, wi] = gm[c].v
                s_st[LB2_GM + 2 * c + 1, sln_, wi] = gm[c].t
            s_st[LB2_DD, sln_, wi] = d_d.v
            s_st[LB2_DD + 1, sln_, wi] = d_d.t
            pok = inw and lane < SB
            pa0 = pa0 + fsel(pok, (denv * ec).t, 0.0)
            pa0 = pa0 - fsel(pok, (cm_tpD * cm_ext).t, 0.0)
            pa1 = pa1 + fsel(pok, (denv * ea).t, 0.0)
            pa2 = pa2 + fsel(pok, (denv * eb).t, 0.0)
            cute.arch.sync_warp()
            # ---------------- phase C: lanes = (head parity, 4 basis channels) / (head, channel) for g2_dD
            nb = cutlass.min(ncand - cb, SB)
            if cutlass.const_expr(LB_PAIR):
                # two slots per iteration (A = sl, B = sl + 1): their load / FMA / butterfly chains are independent and
                # interleave (the serial slot walk is latency bound).  Both slots' gk / dd_gk rows are issued first; a B
                # past the batch end is the clamped slot A with exact-zero weights and no stash store.  B's g2_gk
                # contribution is held apart until the pair order is resolved at the end of the iteration (same runs,
                # same deposits as the one-slot walk).  Non-in-window slots carry exact-zero dpre / cpi from phase B.
                gkA = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gtA = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gkB = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gtB = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gkaccB = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                for sl in cutlass.range(0, nb, 2):
                    hasb = sl + 1 < nb
                    slb = cutlass.min(sl + 1, nb - 1)
                    jA = s_si[1, sl, wi]
                    jB = s_si[1, slb, wi]
                    for mh in cutlass.range_constexpr(MH):
                        hh = 2 * mh + hp
                        ld_f4_into(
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
                        ld_f4_into(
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
                gkn = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gtn = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gkc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                gtc = cute.make_rmem_tensor(cute.make_layout((4, MH)), Float32)
                j0n = s_si[1, 0, wi]
                for mh in cutlass.range_constexpr(MH):
                    hh = 2 * mh + hp
                    if cutlass.const_expr(LB_GLA):
                        ld_f4_into(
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
                for sl in cutlass.range(nb):
                    for mh in cutlass.range_constexpr(MH):
                        if cutlass.const_expr(LB_GLA):
                            for e in cutlass.range_constexpr(4):
                                gkc[e, mh] = gkn[e, mh]
                        if cutlass.const_expr(LB_TLA):
                            for e in cutlass.range_constexpr(4):
                                gtc[e, mh] = gtn[e, mh]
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
                            ld_f4_into(
                                mGk,
                                p64 * sgk_p
                                + Int64(jg_) * sgk_n
                                + Int64(hh) * sgk_h
                                + Int64(16 * rsh + a4),
                                gkc[None, mh],
                            )
                    if sl + 1 < nb:
                        jn = s_si[1, sl + 1, wi]
                        for mh in cutlass.range_constexpr(MH):
                            hh = 2 * mh + hp
                            if cutlass.const_expr(LB_GLA):
                                ld_f4_into(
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
                                    ((p64 * N64 + Int64(jn)) * Int64(HL_) + Int64(hh)) * Int64(NB_)
                                    + Int64(16 * rsh + a4),
                                )
                                for e in cutlass.range_constexpr(4):
                                    gtn[e, mh] = t4n[e]
                    if s_si[0, sl, wi] != 0:
                        kk = s_si[2, sl, wi]
                        jj = s_si[1, sl, wi]
                        if kk != kcur:
                            if kcur >= 0:
                                for mh in cutlass.range_constexpr(MH):
                                    hh = 2 * mh + hp
                                    go_ = (
                                        (p64 * N64 + Int64(jcur)) * Int64(HL_) + Int64(hh)
                                    ) * Int64(NB_) + Int64(16 * rsh + a4)
                                    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    for e in cutlass.range_constexpr(4):
                                        v4[e] = gkacc[e, mh]
                                    cute.arch.atomic_add(sptr(mG2gk, go_, Float32, 16), v4.load())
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
                            phv4[2 * e2], phv4[2 * e2 + 1] = cute.arch.mul_packed_f32x2(
                                (shv.v, shv.v), yv2
                            )
                            pht4[2 * e2], pht4[2 * e2 + 1] = cute.arch.fma_packed_f32x2(
                                (shv.t, shv.t), yv2, cute.arch.mul_packed_f32x2((shv.v, shv.v), yt2)
                            )
                        for mh in cutlass.range_constexpr(MH):
                            hh = 2 * mh + hp
                            dpv = s_st[LB_DPRE + 2 * hh, sl, wi]
                            dpt = s_st[LB_DPRE + 2 * hh + 1, sl, wi]
                            if cutlass.const_expr(LB_GQG):
                                cq4 = ld_f4(mGq, gqrow + Int64(hh) * sgq_h + Int64(16 * rsh + a4))
                            else:
                                cq4 = ld_f4(s_gq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
                            cqt4 = ld_f4(s_dgq, wi * (HL_ * NB_) + hh * NB_ + 16 * rsh + a4)
                            gk4 = gk4_of(gkc, mh)
                            dv2 = (dpv, dpv)
                            dt2 = (dpt, dpt)
                            for e2 in cutlass.range_constexpr(2):
                                e0 = 2 * e2
                                e1 = e0 + 1
                                ph2 = (phv4[e0], phv4[e1])
                                pt2 = (pht4[e0], pht4[e1])
                                gkv2 = (gk4[e0], gk4[e1])
                                gkt2 = (gtc[e0, mh], gtc[e1, mh])
                                gqv2 = (cq4[e0], cq4[e1])
                                gqt2 = (cqt4[e0], cqt4[e1])
                                uv2 = cute.arch.mul_packed_f32x2(dv2, ph2)
                                ut2 = cute.arch.fma_packed_f32x2(
                                    dt2, ph2, cute.arch.mul_packed_f32x2(dv2, pt2)
                                )
                                gqacc[e0, mh], gqacc[e1, mh] = cute.arch.fma_packed_f32x2(
                                    gkv2,
                                    ut2,
                                    cute.arch.fma_packed_f32x2(
                                        gkt2, uv2, (gqacc[e0, mh], gqacc[e1, mh])
                                    ),
                                )
                                gkacc[e0, mh], gkacc[e1, mh] = cute.arch.fma_packed_f32x2(
                                    gqv2,
                                    ut2,
                                    cute.arch.fma_packed_f32x2(
                                        gqt2, uv2, (gkacc[e0, mh], gkacc[e1, mh])
                                    ),
                                )
                                gg2 = cute.arch.mul_packed_f32x2(gqv2, gkv2)
                                zv[e0], zv[e1] = cute.arch.fma_packed_f32x2(
                                    dv2, gg2, (zv[e0], zv[e1])
                                )
                                gm2 = cute.arch.fma_packed_f32x2(
                                    gqt2, gkv2, cute.arch.mul_packed_f32x2(gqv2, gkt2)
                                )
                                zt[e0], zt[e1] = cute.arch.fma_packed_f32x2(
                                    dt2, gg2, cute.arch.fma_packed_f32x2(dv2, gm2, (zt[e0], zt[e1]))
                                )
                        for m in cutlass.range_constexpr(LB_DDM):
                            fidx = lane + 32 * m
                            hh = fidx // NCH
                            cc = fidx - hh * NCH
                            hhc = cutlass.min(hh, HL_ - 1)
                            cpv = s_st[LB_CPI + 2 * hhc, sl, wi]
                            cpt = s_st[LB_CPI + 2 * hhc + 1, sl, wi]
                            fv = s_st[40 + 2 * cc, sl, wi]
                            ft = s_st[40 + 2 * cc + 1, sl, wi]
                            ddacc[m] = ddacc[m] + fsel(hh < HL_, cpt * fv + cpv * ft, 0.0)
                        # dH[a] = sum_h dpre_h sum_r sh_r G_h[16 r + a], dHp[a] (shell derivatives): lane-local partial
                        # over the lane's MH heads and shell, transpose-butterfly reduced over (head parity, shell)
                        shpv = s_st[LB_SHP + 2 * rsh, sl, wi]
                        shpt = s_st[LB_SHP + 2 * rsh + 1, sl, wi]
                        v16 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        for e in cutlass.range_constexpr(4):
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
            cute.arch.sync_warp()
            # ---------------- phase D: lane = slot, the basis-dependent part of the geometry gradient
            if lane < nb:
                if s_si[3, lane, wi] != 0:
                    dHd = [Dl(s_st[40 + a, lane, wi], s_st[56 + a, lane, wi]) for a in range(16)]
                    dHpd = [Dl(s_st[72 + a, lane, wi], s_st[88 + a, lane, wi]) for a in range(16)]
                    Yd = [
                        Dl(s_st[8 + 2 * a, lane, wi], s_st[8 + 2 * a + 1, lane, wi])
                        for a in range(16)
                    ]
                    # live non-self slot: recompute d / dsafe / rh / U exactly as slot_geom2 does (lns branch)
                    sod = rowc + Int64(s_si[4, lane, wi])
                    qx = ld(mDisp, sod * Int64(3))
                    qy = ld(mDisp, sod * Int64(3) + Int64(1))
                    qz = ld(mDisp, sod * Int64(3) + Int64(2))
                    ux = ld(mDDnd, sod * Int64(3))
                    uy = ld(mDDnd, sod * Int64(3) + Int64(1))
                    uz = ld(mDDnd, sod * Int64(3) + Int64(2))
                    Rd = [Dl(qx, ux), Dl(qy, uy), Dl(qz, uz)]
                    qrr = qx * qx + qy * qy + qz * qz
                    qrrc = cute.arch.fmax(qrr, Float32(1e-30))
                    qrdn = cute.math.rsqrt(qrrc, approx=True, ftz=True)
                    qdn = sqrt_nr(qrrc, qrdn)
                    dsf = Dl(qdn, (qx * ux + qy * uy + qz * uz) * qrdn)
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
                    dd_ = Dl(s_st[LB2_DD, lane, wi], s_st[LB2_DD + 1, lane, wi])
                    for a in cutlass.range_constexpr(16):
                        dd_ = dd_ + dHpd[a] * Yd[a]
                    du = sh_grad_dot(dHd, Ud[0], Ud[1], Ud[2])
                    rdu = rhd[0] * du[0] + rhd[1] * du[1] + rhd[2] * du[2]
                    for c in cutlass.range_constexpr(3):
                        dr = rhd[c] * dd_ - (du[c] - rhd[c] * rdu) * idsd - gmd[c]
                        st(mG2nd, sod * Int64(3) + Int64(c), dr.t)
            cute.arch.sync_warp()
        if kcur >= 0:
            for mh in cutlass.range_constexpr(MH):
                hh = 2 * mh + hp
                go_ = ((p64 * N64 + Int64(jcur)) * Int64(HL_) + Int64(hh)) * Int64(NB_) + Int64(
                    16 * rsh + a4
                )
                v4f = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for e in cutlass.range_constexpr(4):
                    v4f[e] = gkacc[e, mh]
                cute.arch.atomic_add(sptr(mG2gk, go_, Float32, 16), v4f.load())
        for mh in cutlass.range_constexpr(MH):
            hh = 2 * mh + hp
            go_ = (row * Int64(HL_) + Int64(hh)) * Int64(NB_) + Int64(16 * rsh + a4)
            if cutlass.const_expr(HL_ == 16):
                cute.autovec_copy(
                    gqacc[None, mh],
                    cute.make_tensor(sptr(mG2gq, go_, Float32, 16), cute.make_layout(4)),
                )
            else:
                for e in cutlass.range_constexpr(4):
                    st(mG2gq, go_ + Int64(e), gqacc[e, mh])
        for m in cutlass.range_constexpr(LB_DDM):
            fidx = lane + 32 * m
            hh = fidx // NCH
            cc = fidx - hh * NCH
            if hh < HL_:
                st(mG2dD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(cc), ddacc[m])
        for m in cutlass.range_constexpr(LB_ZPM):
            fidx = lane + 32 * m
            if fidx < HL_ * (CD_ - NCH):
                hh = fidx // (CD_ - NCH)
                cc = fidx - hh * (CD_ - NCH) + NCH
                st(mG2dD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(cc), Float32(0.0))
    pa0 = cute.arch.warp_reduction_sum(pa0)
    pa1 = cute.arch.warp_reduction_sum(pa1)
    pa2 = cute.arch.warp_reduction_sum(pa2)
    if lane == 0:
        s_pa[0, wi] = pa0
        s_pa[1, wi] = pa1
        s_pa[2, wi] = pa2
    cute.arch.barrier()
    if tidx < 3:
        pav = s_pa[tidx, 0]
        for w_ in cutlass.range_constexpr(1, LB_WPC):
            pav = pav + s_pa[tidx, w_]
        cute.arch.atomic_add(mG2par.iterator + (p64 * Int64(6) + Int64(tidx)), pav)
    # PDL transitivity: unconditional tail wait, after every global write of this thread: the grid completes only
    # after its predecessor, whichever guarded / role-specific waits above ran (free: those threads' predecessor has completed).
    cute.arch.griddepcontrol_wait()


ATT_LPT_PN = (
    4096  # P * N up to which the attention launches take every pack's heaviest row blocks first
)
LPT_FOOTPRINT = 180000  # include every P29 head geometry; P58 retains row/L2 order
NBK = 64  # 16 candidate slots per exact-cost bucket; last bucket is open-ended


@cute.kernel
def k_gatecost(mDist: cute.Tensor, mNcg: cute.Tensor, N: Int32, lc: Float32):
    """warp per row: the row's live image-list length (live slots first, padded tail beyond the cutoff) by a two-round
    32-ary search -- the gate's per-row cost estimate (scheduling only: any value is safe)."""
    bx, p, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    i = bx * 4 + cute.arch.warp_idx()
    if i < N:
        rowc = (Int64(p) * Int64(N) + Int64(i)) * Int64(C_)
        if cutlass.const_expr(C_ < 1024):
            # the search is 32 x 32 slots: at a narrower capacity the lanes past the row's last 32-slot block count as dead (no read
            # past the row; found by initcheck at C = 768) and the second round is clamped to the last block
            d1 = Float32(3.0e38)
            if lane * 32 + 31 < C_:
                d1 = ld(mDist, rowc + Int64(32 * lane + 31))
            b1 = cute.arch.vote_ballot_sync(d1 >= lc)
        else:
            b1 = cute.arch.vote_ballot_sync(ld(mDist, rowc + Int64(32 * lane + 31)) >= lc)
        cnt = Int32(C_)
        if b1 != Int32(0):
            c = cute.arch.popc((b1 & (Int32(0) - b1)) - Int32(1))
            if cutlass.const_expr(C_ < 1024):
                c = cutlass.min(c, Int32(C_ // 32 - 1))
            b2 = cute.arch.vote_ballot_sync(ld(mDist, rowc + Int64(32 * c + lane)) >= lc)
            cnt = 32 * c + cute.arch.popc((b2 & (Int32(0) - b2)) - Int32(1))
        if lane == 0:
            st(mNcg, Int64(p) * Int64(N) + Int64(i), cnt)


NBK2 = 256  # k_rowsort buckets
RS_SH = 2  # bucket width 4 slots (NBK2 << RS_SH = 1024 >= C)
RS_BPL = NBK2 // 32
assert (NBK2 << RS_SH) >= 1024 and NBK2 % 32 == 0  # noqa: S101


@cute.kernel
def k_rowsort(mNc: cute.Tensor, mPerm: cute.Tensor, N: Int32):
    """Per-pack counting sort of rows by descending candidate-slot count (buckets of RS_W slots, NBK2 buckets: the rows
    sharing a k_lbwd2 CTA differ by fewer than RS_W slots of their serial slot walks)."""
    tidx, _, _ = cute.arch.thread_idx()
    p, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    smem = cutlass.utils.SmemAllocator()
    sh = smem.allocate_tensor(Int32, cute.make_layout(NBK2), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    for t in cutlass.range(tidx, NBK2, 256):
        sh[t] = Int32(0)
    cute.arch.barrier()
    for t in cutlass.range(tidx, N, 256):
        bk = Int32(NBK2 - 1) - cutlass.min(ld(mNc, p64 * N64 + Int64(t)) >> RS_SH, Int32(NBK2 - 1))
        cute.arch.atomic_add(sh.iterator + bk, Int32(1))
    cute.arch.barrier()
    if tidx < 32:
        loc = cute.make_rmem_tensor(cute.make_layout(RS_BPL), Int32)
        tot = Int32(0)
        for j in cutlass.range_constexpr(RS_BPL):
            loc[j] = sh[RS_BPL * lane + j]
            tot = tot + loc[j]
        inc = tot
        for d in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(inc, 1 << d)
            inc = inc + isel(lane >= (1 << d), other, 0)
        run_ = inc - tot
        for j in cutlass.range_constexpr(RS_BPL):
            sh[RS_BPL * lane + j] = run_
            run_ = run_ + loc[j]
    cute.arch.barrier()
    for t in cutlass.range(tidx, N, 256):
        bk = Int32(NBK2 - 1) - cutlass.min(ld(mNc, p64 * N64 + Int64(t)) >> RS_SH, Int32(NBK2 - 1))
        pos = cute.arch.atomic_add(sh.iterator + bk, Int32(1))
        st(mPerm, p64 * N64 + Int64(pos), t)


# ----------------------------------------------------------------------------------------------- varhead smem budget
def _vh_smem_bytes(allocs):
    """Bytes of a SmemAllocator sequence [(bytes, byte_alignment), ...] from offset 0 (pure Python)."""
    off = 0
    for nbytes, align in allocs:
        off = -(-off // align) * align + nbytes
    return off


_VH_SMEM_LIMIT = 232448
_VH_F32, _VH_I32, _VH_BF16 = 4, 4, 2
# k_attnL32 / k_attn4_32 hold every operand tile as three bf16 pieces: 1 CTA / SM (8 warps).
_VH_SMEM_BYTES = {
    "k_gwc": _vh_smem_bytes(
        [
            (HL_ * NB_ * 4 * _VH_F32, 16),
            (HL_ * NB_ * 4 * _VH_F32, 16),  # s_gq, s_dgq (fp32)
            (((GST + 1) * SBG * 4 - 1) * _VH_F32, 16),  # s_st
            (3 * SBG * 4 * _VH_I32, 16),
        ]
    ),  # s_si
    "k_attn4_32": _vh_smem_bytes(
        [(OPT_E * _VH_BF16, 1024)] * 14
        + [(8 * ELT_E * _VH_BF16, 1024)]
        + [(BM2 * RWS * _VH_F32, 16), (BM2 * 8 * _VH_F32, 16)]
        + [(2 * BN * _VH_I32, 16)] * 2
        + [(6 * BN * _VH_F32, 16)] * 2
        + [
            ((BM2 + BN) * 4 * 4 * _VH_F32, 16),
            (3 * (NTH2 // 32) * _VH_F32, 16),
            (MAXB * 4 * _VH_I32, 16),
            ((MAXB + 1) * _VH_I32, 16),
            ((MAXB + 4) * _VH_I32, 16),
            (16, 16),
            (4 * _VH_I32, 16),
            (16 * NTH2 * _VH_F32, 16),
            ((NTH2 // 32) * XPH * 32 * _VH_F32, 16),
        ]
    ),
    "k_lbwd2": _vh_smem_bytes(
        [
            ((16 if LB_GQG else HL_ * NB_ * 4) * _VH_F32, 16),
            (HL_ * NB_ * 4 * _VH_F32, 16),
            (HL_ * 20 * 4 * _VH_F32, 16),  # s_dd
            (((SPS2 + 1) * SB * 4 - 1) * _VH_F32, 16),  # s_st
            (5 * SB * 4 * _VH_I32, 16),
            (3 * 4 * _VH_F32, 16),
        ]
    ),  # s_si, s_pa
}
assert all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values()), (  # noqa: S101
    "varhead: static smem over budget",
    _VH_SMEM_BYTES,
)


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
    mRst: cute.Tensor,
    mWst: cute.Tensor,
    mCmp: cute.Tensor,
    mNc: cute.Tensor,
    mCmb: cute.Tensor,
    mBlk: cute.Tensor,
    mBor: cute.Tensor,
    mBm: cute.Tensor,
    mBr: cute.Tensor,
    mPerm: cute.Tensor,
    mBord: cute.Tensor,
    mNcg: cute.Tensor,
    mPermG: cute.Tensor,
    mTil: cute.Tensor,
    mDTil: cute.Tensor,
    mDcnt: cute.Tensor,
    mScr: cute.Tensor,
    lpt: cutlass.Constexpr[int],
    part: cutlass.Constexpr[int],
    P: Int32,
    NR: Int32,
    N: Int32,
    NRS: Int32,
    R0: Int32,
    ZC: Int32,
    PC: Int32,
    SCAP: Int32,
    SLOTS: Int32,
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
):
    """One launch chunk: P packs x the rows [0, NR) of the chunk (row r = column atom R0 + r of the N columns; row
    tensors are views at the chunk's first row, head-major ones with head stride NRS rows); ZC: zero the column
    partials (the first row chunk of the packs)."""
    nrb = (NR + 3) // 4
    nrg = (NR + GW_WPC - 1) // GW_WPC  # k_gwc row CTAs
    nrl = (NR + LB_WPC - 1) // LB_WPC  # k_lbwd2 row CTAs
    nbx = (
        NR + BM2 - 1
    ) // BM2 + BLK_EXTRA  # bounded sample-aligned blocks; blk_scan keeps exact tile fallback
    # Ordinary stream ordering covers all input loads, including each kernel's prologue and callers' producers.
    # Part 0 and the dense attention launch are not PDL (each starts after its predecessor completed); the list attention and k_lbwd2 launches are PDL:
    # both wait (k_attnL32u before its first global write, k_lbwd2 before reading rec2), so each grid's completion implies its predecessor's.
    # part 0: the gate pass and the row blocks (compiled at --opt-level 2);
    # part 1: the attention kernels and the list backward (default optimisation level)
    if cutlass.const_expr(part == 0):
        if cutlass.const_expr((lpt & 2) != 0):
            k_gatecost(mDist, mNcg, NR, lc).launch(
                grid=(nrb, P, 1), block=(128, 1, 1), stream=stream, use_pdl=False
            )
            k_rowsort(mNcg, mPermG, NR).launch(
                grid=(P, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=False
            )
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
            mG2par,
            N,
            NR,
            NRS,
            R0,
            ZC,
            PC,
            lc,
            cub,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            nrg,
            mSid,
            mBlk,
            mBor,
            nbx,
            mAmask,
            mBm,
            mG2q,
            mG2go,
            mBord,
            (lpt >> 1) & 1,
            mPermG,
            (lpt >> 1) & 1,
        ).launch(
            grid=(P, nrg + 1, 1) if cutlass.const_expr((lpt & 2) != 0) else (nrg + 1, P, 1),
            block=(32 * GW_WPC, 1, 1),
            stream=stream,
            min_blocks_per_mp=GW_MIN_BLOCKS * (4 // GW_WPC),
            use_pdl=False,
        )
        k_blockrange(
            mNpair,
            mPcol,
            mBlk,
            mBr,
            mBm,
            mSid,
            mAmask,
            mPos,
            mHm,
            mPar,
            mTil,
            mDTil,
            mDcnt,
            NR,
            N,
            R0,
            PC,
        ).launch(grid=(nbx, P, 1), block=(32 * BR_WARPS, 1, 1), stream=stream, use_pdl=False)
        # k_lbwd2's per-pack row order (it needs only k_gwc's candidate counts): sorted here, ahead of the attention
        # launches, so the PDL chain attention -> k_lbwd2 stays unbroken
        k_rowsort(mNc, mPerm, NR).launch(
            grid=(P, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=False
        )
    else:
        k_attn4_32(
            mQ,
            mK,
            mV,
            mGo,
            mDq,
            mDk,
            mDv,
            mLse,
            mHm,
            mAmask,
            mSid,
            mPos,
            mDDpos,
            mPar,
            mDDpar,
            mBlk,
            mBm,
            mBr,
            mDTil,
            mDcnt,
            mScr,
            SCAP,
            SLOTS,
            mG2q,
            mG2k,
            mG2v,
            mG2go,
            mG2pos,
            mG2par,
            NR,
            N,
            NRS,
            R0,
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
            mBord,
            (lpt >> 1) & 1,
        ).launch(
            grid=(H_ - HL_, P, nbx) if cutlass.const_expr((lpt & 2) != 0) else (nbx, H_ - HL_, P),
            block=(NTH2, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=False,
        )
        k_attnL32u(
            mQ,
            mK,
            mV,
            mGo,
            mDq,
            mDk,
            mDv,
            mLse,
            mHm,
            mAmask,
            mSid,
            mNpair,
            mPcol,
            mBlk,
            mBor,
            mRec1,
            mRec2,
            mBm,
            mBr,
            mTil,
            mG2q,
            mG2k,
            mG2v,
            mG2go,
            NR,
            N,
            NRS,
            R0,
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
            mBord,
            (lpt >> 1) & 1,
        ).launch(
            grid=(HL_, P, nbx) if cutlass.const_expr((lpt & 2) != 0) else (nbx, HL_, P),
            block=(NTH2, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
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
            NR,
            N,
            PC,
            lc,
            cub,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            mPerm,
            Int32(2 - (lpt & 1)),
        ).launch(
            grid=(
                P if cutlass.const_expr((lpt & 1) != 0) else nrl,
                nrl if cutlass.const_expr((lpt & 1) != 0) else P,
                1,
            ),
            block=(32 * LB_WPC, 1, 1),
            stream=stream,
            min_blocks_per_mp=LB2_MIN_BLOCKS * (4 // LB_WPC),
            use_pdl=True,
        )


# ----------------------------------------------------------------------------------------------- python entry
_COMPILED = {}
_DTS = [
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Int32,
    Float32,
    Float32,
    Float32,
    Int32,
    Int32,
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
    Float32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Int32,
    Float32,
]


def _fake(dtype, align=4):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _get_compiled(lpt):
    fn = _COMPILED.get(lpt)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d) for d in _DTS]
        fn = tuple(
            cute.compile(
                host,
                *fakes,
                lpt,
                part,
                *([Int32(1)] * 9),
                Float32(1.0),
                Float32(1.0),
                Float32(1.0),
                *([Int64(8)] * 18),
                make_fake_stream(),
                options=opts,
            )
            for part, opts in (
                (0, "--enable-tvm-ffi --opt-level 2"),
                (1, "--enable-tvm-ffi"),
            )
        )
        _COMPILED[lpt] = fn
    return fn


_MAXE = (1 << 31) - 1
# dense sweep-1 score cache: tiles per row block kept in the per-SM scratch (past the TMEM cache); 16 KB per tile
_SCR_TILES = 256
_NSM = {}


def _num_sms(dev):
    n = _NSM.get(dev)
    if n is None:
        n = _NSM[dev] = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return n


# per-launch-chunk workspace budget (bytes): the per-row pair records / slot workspaces of a chunk of rows
_WS_BUDGET = 8 << 30


def _flatv(t):
    """a (possibly strided) view as a flat fp32 / int32 view from its first element over its span (raw-pointer
    indexing in the kernels; 64-bit offsets)."""
    if t.numel() == 0:
        return t.as_strided((1,), (1,))
    span = 1 + sum((sz - 1) * st_ for sz, st_ in zip(t.shape, t.stride()))
    return t.as_strided((min(span, _MAXE),), (1,))


def _strided(t):
    """a strided fp32 operand as a flat view over its span + its leading strides (run-time values, rule 12)."""
    st_ = t.stride()
    if st_[-1] != 1:
        raise ValueError("last dim must be unit-stride")
    # a size-1 dim's stride is never used, so it is exempt (as the contract's _strided)
    if any((s_ % 4) != 0 or s_ < 0 for sz, s_ in zip(t.shape[:-1], st_[:-1]) if sz > 1) or (
        t.data_ptr() & 15
    ):
        raise ValueError(
            "strided fp32 operands need 16-byte aligned rows (strides multiple of 4 elements)"
        )
    return _flatv(t), st_[:-1]


def _ws_row_bytes(PC):
    """workspace bytes per (pack, row) of a launch chunk: rec1 + rec2 (8 HL PC) + recb (2 HL PC) fp32, wst (2 C HL)
    fp32, cmp + cmb (2 C), pcol (PC) and the per-row / per-block int32 tables."""
    return 4 * (10 * HL_ * PC + 2 * C_ * HL_ + 2 * C_ + 2 * PC + 16)


def _launch_chunk(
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
    NRS,
    R0,
    ZC,
    scale,
    list_cutoff,
    dv_cubic_scale,
):
    P, NR, N = int(q.shape[0]), int(q.shape[2]), int(k.shape[2])
    dev = q.device
    PC = min(N, C_)
    assert GATE_DIRECT, "the smooth cutoff is ported to k_gw2_direct only"  # noqa: S101
    params = cm_params_tail(params)  # params[8] = the runtime taper width
    i32, f32 = torch.int32, torch.float32
    npair = torch.empty(P * NR, dtype=i32, device=dev)
    pcol = torch.empty(P * NR * PC, dtype=i32, device=dev)
    pst = torch.empty(16, dtype=i32, device=dev)
    recb = torch.empty(P * HL_ * NR * PC * 2, dtype=f32, device=dev)
    rst = torch.empty(4, dtype=f32, device=dev)
    # second planes: rec1 (T, T', true log-W tangent, +-ties), rec2 (x, x', T, T'), wst (sat(s) duals)
    rec1 = torch.empty(2 * P * HL_ * NR * PC * 4, dtype=f32, device=dev)
    rec2 = torch.empty(2 * P * HL_ * NR * PC * 4, dtype=f32, device=dev)
    wst = torch.empty(2 * P * NR * C_ * HL_ * 2, dtype=f32, device=dev)
    if (
        max(rec1.numel(), rec2.numel(), wst.numel()) > _MAXE
    ):  # the kernels place plane 2 at size(flat view) // 2
        raise RuntimeError(
            "smooth dbl workspace past the 2^31 - 1 flat-view clamp (the chunk budget keeps it below)"
        )
    cmp = torch.empty(P * NR * C_, dtype=i32, device=dev)
    nc = torch.empty(P * NR, dtype=i32, device=dev)
    cmb = torch.empty(P * NR * C_, dtype=i32, device=dev)
    blk = torch.empty(P * (NR + 2), dtype=i32, device=dev)
    bor = torch.empty(P * NR, dtype=i32, device=dev)
    bm = torch.empty(P * (NR + 2), dtype=i32, device=dev)
    br = torch.empty(P * (NR + 2) * 4, dtype=i32, device=dev)
    perm = torch.empty(P * NR, dtype=i32, device=dev)
    bord = torch.empty(P * (NR + 2), dtype=i32, device=dev)
    ncg = torch.empty(P * NR, dtype=i32, device=dev)
    permg = torch.empty(P * NR, dtype=i32, device=dev)
    til = torch.empty(P * NR * PC, dtype=i32, device=dev)
    dtil = torch.empty(P * (NR + 2) * PC, dtype=i32, device=dev)
    dcnt = torch.empty(P * (NR + 2), dtype=i32, device=dev)
    slots = _num_sms(dev)
    scap = max(0, min(_SCR_TILES, (N + 31) // 32 + 1) - DCACHE)
    scr = torch.empty(max(1, slots * scap * 16 * NTH2), dtype=f32, device=dev)
    fq, (sq_p, sq_h, sq_n) = _strided(q)
    fk, (sk_p, sk_h, sk_n) = _strided(k)
    fv, (sv_p, sv_h, sv_n) = _strided(v)
    fgo, (sgo_p, sgo_n, sgo_h) = _strided(go)
    fgq, (sgq_p, sgq_n, sgq_h) = _strided(gq)
    fgk, (sgk_p, sgk_n, sgk_h) = _strided(gk)
    c = _flatv
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    # bit 0: longest-rows-first list walk; bit 1: heaviest-row-blocks-first attention launches (few packs: the
    # attention grids are a few CTA waves, so the heaviest blocks bound them; more packs keep the L2-friendly order)
    lpt = int(P * NR * HL_ <= LPT_FOOTPRINT) | (2 * int(P * NR <= ATT_LPT_PN))
    fns = _get_compiled(lpt)
    args = (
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
        rst,
        wst,
        cmp,
        nc,
        cmb,
        blk,
        bor,
        bm,
        br,
        perm,
        bord,
        ncg,
        permg,
        til,
        dtil,
        dcnt,
        scr,
        P,
        NR,
        N,
        int(NRS),
        int(R0),
        int(ZC),
        PC,
        scap,
        slots,
        float(scale),
        float(list_cutoff),
        float(dv_cubic_scale),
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
        stream,
    )
    fns[0](*args)
    fns[1](*args)


_ROW_ARGS = (
    "q",
    "nbr_disp",
    "nbr_dist",
    "nbr_col",
    "gq",
    "head_mask",
    "lse",
    "go",
    "dD",
    "dd_q",
    "dd_gq",
    "dd_nbr_disp",
    "g2_q",
    "g2_gq",
    "g2_nbr_disp",
    "g2_go",
    "g2_dD",
)
_ROW_DIM = {
    "q": 2,
    "lse": 2,
    "dd_q": 2,
    "g2_q": 2,
}  # head-major row tensors: rows on dim 2; the others on dim 1


@_varhead_entry
def run_rect(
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
    """Rectangular call: rows [row0, row0 + NR) of N columns.  Launch chunks of packs (all rows) or, when one pack's
    rows exceed the workspace budget, of 128-aligned row ranges of one pack; the first chunk of each pack range zeroes
    its column partials, later chunks accumulate into them (fp32 atomics)."""
    P, H, NR, Dh = (int(x) for x in q.shape)
    N = int(k.shape[2])
    r0 = int(row0)
    if (
        H != H_
        or Dh != DH_
        or gq.shape[2] != HL_
        or gq.shape[3] != NB_
        or nbr_dist.shape[2] != C_
        or dD.shape[3] != CD_
        or k.shape[1] != H_
    ):
        raise ValueError("fixed-axis shape mismatch")
    if r0 < 0 or r0 + NR > N:
        raise ValueError(f"rows [{r0}, {r0 + NR}) outside the {N} columns")
    if P == 0 or N == 0:
        return
    _contract_check_list_dbl_bwd(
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
        r0,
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
    named = dict(
        q=q,
        nbr_disp=nbr_disp,
        nbr_dist=nbr_dist,
        nbr_col=nbr_col,
        gq=gq,
        head_mask=head_mask,
        lse=lse,
        go=go,
        dD=dD,
        dd_q=dd_q,
        dd_gq=dd_gq,
        dd_nbr_disp=dd_nbr_disp,
        g2_q=g2_q,
        g2_gq=g2_gq,
        g2_nbr_disp=g2_nbr_disp,
        g2_go=g2_go,
        g2_dD=g2_dD,
    )
    for nm in (
        "nbr_disp",
        "nbr_dist",
        "nbr_col",
        "head_mask",
        "lse",
        "dD",
        "dd_q",
        "dd_gq",
        "dd_nbr_disp",
        "g2_q",
        "g2_gq",
        "g2_nbr_disp",
        "g2_go",
        "g2_dD",
    ):
        if not named[nm].is_contiguous():
            raise ValueError(f"{nm}: expected a contiguous tensor")
    cols = [
        k,
        v,
        gk,
        pos,
        amask,
        sid,
        dd_k,
        dd_v,
        dd_gk,
        dd_params,
        dd_pos,
        g2_k,
        g2_v,
        g2_gk,
        g2_params,
        g2_pos,
    ]
    for t in cols[3:]:
        if not t.is_contiguous():
            raise ValueError("expected contiguous column tensors")
    if NR == 0:
        return
    per_row = _ws_row_bytes(min(N, C_))
    per_row = per_row + 4 * (8 * HL_ * min(N, C_) + 2 * C_ * HL_)  # the second planes
    Pc = max(1, min(P, _WS_BUDGET // max(1, NR * per_row)))
    NRc = (
        NR
        if Pc > 1 or NR * per_row <= _WS_BUDGET
        else max(128, (_WS_BUDGET // per_row) // 128 * 128)
    )
    for p0 in range(0, P, Pc):
        p1 = min(P, p0 + Pc)
        cs = [t[p0:p1] for t in cols]
        for rc in range(0, NR, NRc):
            n = min(NRc, NR - rc)
            rv = {nm: t[p0:p1].narrow(_ROW_DIM.get(nm, 1), rc, n) for nm, t in named.items()}
            (
                k_,
                v_,
                gk_,
                pos_,
                amask_,
                sid_,
                dd_k_,
                dd_v_,
                dd_gk_,
                dd_params_,
                dd_pos_,
                g2_k_,
                g2_v_,
                g2_gk_,
                g2_params_,
                g2_pos_,
            ) = cs
            _launch_chunk(
                rv["q"],
                k_,
                v_,
                rv["nbr_disp"],
                rv["nbr_dist"],
                rv["nbr_col"],
                rv["gq"],
                gk_,
                pos_,
                amask_,
                sid_,
                params,
                rv["head_mask"],
                rv["lse"],
                rv["go"],
                rv["dD"],
                rv["dd_q"],
                dd_k_,
                dd_v_,
                rv["dd_gq"],
                dd_gk_,
                dd_params_,
                rv["dd_nbr_disp"],
                dd_pos_,
                rv["g2_q"],
                g2_k_,
                g2_v_,
                rv["g2_gq"],
                g2_gk_,
                g2_params_,
                rv["g2_nbr_disp"],
                g2_pos_,
                rv["g2_go"],
                rv["g2_dD"],
                NR,
                r0 + rc,
                1 if rc == 0 else 0,
                scale,
                list_cutoff,
                dv_cubic_scale,
            )
