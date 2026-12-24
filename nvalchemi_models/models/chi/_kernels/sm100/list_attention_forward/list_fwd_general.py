# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import functools as _vh_functools
import hashlib as _vh_hashlib
import importlib.util as _vh_ilu
import os as _vh_os
import sys as _vh_sys
import threading as _vh_threading

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Int16, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp

VARHEAD_DH = 128
VARHEAD_HL_MIN = 4
VARHEAD_HL_MAX = 24


def varhead_check(H, HL, DH=VARHEAD_DH):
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


_VARHEAD_GEOMETRY = globals().get("_VARHEAD_GEOMETRY", (24, 12))
SQ_FULL_WAVES = 0.5
_CANON_CW = globals().get("_CANON_CW", 8)
_CANON_GSW = globals().get("_CANON_GSW", 8)
H_, HL_ = varhead_check(_VARHEAD_GEOMETRY[0], _VARHEAD_GEOMETRY[1])
_VH_LOCK = _vh_threading.Lock()


def _varhead_module(H, HL, cw, gsw):
    path = _vh_os.path.abspath(__file__)
    stem = _vh_os.path.splitext(_vh_os.path.basename(path))[0]
    tag = _vh_hashlib.sha1(path.encode(), usedforsecurity=False).hexdigest()[:10]
    name = f"_varhead_{stem}_{tag}_h{H}_hl{HL}_cw{cw}_gsw{gsw}"
    with _VH_LOCK:
        mod = _vh_sys.modules.get(name)
        if mod is None:
            spec = _vh_ilu.spec_from_file_location(name, path)
            mod = _vh_ilu.module_from_spec(spec)
            mod._VARHEAD_GEOMETRY = (H, HL)
            mod._TINY_MODS = _TINY_MODS
            mod._CANON_CW = cw
            mod._CANON_GSW = gsw
            _vh_sys.modules[name] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                del _vh_sys.modules[name]
                raise
    return mod


def _varhead_entry(fn):
    @_vh_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        k = args[1] if len(args) > 1 else kwargs["k"]
        gq = args[6] if len(args) > 6 else kwargs["gq"]
        tile_cols = args[19] if len(args) > 19 else kwargs["tile_cols"]
        if q.dim() != 4 or gq.dim() != 4:
            raise ValueError("varhead: q must be (P, H, N, DH) and gq (P, N, HL, NB)")
        H, HL = varhead_check(q.shape[1], gq.shape[2], q.shape[3])
        cw = 32 if int(k.shape[2]) <= 512 else 8
        nk_, tw_ = int(k.shape[2]), int(tile_cols.shape[1])
        if (
            tw_ <= 4
            and int(q.shape[0]) == 1
            and ((H <= 8 and 384 < nk_ <= 512) or (8 < H <= 16 and 256 < nk_ <= 512))
        ):
            gsw = 18
        elif tw_ <= 4 and H in (8, 16, 24) and 512 < nk_ <= 1024:
            gsw = 17
        else:
            gsw = 16 if (tw_ <= 4 and (nk_ <= 352 or (H in (8, 16, 24) and nk_ <= 512))) else 8
        full_gate_tiles = int(q.shape[0]) * ((nk_ + 63) // 64) * HL
        if (
            H >= 24
            and 256 < nk_ <= 352
            and int(q.shape[2]) == nk_
            and int((args[4] if len(args) > 4 else kwargs["nbr_dist"]).shape[2]) >= 384
            and full_gate_tiles >= 4 * _nsm(q.device)
        ):
            gsw = (
                21 if nk_ <= 350 else (20 if int(q.shape[0]) * (HL // 2) >= _nsm(q.device) else 18)
            )
        elif (
            H >= 24
            and 256 < nk_ <= 352
            and int(q.shape[2]) == nk_
            and int((args[4] if len(args) > 4 else kwargs["nbr_dist"]).shape[2]) >= 384
            and full_gate_tiles >= SQ_FULL_WAVES * _nsm(q.device)
        ):
            gsw = 20
        elif (
            H >= 24
            and 128 < nk_ <= 256
            and tw_ <= 4
            and int(q.shape[2]) == nk_
            and int(q.shape[0]) * nk_ >= 1536
        ):
            gsw = 20
        elif (
            16 < H <= 24
            and 128 < nk_ <= 256
            and tw_ <= 4
            and int(q.shape[2]) == nk_
            and int(q.shape[0]) > 1
        ):
            gsw = 18
        if (H, HL, cw, gsw) == (H_, HL_, _CANON_CW, _CANON_GSW):
            return fn(*args, **kwargs)
        return getattr(_varhead_module(H, HL, cw, gsw), fn.__name__)(*args, **kwargs)

    return wrapper


DH_ = 128
CD_ = 24
NB_ = 64
NCH_ = 19
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
HARD = -1.0e4
GATE_CLAMP = 10.0

RAD_CLAMP_SOFT_KNEE = 9.0  # the soft-clamp knee (checked against gate_clamp.KNEE at load)
_GC_A = 9.0
_GC_W = 1.0
_GC_K = -2.0 * 1.4426950408889634 / _GC_W


@cute.jit
def gate_soft(x):
    """soft(x), fp32: x for |x| <= a, else sign(x) (a + (c - a) tanh((|x| - a) / (c - a)))."""
    ax = cute.math.absf(x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(-_GC_K), fastmath=True)
    r = cute.arch.rcp_approx(Float32(1.0) + e)
    y = Float32(_GC_A + _GC_W) - Float32(2.0 * _GC_W) * r
    return cute.arch.fmin(x, y, abs=True)


ATTN_CUTOFF_SMOOTH = True
CM_DELTA_IDX = 8
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = -2.0 * 1.4426950408889634 / _CM_W
_PAGE_STATE = {"ev": None, "host": None, "warned": False, "total": 0}


CM_SAT2 = 38.0
CM_CAP10 = 10.0 * 1.4426950408889634


_CM_TAILS = {}


def _cm_capturing(t):
    """Whether a CUDA graph capture is underway on the current stream (``t``'s device)."""
    return t.is_cuda and torch.cuda.is_current_stream_capturing()


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


def cm_params_tail(params):
    """``params`` (2, 4) fp32 -> a fresh flat 16-float buffer ``[params (8), delta, 0 x 7]``: the kernels read the RUNTIME taper width at ``params[8]``."""
    dl = _cutoff_delta()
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


_SMOOTH_ONLY_OK = {}


def smooth_only_check():
    """Raise unless this process runs the smooth attention cutoff: this bundle is smooth-only."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cm

    key = _cm.attn_cutoff_mode()
    if _SMOOTH_ONLY_OK.get(key):
        return
    if key != "smooth":
        raise RuntimeError(
            f"list_attn_fwd_bf16 is smooth-only (SMOOTH_CUTOFF.md): process cutoff mode is {key!r}"
        )
    _SMOOTH_ONLY_OK[key] = True


@cute.jit
def cut_cap(x):
    """(cap(x), cap'(x)), fp32, natural units: x for |x| <= 8, else sign(x) (8 + 2 tanh((|x| - 8) / 2)); cap' = 1 inside, sech^2 beyond (4 e r^2, e = exp(-2 v), r = 1 / (1 + e))."""
    ax = cute.arch.fmax(x, -x)
    v = cute.arch.fmax(ax - Float32(_CM_KNEE), Float32(0.0))
    e = cute.math.exp2(v * Float32(_CM_K))
    r = cute.math.rcp(Float32(1.0) + e, approx=True)
    y = Float32(_CM_KNEE) + Float32(_CM_W) * ((Float32(1.0) - e) * r)
    inside = ax <= Float32(_CM_KNEE)
    ys = y if x >= Float32(0.0) else -y
    return (x if inside else ys), (Float32(1.0) if inside else Float32(4.0) * e * (r * r))


@cute.jit
def cut_cap2(x2):
    """cap(x) in LOG2 units from the log2-unit score x2 = x log2(e), exactly the contract's cap (knee 8, width 2): for |x| > 8, 8 + 2 tanh((|x| - 8) / 2) = 10 - 4 / (1 + exp(|x| - 8)) =: f(|x|), and since f'(a) = 4 sigma (1 - sigma) <= 1 with equality only at the knee, f(a) > a for a < 8 and f(a) < a for a > 8: cap(x) = clamp(x, -f, f) on the whole line (branch-free, one MUFU exp2 + one MUFU rcp, no sign / knee selects)."""
    w = cute.math.absf(x2) - Float32(8.0 * LOG2E)
    e = cute.math.exp2(w, fastmath=True)
    r = cute.arch.rcp_approx(Float32(1.0) + e)
    f = Float32(10.0 * LOG2E) - Float32(4.0 * LOG2E) * r
    return cute.arch.fmin(x2, f, abs=True)


@cute.jit
def cut_taper2(sq, ta, tb):
    """t(d) from the scaled distance sq = d / c1 with the hoisted constants ta = c1 / delta, tb = 1 - ta: u = clamp(sq ta + tb, 0, 1) = clamp((d - (c1 - delta)) / delta, 0, 1), t = 1 - u^2 (3 - 2 u)."""
    u = cute.arch.fmin(cute.arch.fmax(sq * ta + tb, Float32(0.0)), Float32(1.0))
    q = Float32(3.0) - Float32(2.0) * u
    return Float32(1.0) - (u * u) * q


@cute.jit
def cut_taper2x2(s0, s1, ta, tb):
    """cut_taper2 of two scaled distances at once: u = clamp(s ta + tb, 0, 1), t = 1 + u^2 (2 u - 3) (= 1 - u^2 (3 - 2 u)) as three packed f32x2 ops after the two saturating FMAs."""
    u0 = cute.arch.fmin(cute.arch.fmax(s0 * ta + tb, Float32(0.0)), Float32(1.0))
    u1 = cute.arch.fmin(cute.arch.fmax(s1 * ta + tb, Float32(0.0)), Float32(1.0))
    q0, q1 = cute.arch.fma_packed_f32x2(
        (u0, u1), (Float32(2.0), Float32(2.0)), (Float32(-3.0), Float32(-3.0))
    )
    w0, w1 = cute.arch.mul_packed_f32x2((u0, u1), (u0, u1))
    return cute.arch.fma_packed_f32x2((w0, w1), (q0, q1), (Float32(1.0), Float32(1.0)))


@cute.jit
def cm_swz(rr, c):
    """Word offset of (row rr, column c) inside a pair-taper tile row: the column XOR-swizzled by (rr & 7) * 4 (bits 2..4), so the 8 rows of an MMA fragment's 2-wide loads hit distinct banks; even columns stay even (8-byte aligned pairs) and a 4-aligned group of 4 stays contiguous."""
    return Int32(c) ^ ((Int32(rr) & Int32(7)) << Int32(2))


K1_WARPS = 8
DW = 4
DT_LD = 24
GK_LD = 64
GST_N = 384
GBK = 128
CMP = _CANON_CW == 8
NPF = 8
NB8 = 4 if CMP else 6
TMAX = 128 if CMP else 32
TPL = TMAX // 32
TM = 64
IDX_U = 8
TN = 32
CW = 32 if _CANON_CW == 32 else 16
CW_LOG2 = {8: 3, 16: 4, 32: 5}[CW]
CW_WORD_SHIFT = CW_LOG2 + 5
if not (CW in (8, 16, 32) and TN % CW == 0):
    raise AssertionError()
CPS = TN // CW
DEN_LD = TN + 8
DB = 8
OLD = 136
KCAP = 49
DPF = 3
LDP = TN + 8


@cute.jit
def _pow_nonneg_fast(v: Float32, e: Float32) -> Float32:
    r = Float32(0.0)
    if v > Float32(0.0):
        r = cute.math.exp2(e * cute.math.log2(v, fastmath=True), fastmath=True)
    else:
        if e == Float32(0.0):
            r = Float32(1.0)
        else:
            if e < Float32(0.0):
                r = Float32(float("inf"))
    return r


@cute.jit
def _envelope_fast(d: Float32, c: Float32, alpha: Float32, beta: Float32) -> Float32:
    x = d / c
    env = Float32(0.0)
    if x < Float32(1.0):
        p = _pow_nonneg_fast(x, alpha)
        v = cute.math.max(Float32(1.0) - p, Float32(0.0))
        env = _pow_nonneg_fast(v, beta)
    return env


@cute.jit
def _warp_max_i32(v: Int32) -> Int32:
    return cute.arch.warp_redux_sync(v, "max")


@cute.jit
def _warp_or_i32(v: Int32) -> Int32:
    return cute.arch.warp_redux_sync(v, "or")


@cute.jit
def _warp_min_i32(v: Int32) -> Int32:
    return cute.arch.warp_redux_sync(v, "min")


def _mn_layout(acc_layout):
    lay = cute.make_layout(acc_layout.shape)
    shape = ((lay.shape[0][1], lay.shape[1]), (lay.shape[0][0], lay.shape[2]))
    stride = ((lay.stride[0][1], lay.stride[1]), (lay.stride[0][0], lay.stride[2]))
    return cute.composition(acc_layout, cute.make_layout(shape, stride=stride))


def _mn_view(t):
    return cute.make_tensor(t.iterator, _mn_layout(t.layout))


def _frgA_layout(acc_layout):
    lay = cute.logical_divide(acc_layout, (None, None, 2))
    return cute.make_layout(
        ((lay.shape[0], lay.shape[2][0]), lay.shape[1], lay.shape[2][1]),
        stride=((lay.stride[0], lay.stride[2][0]), lay.stride[1], lay.stride[2][1]),
    )


def _smem_atom_bf16_128():
    return cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_ordered_layout((8, 64), order=(1, 0))
    )


UW = 16384
UW_S = 4096
UW_M = 8192
UW_P = UW_M + 128
PREP_CFGS = ((32, UW_S), (8, UW_S), (8, UW_M), (16, UW_S), (8, UW_P))
FD_WORDS = 64
FD_CHUNKS = 128
PREP_SC = {32: 128, 16: 64}
UCAP = 4096 if CMP else 16
TI_W = 12
OWN_BOX = _CANON_CW == 32
OWN_NKT = 16
OWN_N_MAX = 2048
OWN_NKT_X = OWN_NKT if OWN_BOX else OWN_N_MAX // 32
UCC_C = 1536
UCCAP = 768
UCC_MIN = 384
KIDX = 4096 if CMP else 512
DSEG = KIDX - 32
SLOTCAP = 4096
CDCAP = 2048
UA_NB = SLOTCAP // TN
if not ((not CMP) or ((2 * TM * LDP) // 2 + (TN // 2) * TM + UA_NB + 8 <= KIDX)):
    raise AssertionError("block pointers share the tail of sIdx")
UA_W = SLOTCAP + CDCAP + UA_NB + 8
LAZY_C = 112.0
DKCAP = 8192 if CMP else 64
DKH = DKCAP // 2
DC_C1MAX = 64.0
DC_C1MAX_MB2 = 12.0
DC_SEG = 32
LPT_BK = 4
LPT_CH = 2
LPT_C1MIN = 12.0
DR_SEG = 32 if CMP else 0
DR_CD = 8
DR_BP = DR_CD + 2 * DC_SEG
DR_SC = 128
DR_W = DR_SC + DC_SEG * TN
DKST = DKCAP + DR_SEG * DR_W
DR_FLAG = 1 << 20
DK_SCH = 1024 if CMP else 256
DK_U = 4 if CMP else 2
DK_NW = 16 if CMP else 8
STCAP = (4 * 16 * (TN + 8) - (TM + 2 * TN) * 4 - 8) * 2
if not ((not CMP) or 4 * 32 * 32 <= KIDX):
    raise AssertionError(
        "a dense key segment (4 rounds x 32 subtiles x 32 keys) must fit the key list"
    )
HDN_ = H_ - HL_
HMASK_W = (H_ + 31) // 32
SRED_SLOTS = 10 + (HMASK_W - 1)
if not (H_ == 2 * HL_ and HDN_ == HL_):
    raise AssertionError("varhead: dense:list must be 1:1")
if not (HL_ < 32):
    raise AssertionError("varhead: the dense-live test shifts mask word 0 by HL_ (< 32)")
if not (1 <= HMASK_W <= 2):
    raise AssertionError("varhead: the tile live-head mask holds at most 64 heads")
if not (UCAP <= KIDX and TMAX % 32 == 0):
    raise AssertionError("the attention stages the whole union in sIdx")
if not ((not CMP) or 2 * TM * LDP * 2 + (TN // 2) * TM * 4 <= KIDX * 4):
    raise AssertionError("compacted path: P hi / lo and the chunk alphas fit sIdx")
if not (HMASK_W == 1 or TI_W >= 7):
    raise AssertionError("varhead: mask word 1 is stored in tile-info slot 6")


def _vh_bit(b):
    return (1 << b) if b < 31 else -(1 << 31)


CM_PSEG = 16 * LDP // 2
CM_TAP_FLOATS = 4 if CMP else 4 * 16 * DEN_LD
if not (8 * DEN_LD <= CM_PSEG and (TM * LDP) % 64 == 0 and CM_PSEG % 32 == 0):
    raise AssertionError("smooth cutoff: T rows no longer fit P rows")


@cute.jit
def cm_tptr(sIdx: cute.Tensor, sTap: cute.Tensor, wid, rr, c, align: cutlass.Constexpr[int]):
    """Float32 smem pointer of T(row rr of warp wid's 16 rows, column c)."""
    if const_expr(CMP):
        w = Int32(wid) * Int32(CM_PSEG) + (Int32(rr) >> Int32(3)) * Int32(TM * LDP // 2)
        w = w + (Int32(rr) & Int32(7)) * Int32(DEN_LD) + Int32(c)
        a = (cute.recast_ptr(sIdx.iterator, dtype=Float32) + w).toint()
    else:
        a = (sTap.iterator + ((Int32(wid) * 16 + Int32(rr)) * DEN_LD + Int32(c))).toint()
    return cute.make_ptr(Float32, a, sTap.memspace, assumed_align=align)


@cute.jit
def _warp_incl_scan(v: Int32, lane: Int32) -> Int32:
    for o in cutlass.range_constexpr(5):
        nb = cute.arch.shuffle_sync_up(v, offset=1 << o)
        if lane >= (1 << o):
            v = v + nb
    return v


@cute.jit
def _prep_step(
    d: Float32,
    cc: Int32,
    rv4: cute.Tensor,
    lane: Int32,
    far: Float32,
    c0: Float32,
    a0: Float32,
    be0: Float32,
    mm: Float32,
    cnt: Int32,
    mono: Int32,
    prevj: Int32,
    go: Int32,
    jlo: Int32,
    jhi: Int32,
    wj_r: cute.Tensor,
    wd_r: cute.Tensor,
    wx_r: cute.Tensor,
    slot: Int32,
    sJr: cute.Tensor,
    sBits: cute.Tensor,
    sc: cutlass.Constexpr[int],
    fixed_domain: cutlass.Constexpr[bool],
    wt_r: cute.Tensor,
):
    live = d < far
    lb = cute.arch.vote_ballot_sync(live)
    if lb != Int32(-1):
        go = Int32(0)
    jl = Int32(0)
    if live:
        jl = cc
    jp = cute.arch.shuffle_sync_up(jl, offset=1)
    if lane == 0:
        jp = prevj
    if cute.arch.vote_any_sync(live & (jl < jp)):
        mono = Int32(0)
    prevj = cute.arch.shuffle_sync(jl, 31)
    env = Float32(0.0)
    if live:
        env = _envelope_fast(d, c0, a0, be0)
    inw = live & (env > Float32(0.0))
    wb = cute.arch.vote_ballot_sync(inw)
    pos = cnt + cute.arch.popc(wb & cute.arch.lanemask_lt())
    if const_expr(fixed_domain):
        if inw:
            cute.arch.atomic_or(sBits.iterator + (jl >> Int32(5)), Int32(1) << (jl & Int32(31)))
    if inw & (pos < slot):
        wj_r[pos] = jl
        if const_expr(sc > 0):
            if pos < Int32(sc):
                sJr[pos] = jl
        rv4[3] = d
        wd_r[None, pos].store(rv4.load())
        wx_r[pos] = mm * (Float32(1.0) - env)
        wt_r[pos] = Float32(0.0)
    if inw:
        jlo = cute.math.min(jlo, jl)
        jhi = cute.math.max(jhi, jl)
    cnt = cnt + cute.arch.popc(wb)
    return cnt, mono, prevj, go, jlo, jhi


PG_WORDS = 128
PAGED_MIN_UW = UW_P
PG_SHIFT = CW_WORD_SHIFT + 7
PG_MAX = 1024
PGB_WORDS = PG_MAX // 32
PGW_PER_LANE = PGB_WORDS // 32
PG_BASE_G = PG_SHIFT - CW_LOG2


@cute.jit
def _widx(j: Int32, pg: Boolean, wbase: Int32, pbase: Int32, sPs: cute.Tensor) -> Int32:
    w = (j >> CW_WORD_SHIFT) - wbase
    if pg:
        w = sPs[(j >> PG_SHIFT) - pbase].to(Int32) * Int32(PG_WORDS) + (
            (j >> CW_WORD_SHIFT) & Int32(PG_WORDS - 1)
        )
    return w


@cute.jit
def _group_of(w: Int32, pg: Boolean, wbase: Int32, sPgInv: cute.Tensor) -> Int32:
    g = (wbase + w) * Int32(32)
    if pg:
        g = (sPgInv[w // Int32(PG_WORDS)] << Int32(PG_BASE_G)) + (w & Int32(PG_WORDS - 1)) * Int32(
            32
        )
    return g


@cute.jit
def _page_scan(
    sPgB: cute.Tensor,
    sPs: cute.Tensor,
    sPgInv: cute.Tensor,
    sPgN: cute.Tensor,
    pbase: Int32,
    cap: Int32,
    lane: Int32,
    wid: Int32,
):
    if wid == 0:
        c = Int32(0)
        for e in cutlass.range_constexpr(PGW_PER_LANE):
            c = c + cute.arch.popc(sPgB[lane * PGW_PER_LANE + e])
        incl = _warp_incl_scan(c, lane)
        run = incl - c
        for e in cutlass.range_constexpr(PGW_PER_LANE):
            w = lane * PGW_PER_LANE + e
            bits = sPgB[w]
            for bt in cutlass.range_constexpr(32):
                if bits >> bt & Int32(1) != Int32(0):
                    slot = run + cute.arch.popc(bits & Int32((1 << bt) - 1))
                    if slot < cap:
                        sPs[w * 32 + bt] = slot.to(Int16)
                        sPgInv[slot] = pbase + w * 32 + bt
            run = run + cute.arch.popc(bits)
        if lane == 31:
            sPgN[0] = incl


@cute.jit
def _prow_rd(sR: cute.Tensor, gR: cute.Tensor, k: Int32, sc: cutlass.Constexpr[int]) -> Int32:
    """Slot k of a row's prep list: the smem copy for k < sc, else the global row."""
    v = Int32(0)
    if const_expr(sc > 0):
        if k < Int32(sc):
            v = sR[k]
        else:
            v = gR[k]
    else:
        v = gR[k]
    return v


@cute.jit
def _prep_compact(
    sCm: cute.Tensor,
    sSu: cute.Tensor,
    sRed: cute.Tensor,
    sRowC: cute.Tensor,
    hist_w: cute.Tensor,
    uc_r: cute.Tensor,
    mUA: cute.Tensor,
    mWU: cute.Tensor,
    mWA: cute.Tensor,
    mCnt: cute.Tensor,
    mTO: cute.Tensor,
    mTI: cute.Tensor,
    tile64: Int64,
    bN64: Int64,
    ws0: Int64,
    U: Int32,
    umode: Boolean,
    cok: Boolean,
    nact: Int32,
    r0: Int32,
    wid: Int32,
    lane: Int32,
    tidx: Int32,
    slot: Int32,
    sU: cute.Tensor,
    PW: cutlass.Constexpr[int],
    PT: cutlass.Constexpr[int],
    RPW: cutlass.Constexpr[int],
    sc: cutlass.Constexpr[int],
):
    """Compacted attention slots of a tile: the union chunks in column order, each chunk's USED columns packed (rounded up to an even slot count) into TN-slot key blocks, a chunk never straddling a block."""
    ua_r = cute.make_tensor(mUA.iterator + tile64 * UA_W, cute.make_layout(UA_W))
    CPW = 32 // CW
    CMASK = (1 << CW) - 1
    nU = Int32(0)
    if cok:
        nU = U // CW
    if wid == 0:
        kb0 = Int32(0)
        blk = Int32(0)
        lastf = Int32(0)
        while kb0 < nU:
            k = kb0 + lane
            ne = Int32(64)
            if k < nU:
                n = cute.arch.popc((sCm[k // CPW] >> ((k % CPW) * CW)) & Int32(CMASK))
                ne = n + (n & Int32(1))
            incl = _warp_incl_scan(ne, lane)
            s0 = Int32(0)
            base = Int32(0)
            more = Int32(1)
            while more != 0:
                rel = incl - base
                fit = (lane >= s0) & (rel <= Int32(TN))
                nfit = cute.arch.popc(cute.arch.vote_ballot_sync(fit))
                send = s0 + nfit
                if (send >= Int32(32)) & (kb0 + Int32(32) < nU) & (s0 > Int32(0)):
                    more = Int32(0)
                else:
                    if fit & (blk < Int32(UA_NB)):
                        sSu[k] = (blk * TN + rel - ne).to(Int16)
                        if k < Int32(CDCAP):
                            ua_r[SLOTCAP + k] = (rel - ne) | (ne << 8)
                    if (lane == 0) & (blk < Int32(UA_NB)):
                        ua_r[SLOTCAP + CDCAP + blk] = kb0 + s0
                    nb = cute.arch.shuffle_sync(incl, send - 1)
                    lastf = nb - base
                    base = nb
                    s0 = send
                    blk = blk + 1
                    if (s0 >= Int32(32)) | (kb0 + s0 >= nU):
                        more = Int32(0)
            kb0 = kb0 + s0
        Uc = Int32(-1)
        if cok & (blk <= Int32(UA_NB)) & (nU <= Int32(CDCAP)):
            Uc = Int32(0)
            if blk > 0:
                Uc = (blk - 1) * TN + lastf
            if lane == 0:
                ua_r[SLOTCAP + CDCAP + blk] = nU
        if lane == 0:
            sRed[9 * PW] = Uc
            if nact > 0:
                mTI[tile64 * TI_W + 9] = Uc
    cute.arch.barrier()
    Uc = sRed[9 * PW]
    cm = Uc >= 0
    if cm:
        for it in cutlass.range((nU + PT - 1) // PT, unroll=1):
            k = it * PT + tidx
            if k < nU:
                msk = (sCm[k // CPW] >> ((k % CPW) * CW)) & Int32(CMASK)
                s = sSu[k].to(Int32)
                col0 = uc_r[k] * CW
                rank = Int32(0)
                last = col0
                for bt in cutlass.range_constexpr(CW):
                    if ((msk >> bt) & Int32(1)) != Int32(0):
                        ua_r[s + rank] = col0 + bt
                        rank = rank + 1
                        last = col0 + bt
                e = s + rank
                if (rank & Int32(1)) != Int32(0):
                    ua_r[e] = last
                    e = e + 1
                islast = Int32(1)
                if k < nU - 1:
                    if (sSu[k + 1].to(Int32) >> 5) == (s >> 5):
                        islast = Int32(0)
                if islast != 0:
                    for g in cutlass.range(e, (s | Int32(TN - 1)) + 1, unroll=1):
                        ua_r[g] = last
    for rr in cutlass.range(RPW, unroll=1):
        rl = wid * RPW + rr
        i = r0 + rl
        if i < nact:
            g64 = bN64 + i
            rc = sRowC[rl]
            cnt = rc & Int32(0xFFFFF)
            mono = rc >> 24
            srt = Int32(0)
            if cm & (mono != 0):
                srt = Int32(1)
            nhist = ((Uc + Int32(TN - 1)) // TN) if srt != 0 else Int32(0)
            gw = g64 - ws0
            wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
            wa_r = cute.make_tensor(mWA.iterator + gw * slot, cute.make_layout(slot))
            for e in cutlass.range_constexpr(TPL):
                he = lane * TPL + e
                if he < nhist:
                    hist_w[he] = Int32(0)
            cute.arch.sync_warp()
            sUr = cute.make_tensor(sU.iterator + rl * sc, cute.make_layout(max(sc, 1)))
            for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                k = kb * 32 + lane
                if k < cnt:
                    up = _prow_rd(sUr, wu_r, k, sc)
                    wa = up
                    if cm:
                        ck = up >> CW_LOG2
                        bt = up & Int32(CW - 1)
                        msk = (sCm[ck // CPW] >> ((ck % CPW) * CW)) & Int32(CMASK)
                        wa = sSu[ck].to(Int32) + cute.arch.popc(msk & ((Int32(1) << bt) - Int32(1)))
                        if srt != 0:
                            cute.arch.atomic_add(hist_w.iterator + (wa >> 5), Int32(1))
                    else:
                        if umode:
                            wa = uc_r[up >> CW_LOG2] * CW + (up & Int32(CW - 1))
                    wa_r[k] = wa
            cute.arch.sync_warp()
            hvl = cute.make_rmem_tensor(cute.make_layout(TPL), Int32)
            hv = Int32(0)
            for e in cutlass.range_constexpr(TPL):
                he = lane * TPL + e
                hvl[e] = Int32(0)
                if he < nhist:
                    hvl[e] = hist_w[he]
                hv = hv + hvl[e]
            excl = _warp_incl_scan(hv, lane) - hv
            if srt != 0:
                to_r = cute.make_tensor(mTO.iterator + g64 * (TMAX + 1), cute.make_layout(TMAX + 1))
                for e in cutlass.range_constexpr(TPL):
                    he = lane * TPL + e
                    if he < nhist:
                        to_r[he] = excl.to(Int16)
                    excl = excl + hvl[e]
                if lane == 0:
                    to_r[nhist] = cnt.to(Int16)
            if lane == 0:
                mCnt[g64] = cnt | ((Int32(1) - srt) << 20) | ((Int32(1) - mono) << 21)
            cute.arch.sync_warp()


@cute.kernel
def _prep_kernel(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mHm: cute.Tensor,
    mParams: cute.Tensor,
    mCnt: cute.Tensor,
    mWJ: cute.Tensor,
    mWU: cute.Tensor,
    mWX: cute.Tensor,
    mWD: cute.Tensor,
    mTO: cute.Tensor,
    mUC: cute.Tensor,
    mTI: cute.Tensor,
    mPos: cute.Tensor,
    mTB: cute.Tensor,
    mRB: cute.Tensor,
    mUCC: cute.Tensor,
    mWA: cute.Tensor,
    mUA: cute.Tensor,
    N: Int32,
    NQT: Int32,
    far: Float32,
    qt0: Int32,
    nqc: Int32,
    ws0: Int64,
    Nc: Int32,
    g0: Int32,
    slot: Int32,
    mode: Int32,
    C: Int32,
    keep_gcol: Int32,
    pw: cutlass.Constexpr[int],
    dense_range: cutlass.Constexpr[bool],
    uw: cutlass.Constexpr[int],
    has_pred: cutlass.Constexpr[bool],
    fixed_domain: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    tl = qt0 + bidx
    b = tl // NQT
    qt = tl - b * NQT
    tile64 = Int64(b * NQT + qt)
    skipf = Int32(0)
    if mode != 0:
        if mTI[tile64 * TI_W + 7] == 0:
            skipf = Int32(1)
    if skipf == 0:
        if mode != 0:
            cute.arch.griddepcontrol_wait()
        r0 = qt * TM
        nact = N
        wid = tidx // 32
        lane = tidx % 32
        PW = pw
        PT = 32 * pw
        RPW = TM // pw
        smem = cutlass.utils.SmemAllocator()
        sBits = smem.allocate_tensor(
            Int32, cute.make_layout(FD_WORDS if fixed_domain else uw), byte_alignment=16
        )
        sPre = smem.allocate_tensor(
            Int16, cute.make_layout(FD_CHUNKS if fixed_domain else uw), byte_alignment=16
        )
        sPgB = smem.allocate_tensor(
            Int32, cute.make_layout(PGB_WORDS if uw >= PAGED_MIN_UW else 1), byte_alignment=16
        )
        sPs = smem.allocate_tensor(
            Int16, cute.make_layout(PG_MAX if uw >= PAGED_MIN_UW else 1), byte_alignment=16
        )
        sPgInv = smem.allocate_tensor(Int32, cute.make_layout(uw // PG_WORDS), byte_alignment=16)
        sPgN = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
        sRowC = smem.allocate_tensor(Int32, cute.make_layout(TM), byte_alignment=16)
        sRed = smem.allocate_tensor(Int32, cute.make_layout(SRED_SLOTS * PW), byte_alignment=16)
        sHist = smem.allocate_tensor(Int32, cute.make_layout(PW * TMAX), byte_alignment=16)
        sCm = smem.allocate_tensor(Int32, cute.make_layout(UCC_C), byte_alignment=16)
        sCpre = smem.allocate_tensor(Int32, cute.make_layout(UCC_C), byte_alignment=16)
        sSu = smem.allocate_tensor(Int16, cute.make_layout(UCAP if CMP else 8), byte_alignment=16)
        SC = PREP_SC.get(pw, 0)
        sJ = smem.allocate_tensor(Int32, cute.make_layout(max(TM * SC, 4)), byte_alignment=16)
        sU = smem.allocate_tensor(Int32, cute.make_layout(max(TM * SC, 4)), byte_alignment=16)
        hist_w = cute.make_tensor(sHist.iterator + wid * TMAX, cute.make_layout(TMAX))
        bN64 = Int64(b) * Int64(N)
        bC64 = Int64(b) * Int64(Nc) + Int64(g0)
        c0 = mParams[0]
        a0 = mParams[1]
        be0 = mParams[2]
        mm = mParams[3]
        if const_expr(fixed_domain):
            fd_nw = (N + Int32(31)) >> Int32(5)
            for it in cutlass.range((fd_nw + PT - 1) // PT, unroll=1):
                w = it * PT + tidx
                if w < fd_nw:
                    sBits[w] = Int32(0)
            cute.arch.barrier()
        am_b = cute.make_tensor(mAmask.iterator + bC64, cute.make_layout(N))
        sid_b = cute.make_tensor(mSid.iterator + bC64, cute.make_layout(N))
        BIG = Int32(0x3FFFFFFF)
        rreal = Int32(0)
        rmask = Int32(0)
        rmask1 = Int32(0)
        dreal = Int32(0)
        jlo = BIG
        jhi = Int32(-1)
        if tidx < TM:
            i = r0 + tidx
            if i < nact:
                hm_r = cute.make_tensor(mHm.iterator + (bN64 + i) * H_, cute.make_layout(H_))
                for hh in cutlass.range_constexpr(H_):
                    if hm_r[hh] != Float32(0.0):
                        if const_expr(hh < 32):
                            rmask = rmask | Int32(_vh_bit(hh))
                        else:
                            rmask1 = rmask1 | Int32(_vh_bit(hh - 32))
                si = sid_b[i]
                if (am_b[i] != 0) & (si >= 0):
                    rreal = Int32(1)
                    if const_expr(dense_range):
                        if const_expr(HMASK_W == 1):
                            if (rmask >> HL_) != Int32(0):
                                dreal = Int32(1)
                        else:
                            if ((rmask >> HL_) | rmask1) != Int32(0):
                                dreal = Int32(1)
        rreal = _warp_or_i32(rreal)
        rmask = _warp_or_i32(rmask)
        if const_expr(HMASK_W > 1):
            rmask1 = _warp_or_i32(rmask1)
        if const_expr(dense_range):
            dreal = _warp_or_i32(dreal)
        if lane == 0:
            sRed[wid] = rreal
            sRed[2 * PW + wid] = rmask
            if const_expr(HMASK_W > 1):
                sRed[(SRED_SLOTS - 1) * PW + wid] = rmask1
            if const_expr(dense_range):
                sRed[6 * PW + wid] = dreal
        cmx = Int32(0)
        nchw = C // 32
        am_n = Int32(0)
        dpn = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        dpn.fill(far)
        if r0 + wid * RPW < nact:
            ia = r0 + wid * RPW
            am_n = am_b[ia]
            for u in cutlass.range_constexpr(3):
                if u < nchw:
                    dpn[u] = mDist[(bN64 + ia) * Int64(C) + u * 32 + lane]
        for rr in cutlass.range(RPW, unroll=1):
            rl = wid * RPW + rr
            i = r0 + rl
            am_c = am_n
            dpc = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            dpc.store(dpn.load())
            if rr + 1 < RPW:
                if i + 1 < nact:
                    am_n = am_b[i + 1]
                    for u in cutlass.range_constexpr(3):
                        if u < nchw:
                            dpn[u] = mDist[(bN64 + i + 1) * Int64(C) + u * 32 + lane]
            if i < nact:
                g64 = bN64 + i
                gw = g64 - ws0
                cnt = Int32(0)
                mono = Int32(1)
                prevj = Int32(-1)
                wj_r = cute.make_tensor(mWJ.iterator + gw * slot, cute.make_layout(slot))
                wd_r = cute.make_tensor(
                    mWD.iterator + cute.assume(gw * (slot * 4), divby=4),
                    cute.make_layout((4, slot), stride=(1, 4)),
                )
                wx_r = cute.make_tensor(mWX.iterator + gw * slot, cute.make_layout(slot))
                wt_r = cute.make_tensor(
                    mWX.iterator + (Int64(cute.size(mWX)) // Int64(2) + gw * slot),
                    cute.make_layout(slot),
                )
                sJr = cute.make_tensor(sJ.iterator + rl * SC, cute.make_layout(max(SC, 1)))
                if am_c != 0:
                    nch = nchw
                    dist_r = cute.make_tensor(mDist.iterator + g64 * Int64(C), cute.make_layout(C))
                    col_r = cute.make_tensor(mCol.iterator + g64 * Int64(C), cute.make_layout(C))
                    disp_r = cute.make_tensor(
                        mDisp.iterator + g64 * Int64(C * 3), cute.make_layout(C * 3)
                    )
                    go = Int32(1)
                    dpre = cute.make_rmem_tensor(cute.make_layout(3), Float32)
                    cpre = cute.make_rmem_tensor(cute.make_layout(3), Int32)
                    rpre = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), Float32)
                    for u in cutlass.range_constexpr(3):
                        dpre[u] = dpc[u]
                        cpre[u] = Int32(0)
                        for e in cutlass.range_constexpr(3):
                            rpre[e, u] = Float32(0.0)
                    for u in cutlass.range_constexpr(3):
                        if (u < nch) & (dpre[u] < far):
                            cpre[u] = col_r[u * 32 + lane]
                            for e in cutlass.range_constexpr(3):
                                rpre[e, u] = disp_r[(u * 32 + lane) * 3 + e]
                    ch = Int32(0)
                    for u in cutlass.range_constexpr(3):
                        if (go != 0) & (u < nch):
                            rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for e in cutlass.range_constexpr(3):
                                rv4[e] = rpre[e, u]
                            cnt, mono, prevj, go, jlo, jhi = _prep_step(
                                dpre[u],
                                cpre[u],
                                rv4,
                                lane,
                                far,
                                c0,
                                a0,
                                be0,
                                mm,
                                cnt,
                                mono,
                                prevj,
                                go,
                                jlo,
                                jhi,
                                wj_r,
                                wd_r,
                                wx_r,
                                slot,
                                sJr,
                                sBits,
                                SC,
                                fixed_domain,
                                wt_r,
                            )
                            ch = ch + 1
                    dn = Float32(0.0)
                    cn = Int32(0)
                    rvp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    rvp.fill(0.0)
                    if (go != 0) & (ch < nch):
                        dn = dist_r[ch * 32 + lane]
                        if dn < far:
                            cn = col_r[ch * 32 + lane]
                            for e in cutlass.range_constexpr(3):
                                rvp[e] = disp_r[(ch * 32 + lane) * 3 + e]
                    while (go != 0) & (ch < nch):
                        if go != 0:
                            s = ch * 32 + lane
                            d = dn
                            cc = cn
                            rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            rv4.store(rvp.load())
                            if ch + 1 < nch:
                                dn = dist_r[s + 32]
                                cn = Int32(0)
                                rvp.fill(0.0)
                                if dn < far:
                                    cn = col_r[s + 32]
                                    for e in cutlass.range_constexpr(3):
                                        rvp[e] = disp_r[(s + 32) * 3 + e]
                            cnt, mono, prevj, go, jlo, jhi = _prep_step(
                                d,
                                cc,
                                rv4,
                                lane,
                                far,
                                c0,
                                a0,
                                be0,
                                mm,
                                cnt,
                                mono,
                                prevj,
                                go,
                                jlo,
                                jhi,
                                wj_r,
                                wd_r,
                                wx_r,
                                slot,
                                sJr,
                                sBits,
                                SC,
                                fixed_domain,
                                wt_r,
                            )
                            ch = ch + 1
                if lane == 0:
                    sRowC[rl] = cnt | (mono << 24)
                cmx = cute.math.max(cmx, cnt)
        jlo = _warp_min_i32(jlo)
        jhi = _warp_max_i32(jhi)
        if lane == 0:
            sRed[3 * PW + wid] = jlo
            sRed[4 * PW + wid] = jhi
            sRed[8 * PW + wid] = cmx
        cute.arch.barrier()
        lw = lane & Int32(PW - 1)
        ovf = Int32(0)
        if _warp_max_i32(sRed[8 * PW + lw]) > slot:
            ovf = Int32(1)
        if ovf != 0:
            nact = Int32(0)
        treal = _warp_or_i32(sRed[lw])
        tmaskv = _warp_or_i32(sRed[2 * PW + lw])
        jmin = _warp_min_i32(sRed[3 * PW + lw])
        jmax = _warp_max_i32(sRed[4 * PW + lw])
        tmaskv1 = Int32(0)
        if const_expr(HMASK_W > 1):
            tmaskv1 = _warp_or_i32(sRed[(SRED_SLOTS - 1) * PW + lw])
        tdreal = Int32(0)
        if const_expr(dense_range):
            tdreal = _warp_or_i32(sRed[6 * PW + lw])
        wbase = Int32(0)
        NW = Int32(0)
        if (jmax >= jmin) & (nact > 0):
            wbase = jmin >> CW_WORD_SHIFT
            NW = (jmax >> CW_WORD_SHIFT) - wbase + Int32(1)
        if const_expr(fixed_domain):
            wbase = Int32(0)
            NW = (N + Int32(31)) >> Int32(5)
        fits = NW <= Int32(uw)
        pg = False
        pbase = Int32(0)
        pgovf = Int32(0)
        if const_expr((not fixed_domain) and uw >= PAGED_MIN_UW):
            pg = NW > Int32(uw)
            if pg:
                pbase = jmin >> PG_SHIFT
                pgok = ((jmax >> PG_SHIFT) - pbase + Int32(1)) <= Int32(PG_MAX)
                if tidx < PGB_WORDS:
                    sPgB[tidx] = Int32(0)
                if tidx == 0:
                    sPgN[0] = Int32(0)
                cute.arch.barrier()
                if pgok:
                    for rr in cutlass.range(RPW, unroll=1):
                        rl = wid * RPW + rr
                        i = r0 + rl
                        if i < nact:
                            cnt = sRowC[rl] & Int32(1048575)
                            gw = bN64 + i - ws0
                            wj_r = cute.make_tensor(
                                mWJ.iterator + gw * slot, cute.make_layout(slot)
                            )
                            sJr = cute.make_tensor(
                                sJ.iterator + rl * SC, cute.make_layout(max(SC, 1))
                            )
                            for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                                k = kb * 32 + lane
                                if k < cnt:
                                    j = _prow_rd(sJr, wj_r, k, SC)
                                    pgi = (j >> PG_SHIFT) - pbase
                                    cute.arch.atomic_or(
                                        sPgB.iterator + (pgi >> 5), Int32(1) << (pgi & Int32(31))
                                    )
                cute.arch.barrier()
                if pgok:
                    _page_scan(sPgB, sPs, sPgInv, sPgN, pbase, Int32(uw // PG_WORDS), lane, wid)
                cute.arch.barrier()
                npo = sPgN[0]
                fits = pgok & (npo <= Int32(uw // PG_WORDS))
                if fits:
                    NW = npo * Int32(PG_WORDS)
                else:
                    pgovf = Int32(1)
        if not fits:
            NW = Int32(0)
        if const_expr(not fixed_domain):
            for it in cutlass.range((NW + PT - 1) // PT, unroll=1):
                wr = it * PT + tidx
                if wr < NW:
                    sBits[wr] = Int32(0)
            cute.arch.barrier()
            for rr in cutlass.range(RPW, unroll=1):
                rl = wid * RPW + rr
                i = r0 + rl
                if i < nact:
                    cnt = sRowC[rl] & Int32(0xFFFFF)
                    gw = bN64 + i - ws0
                    wj_r = cute.make_tensor(mWJ.iterator + gw * slot, cute.make_layout(slot))
                    sJr = cute.make_tensor(sJ.iterator + rl * SC, cute.make_layout(max(SC, 1)))
                    if fits:
                        for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                            k = kb * 32 + lane
                            if k < cnt:
                                j = _prow_rd(sJr, wj_r, k, SC)
                                cute.arch.atomic_or(
                                    sBits.iterator + _widx(j, pg, wbase, pbase, sPs),
                                    Int32(1) << ((j >> CW_LOG2) & Int32(31)),
                                )
            cute.arch.barrier()
        per = (NW + PT - 1) // PT
        w0 = tidx * per
        tot = Int32(0)
        for e in cutlass.range(per, unroll=1):
            w = w0 + e
            if w < NW:
                bits = sBits[w]
                if const_expr(fixed_domain):
                    for q in cutlass.range_constexpr(CPS):
                        if ((bits >> (q * CW)) & Int32((1 << CW) - 1)) != Int32(0):
                            tot = tot + Int32(1)
                else:
                    tot = tot + cute.arch.popc(bits)
        incl = _warp_incl_scan(tot, lane)
        if lane == 31:
            sRed[5 * PW + wid] = incl
        cute.arch.barrier()
        vv = Int32(0)
        if lane < PW:
            vv = sRed[5 * PW + lane]
        vinc = _warp_incl_scan(vv, lane)
        U = cute.arch.shuffle_sync(vinc, 31)
        wsum = cute.arch.shuffle_sync(vinc - vv, wid)
        U = U * CW
        umode = fits & (U <= Int32(UCAP * CW))
        run_ = wsum + incl - tot
        uc_r = cute.make_tensor(mUC.iterator + tile64 * UCAP, cute.make_layout(UCAP))
        for e in cutlass.range(per, unroll=1):
            w = w0 + e
            if w < NW:
                bits = sBits[w]
                if const_expr(fixed_domain):
                    for q in cutlass.range_constexpr(CPS):
                        msk = (bits >> (q * CW)) & Int32((1 << CW) - 1)
                        if msk != Int32(0):
                            if umode:
                                sPre[w * CPS + q] = run_.to(Int16)
                                uc_r[run_] = w * CPS + q
                            run_ = run_ + Int32(1)
                else:
                    if umode & (bits != Int32(0)):
                        sPre[w] = run_.to(Int16)
                        for bt in cutlass.range_constexpr(32):
                            if ((bits >> bt) & Int32(1)) != Int32(0):
                                uc_r[run_ + cute.arch.popc(bits & Int32((1 << bt) - 1))] = (
                                    _group_of(w, pg, wbase, sPgInv) + bt
                                )
                    run_ = run_ + cute.arch.popc(bits)
        if const_expr(dense_range and not OWN_BOX):
            if mode == 0:
                cute.arch.griddepcontrol_wait()
        if (tidx == 0) & (mode == 0):
            mTI[tile64 * TI_W + 7] = ovf
        if (tidx < TM) & (ovf != 0):
            if r0 + tidx < N:
                mCnt[bN64 + r0 + tidx] = Int32(0)
        if (tidx == 0) & (nact > 0):
            jl = BIG
            jh = Int32(-1)
            if treal != 0:
                jl = Int32(0)
                jh = Nc - 1
            jld = jl
            jhd = jh
            if const_expr(dense_range):
                jld = BIG
                jhd = Int32(-1)
                if tdreal != 0:
                    jld = Int32(0)
                    jhd = Nc - 1
            ti = cute.make_tensor(mTI.iterator + tile64 * TI_W, cute.make_layout(TI_W))
            ti[0] = jl
            ti[1] = jh
            ti[2] = tmaskv
            ti[3] = U if umode else Int32(-1)
            ti[4] = jld
            ti[10] = pgovf
            ti[5] = jhd
            if const_expr(HMASK_W > 1):
                ti[6] = tmaskv1
        cute.arch.barrier()
        for rr in cutlass.range(RPW, unroll=1):
            rl = wid * RPW + rr
            i = r0 + rl
            if i < nact:
                g64 = bN64 + i
                rc = sRowC[rl]
                cnt = rc & Int32(0xFFFFF)
                mono = rc >> 24
                srt = Int32(0)
                if const_expr(not CMP):
                    if umode & (mono != 0) & (U <= Int32(TMAX * TN)):
                        srt = Int32(1)
                nhist = ((U + Int32(TN - 1)) // TN) if srt != 0 else Int32(0)
                gw = g64 - ws0
                wj_r = cute.make_tensor(mWJ.iterator + gw * slot, cute.make_layout(slot))
                wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
                sJr = cute.make_tensor(sJ.iterator + rl * SC, cute.make_layout(max(SC, 1)))
                sUr = cute.make_tensor(sU.iterator + rl * SC, cute.make_layout(max(SC, 1)))
                jq0 = Int32(0)
                jq1 = Int32(0)
                if const_expr(SC == 0):
                    if lane < cnt:
                        jq0 = wj_r[lane]
                    if lane + 32 < cnt:
                        jq1 = wj_r[lane + 32]
                for e in cutlass.range_constexpr(TPL):
                    he = lane * TPL + e
                    if he < nhist:
                        hist_w[he] = Int32(0)
                cute.arch.sync_warp()
                for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                    k = kb * 32 + lane
                    if k < cnt:
                        j = jq0
                        if const_expr(SC > 0):
                            j = _prow_rd(sJr, wj_r, k, SC)
                        else:
                            if kb == 1:
                                j = jq1
                            if kb > 1:
                                j = wj_r[k]
                        up = j
                        if umode:
                            if const_expr(fixed_domain):
                                up = sPre[j >> CW_LOG2].to(Int32) * CW + (j & Int32(CW - 1))
                            else:
                                wd_ = _widx(j, pg, wbase, pbase, sPs)
                                bt_ = (j >> CW_LOG2) & Int32(31)
                                up = (
                                    sPre[wd_].to(Int32)
                                    + cute.arch.popc(sBits[wd_] & ((Int32(1) << bt_) - Int32(1)))
                                ) * CW + (j & Int32(CW - 1))
                        wu_r[k] = up
                        if const_expr(SC > 0):
                            if k < Int32(SC):
                                sUr[k] = up
                        if keep_gcol == 0:
                            wj_r[k] = up
                        if srt != 0:
                            cute.arch.atomic_add(hist_w.iterator + (up // TN), Int32(1))
                cute.arch.sync_warp()
                hvl = cute.make_rmem_tensor(cute.make_layout(TPL), Int32)
                hv = Int32(0)
                for e in cutlass.range_constexpr(TPL):
                    he = lane * TPL + e
                    hvl[e] = Int32(0)
                    if he < nhist:
                        hvl[e] = hist_w[he]
                    hv = hv + hvl[e]
                excl = _warp_incl_scan(hv, lane) - hv
                if srt != 0:
                    to_r = cute.make_tensor(
                        mTO.iterator + g64 * (TMAX + 1), cute.make_layout(TMAX + 1)
                    )
                    for e in cutlass.range_constexpr(TPL):
                        he = lane * TPL + e
                        if he < nhist:
                            to_r[he] = excl.to(Int16)
                        excl = excl + hvl[e]
                    if lane == 0:
                        to_r[nhist] = cnt.to(Int16)
                if lane == 0:
                    mCnt[g64] = cnt | ((Int32(1) - srt) << 20) | ((Int32(1) - mono) << 21)
                cute.arch.sync_warp()
        cfit = umode & (U > Int32(UCC_MIN)) & (((U + Int32(31)) >> 5) <= Int32(UCC_C))
        nchk = Int32(0)
        if cfit:
            nchk = (U + Int32(31)) >> 5
        nchk_a = nchk
        cok = Boolean(False)
        if const_expr(CMP):
            cok = umode & (((U + Int32(31)) >> 5) <= Int32(UCC_C))
            if cok:
                nchk_a = (U + Int32(31)) >> 5
        ucc_work = cfit
        if const_expr(CMP):
            ucc_work = Boolean(True)
        if ucc_work:
            for it in cutlass.range((nchk_a + PT - 1) // PT, unroll=1):
                u = it * PT + tidx
                if u < nchk_a:
                    sCm[u] = Int32(0)
            cute.arch.barrier()
            if const_expr(fixed_domain):
                for it in cutlass.range((NW + PT - 1) // PT, unroll=1):
                    w = it * PT + tidx
                    if w < NW:
                        bits = sBits[w]
                        for q in cutlass.range_constexpr(CPS):
                            msk = (bits >> (q * CW)) & Int32((1 << CW) - 1)
                            if msk != Int32(0):
                                up = sPre[w * CPS + q].to(Int32) * CW
                                cute.arch.atomic_or(
                                    sCm.iterator + (up >> Int32(5)), msk << (up & Int32(31))
                                )
            else:
                for rr in cutlass.range(RPW, unroll=1):
                    rl = wid * RPW + rr
                    i = r0 + rl
                    if (i < nact) & (nchk_a > 0):
                        cnt = sRowC[rl] & Int32(0xFFFFF)
                        gw = bN64 + i - ws0
                        wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
                        sUr = cute.make_tensor(sU.iterator + rl * SC, cute.make_layout(max(SC, 1)))
                        for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                            k = kb * 32 + lane
                            if k < cnt:
                                up = _prow_rd(sUr, wu_r, k, SC)
                                cute.arch.atomic_or(
                                    sCm.iterator + (up >> 5), Int32(1) << (up & Int32(31))
                                )
            cute.arch.barrier()
            if const_expr(CMP):
                _prep_compact(
                    sCm,
                    sSu,
                    sRed,
                    sRowC,
                    hist_w,
                    uc_r,
                    mUA,
                    mWU,
                    mWA,
                    mCnt,
                    mTO,
                    mTI,
                    tile64,
                    bN64,
                    ws0,
                    U,
                    umode,
                    cok,
                    nact,
                    r0,
                    wid,
                    lane,
                    tidx,
                    slot,
                    sU,
                    PW,
                    PT,
                    RPW,
                    SC,
                )
            per2 = (nchk + PT - 1) // PT
            cc0 = tidx * per2
            tot2 = Int32(0)
            for e in cutlass.range(per2, unroll=1):
                c = cc0 + e
                if c < nchk:
                    tot2 = tot2 + cute.arch.popc(sCm[c])
            incl2 = _warp_incl_scan(tot2, lane)
            if lane == 31:
                sRed[5 * PW + wid] = incl2
            cute.arch.barrier()
            vv2 = Int32(0)
            if lane < PW:
                vv2 = sRed[5 * PW + lane]
            vinc2 = _warp_incl_scan(vv2, lane)
            Ucq = cute.arch.shuffle_sync(vinc2, 31)
            wsum2 = cute.arch.shuffle_sync(vinc2 - vv2, wid)
            run2 = wsum2 + incl2 - tot2
            ucc_r = cute.make_tensor(mUCC.iterator + tile64 * UCCAP, cute.make_layout(UCCAP))
            for e in cutlass.range(per2, unroll=1):
                c = cc0 + e
                if c < nchk:
                    bits2 = sCm[c]
                    sCpre[c] = run2
                    if run2 < Int32(UCCAP):
                        ucv4 = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
                        for q in cutlass.range_constexpr(CPS):
                            ucv4[q] = Int32(0)
                            if ((bits2 >> (q * CW)) & Int32((1 << CW) - 1)) != Int32(0):
                                ucv4[q] = uc_r[c * CPS + q]
                        for bt in cutlass.range_constexpr(32):
                            if ((bits2 >> bt) & Int32(1)) != Int32(0):
                                pos2 = run2 + cute.arch.popc(bits2 & Int32((1 << bt) - 1))
                                if pos2 < Int32(UCCAP):
                                    ucc_r[pos2] = ucv4[bt // CW] * CW + Int32(bt % CW)
                    run2 = run2 + cute.arch.popc(bits2)
            if tidx == 0:
                ucv = Int32(-1)
                if cfit:
                    ucv = Ucq
                mTI[tile64 * TI_W + 8] = ucv
            cute.arch.barrier()
            for rr in cutlass.range(RPW, unroll=1):
                rl = wid * RPW + rr
                i = r0 + rl
                if (i < nact) & cfit:
                    cnt = sRowC[rl] & Int32(0xFFFFF)
                    gw = bN64 + i - ws0
                    wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
                    wj_r = cute.make_tensor(mWJ.iterator + gw * slot, cute.make_layout(slot))
                    sUr = cute.make_tensor(sU.iterator + rl * SC, cute.make_layout(max(SC, 1)))
                    for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                        k = kb * 32 + lane
                        if k < cnt:
                            up = _prow_rd(sUr, wu_r, k, SC)
                            rch = up >> 5
                            if keep_gcol == 0:
                                wj_r[k] = sCpre[rch] + cute.arch.popc(
                                    sCm[rch] & ((Int32(1) << (up & Int32(31))) - Int32(1))
                                )
        else:
            if tidx == 0:
                mTI[tile64 * TI_W + 8] = Int32(-1)
        if const_expr(has_pred and not (dense_range and not OWN_BOX)):
            if mode == 0:
                cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_wait()


@cute.kernel
def _bbox_kernel(
    mAmask: cute.Tensor,
    mPos: cute.Tensor,
    mTB: cute.Tensor,
    mRB: cute.Tensor,
    mSid: cute.Tensor,
    mHm: cute.Tensor,
    mTI: cute.Tensor,
    N: Int32,
    NQT: Int32,
    Nc: Int32,
    g0: Int32,
    P: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    wid = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sBB = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)
    sMK = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    NKT = (Nc + 31) // 32
    NCP = (Nc + TM - 1) // TM
    if bidx >= P * NQT:
        cb = bidx - P * NQT
        bc = cb // NCP
        ct = cb - bc * NCP
        bbc = cute.make_rmem_tensor(cute.make_layout(6), Float32)
        for e in cutlass.range_constexpr(3):
            bbc[e] = Float32(float("inf"))
            bbc[3 + e] = Float32(float("-inf"))
        jc_ = ct * TM + tidx
        bC0 = Int64(bc) * Int64(Nc)
        if jc_ < Nc:
            amc = mAmask[bC0 + jc_]
            pvc = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            for e in cutlass.range_constexpr(3):
                pvc[e] = mPos[(bC0 + jc_) * 3 + e]
            if amc != 0:
                for e in cutlass.range_constexpr(3):
                    bbc[e] = pvc[e]
                    bbc[3 + e] = pvc[e]
        for o in cutlass.range_constexpr(5):
            for e in cutlass.range_constexpr(3):
                bbc[e] = cute.arch.fmin(bbc[e], cute.arch.shuffle_sync_bfly(bbc[e], offset=1 << o))
                bbc[3 + e] = cute.arch.fmax(
                    bbc[3 + e], cute.arch.shuffle_sync_bfly(bbc[3 + e], offset=1 << o)
                )
        ktc = 2 * ct + wid
        if (lane == 0) & (ktc < NKT):
            tb_r = cute.make_tensor(
                mTB.iterator + (Int64(bc) * Int64(NKT) + ktc) * 8, cute.make_layout(8)
            )
            for e in cutlass.range_constexpr(6):
                tb_r[e] = bbc[e]
    else:
        _bbox_rows(
            mAmask, mPos, mRB, mSid, mHm, mTI, N, NQT, Nc, g0, bidx, tidx, wid, lane, sBB, sMK
        )
    cute.arch.griddepcontrol_wait()


@cute.jit
def _bbox_rows(
    mAmask: cute.Tensor,
    mPos: cute.Tensor,
    mRB: cute.Tensor,
    mSid: cute.Tensor,
    mHm: cute.Tensor,
    mTI: cute.Tensor,
    N: Int32,
    NQT: Int32,
    Nc: Int32,
    g0: Int32,
    bidx: Int32,
    tidx: Int32,
    wid: Int32,
    lane: Int32,
    sBB: cute.Tensor,
    sMK: cute.Tensor,
):
    b = bidx // NQT
    qt = bidx - b * NQT
    r0 = qt * TM
    bN64 = Int64(b) * Int64(N)
    bC64 = Int64(b) * Int64(Nc) + Int64(g0)
    rmask = Int32(0)
    rmask1 = Int32(0)
    rreal = Int32(0)
    ir = r0 + tidx
    amr = Int32(0)
    pvr = cute.make_rmem_tensor(cute.make_layout(3), Float32)
    pvr.fill(0.0)
    if ir < N:
        amr = mAmask[bC64 + ir]
        for e in cutlass.range_constexpr(3):
            pvr[e] = mPos[(bC64 + ir) * 3 + e]
    if ir < N:
        hm_r = cute.make_tensor(mHm.iterator + (bN64 + ir) * H_, cute.make_layout(H_))
        for hh in cutlass.range_constexpr(H_):
            if hm_r[hh] != Float32(0.0):
                if const_expr(hh < 32):
                    rmask = rmask | Int32(_vh_bit(hh))
                else:
                    rmask1 = rmask1 | Int32(_vh_bit(hh - 32))
        if (amr != 0) & (mSid[bC64 + ir] >= 0):
            rreal = Int32(1)
    rmask = _warp_or_i32(rmask)
    if const_expr(HMASK_W > 1):
        rmask1 = _warp_or_i32(rmask1)
    rreal = _warp_or_i32(rreal)
    if lane == 0:
        sMK[4 * wid] = rmask
        sMK[4 * wid + 1] = rmask1
        sMK[4 * wid + 2] = rreal
    bbv = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    for e in cutlass.range_constexpr(3):
        bbv[e] = Float32(float("inf"))
        bbv[3 + e] = Float32(float("-inf"))
    i = r0 + tidx
    if i < N:
        if amr != 0:
            for e in cutlass.range_constexpr(3):
                bbv[e] = pvr[e]
                bbv[3 + e] = pvr[e]
    for o in cutlass.range_constexpr(5):
        for e in cutlass.range_constexpr(3):
            bbv[e] = cute.arch.fmin(bbv[e], cute.arch.shuffle_sync_bfly(bbv[e], offset=1 << o))
            bbv[3 + e] = cute.arch.fmax(
                bbv[3 + e], cute.arch.shuffle_sync_bfly(bbv[3 + e], offset=1 << o)
            )
    if lane == 0:
        for e in cutlass.range_constexpr(6):
            sBB[8 * wid + e] = bbv[e]
    cute.arch.barrier()
    if tidx == 0:
        rb_r = cute.make_tensor(
            mRB.iterator + (Int64(b) * Int64(NQT) + qt) * 8, cute.make_layout(8)
        )
        for e in cutlass.range_constexpr(3):
            rb_r[e] = cute.arch.fmin(sBB[e], sBB[8 + e])
            rb_r[3 + e] = cute.arch.fmax(sBB[3 + e], sBB[11 + e])
        jl = Int32(0x3FFFFFFF)
        jh = Int32(-1)
        if (sMK[2] | sMK[6]) != Int32(0):
            jl = Int32(0)
            jh = Nc - 1
        ti = cute.make_tensor(
            mTI.iterator + (Int64(b) * Int64(NQT) + qt) * TI_W, cute.make_layout(TI_W)
        )
        ti[0] = jl
        ti[1] = jh
        ti[2] = sMK[0] | sMK[4]
        ti[4] = jl
        ti[5] = jh
        if const_expr(HMASK_W > 1):
            ti[6] = sMK[1] | sMK[5]


@cute.jit
def _sel(c: Boolean, a: Float32, b: Float32) -> Float32:
    r = b
    if c:
        r = a
    return r


GB_WARPS = 4
GB_THREADS = 32 * GB_WARPS
GB_CAP = 512
GATE_CFGS = ((8, GB_CAP, 3),)


@cute.jit
def _gate_bf_row(
    sOrd: cute.Tensor,
    gg: Int32,
    wid: Int32,
    sr: Int32,
    nloc: Int32,
    r0: Int32,
    N: Int32,
    gbw: cutlass.Constexpr[int],
) -> Int32:
    wsn = wid
    if (gg & Int32(1)) != Int32(0):
        wsn = Int32(gbw - 1) - wid
    pidx = (wsn + gg * gbw) * 4 + sr
    ent = Int32(-1)
    if pidx < nloc:
        ent = sOrd[pidx]
    return ent


G4_CFGS = (
    (2, 8, 384, 2),
    (1, 16, 512, 1),
    (2, 16, 384, 1),
)
if not (all(c[0] * c[2] <= UCCAP for c in G4_CFGS)):
    raise AssertionError(
        "the gate stages at most gh * gcap rows of the per-tile UCCAP list ``ucc``"
    )
_G4SEL = 0
GS_N = (
    1024
    if _CANON_GSW == 17
    else (512 if _CANON_GSW in (16, 18) else (350 if _CANON_GSW == 21 else 352))
)
GS_HP = 4 if _CANON_GSW == 21 else (2 if _CANON_GSW == 20 else 1)
GS_WARPS = (
    12
    if _CANON_GSW == 21
    else (16 if _CANON_GSW == 17 else (8 if _CANON_GSW in (18, 20) else _CANON_GSW))
)
GS_THREADS = 32 * GS_WARPS
GS_GROUPS = HL_ // GS_HP
GS_COPY_THREADS = (GS_WARPS // GS_HP) * 32
if not (HL_ % GS_HP == 0 and GS_WARPS % GS_HP == 0):
    raise AssertionError()


def _gate_dot_hn(src, off0, hstride, gq4, ya, yb, shl, sl, acc, gh):
    gqw = cute.make_tensor(
        cute.recast_ptr(gq4.iterator, dtype=Int32), cute.make_layout((4, 8, gh), stride=(1, 4, 32))
    )
    kf = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    k16 = cute.recast_tensor(kf, cutlass.BFloat16)
    gf = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    g16 = cute.recast_tensor(gf, cutlass.BFloat16)
    px = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    py = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    acc.fill(0.0)
    for m in range(4):
        px.fill(0.0)
        py.fill(0.0)
        for qq in range(2):
            q = 2 * m + qq
            for hp in range(gh):
                gkw = cute.make_tensor(
                    cute.recast_ptr(
                        src.iterator + cute.assume(off0 + hp * hstride, divby=8), dtype=Int32
                    ),
                    cute.make_layout((4, 8), stride=(1, 4)),
                )
                kf.store(gkw[None, sl ^ Int32(q)].load())
                gf.store(gqw[None, sl ^ Int32(q), hp].load())
                for e in range(4):
                    y0 = ya[2 * e]
                    y1 = ya[2 * e + 1]
                    if qq == 1:
                        y0 = yb[2 * e]
                        y1 = yb[2 * e + 1]
                    tl = cute.math.fma(g16[2 * e].to(Float32), k16[2 * e].to(Float32), Float32(0.0))
                    th = cute.math.fma(
                        g16[2 * e + 1].to(Float32), k16[2 * e + 1].to(Float32), Float32(0.0)
                    )
                    px[hp], py[hp] = cute.arch.fma_packed_f32x2(
                        (tl, th), (y0, y1), (px[hp], py[hp])
                    )
        for hp in range(gh):
            acc[hp] = acc[hp] + shl[m] * (px[hp] + py[hp])


@cute.jit
def _gate_rows_hn(
    mGk: cute.Tensor,
    mCnt: cute.Tensor,
    mWD: cute.Tensor,
    mWX: cute.Tensor,
    mWLW: cute.Tensor,
    mWLP: cute.Tensor,
    mWU: cute.Tensor,
    uc_r: cute.Tensor,
    sGk: cute.Tensor,
    sGq: cute.Tensor,
    sOrd: cute.Tensor,
    N: Int32,
    r0: Int32,
    nloc: Int32,
    h0: Int32,
    bN64: Int64,
    gk_b0: Int64,
    gk_sH: Int64,
    gk_sN: Int64,
    U: Int32,
    sw: Float32,
    sinv: Float32,
    wid: Int32,
    lane: Int32,
    ws0: Int64,
    slot: Int32,
    mParams: cute.Tensor,
    gbw: cutlass.Constexpr[int],
    gh: cutlass.Constexpr[int],
    gcap: cutlass.Constexpr[int],
    staged: cutlass.Constexpr,
    gqh: cutlass.Constexpr[int],
    hq: Int32,
):
    cm_c0 = mParams[0]
    cm_dl = mParams[CM_DELTA_IDX]
    cm_rdl = cute.arch.rcp_approx(cm_dl)
    cm_tb0 = Float32(1.0) - cm_c0 * cm_rdl
    cm_hx = Int64(cute.size(mWX)) // Int64(2)
    cm_own = h0 == Int32(0)
    tkr = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    tsr = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    cmT = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    sr = lane // 8
    sl = lane % 8
    swp = (sl & Int32(1)) != Int32(0)
    slh = sl >> 1
    ngl = (nloc + 3) // 4
    ya = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    yb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    shl = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    acc = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    cw = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    sv = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    ngw = (ngl + gbw - 1) // gbw
    ent0 = sOrd[0]
    ent_n = _gate_bf_row(sOrd, Int32(0), wid, sr, nloc, r0, N, gbw)
    i_n = N
    if ent_n >= 0:
        i_n = r0 + (ent_n & Int32(TM - 1))
    ent_use = ent_n if ent_n >= 0 else ent0
    ic_n = r0 + (ent_use & Int32(TM - 1))
    gi_n = bN64 + ic_n - ws0
    craw_n = ent_use >> 6
    ksl_n = sl
    if (craw_n & Int32(0xFFFFF)) < Int32(8):
        ksl_n = cute.math.min(sl, (craw_n & Int32(0xFFFFF)) - 1)
    jn_n = mWU[gi_n * slot + ksl_n]
    xn_n = mWX[gi_n * slot + ksl_n]
    rvn_n = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    rvn_n.store(
        cute.make_tensor(
            mWD.iterator + cute.assume((gi_n * slot + ksl_n) * 4, divby=4), cute.make_layout(4)
        ).load()
    )
    rvn = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for gg in cutlass.range(ngw, unroll=1):
        i = i_n
        craw = craw_n
        jn = jn_n
        xn = xn_n
        rvn.store(rvn_n.load())
        if gg + 1 < ngw:
            ent_n = _gate_bf_row(sOrd, gg + 1, wid, sr, nloc, r0, N, gbw)
            i_n = N
            if ent_n >= 0:
                i_n = r0 + (ent_n & Int32(TM - 1))
            ent_use = ent_n if ent_n >= 0 else ent0
            ic_n = r0 + (ent_use & Int32(TM - 1))
            gi_n = bN64 + ic_n - ws0
            craw_n = ent_use >> 6
            ksl_n = sl
            if (craw_n & Int32(0xFFFFF)) < Int32(8):
                ksl_n = cute.math.min(sl, (craw_n & Int32(0xFFFFF)) - 1)
            jn_n = mWU[gi_n * slot + ksl_n]
            xn_n = mWX[gi_n * slot + ksl_n]
            rvn_n.store(
                cute.make_tensor(
                    mWD.iterator + cute.assume((gi_n * slot + ksl_n) * 4, divby=4),
                    cute.make_layout(4),
                ).load()
            )
        il = i - r0
        cnt = Int32(0)
        nmono = Int32(0)
        if i < N:
            cnt = craw & Int32(0xFFFFF)
            nmono = (craw >> 21) & Int32(1)
        ic = i if i < N else r0
        ilc = cute.math.max(cute.math.min(il, Int32(TM - 1)), Int32(0))
        gi = bN64 + ic - ws0
        npass = _warp_max_i32((cnt + 7) // 8)
        gq4 = cute.make_tensor(
            sGq.iterator + cute.assume(ilc * (gqh * NB_) + hq * NB_, divby=NB_),
            cute.make_layout(gh * NB_),
        )
        wj_r = cute.make_tensor(mWU.iterator + gi * slot, cute.make_layout(slot))
        wx_r = cute.make_tensor(mWX.iterator + gi * slot, cute.make_layout(slot))
        wd_r = cute.make_tensor(
            mWD.iterator + cute.assume(gi * (slot * 4), divby=4),
            cute.make_layout((4, slot), stride=(1, 4)),
        )
        lwb = gi * (slot * HL_) + Int64(h0) * Int64(slot)
        wt_g = cute.make_tensor(mWX.iterator + (cm_hx + gi * slot), cute.make_layout(slot))
        cj = Int32(-1)
        cw.fill(0.0)
        cmT.fill(0.0)
        jn2 = Int32(0)
        if sl + 8 < cnt:
            jn2 = wj_r[sl + 8]
        for p in cutlass.range(npass, unroll=1):
            k = 8 * p + sl
            j = jn
            xlog = xn
            rv = rvn.load()
            jn = jn2
            if k + 16 < cnt:
                jn2 = wj_r[k + 16]
            if k + 8 < cnt:
                xn = wx_r[k + 8]
                rvn.store(wd_r[None, k + 8].load())
            jprev = cute.arch.shuffle_sync_up(j, offset=1)
            if sl == 0:
                jprev = cj
            hd0 = Int32(0)
            if jprev != j:
                hd0 = Int32(1)
            jnext = cute.arch.shuffle_sync_down(j, offset=1)
            jn0 = cute.arch.shuffle_sync(jn, (lane // 8) * 8)
            if sl == 7:
                jnext = jn0
            rend = (k == cnt - 1) | (jnext != j)
            scond = (k >= cnt) | ((hd0 != 0) & rend)
            single = cute.arch.vote_all_sync(scond)
            sgb = (cute.arch.vote_ballot_sync(scond) >> (sr * 8)) & Int32(0xFF)
            gsingle = sgb == Int32(0xFF)
            sv.fill(0.0)
            tkr[0] = Float32(0.0)
            if k < cnt:
                d = rv[3]
                tkr[0] = cut_taper2(d, cm_rdl, cm_tb0)
                rdd = cute.arch.rcp_approx(cute.arch.fmax(d, Float32(1e-6)))
                ux = -rv[0] * rdd
                uy = -rv[1] * rdd
                uz = -rv[2] * rdd
                x2 = ux * ux
                y2 = uy * uy
                z2 = uz * uz
                sh = (
                    Float32(1.0),
                    ux,
                    uy,
                    uz,
                    ux * uy,
                    uy * uz,
                    Float32(2.0) * z2 - x2 - y2,
                    ux * uz,
                    x2 - y2,
                    uy * (Float32(3.0) * x2 - y2),
                    ux * uy * uz,
                    uy * (Float32(4.0) * z2 - x2 - y2),
                    uz * (Float32(2.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2),
                    ux * (Float32(4.0) * z2 - x2 - y2),
                    uz * (x2 - y2),
                    ux * (x2 - Float32(3.0) * y2),
                )
                for e in cutlass.range_constexpr(8):
                    ya[e] = _sel(swp, sh[8 + e], sh[e])
                    yb[e] = _sel(swp, sh[e], sh[8 + e])
                for m in cutlass.range_constexpr(4):
                    cen = sw * (Float32(0.5) + (Int32(m) ^ slh).to(Float32))
                    zr = (d - cen) * sinv
                    shl[m] = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, fastmath=True)
                if const_expr(staged):
                    _gate_dot_hn(sGk, j * NB_, gcap * NB_, gq4, ya, yb, shl, sl, acc, gh)
                else:
                    jg = j
                    if U >= 0:
                        jg = uc_r[j // CW] * CW + (j & Int32(CW - 1))
                    _gate_dot_hn(
                        mGk, gk_b0 + Int64(jg) * gk_sN, gk_sH, gq4, ya, yb, shl, sl, acc, gh
                    )
                for hp in cutlass.range_constexpr(gh):
                    sgate = gate_soft(acc[hp])
                    lw = xlog + tkr[0] * sgate
                    mWLW[lwb + Int64(hp * slot + k)] = lw
                    if gsingle:
                        sv[hp] = lw
                    else:
                        sv[hp] = cute.math.exp2(lw * Float32(LOG2E), fastmath=True)
            if single:
                if k < cnt:
                    for hp in cutlass.range_constexpr(gh):
                        mWLP[lwb + Int64(hp * slot + k)] = sv[hp] * Float32(LOG2E)
                    if cm_own:
                        wt_g[k] = tkr[0]
                cw.fill(0.0)
                cmT.fill(0.0)
            else:
                if cm_own:
                    tsc = tkr[0]
                    hdt = hd0
                    for o in cutlass.range_constexpr(3):
                        hdtp = cute.arch.shuffle_sync_up(hdt, offset=1 << o)
                        tsp = cute.arch.shuffle_sync_up(tsc, offset=1 << o)
                        if (sl >= (1 << o)) & (hdt == 0):
                            tsc = cute.arch.fmax(tsc, tsp)
                        if sl >= (1 << o):
                            hdt = hdt | hdtp
                    if hdt == 0:
                        tsc = cute.arch.fmax(tsc, cmT[0])
                    cmT[0] = cute.arch.shuffle_sync(tsc, (lane // 8) * 8 + 7)
                    if k < cnt:
                        wt_g[k] = tsc
                hd = hd0
                for o in cutlass.range_constexpr(3):
                    hdp = cute.arch.shuffle_sync_up(hd, offset=1 << o)
                    for hp in cutlass.range_constexpr(gh):
                        svp = cute.arch.shuffle_sync_up(sv[hp], offset=1 << o)
                        if (sl >= (1 << o)) & (hd == 0):
                            sv[hp] = sv[hp] + svp
                    if sl >= (1 << o):
                        hd = hd | hdp
                for hp in cutlass.range_constexpr(gh):
                    if hd == 0:
                        sv[hp] = sv[hp] + cw[hp]
                    if k < cnt:
                        lp = Float32(float("nan"))
                        if rend:
                            lp = cute.math.log2(sv[hp], fastmath=True)
                        if gsingle:
                            lp = sv[hp] * Float32(LOG2E)
                        mWLP[lwb + Int64(hp * slot + k)] = lp
                    cw[hp] = cute.arch.shuffle_sync(sv[hp], (lane // 8) * 8 + 7)
            cj = cute.arch.shuffle_sync(j, (lane // 8) * 8 + 7)
        cute.arch.sync_warp()
        if nmono != 0:
            for kk in cutlass.range((cnt - sl + 7) // 8, unroll=1):
                k = sl + 8 * kk
                jk = wj_r[k]
                first = Int32(1)
                sv.fill(0.0)
                tsr[0] = Float32(0.0)
                for k2 in cutlass.range(cnt, unroll=1):
                    if wj_r[k2] == jk:
                        if k2 < k:
                            first = Int32(0)
                        if cm_own:
                            tsr[0] = cute.arch.fmax(tsr[0], cut_taper2(wd_r[3, k2], cm_rdl, cm_tb0))
                        for hp in cutlass.range_constexpr(gh):
                            sv[hp] = sv[hp] + cute.math.exp2(
                                mWLW[lwb + Int64(hp * slot + k2)].to(Float32) * Float32(LOG2E),
                                fastmath=True,
                            )
                for hp in cutlass.range_constexpr(gh):
                    lp = Float32(float("nan"))
                    if first != 0:
                        lp = cute.math.log2(sv[hp], fastmath=True)
                    mWLP[lwb + Int64(hp * slot + k)] = lp
                if cm_own & (first != 0):
                    wt_g[k] = tsr[0]


@cute.kernel
def _gate_hn_kernel(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mCnt: cute.Tensor,
    mWD: cute.Tensor,
    mWX: cute.Tensor,
    mWLW: cute.Tensor,
    mWLP: cute.Tensor,
    mWU: cute.Tensor,
    mUC: cute.Tensor,
    mTI: cute.Tensor,
    mWJ: cute.Tensor,
    mUCC: cute.Tensor,
    mParams: cute.Tensor,
    N: Int32,
    NQT: Int32,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    sw: Float32,
    sinv: Float32,
    hfast: Int32,
    qt0: Int32,
    nqc: Int32,
    ws0: Int64,
    slot: Int32,
    mode: Int32,
    Nc: Int32,
    gh: cutlass.Constexpr[int],
    gbw: cutlass.Constexpr[int],
    gcap: cutlass.Constexpr[int],
    etrig: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    b0, b1, _ = cute.arch.block_idx()
    if const_expr(etrig):
        cute.arch.griddepcontrol_launch_dependents()
    bx = b0
    hg = b1
    if hfast != 0:
        bx = b1
        hg = b0
    tl = qt0 + (nqc - 1 - bx)
    b = tl // NQT
    qt = tl - b * NQT
    r0 = qt * TM
    h0 = hg * gh
    wid = tidx // 32
    lane = tidx % 32
    nthr = 32 * gbw
    atom_g2s = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    smem = cutlass.utils.SmemAllocator()
    sGk = smem.allocate_tensor(
        cutlass.BFloat16, cute.make_layout(gh * gcap * NB_), byte_alignment=128
    )
    sGq = smem.allocate_tensor(
        cutlass.BFloat16, cute.make_layout(TM * gh * NB_), byte_alignment=128
    )
    sHist = smem.allocate_tensor(Int32, cute.make_layout(GBK), byte_alignment=16)
    sOrd = smem.allocate_tensor(Int32, cute.make_layout(TM), byte_alignment=16)
    sAct = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)
    bN64 = Int64(b) * Int64(N)
    gq_b0 = Int64(b) * gq_sP + Int64(h0) * gq_sH
    gk_b0 = Int64(b) * gk_sP + Int64(h0) * gk_sH
    cnt_b = cute.make_tensor(mCnt.iterator + bN64, cute.make_layout(N))
    nloc = cute.math.max(cute.math.min(Int32(TM), N - r0), Int32(0))
    if tidx < GBK:
        sHist[tidx] = Int32(0)
    pre = Boolean(True)
    if mode != 0:
        pre = mTI[Int64(b * NQT + qt) * TI_W + 7] == mode
    if pre:
        for it in cutlass.range((TM * gh * 8 + nthr - 1) // nthr, unroll=2):
            c = it * nthr + tidx
            rl = c // (gh * 8)
            rem = c - rl * (gh * 8)
            hp = rem // 8
            q = rem - hp * 8
            if (rl < nloc) & pre:
                srcq = cute.make_tensor(
                    mGq.iterator
                    + cute.assume(
                        gq_b0 + Int64(hp) * gq_sH + Int64(r0 + rl) * gq_sN + Int64(q * 8), divby=8
                    ),
                    cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                )
                dstq = cute.make_tensor(
                    sGq.iterator + cute.assume(c * 8, divby=8),
                    cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                )
                cute.copy(atom_g2s, srcq, dstq)
        cute.arch.cp_async_commit_group()
        cute.arch.griddepcontrol_wait()
        if const_expr(not etrig):
            cute.arch.griddepcontrol_launch_dependents()
        tile64 = Int64(b * NQT + qt)
        U = mTI[tile64 * TI_W + 3]
        mine = mTI[tile64 * TI_W + 7] == mode
        craw_s = Int32(0)
        ci_s = Int32(0)
        if (tidx < nloc) & mine:
            craw_s = cnt_b[r0 + tidx]
            ci_s = craw_s & Int32(0xFFFFF)
        uc_r = cute.make_tensor(mUC.iterator + tile64 * UCAP, cute.make_layout(UCAP))
        ucc_r = cute.make_tensor(mUCC.iterator + tile64 * UCCAP, cute.make_layout(UCCAP))
        Ucq = mTI[tile64 * TI_W + 8]
        useu = (U >= 0) & (Ucq < 0)
        Us = Ucq
        if useu:
            Us = U
        staged = (Us >= 0) & (Us <= Int32(gcap)) & mine
        if staged:
            npr = nthr // (gh * 8)
            assert nthr % (gh * 8) == 0  # noqa: S101
            ur0 = tidx // (gh * 8)
            rem0 = tidx - ur0 * (gh * 8)
            hp0 = rem0 // 8
            q0 = rem0 - hp0 * 8
            src0 = gk_b0 + Int64(hp0) * gk_sH + Int64(q0 * 8)
            dst0 = (hp0 * gcap + ur0) * NB_ + q0 * 8
            urmax = cute.math.max(Us - 1, Int32(0))
            NIT = (gcap + npr - 1) // npr
            jrv = cute.make_rmem_tensor(cute.make_layout(NIT), Int32)
            for it in cutlass.range_constexpr(NIT):
                urv = cute.math.min(ur0 + it * npr, urmax)
                jcv = Int32(0)
                if Int32(it * npr) < Us:
                    if useu:
                        jcv = cute.math.min(uc_r[urv // CW] * CW + (urv & Int32(CW - 1)), Nc - 1)
                    else:
                        jcv = ucc_r[urv]
                jrv[it] = jcv
            for it in cutlass.range_constexpr(NIT):
                if (Int32(it * npr) < Us) & (ur0 + it * npr < Us):
                    srck = cute.make_tensor(
                        mGk.iterator + cute.assume(src0 + Int64(jrv[it]) * gk_sN, divby=8),
                        cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                    )
                    dstk = cute.make_tensor(
                        sGk.iterator + cute.assume(dst0 + it * npr * NB_, divby=8),
                        cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                    )
                    cute.copy(atom_g2s, srck, dstk)
        cute.arch.cp_async_commit_group()
        bk_s = Int32(GBK - 1) - cute.math.min(ci_s, Int32(GBK - 1))
        cute.arch.barrier()
        if (tidx < nloc) & (ci_s > 0):
            cute.arch.atomic_add(sHist.iterator + bk_s, Int32(1))
        cute.arch.barrier()
        if wid == 0:
            hv = cute.make_rmem_tensor(cute.make_layout(GBK // 32), Int32)
            tot = Int32(0)
            for e in cutlass.range_constexpr(GBK // 32):
                hv[e] = sHist[lane * (GBK // 32) + e]
                tot = tot + hv[e]
            incl = tot
            for o in cutlass.range_constexpr(5):
                nb = cute.arch.shuffle_sync_up(incl, offset=1 << o)
                if lane >= (1 << o):
                    incl = incl + nb
            run_ = incl - tot
            for e in cutlass.range_constexpr(GBK // 32):
                sHist[lane * (GBK // 32) + e] = run_
                run_ = run_ + hv[e]
            if lane == 31:
                sAct[0] = incl
        cute.arch.barrier()
        if (tidx < nloc) & (ci_s > 0):
            pos = cute.arch.atomic_add(sHist.iterator + bk_s, Int32(1))
            sOrd[pos] = (craw_s << 6) | tidx
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        nactive = sAct[0]
        if nactive > 0:
            if staged:
                _gate_rows_hn(
                    mGk,
                    mCnt,
                    mWD,
                    mWX,
                    mWLW,
                    mWLP,
                    mWJ,
                    uc_r,
                    sGk,
                    sGq,
                    sOrd,
                    N,
                    r0,
                    nactive,
                    h0,
                    bN64,
                    gk_b0,
                    gk_sH,
                    gk_sN,
                    U,
                    sw,
                    sinv,
                    wid,
                    lane,
                    ws0,
                    slot,
                    mParams,
                    gbw,
                    gh,
                    gcap,
                    True,
                    gh,
                    Int32(0),
                )
        if not staged:
            big = (Us > Int32(gcap)) & (Us <= Int32(gh * gcap)) & mine
            for hh in cutlass.range(gh, unroll=1):
                if big:
                    npb = nthr // 8
                    ub0 = tidx // 8
                    qb0 = tidx - ub0 * 8
                    srcb0 = gk_b0 + Int64(hh) * gk_sH + Int64(qb0 * 8)
                    ubmax = cute.math.max(Us - 1, Int32(0))
                    NITB = (gh * gcap + npb - 1) // npb
                    jrb = cute.make_rmem_tensor(cute.make_layout(NITB), Int32)
                    for it in cutlass.range_constexpr(NITB):
                        urb = cute.math.min(ub0 + it * npb, ubmax)
                        jcb = Int32(0)
                        if Int32(it * npb) < Us:
                            if useu:
                                jcb = cute.math.min(
                                    uc_r[urb // CW] * CW + (urb & Int32(CW - 1)), Nc - 1
                                )
                            else:
                                jcb = ucc_r[urb]
                        jrb[it] = jcb
                    for it in cutlass.range_constexpr(NITB):
                        if ub0 + it * npb < Us:
                            srck = cute.make_tensor(
                                mGk.iterator + cute.assume(srcb0 + Int64(jrb[it]) * gk_sN, divby=8),
                                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                            )
                            dstk = cute.make_tensor(
                                sGk.iterator + cute.assume(tidx * 8 + it * nthr * 8, divby=8),
                                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
                            )
                            cute.copy(atom_g2s, srck, dstk)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                if nactive > 0:
                    if big:
                        _gate_rows_hn(
                            mGk,
                            mCnt,
                            mWD,
                            mWX,
                            mWLW,
                            mWLP,
                            mWJ,
                            uc_r,
                            sGk,
                            sGq,
                            sOrd,
                            N,
                            r0,
                            nactive,
                            h0 + hh,
                            bN64,
                            gk_b0 + Int64(hh) * gk_sH,
                            gk_sH,
                            gk_sN,
                            U,
                            sw,
                            sinv,
                            wid,
                            lane,
                            ws0,
                            slot,
                            mParams,
                            gbw,
                            1,
                            gh * gcap,
                            True,
                            gh,
                            hh,
                        )
                    else:
                        _gate_rows_hn(
                            mGk,
                            mCnt,
                            mWD,
                            mWX,
                            mWLW,
                            mWLP,
                            mWU,
                            uc_r,
                            sGk,
                            sGq,
                            sOrd,
                            N,
                            r0,
                            nactive,
                            h0 + hh,
                            bN64,
                            gk_b0 + Int64(hh) * gk_sH,
                            gk_sH,
                            gk_sN,
                            U,
                            sw,
                            sinv,
                            wid,
                            lane,
                            ws0,
                            slot,
                            mParams,
                            gbw,
                            1,
                            gh * gcap,
                            False,
                            gh,
                            hh,
                        )
                cute.arch.barrier()
    cute.arch.griddepcontrol_wait()


@cute.kernel
def _gate_full_smem_kernel(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mCnt: cute.Tensor,
    mWJ: cute.Tensor,
    mWD: cute.Tensor,
    mWX: cute.Tensor,
    mWLW: cute.Tensor,
    mWLP: cute.Tensor,
    mParams: cute.Tensor,
    N: Int32,
    grs: Int32,
    sw: Float32,
    sinv: Float32,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    slot: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    hg, bx, _ = cute.arch.block_idx()
    b = bx // grs
    rs = bx - b * grs
    h0 = hg * GS_HP
    wid = tidx // 32
    lane = tidx % 32
    sr = lane // 8
    sl = lane % 8
    smem = cutlass.utils.SmemAllocator()
    sGk = smem.allocate_tensor(
        cutlass.BFloat16, cute.make_layout(GS_HP * GS_N * NB_), byte_alignment=128
    )
    sGq = smem.allocate_tensor(
        cutlass.BFloat16, cute.make_layout(2 * GS_WARPS * 4 * GS_HP * NB_), byte_alignment=128
    )
    sHist = smem.allocate_tensor(Int32, cute.make_layout(GBK), byte_alignment=16)
    sOrd = smem.allocate_tensor(Int32, cute.make_layout(GS_N), byte_alignment=16)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(GS_N), byte_alignment=16)
    sAct = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)
    bN64 = Int64(b) * Int64(N)
    atom_g = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    hp_copy = wid % GS_HP
    wr_copy = wid // GS_HP
    nrc = N * (NB_ // 8)
    for it in cutlass.range((nrc + GS_COPY_THREADS - 1) // GS_COPY_THREADS, unroll=2):
        rem = it * GS_COPY_THREADS + wr_copy * 32 + lane
        if rem < nrc:
            j = rem // (NB_ // 8)
            q8 = rem - j * (NB_ // 8)
            off = Int64(b) * gk_sP + Int64(h0 + hp_copy) * gk_sH + Int64(j) * gk_sN + Int64(q8 * 8)
            src = cute.make_tensor(mGk.iterator + cute.assume(off, divby=8), cute.make_layout(8))
            dst = cute.make_tensor(
                sGk.iterator + cute.assume((hp_copy * GS_N + j) * NB_ + q8 * 8, divby=8),
                cute.make_layout(8),
            )
            cute.copy(atom_g, src, dst)
    cute.arch.cp_async_commit_group()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    nloc = (N - rs + grs - 1) // grs
    if tidx < GBK:
        sHist[tidx] = Int32(0)
    cute.arch.barrier()
    for it in cutlass.range((nloc + GS_THREADS - 1) // GS_THREADS, unroll=1):
        il = it * GS_THREADS + tidx
        if il < nloc:
            i = rs + il * grs
            craw = mCnt[bN64 + i]
            sCnt[il] = craw
            ci = craw & Int32(0xFFFFF)
            if ci > 0:
                bk = Int32(GBK - 1) - cute.math.min(ci, Int32(GBK - 1))
                cute.arch.atomic_add(sHist.iterator + bk, Int32(1))
    cute.arch.barrier()
    if wid == 0:
        hv = cute.make_rmem_tensor(cute.make_layout(GBK // 32), Int32)
        tot = Int32(0)
        for e in cutlass.range_constexpr(GBK // 32):
            hv[e] = sHist[lane * (GBK // 32) + e]
            tot = tot + hv[e]
        incl = tot
        for oo in cutlass.range_constexpr(5):
            nb = cute.arch.shuffle_sync_up(incl, offset=1 << oo)
            if lane >= (1 << oo):
                incl = incl + nb
        run_ = incl - tot
        for e in cutlass.range_constexpr(GBK // 32):
            sHist[lane * (GBK // 32) + e] = run_
            run_ = run_ + hv[e]
        if lane == 31:
            sAct[0] = incl
    cute.arch.barrier()
    for it in cutlass.range((nloc + GS_THREADS - 1) // GS_THREADS, unroll=1):
        il = it * GS_THREADS + tidx
        if il < nloc:
            ci = sCnt[il] & Int32(0xFFFFF)
            if ci > 0:
                bk = Int32(GBK - 1) - cute.math.min(ci, Int32(GBK - 1))
                pos = cute.arch.atomic_add(sHist.iterator + bk, Int32(1))
                sOrd[pos] = il
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()
    nactive = sAct[0]
    ngl = (nactive + 3) // 4
    ngg = (ngl + GS_WARPS - 1) // GS_WARPS
    pidx0 = wid * 4 + sr
    ic0 = N - 1
    if pidx0 < nactive:
        ic0 = rs + sOrd[pidx0] * grs
    gq_row0 = Int64(b) * gq_sP + Int64(h0) * gq_sH + Int64(sl * 8)
    for hp in cutlass.range_constexpr(GS_HP):
        offq = gq_row0 + Int64(hp) * gq_sH + Int64(ic0) * gq_sN
        srcq = cute.make_tensor(mGq.iterator + cute.assume(offq, divby=8), cute.make_layout(8))
        dstq = cute.make_tensor(
            sGq.iterator + cute.assume(((wid * 4 + sr) * GS_HP + hp) * NB_ + sl * 8, divby=8),
            cute.make_layout(8),
        )
        cute.copy(atom_g, srcq, dstq)
    cute.arch.cp_async_commit_group()
    swp = (sl & Int32(1)) != Int32(0)
    slh = sl >> 1
    ya = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    yb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    shl = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    acc = cute.make_rmem_tensor(cute.make_layout(GS_HP), Float32)
    cw = cute.make_rmem_tensor(cute.make_layout(GS_HP), Float32)
    sv = cute.make_rmem_tensor(cute.make_layout(GS_HP), Float32)
    cm_c0 = mParams[0]
    cm_dl = mParams[CM_DELTA_IDX]
    cm_rdl = cute.arch.rcp_approx(cm_dl)
    cm_tb0 = Float32(1.0) - cm_c0 * cm_rdl
    cm_hx = Int64(cute.size(mWX)) // Int64(2)
    cm_own = h0 == Int32(0)
    tkr = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    tsr = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    cmT = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    for gg in cutlass.range(ngg, unroll=1):
        wsn = wid
        if (gg & Int32(1)) != Int32(0):
            wsn = Int32(GS_WARPS - 1) - wid
        pidx = (wsn + gg * GS_WARPS) * 4 + sr
        i = N
        craw = Int32(0)
        if pidx < nactive:
            il = sOrd[pidx]
            i = rs + il * grs
            craw = sCnt[il]
        ic = i if i < N else N - 1
        cnt = craw & Int32(0xFFFFF)
        nmono = (craw >> 21) & Int32(1)
        gi = bN64 + ic
        wj_r = cute.make_tensor(mWJ.iterator + gi * slot, cute.make_layout(slot))
        wx_r = cute.make_tensor(mWX.iterator + gi * slot, cute.make_layout(slot))
        wd_r = cute.make_tensor(
            mWD.iterator + cute.assume(gi * (slot * 4), divby=4),
            cute.make_layout((4, slot), stride=(1, 4)),
        )
        jn = Int32(0)
        jn2 = Int32(0)
        xn = Float32(0.0)
        rvn = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rvn.fill(0.0)
        if sl < cnt:
            jn = wj_r[sl]
            xn = wx_r[sl]
            rvn.store(wd_r[None, sl].load())
        if sl + 8 < cnt:
            jn2 = wj_r[sl + 8]
        ggn = gg + 1
        wsn_n = wid
        if (ggn & Int32(1)) != Int32(0):
            wsn_n = Int32(GS_WARPS - 1) - wid
        pidx_n = (wsn_n + ggn * GS_WARPS) * 4 + sr
        ic_n = N - 1
        if pidx_n < nactive:
            ic_n = rs + sOrd[pidx_n] * grs
        if ggn < ngg:
            for hp in cutlass.range_constexpr(GS_HP):
                offq_n = gq_row0 + Int64(hp) * gq_sH + Int64(ic_n) * gq_sN
                srcq_n = cute.make_tensor(
                    mGq.iterator + cute.assume(offq_n, divby=8), cute.make_layout(8)
                )
                dstq_n = cute.make_tensor(
                    sGq.iterator
                    + cute.assume(
                        (((ggn & Int32(1)) * (GS_WARPS * 4) + wid * 4 + sr) * GS_HP + hp) * NB_
                        + sl * 8,
                        divby=8,
                    ),
                    cute.make_layout(8),
                )
                cute.copy(atom_g, srcq_n, dstq_n)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        gq4 = cute.make_tensor(
            sGq.iterator
            + cute.assume(
                ((gg & Int32(1)) * (GS_WARPS * 4) + wid * 4 + sr) * GS_HP * NB_, divby=NB_
            ),
            cute.make_layout((8, 8, GS_HP), stride=(1, 8, 64)),
        )
        lwb = gi * (slot * HL_) + Int64(h0) * Int64(slot)
        wt_g = cute.make_tensor(mWX.iterator + (cm_hx + gi * slot), cute.make_layout(slot))
        npass = _warp_max_i32((cnt + 7) // 8)
        cj = Int32(-1)
        cw.fill(0.0)
        cmT.fill(0.0)
        for pp in cutlass.range(npass, unroll=1):
            k = 8 * pp + sl
            j = jn
            xlog = xn
            rv = rvn.load()
            jn = jn2
            if k + 16 < cnt:
                jn2 = wj_r[k + 16]
            if k + 8 < cnt:
                xn = wx_r[k + 8]
                rvn.store(wd_r[None, k + 8].load())
            jprev = cute.arch.shuffle_sync_up(j, offset=1)
            if sl == 0:
                jprev = cj
            hd0 = Int32(1) if jprev != j else Int32(0)
            jnext = cute.arch.shuffle_sync_down(j, offset=1)
            jn0 = cute.arch.shuffle_sync(jn, (lane // 8) * 8)
            if sl == 7:
                jnext = jn0
            rend = (k == cnt - 1) | (jnext != j)
            scond = (k >= cnt) | ((hd0 != 0) & rend)
            single = cute.arch.vote_all_sync(scond)
            sgb = (cute.arch.vote_ballot_sync(scond) >> (sr * 8)) & Int32(0xFF)
            gsingle = sgb == Int32(0xFF)
            sv.fill(0.0)
            tkr[0] = Float32(0.0)
            if k < cnt:
                d = rv[3]
                tkr[0] = cut_taper2(d, cm_rdl, cm_tb0)
                rdd = cute.arch.rcp_approx(cute.arch.fmax(d, Float32(1e-6)))
                ux = -rv[0] * rdd
                uy = -rv[1] * rdd
                uz = -rv[2] * rdd
                x2, y2, z2 = ux * ux, uy * uy, uz * uz
                sh = (
                    Float32(1.0),
                    ux,
                    uy,
                    uz,
                    ux * uy,
                    uy * uz,
                    Float32(2.0) * z2 - x2 - y2,
                    ux * uz,
                    x2 - y2,
                    uy * (Float32(3.0) * x2 - y2),
                    ux * uy * uz,
                    uy * (Float32(4.0) * z2 - x2 - y2),
                    uz * (Float32(2.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2),
                    ux * (Float32(4.0) * z2 - x2 - y2),
                    uz * (x2 - y2),
                    ux * (x2 - Float32(3.0) * y2),
                )
                for e in cutlass.range_constexpr(8):
                    ya[e] = _sel(swp, sh[8 + e], sh[e])
                    yb[e] = _sel(swp, sh[e], sh[8 + e])
                for mm in cutlass.range_constexpr(4):
                    cen = sw * (Float32(0.5) + (Int32(mm) ^ slh).to(Float32))
                    zr = (d - cen) * sinv
                    shl[mm] = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, fastmath=True)
                _gate_dot_hn(sGk, j * NB_, GS_N * NB_, gq4, ya, yb, shl, sl, acc, GS_HP)
                for hp in cutlass.range_constexpr(GS_HP):
                    sgate = gate_soft(acc[hp])
                    lw = xlog + tkr[0] * sgate
                    mWLW[lwb + Int64(hp * slot + k)] = lw
                    if gsingle:
                        sv[hp] = lw
                    else:
                        sv[hp] = cute.math.exp2(lw * Float32(LOG2E), fastmath=True)
            if single:
                if k < cnt:
                    for hp in cutlass.range_constexpr(GS_HP):
                        mWLP[lwb + Int64(hp * slot + k)] = sv[hp] * Float32(LOG2E)
                    if cm_own:
                        wt_g[k] = tkr[0]
                cw.fill(0.0)
                cmT.fill(0.0)
            else:
                if cm_own:
                    tsc = tkr[0]
                    hdt = hd0
                    for oo in cutlass.range_constexpr(3):
                        hdtp = cute.arch.shuffle_sync_up(hdt, offset=1 << oo)
                        tsp = cute.arch.shuffle_sync_up(tsc, offset=1 << oo)
                        if (sl >= (1 << oo)) & (hdt == 0):
                            tsc = cute.arch.fmax(tsc, tsp)
                        if sl >= (1 << oo):
                            hdt = hdt | hdtp
                    if hdt == 0:
                        tsc = cute.arch.fmax(tsc, cmT[0])
                    cmT[0] = cute.arch.shuffle_sync(tsc, (lane // 8) * 8 + 7)
                    if k < cnt:
                        wt_g[k] = tsc
                hd = hd0
                for oo in cutlass.range_constexpr(3):
                    hdp = cute.arch.shuffle_sync_up(hd, offset=1 << oo)
                    for hp in cutlass.range_constexpr(GS_HP):
                        svp = cute.arch.shuffle_sync_up(sv[hp], offset=1 << oo)
                        if (sl >= (1 << oo)) & (hd == 0):
                            sv[hp] = sv[hp] + svp
                    if sl >= (1 << oo):
                        hd = hd | hdp
                for hp in cutlass.range_constexpr(GS_HP):
                    if hd == 0:
                        sv[hp] = sv[hp] + cw[hp]
                    if k < cnt:
                        lp = Float32(float("nan"))
                        if rend:
                            lp = cute.math.log2(sv[hp], fastmath=True)
                        if gsingle:
                            lp = sv[hp] * Float32(LOG2E)
                        mWLP[lwb + Int64(hp * slot + k)] = lp
                    cw[hp] = cute.arch.shuffle_sync(sv[hp], (lane // 8) * 8 + 7)
            cj = cute.arch.shuffle_sync(j, (lane // 8) * 8 + 7)
        cute.arch.sync_warp()
        if nmono != 0:
            for kk in cutlass.range((cnt - sl + 7) // 8, unroll=1):
                k = sl + 8 * kk
                jk = wj_r[k]
                first = Int32(1)
                sv.fill(0.0)
                tsr[0] = Float32(0.0)
                for k2 in cutlass.range(cnt, unroll=1):
                    if wj_r[k2] == jk:
                        if k2 < k:
                            first = Int32(0)
                        if cm_own:
                            tsr[0] = cute.arch.fmax(tsr[0], cut_taper2(wd_r[3, k2], cm_rdl, cm_tb0))
                        for hp in cutlass.range_constexpr(GS_HP):
                            sv[hp] = sv[hp] + cute.math.exp2(
                                mWLW[lwb + Int64(hp * slot + k2)].to(Float32) * Float32(LOG2E),
                                fastmath=True,
                            )
                for hp in cutlass.range_constexpr(GS_HP):
                    lp = Float32(float("nan"))
                    if first != 0:
                        lp = cute.math.log2(sv[hp], fastmath=True)
                    mWLP[lwb + Int64(hp * slot + k)] = lp
                if cm_own & (first != 0):
                    wt_g[k] = tsr[0]
    cute.arch.griddepcontrol_wait()


@cute.jit
def _dense_bias2x2(
    pix: Float32,
    piy: Float32,
    piz: Float32,
    si: Float32,
    kx: cute.TensorSSA,
    ky: cute.TensorSSA,
    kz: cute.TensorSSA,
    ks: cute.TensorSSA,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
    ta: Float32,
    tb: Float32,
    packed: cutlass.Constexpr = False,
):
    m1 = Float32(-1.0)
    dx0, dx1 = cute.arch.fma_packed_f32x2((kx[0], kx[1]), (m1, m1), (pix, pix))
    dy0, dy1 = cute.arch.fma_packed_f32x2((ky[0], ky[1]), (m1, m1), (piy, piy))
    dz0, dz1 = cute.arch.fma_packed_f32x2((kz[0], kz[1]), (m1, m1), (piz, piz))
    d20, d21 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
    d20, d21 = cute.arch.fma_packed_f32x2((dy0, dy1), (dy0, dy1), (d20, d21))
    d20, d21 = cute.arch.fma_packed_f32x2((dz0, dz1), (dz0, dz1), (d20, d21))
    e0, e1 = cute.arch.mul_packed_f32x2(
        (cute.math.log2(d20, fastmath=True), cute.math.log2(d21, fastmath=True)), (ha1, ha1)
    )
    v0, v1 = cute.arch.fma_packed_f32x2(
        (cute.math.exp2(e0, fastmath=True), cute.math.exp2(e1, fastmath=True)),
        (m1, m1),
        (Float32(1.0), Float32(1.0)),
    )
    f0, f1 = cute.arch.mul_packed_f32x2(
        (cute.math.log2(v0, fastmath=True), cute.math.log2(v1, fastmath=True)), (be1, be1)
    )
    en0 = cute.math.exp2(f0, fastmath=True)
    en1 = cute.math.exp2(f1, fastmath=True)
    w0, w1 = cute.arch.fma_packed_f32x2((en0, en1), (-m2, -m2), (m2, m2))
    hard = Float32(HARD * LOG2E)
    ninf = Float32(float("-inf"))
    b0 = w0 if en0 > Float32(0.0) else hard
    b1 = w1 if en1 > Float32(0.0) else hard
    b0 = (
        b0
        if ((ks[0].bitcast(Int32) == si.bitcast(Int32)) & (si.bitcast(Int32) >= Int32(0)))
        else ninf
    )
    b1 = (
        b1
        if ((ks[1].bitcast(Int32) == si.bitcast(Int32)) & (si.bitcast(Int32) >= Int32(0)))
        else ninf
    )
    r0 = cute.math.sqrt(d20, approx=True, ftz=True)
    r1 = cute.math.sqrt(d21, approx=True, ftz=True)
    if const_expr(packed):
        t0, t1 = cut_taper2x2(r0, r1, ta, tb)
    else:
        t0 = cut_taper2(r0, ta, tb)
        t1 = cut_taper2(r1, ta, tb)
    return b0, b1, t0, t1


@cute.jit
def _dense_bias2x2c(
    pix: Float32,
    piy: Float32,
    piz: Float32,
    si: Float32,
    kx: cute.TensorSSA,
    ky: cute.TensorSSA,
    kz: cute.TensorSSA,
    ks: cute.TensorSSA,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
    ta: Float32,
    tb: Float32,
    packed: cutlass.Constexpr = False,
    wc=None,
):
    """_dense_bias2x2 with the pair outside the cutoff at -inf (the compacted dense class: weight 0 exactly as HARD for a live row, independent of which out-of-cutoff columns a tile stages); also the pair tapers (smooth cutoff)."""
    m1 = Float32(-1.0)
    dx0, dx1 = cute.arch.fma_packed_f32x2((kx[0], kx[1]), (m1, m1), (pix, pix))
    dy0, dy1 = cute.arch.fma_packed_f32x2((ky[0], ky[1]), (m1, m1), (piy, piy))
    dz0, dz1 = cute.arch.fma_packed_f32x2((kz[0], kz[1]), (m1, m1), (piz, piz))
    d20, d21 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
    d20, d21 = cute.arch.fma_packed_f32x2((dy0, dy1), (dy0, dy1), (d20, d21))
    d20, d21 = cute.arch.fma_packed_f32x2((dz0, dz1), (dz0, dz1), (d20, d21))
    e0, e1 = cute.arch.mul_packed_f32x2(
        (cute.math.log2(d20, fastmath=True), cute.math.log2(d21, fastmath=True)), (ha1, ha1)
    )
    v0, v1 = cute.arch.fma_packed_f32x2(
        (cute.math.exp2(e0, fastmath=True), cute.math.exp2(e1, fastmath=True)),
        (m1, m1),
        (Float32(1.0), Float32(1.0)),
    )
    f0, f1 = cute.arch.mul_packed_f32x2(
        (cute.math.log2(v0, fastmath=True), cute.math.log2(v1, fastmath=True)), (be1, be1)
    )
    en0 = cute.math.exp2(f0, fastmath=True)
    en1 = cute.math.exp2(f1, fastmath=True)
    if const_expr(wc is None):
        wc = m2
    w0, w1 = cute.arch.fma_packed_f32x2((en0, en1), (-m2, -m2), (wc, wc))
    ninf = Float32(float("-inf"))
    b0 = (
        w0
        if (en0 > Float32(0.0))
        & (ks[0].bitcast(Int32) == si.bitcast(Int32))
        & (si.bitcast(Int32) >= Int32(0))
        else ninf
    )
    b1 = (
        w1
        if (en1 > Float32(0.0))
        & (ks[1].bitcast(Int32) == si.bitcast(Int32))
        & (si.bitcast(Int32) >= Int32(0))
        else ninf
    )
    r0 = cute.math.sqrt(d20, approx=True, ftz=True)
    r1 = cute.math.sqrt(d21, approx=True, ftz=True)
    if const_expr(packed):
        t0, t1 = cut_taper2x2(r0, r1, ta, tb)
    else:
        t0 = cut_taper2(r0, ta, tb)
        t1 = cut_taper2(r1, ta, tb)
    return b0, b1, t0, t1


def _monos(vx, vy, vz, cb):
    return (
        vx,
        vy,
        vz,
        vx * vx,
        vy * vy,
        vz * vz,
        vx * vy,
        vx * vz,
        vy * vz,
        vx * vx * vx * cb,
        vy * vy * vy * cb,
        vz * vz * vz * cb,
        vx * vx * vy * cb,
        vx * vx * vz * cb,
        vy * vy * vx * cb,
        vy * vy * vz * cb,
        vz * vz * vx * cb,
        vz * vz * vy * cb,
        vx * vy * vz * cb,
    )


@cute.kernel
def _dense_keys_kernel(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mParams: cute.Tensor,
    mTI: cute.Tensor,
    mRP: cute.Tensor,
    mTC: cute.Tensor,
    mTB: cute.Tensor,
    mRB: cute.Tensor,
    mDCnt: cute.Tensor,
    mDIdx: cute.Tensor,
    mHm: cute.Tensor,
    N: Int32,
    NQT: Int32,
    Nc: Int32,
    g0: Int32,
    tcw: Int32,
    own: Int32,
    packrec: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    if const_expr(packrec):
        cute.arch.griddepcontrol_wait()
        nbd, _, _ = cute.arch.grid_dim()
        bidx = nbd - 1 - bidx
    wid = tidx // 32
    lane = tidx % 32
    b = bidx // NQT
    qt = bidx - b * NQT
    r0 = qt * TM
    bN64 = Int64(b) * Int64(Nc)
    smem = cutlass.utils.SmemAllocator()
    sRows = smem.allocate_tensor(
        Float32, cute.make_layout(((2, TM // 2), 4), stride=((1, 8), 2)), byte_alignment=16
    )
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(2 * DK_NW), byte_alignment=16)
    sCntA = smem.allocate_tensor(Int32, cute.make_layout(2 * DK_NW), byte_alignment=16)
    sSub = smem.allocate_tensor(Int32, cute.make_layout(DK_SCH), byte_alignment=16)
    sSid = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    sGB = smem.allocate_tensor(Float32, cute.make_layout(4 * 8), byte_alignment=16)
    ti = cute.make_tensor(mTI.iterator + Int64(bidx) * TI_W, cute.make_layout(TI_W))
    dense_live = Int32(0)
    sMK = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    sBB = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)
    sTB = smem.allocate_tensor(Float32, cute.make_layout(OWN_NKT_X * 8), byte_alignment=16)
    sPk = smem.allocate_tensor(
        Int32,
        cute.make_layout(DK_NW * 6 * DC_SEG if (DR_SEG > 0 and packrec) else 4),
        byte_alignment=16,
    )
    own_b = own != Int32(0)
    if const_expr(OWN_BOX):
        own_b = Boolean(True)
    if own_b:
        bR64 = Int64(b) * Int64(N)
        bC64r = bN64 + Int64(g0)
        rmask = Int32(0)
        rmask1 = Int32(0)
        rreal = Int32(0)
        bbv = cute.make_rmem_tensor(cute.make_layout(6), Float32)
        for e in cutlass.range_constexpr(3):
            bbv[e] = Float32(float("inf"))
            bbv[3 + e] = Float32(float("-inf"))
        ir = r0 + tidx
        if (tidx < TM) & (ir < N):
            hm_o = cute.make_tensor(mHm.iterator + (bR64 + ir) * H_, cute.make_layout(H_))
            for hh in cutlass.range_constexpr(H_):
                if hm_o[hh] != Float32(0.0):
                    if const_expr(hh < 32):
                        rmask = rmask | Int32(_vh_bit(hh))
                    else:
                        rmask1 = rmask1 | Int32(_vh_bit(hh - 32))
            if mAmask[bC64r + ir] != 0:
                if mSid[bC64r + ir] >= 0:
                    rreal = Int32(1)
                for e in cutlass.range_constexpr(3):
                    pv = mPos[(bC64r + ir) * 3 + e]
                    bbv[e] = pv
                    bbv[3 + e] = pv
        rmask = _warp_or_i32(rmask)
        if const_expr(HMASK_W > 1):
            rmask1 = _warp_or_i32(rmask1)
        rreal = _warp_or_i32(rreal)
        for o in cutlass.range_constexpr(5):
            for e in cutlass.range_constexpr(3):
                bbv[e] = cute.arch.fmin(bbv[e], cute.arch.shuffle_sync_bfly(bbv[e], offset=1 << o))
                bbv[3 + e] = cute.arch.fmax(
                    bbv[3 + e], cute.arch.shuffle_sync_bfly(bbv[3 + e], offset=1 << o)
                )
        if (lane == 0) & (wid < 2):
            sMK[4 * wid] = rmask
            sMK[4 * wid + 1] = rmask1
            sMK[4 * wid + 2] = rreal
            for e in cutlass.range_constexpr(6):
                sBB[8 * wid + e] = bbv[e]
        NKTo = (Nc + 31) // 32
        for kt0 in cutlass.range((NKTo + DK_NW - 1) // DK_NW, unroll=1):
            kt = kt0 * DK_NW + wid
            bbc = cute.make_rmem_tensor(cute.make_layout(6), Float32)
            for e in cutlass.range_constexpr(3):
                bbc[e] = Float32(float("inf"))
                bbc[3 + e] = Float32(float("-inf"))
            jc_ = kt * 32 + lane
            if (kt < NKTo) & (jc_ < Nc):
                if mAmask[bN64 + jc_] != 0:
                    for e in cutlass.range_constexpr(3):
                        pv = mPos[(bN64 + jc_) * 3 + e]
                        bbc[e] = pv
                        bbc[3 + e] = pv
            for o in cutlass.range_constexpr(5):
                for e in cutlass.range_constexpr(3):
                    bbc[e] = cute.arch.fmin(
                        bbc[e], cute.arch.shuffle_sync_bfly(bbc[e], offset=1 << o)
                    )
                    bbc[3 + e] = cute.arch.fmax(
                        bbc[3 + e], cute.arch.shuffle_sync_bfly(bbc[3 + e], offset=1 << o)
                    )
            if (lane == 0) & (kt < NKTo):
                for e in cutlass.range_constexpr(6):
                    sTB[kt * 8 + e] = bbc[e]
                if const_expr(not OWN_BOX):
                    tb_w = cute.make_tensor(
                        mTB.iterator + (Int64(b) * Int64(NKTo) + kt) * 8, cute.make_layout(8)
                    )
                    for e in cutlass.range_constexpr(6):
                        tb_w[e] = bbc[e]
        cute.arch.barrier()
        dense_live = (sMK[0] | sMK[4]) >> HL_
        if const_expr(HMASK_W > 1):
            dense_live = dense_live | sMK[1] | sMK[5]
        if tidx == 0:
            rb_w = cute.make_tensor(mRB.iterator + Int64(bidx) * 8, cute.make_layout(8))
            for e in cutlass.range_constexpr(3):
                rb_w[e] = cute.arch.fmin(sBB[e], sBB[8 + e])
                rb_w[3 + e] = cute.arch.fmax(sBB[3 + e], sBB[11 + e])
    else:
        dense_live = ti[2] >> HL_
        if const_expr(HMASK_W > 1):
            dense_live = dense_live | ti[6]
    if (dense_live != 0) & (tidx < TM):
        i = r0 + tidx
        ic = cute.math.min(i, N - 1) + g0
        sir = mSid[bN64 + ic]
        valid = (i < N) & (mAmask[bN64 + ic] != 0) & (sir >= 0)
        glo = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        ghi = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        for dd in cutlass.range_constexpr(3):
            pv = mPos[(bN64 + ic) * 3 + dd]
            sRows[tidx, dd] = pv if valid else Float32(1.0e18)
            glo[dd] = pv if valid else Float32(float("inf"))
            ghi[dd] = pv if valid else Float32(float("-inf"))
        sRows[tidx, 3] = sir.bitcast(Float32) if valid else Int32(-2).bitcast(Float32)
        for o in cutlass.range_constexpr(4):
            for dd in cutlass.range_constexpr(3):
                glo[dd] = cute.arch.fmin(
                    glo[dd], cute.arch.shuffle_sync_bfly(glo[dd], offset=1 << o)
                )
                ghi[dd] = cute.arch.fmax(
                    ghi[dd], cute.arch.shuffle_sync_bfly(ghi[dd], offset=1 << o)
                )
        if (lane % 16) == 0:
            for dd in cutlass.range_constexpr(3):
                sGB[(tidx // 16) * 8 + dd] = glo[dd]
                sGB[(tidx // 16) * 8 + 4 + dd] = ghi[dd]
        if const_expr(CMP):
            ref_sid = cute.arch.shuffle_sync(sir, 0)
            same_sid = Int32(1)
            if valid & (sir != ref_sid):
                same_sid = Int32(0)
            all_same = cute.arch.vote_all_sync(same_sid != Int32(0))
            any_valid = cute.arch.vote_any_sync(valid)
            lane0_valid = cute.arch.shuffle_sync(Int32(1) if valid else Int32(0), 0)
            sid_state = Int32(0)
            if any_valid:
                sid_state = Int32(1) if (lane0_valid != Int32(0)) & all_same else Int32(-1)
            if lane == 0:
                sSid[2 * wid] = ref_sid
                sSid[2 * wid + 1] = sid_state
    cute.arch.barrier()
    fill = Int32(0)
    if dense_live != 0:
        tsf = Int32(-3)
        if const_expr(CMP):
            ss0 = sSid[1]
            ss1 = sSid[3]
            one_sid = (
                (ss0 >= Int32(0)) & (ss1 >= Int32(0)) & ((ss0 == Int32(1)) | (ss1 == Int32(1)))
            )
            if (ss0 == Int32(1)) & (ss1 == Int32(1)):
                one_sid = one_sid & (sSid[0] == sSid[2])
            if one_sid:
                ts = sSid[0] if ss0 == Int32(1) else sSid[2]
                tsf = ts
        T = (N + 127) // 128
        _Tc = (Nc + 127) // 128
        ta = r0 // 128
        rp = cute.make_tensor(mRP.iterator + Int64(b) * Int64(T + 1), cute.make_layout(T + 1))
        rp0 = rp[ta]
        nnz = rp[ta + 1] - rp0
        tc = cute.make_tensor(mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw))
        rb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        jlo = Int32(0)
        jhi = Int32(0)
        if own_b:
            for e in cutlass.range_constexpr(3):
                rb[e] = cute.arch.fmin(sBB[e], sBB[8 + e])
                rb[3 + e] = cute.arch.fmax(sBB[3 + e], sBB[11 + e])
            jlo = Int32(0x3FFFFFFF)
            jhi = Int32(-1)
            if (sMK[2] | sMK[6]) != Int32(0):
                jlo = Int32(0)
                jhi = Nc - 1
        else:
            rb.store(cute.make_tensor(mRB.iterator + Int64(bidx) * 8, cute.make_layout(8)).load())
            jlo = ti[4]
            jhi = ti[5]
        dc1 = mParams[4]
        cut2 = dc1 * dc1 * Float32(1.0001) + Float32(1e-4)
        keycut2 = dc1 * dc1 * Float32(1.001)
        NKT = (Nc + 31) // 32
        nsub = 4 * nnz
        for ch in cutlass.range((nsub + DK_SCH - 1) // DK_SCH, unroll=1):
            if fill <= DKH:
                nsv = Int32(0)
                for rd in cutlass.range(DK_SCH // (32 * DK_NW), unroll=1):
                    st = ch * DK_SCH + rd * (32 * DK_NW) + tidx
                    kb = Int32(0)
                    boxkeep = Boolean(False)
                    if st < nsub:
                        kb = tc[st >> 2] * 128 + (st & Int32(3)) * TN
                        boxkeep = (kb <= jhi) & (kb + TN > jlo) & (kb < Nc)
                        if boxkeep:
                            tb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            if own_b:
                                for e in cutlass.range_constexpr(6):
                                    tb[e] = sTB[(kb // TN) * 8 + e]
                            else:
                                tb.store(
                                    cute.make_tensor(
                                        mTB.iterator + (Int64(b) * Int64(NKT) + kb // TN) * 8,
                                        cute.make_layout(8),
                                    ).load()
                                )
                            g2 = Float32(0.0)
                            for dd in cutlass.range_constexpr(3):
                                gp = cute.arch.fmax(tb[dd] - rb[3 + dd], rb[dd] - tb[3 + dd])
                                gp = cute.arch.fmax(gp, Float32(0.0))
                                g2 = g2 + gp * gp
                            boxkeep = g2 < cut2
                    bal = cute.arch.vote_ballot_sync(boxkeep)
                    if lane == 0:
                        sCntA[(rd % 2) * DK_NW + wid] = cute.arch.popc(bal)
                    cute.arch.barrier()
                    base = nsv
                    total = Int32(0)
                    for ww in cutlass.range_constexpr(DK_NW):
                        cw = sCntA[(rd % 2) * DK_NW + ww]
                        total = total + cw
                        if Int32(ww) < wid:
                            base = base + cw
                    if boxkeep:
                        sSub[base + cute.arch.popc(bal & cute.arch.lanemask_lt())] = kb
                    nsv = nsv + total
                cute.arch.barrier()
                for it in cutlass.range((nsv + DK_NW * DK_U - 1) // (DK_NW * DK_U), unroll=1):
                    sv0 = it * (DK_NW * DK_U) + wid * DK_U
                    kk = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    pk = cute.make_rmem_tensor(cute.make_layout((DK_U, 3), stride=(3, 1)), Float32)
                    md = cute.make_rmem_tensor(cute.make_layout(DK_U), Float32)
                    ksd = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    anyk = Int32(0)
                    for u in cutlass.range_constexpr(DK_U):
                        su = sv0 + u
                        kbu = sSub[cute.math.min(su, nsv - 1)]
                        j = kbu + lane
                        jc = cute.math.min(j, Nc - 1)
                        kp = (
                            (su < nsv)
                            & (j < Nc)
                            & (j >= jlo)
                            & (j <= jhi)
                            & (mAmask[bN64 + jc] != 0)
                        )
                        kk[u] = Int32(1) if kp else Int32(0)
                        anyk = anyk | kk[u]
                        for dd in cutlass.range_constexpr(3):
                            pk[u, dd] = mPos[(bN64 + jc) * 3 + dd]
                        ksd[u] = mSid[bN64 + jc]
                        md[u] = Float32(1.0e30)
                    fast_s = Boolean(False)
                    if const_expr(CMP):
                        one_s = Int32(1)
                        for u in cutlass.range_constexpr(DK_U):
                            if (kk[u] != Int32(0)) & (ksd[u] != tsf):
                                one_s = Int32(0)
                        fast_s = cute.arch.vote_all_sync((one_s != Int32(0)) & (tsf >= Int32(0)))
                    gnear = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    for g in cutlass.range_constexpr(4):
                        bx = cute.make_tensor(
                            sGB.iterator + cute.assume(g * 8, divby=8), cute.make_layout(8)
                        ).load()
                        nr = Int32(0)
                        for u in cutlass.range_constexpr(DK_U):
                            gb2 = Float32(0.0)
                            for dd in cutlass.range_constexpr(3):
                                gp = cute.arch.fmax(
                                    cute.arch.fmax(bx[dd] - pk[u, dd], pk[u, dd] - bx[4 + dd]),
                                    Float32(0.0),
                                )
                                gb2 = gb2 + gp * gp
                            if (kk[u] != Int32(0)) & (gb2 < keycut2 * Float32(1.01)):
                                nr = Int32(1)
                        gnear[g] = Int32(1) if cute.arch.vote_any_sync(nr != Int32(0)) else Int32(0)
                    if anyk != Int32(0):
                        m1 = Float32(-1.0)
                        if fast_s:
                            for g in cutlass.range_constexpr(4):
                                if gnear[g] != Int32(0):
                                    for rr in cutlass.range(8 * g, 8 * g + 8, unroll=2):
                                        ra = cute.make_tensor(
                                            sRows.iterator + cute.assume(8 * rr, divby=8),
                                            cute.make_layout(8),
                                        ).load()
                                        for u in cutlass.range_constexpr(DK_U):
                                            dx0, dx1 = cute.arch.fma_packed_f32x2(
                                                (ra[0], ra[1]), (m1, m1), (pk[u, 0], pk[u, 0])
                                            )
                                            dy0, dy1 = cute.arch.fma_packed_f32x2(
                                                (ra[2], ra[3]), (m1, m1), (pk[u, 1], pk[u, 1])
                                            )
                                            dz0, dz1 = cute.arch.fma_packed_f32x2(
                                                (ra[4], ra[5]), (m1, m1), (pk[u, 2], pk[u, 2])
                                            )
                                            q0, q1 = cute.arch.mul_packed_f32x2(
                                                (dx0, dx1), (dx0, dx1)
                                            )
                                            q0, q1 = cute.arch.fma_packed_f32x2(
                                                (dy0, dy1), (dy0, dy1), (q0, q1)
                                            )
                                            q0, q1 = cute.arch.fma_packed_f32x2(
                                                (dz0, dz1), (dz0, dz1), (q0, q1)
                                            )
                                            md[u] = cute.arch.fmin(md[u], cute.arch.fmin(q0, q1))
                        else:
                            for rr in cutlass.range(TM // 2, unroll=2):
                                ra = cute.make_tensor(
                                    sRows.iterator + cute.assume(8 * rr, divby=8),
                                    cute.make_layout(8),
                                ).load()
                                for u in cutlass.range_constexpr(DK_U):
                                    dx0, dx1 = cute.arch.fma_packed_f32x2(
                                        (ra[0], ra[1]), (m1, m1), (pk[u, 0], pk[u, 0])
                                    )
                                    dy0, dy1 = cute.arch.fma_packed_f32x2(
                                        (ra[2], ra[3]), (m1, m1), (pk[u, 1], pk[u, 1])
                                    )
                                    dz0, dz1 = cute.arch.fma_packed_f32x2(
                                        (ra[4], ra[5]), (m1, m1), (pk[u, 2], pk[u, 2])
                                    )
                                    q0, q1 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
                                    q0, q1 = cute.arch.fma_packed_f32x2(
                                        (dy0, dy1), (dy0, dy1), (q0, q1)
                                    )
                                    q0, q1 = cute.arch.fma_packed_f32x2(
                                        (dz0, dz1), (dz0, dz1), (q0, q1)
                                    )
                                    q0 = q0 if ra[6].bitcast(Int32) == ksd[u] else Float32(1.0e30)
                                    q1 = q1 if ra[7].bitcast(Int32) == ksd[u] else Float32(1.0e30)
                                    md[u] = cute.arch.fmin(md[u], cute.arch.fmin(q0, q1))
                    bal = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    bqv = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    cw_tot = Int32(0)
                    for u in cutlass.range_constexpr(DK_U):
                        keepu = (kk[u] != Int32(0)) & (md[u] < keycut2)
                        bq = cute.arch.vote_ballot_sync(keepu)
                        bqv[u] = bq
                        bal[u] = Int32(1) if bq != Int32(0) else Int32(0)
                        cw_tot = cw_tot + bal[u]
                    if lane == 0:
                        sCnt[(it % 2) * DK_NW + wid] = cw_tot
                    cute.arch.barrier()
                    base = fill
                    total = Int32(0)
                    for ww in cutlass.range_constexpr(DK_NW):
                        cw = sCnt[(it % 2) * DK_NW + ww]
                        total = total + cw
                        if Int32(ww) < wid:
                            base = base + cw
                    for u in cutlass.range_constexpr(DK_U):
                        if (bal[u] != Int32(0)) & (lane == 0) & (base < DKH):
                            kbu_out = sSub[cute.math.min(sv0 + u, nsv - 1)]
                            mDIdx[Int64(bidx) * DKST + base] = kbu_out >> 5
                            mDIdx[Int64(bidx) * DKST + DKH + base] = bqv[u]
                        base = base + bal[u]
                    fill = fill + total
                cute.arch.barrier()
    drec = Int32(0)
    if const_expr(DR_SEG > 0 and packrec):
        nsg = (fill + DC_SEG - 1) // DC_SEG
        if (
            (dense_live != 0)
            & (fill > 0)
            & (fill <= DKH)
            & (nsg <= DR_SEG)
            & (mParams[4] < Float32(DC_C1MAX))
        ):
            drec = Int32(DR_FLAG)
            cute.arch.barrier()
            wId = cute.make_tensor(sPk.iterator + wid * (6 * DC_SEG), cute.make_layout(2 * DC_SEG))
            wMk = cute.make_tensor(
                sPk.iterator + wid * (6 * DC_SEG) + 2 * DC_SEG, cute.make_layout(2 * DC_SEG)
            )
            wCD = cute.make_tensor(
                sPk.iterator + wid * (6 * DC_SEG) + 4 * DC_SEG, cute.make_layout(2 * DC_SEG)
            )
            tb64 = Int64(bidx) * DKST
            for sgi in cutlass.range((nsg - wid + DK_NW - 1) // DK_NW, unroll=1):
                sg = wid + sgi * DK_NW
                rec = cute.make_tensor(
                    mDIdx.iterator + (tb64 + DKCAP + Int64(sg * DR_W)), cute.make_layout(DR_W)
                )
                for i32w in cutlass.range_constexpr(DR_W // 32):
                    rec[i32w * 32 + lane] = Int32(-1) if i32w * 32 >= DR_SC else Int32(0)
                e = sg * DC_SEG + lane
                sid_e = Int32(0)
                msk_e = Int32(0)
                if e < fill:
                    sid_e = mDIdx[tb64 + e]
                    msk_e = mDIdx[tb64 + DKH + e]
                clo = Int32(0)
                chi = Int32(0)
                if (msk_e & Int32(0xFFFF)) != Int32(0):
                    clo = Int32(1)
                if ((msk_e >> 16) & Int32(0xFFFF)) != Int32(0):
                    chi = Int32(1)
                cnt2 = clo + chi
                incl2 = _warp_incl_scan(cnt2, lane)
                p0 = incl2 - cnt2
                if clo != 0:
                    wId[p0] = 2 * sid_e
                    wMk[p0] = msk_e & Int32(0xFFFF)
                if chi != 0:
                    wId[p0 + clo] = 2 * sid_e + 1
                    wMk[p0 + clo] = (msk_e >> 16) & Int32(0xFFFF)
                nch = cute.arch.shuffle_sync(incl2, 31)
                cute.arch.sync_warp()
                kc0 = Int32(0)
                blk = Int32(0)
                while kc0 < nch:
                    k = kc0 + lane
                    ne = Int32(64)
                    if k < nch:
                        n = cute.arch.popc(wMk[k])
                        ne = n + (n & Int32(1))
                    incl = _warp_incl_scan(ne, lane)
                    s = Int32(0)
                    base = Int32(0)
                    more = Int32(1)
                    while more != 0:
                        rel = incl - base
                        fit = (lane >= s) & (rel <= Int32(TN))
                        nfit = cute.arch.popc(cute.arch.vote_ballot_sync(fit))
                        send = s + nfit
                        if (send >= Int32(32)) & (kc0 + Int32(32) < nch) & (s > Int32(0)):
                            more = Int32(0)
                        else:
                            if fit:
                                wCD[k] = (rel - ne) | (ne << 8) | (blk << 16)
                            if lane == 0:
                                rec[DR_BP + blk] = kc0 + s
                            blk = blk + 1
                            base = cute.arch.shuffle_sync(incl, send - 1)
                            s = send
                            if (s >= Int32(32)) | (kc0 + s >= nch):
                                more = Int32(0)
                    kc0 = kc0 + s
                if lane == 0:
                    rec[DR_BP + blk] = nch
                    rec[0] = nch
                    rec[1] = blk
                cute.arch.sync_warp()
                for cc in cutlass.range_constexpr(2):
                    c = cc * 32 + lane
                    if c < nch:
                        dsc0 = wCD[c]
                        rec[DR_CD + c] = dsc0
                        s0c = (dsc0 >> 16) * TN + (dsc0 & Int32(0xFF))
                        mk16 = wMk[c]
                        col0 = wId[c] * CW
                        rank = Int32(0)
                        for bt in cutlass.range_constexpr(CW):
                            if ((mk16 >> bt) & Int32(1)) != Int32(0):
                                rec[DR_SC + s0c + rank] = col0 + bt
                                rank = rank + 1
                cute.arch.sync_warp()
    if tidx == 0:
        mDCnt[bidx] = (fill + drec) if fill <= DKH else Int32(-1)
    cute.arch.griddepcontrol_wait()


class _Attn:
    def __init__(
        self,
        only: int = 0,
        hloop: int = 1,
        fuse_d: bool = False,
        minb: int = 3,
        list_first: bool = False,
        fixed_dense128: bool = False,
        kpart: bool = False,
        selfdense: bool = False,
        nofb: bool = False,
        reg_minb: int = 0,
    ):
        self.nofb = nofb
        self.selfdense = selfdense
        self.kpart = kpart
        self.minb = minb
        self.reg_minb = reg_minb if reg_minb else minb
        self.list_first = list_first
        self.fuse_d = fuse_d
        self.fixed_dense128 = fixed_dense128
        self.dtype = cutlass.BFloat16
        self.only = only
        self.hloop = hloop

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mCnt: cute.Tensor,
        mWJ: cute.Tensor,
        mWLP: cute.Tensor,
        mWSC: cute.Tensor,
        mWLW: cute.Tensor,
        mWD: cute.Tensor,
        mD: cute.Tensor,
        mTO: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mTI: cute.Tensor,
        mUC: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mTB: cute.Tensor,
        mRB: cute.Tensor,
        mDCnt: cute.Tensor,
        mDIdx: cute.Tensor,
        mO: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        cubic: Float32,
        N: Int32,
        P: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int32,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        qoff: Int32,
        nqc: Int32,
        ws0: Int64,
        qoffd: Int32,
        nqd: Int32,
        Nc: Int32,
        g0: Int32,
        slot: Int32,
        mode: Int32,
        tcw: Int32,
        ksplit: Int32,
        stream,
    ):
        atom = _smem_atom_bf16_128()
        sQ_layout = cute.tile_to_shape(atom, (TM, DH_), (0, 1))
        sKV_layout = cute.tile_to_shape(atom, (TN, DH_, 2), (0, 1, 2))
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
            (4, 1, 1),
            permutation_mnk=(TM, 16, 16),
        )
        atom_cp = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.dtype,
            num_bits_per_copy=128,
        )
        tcopy = cute.make_tiled_copy_tv(
            atom_cp, cute.make_ordered_layout((8, 16), order=(1, 0)), cute.make_layout((1, 8))
        )
        atom_cp32 = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            Float32,
            num_bits_per_copy=128,
        )
        tiled_mma_d = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, Float32, (16, 8, 16)), (1, 1, 1)
        )
        tcopy32 = cute.make_tiled_copy_tv(
            atom_cp32,
            cute.make_ordered_layout((128 // (TN // 4), TN // 4), order=(1, 0)),
            cute.make_layout((1, 4)),
        )

        @cute.struct
        class Smem:
            sQ: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sKV_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sKV_layout)], 1024]
            sDen: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 16 * DEN_LD], 16]
            sRow: cute.struct.Align[cute.struct.MemRange[Float32, 1], 16]
            sRed: cute.struct.Align[cute.struct.MemRange[Int32, 1], 16]
            sCol: cute.struct.Align[cute.struct.MemRange[Float32, 4], 16]
            sIdx: cute.struct.Align[cute.struct.MemRange[Int32, KIDX], 16]
            sTap: cute.struct.Align[cute.struct.MemRange[Float32, CM_TAP_FLOATS], 16]

        nqt = (N + TM - 1) // TM
        hgrid = HL_ if self.hloop == 1 else 1
        grid = [(HDN_ * nqd + hgrid * nqc) * ksplit, 1, 1]
        self.kernel(
            mQ,
            mK,
            mV,
            mAmask,
            mSid,
            mHm,
            mCnt,
            mWJ,
            mWLP,
            mWSC,
            mWLW,
            mWD,
            mD,
            mTO,
            mPos,
            mParams,
            mTI,
            mUC,
            mRP,
            mTC,
            mTB,
            mRB,
            mDCnt,
            mDIdx,
            mO,
            mO32,
            mLSE,
            scale,
            cubic,
            N,
            nqt,
            Nc,
            g0,
            slot,
            mode,
            tcw,
            q_sP,
            q_sH,
            q_sN,
            k_sP,
            k_sH,
            k_sN,
            v_sP,
            v_sH,
            v_sN,
            o_sP,
            o_sN,
            o_sH,
            qoff,
            nqc,
            ws0,
            qoffd,
            nqd,
            sQ_layout,
            sKV_layout,
            tiled_mma,
            atom_cp,
            tcopy,
            tcopy32,
            Smem,
            tiled_mma_d,
        ).launch(
            grid=grid,
            block=[128, 1, 1],
            smem=Smem.size_in_bytes(),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=self.reg_minb,
        )

    @cute.jit
    def qk_block(
        self,
        acc_S: cute.Tensor,
        s_thr_Q,
        s_thr_K,
        tSsQ: cute.Tensor,
        tSsK_s: cute.Tensor,
        tSrQ_v: cute.Tensor,
        tSrK_v: cute.Tensor,
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,
        tiled_mma: cute.TiledMma,
        qld: cute.Tensor,
    ):
        """S = Q K^T of one staged key block (ldmatrix Q / K slices one k-step ahead of the MMA)."""
        NK = cute.size(tSsQ.shape[2])
        cute.copy(s_thr_Q, tSsQ[None, None, 0], tSrQ_v[None, None, 0])
        cute.copy(s_thr_K, tSsK_s[None, None, 0], tSrK_v[None, None, 0])
        for kk_qk in cutlass.range_constexpr(NK):
            if kk_qk < NK - 1:
                cute.copy(s_thr_Q, tSsQ[None, None, kk_qk + 1], tSrQ_v[None, None, kk_qk + 1])
                cute.copy(s_thr_K, tSsK_s[None, None, kk_qk + 1], tSrK_v[None, None, kk_qk + 1])
            cute.gemm(tiled_mma, acc_S, tSrQ[None, None, kk_qk], tSrK[None, None, kk_qk], acc_S)

    @cute.jit
    def stage_idx(self, src: cute.Tensor, n: Int32, sIdx: cute.Tensor, tidx: Int32):
        """sIdx[0, n) = src[0, n): every thread's IDX_U global loads are issued back to back (one memory round trip per 128 * IDX_U entries instead of one per 128)."""
        for it in cutlass.range((n + 128 * IDX_U - 1) // (128 * IDX_U), unroll=1):
            v = cute.make_rmem_tensor(cute.make_layout(IDX_U), Int32)
            for u in cutlass.range_constexpr(IDX_U):
                e = it * (128 * IDX_U) + u * 128 + tidx
                v[u] = src[cute.math.min(e, n - 1)]
            for u in cutlass.range_constexpr(IDX_U):
                e = it * (128 * IDX_U) + u * 128 + tidx
                if e < n:
                    sIdx[e] = v[u]

    @cute.jit
    def load_rows(
        self,
        atom_cp: cute.CopyAtom,
        mX: cute.Tensor,
        base: Int64,
        rstride: Int64,
        row0: Int32,
        N: Int32,
        tXs: cute.Tensor,
        tidx: Int32,
        gat: Int32,
        sIdx: cute.Tensor,
        ucnt: Int32,
    ):
        c8 = Int64((tidx % 16) * 8)
        rr = tidx // 16
        for m in cutlass.range_constexpr(cute.size(tXs.shape[1])):
            row = cute.math.min(row0 + rr + 8 * m, N - 1)
            if gat != 0:
                row = sIdx[cute.math.min(row0 + rr + 8 * m, ucnt - 1)]
            off = base + Int64(row) * rstride + c8
            src = cute.make_tensor(
                mX.iterator + cute.assume(off, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            cute.copy(atom_cp, src, tXs[None, m, None])

    @cute.jit
    def load_kv_ck(
        self,
        atom_cp: cute.CopyAtom,
        thr_cp,
        mK: cute.Tensor,
        mV: cute.Tensor,
        kbase: Int64,
        vbase: Int64,
        k_sN: Int32,
        v_sN: Int32,
        sK: cute.Tensor,
        sV: cute.Tensor,
        kb: Int32,
        stage: Int32,
        N: Int32,
        tidx: Int32,
        gat: Int32,
        sIdx: cute.Tensor,
        ucnt: Int32,
    ):
        """A list key block: 32 keys at union positions [kb, kb + 32) = one aligned column chunk (gathered through the tile's chunk ids when gat), clamped to the columns."""
        tKs = thr_cp.partition_D(sK[None, None, stage])
        tVs = thr_cp.partition_D(sV[None, None, stage])
        c8 = Int64((tidx % 16) * 8)
        kb0 = kbase + c8
        vb0 = vbase + c8
        rr = tidx // 16
        cbase = kb
        if gat != 0:
            cbase = sIdx[cute.math.min(kb >> 5, ucnt - 1)] * TN
        for m in cutlass.range_constexpr(cute.size(tKs.shape[1])):
            row = cute.math.min(cbase + rr + 8 * m, N - 1)
            offk = kb0 + Int64(row) * Int64(k_sN)
            offv = vb0 + Int64(row) * Int64(v_sN)
            srck = cute.make_tensor(
                mK.iterator + cute.assume(offk, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            srcv = cute.make_tensor(
                mV.iterator + cute.assume(offv, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            cute.copy(atom_cp, srck, tKs[None, m, None])
            cute.copy(atom_cp, srcv, tVs[None, m, None])

    @cute.jit
    def load_kv8(
        self,
        atom_cp: cute.CopyAtom,
        thr_cp,
        mK: cute.Tensor,
        mV: cute.Tensor,
        kbase: Int64,
        vbase: Int64,
        k_sN: Int32,
        v_sN: Int32,
        sK: cute.Tensor,
        sV: cute.Tensor,
        kb: Int32,
        stage: Int32,
        N: Int32,
        tidx: Int32,
        gat: Int32,
        sIdx: cute.Tensor,
        ucnt: Int32,
        cid: cute.Tensor,
    ):
        """A list key block: CPS aligned CW-column chunks at union positions [kb, kb + TN); copy round m covers staged rows [8m, 8m + 8) = chunk m (ids from the staged union list when gat; a plain aligned sweep otherwise)."""
        tKs = thr_cp.partition_D(sK[None, None, stage])
        tVs = thr_cp.partition_D(sV[None, None, stage])
        c8 = Int64((tidx % 16) * 8)
        kb0 = kbase + c8
        vb0 = vbase + c8
        rr = tidx // 16
        for m in cutlass.range_constexpr(cute.size(tKs.shape[1])):
            cbase = kb + 8 * m
            if gat != 0:
                cbase = cid[(8 * m) // CW] * CW + Int32((8 * m) % CW)
            row = cute.math.min(cbase + rr, N - 1)
            offk = kb0 + Int64(row) * Int64(k_sN)
            offv = vb0 + Int64(row) * Int64(v_sN)
            srck = cute.make_tensor(
                mK.iterator + cute.assume(offk, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            srcv = cute.make_tensor(
                mV.iterator + cute.assume(offv, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            cute.copy(atom_cp, srck, tKs[None, m, None])
            cute.copy(atom_cp, srcv, tVs[None, m, None])

    @cute.jit
    def fetch_cid(self, cid: cute.Tensor, uc_r: cute.Tensor, kb: Int32, gat: Int32, ucnt: Int32):
        """Prefetch this staged key block's union chunk ids before its K/V gather dependency chain."""
        if gat != 0:
            c0 = kb // CW
            if c0 + CPS <= ucnt:
                cid.store(
                    cute.make_tensor(
                        uc_r.iterator + cute.assume(c0, divby=CPS), cute.make_layout(CPS)
                    ).load()
                )
            else:
                for m in cutlass.range_constexpr(CPS):
                    cid[m] = uc_r[cute.math.min(c0 + m, ucnt - 1)]

    @cute.jit
    def prefetch(
        self,
        pf_j: cute.Tensor,
        pf_w: cute.Tensor,
        wj_r: cute.Tensor,
        wlw_r: cute.Tensor,
        k0: Int32,
        khi: Int32,
    ):
        for u in cutlass.range_constexpr(NPF):
            k = k0 + 2 * u
            if k < khi:
                pf_j[u] = wj_r[k]
                pf_w[u] = wlw_r[k]

    @cute.jit
    def prefetch_t(
        self,
        pf_j: cute.Tensor,
        pf_w: cute.Tensor,
        pf_t: cute.Tensor,
        wj_r: cute.Tensor,
        wlw_r: cute.Tensor,
        wt_r: cute.Tensor,
        k0: Int32,
        khi: Int32,
    ):
        """prefetch + the slots' pair tapers T (smooth cutoff): all three loads of a slot leave together, one tile ahead."""
        for u in cutlass.range_constexpr(NPF):
            k = k0 + 2 * u
            if k < khi:
                pf_j[u] = wj_r[k]
                pf_w[u] = wlw_r[k]
                pf_t[u] = wt_r[k]

    @cute.jit
    def prefetch_t_only(self, pf_t: cute.Tensor, wt_r: cute.Tensor, k0: Int32, khi: Int32):
        """Load the next tile's tapers after the current tile's softmax/PV tail, shortening their live range."""
        for u in cutlass.range_constexpr(NPF):
            k = k0 + 2 * u
            if k < khi:
                pf_t[u] = wt_r[k]

    @cute.jit
    def load_geo(
        self,
        mPos: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        sWS: cute.Tensor,
        bN64: Int64,
        gsc: Float32,
        i0: Int32,
        row0: Int32,
        nrow: Int32,
        N: Int32,
        tidx: Int32,
    ):
        if tidx < nrow:
            i = i0 + tidx
            ic = cute.math.min(i, N - 1)
            gi = bN64 + ic
            sv = Int32(-1).bitcast(Float32)
            if i < N:
                si = mSid[gi]
                if (mAmask[gi] != 0) & (si >= 0):
                    sv = si.bitcast(Float32)
            for e in cutlass.range_constexpr(3):
                sWS[row0 + tidx, e] = mPos[gi * 3 + e] * gsc
            sWS[row0 + tidx, 3] = sv

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mCnt: cute.Tensor,
        mWJ: cute.Tensor,
        mWLP: cute.Tensor,
        mWSC: cute.Tensor,
        mWLW: cute.Tensor,
        mWD: cute.Tensor,
        mD: cute.Tensor,
        mTO: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mTI: cute.Tensor,
        mUC: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mTB: cute.Tensor,
        mRB: cute.Tensor,
        mDCnt: cute.Tensor,
        mDIdx: cute.Tensor,
        mO: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        cubic: Float32,
        N: Int32,
        nqt_k: Int32,
        Nc: Int32,
        g0: Int32,
        slot: Int32,
        mode: Int32,
        tcw: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int32,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        qoff: Int32,
        nqc: Int32,
        ws0: Int64,
        qoffd: Int32,
        nqd: Int32,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        tcopy32: cute.TiledCopy,
        Smem: cutlass.Constexpr,
        tiled_mma_d: cute.TiledMma,
    ):
        lin, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        ks = Int32(0)
        nks = Int32(1)
        if const_expr(self.kpart):
            gxd, _, _ = cute.arch.grid_dim()
            nks = gxd // ((HL_ if self.hloop == 1 else 1) * nqc + HDN_ * nqd)
            ks = lin % nks
            lin = lin // nks
        dense_n = HDN_ * nqd
        qt0 = Int32(0)
        hz = Int32(0)
        is_dense = lin < dense_n
        dl = lin
        ll = lin - dense_n
        if const_expr(self.list_first):
            list_n = (HL_ if self.hloop == 1 else 1) * nqc
            is_dense = lin >= list_n
            dl = lin - list_n
            ll = lin
        if is_dense:
            qt0 = dl // HDN_
            hz = dl - qt0 * HDN_
            qt0 = qt0 + qoffd
        else:
            lh = Int32(0)
            qtl = ll
            if const_expr(self.hloop == 1):
                qtl = ll // HL_
                lh = ll - qtl * HL_
            qt0 = qtl + qoff
            hz = HDN_ + lh
        b0 = qt0 // nqt_k
        qt0 = qt0 - b0 * nqt_k
        _hb = hz + HL_
        if hz >= H_ - HL_:
            _hb = hz - (H_ - HL_)
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(Smem)
        sQ = st.sQ.get_tensor(sQ_layout)
        sK = st.sK.get_tensor(sKV_layout)
        sV = st.sV.get_tensor(sKV_layout)
        sDen = st.sDen.get_tensor(
            cute.make_layout((4, 16, DEN_LD), stride=(16 * DEN_LD, DEN_LD, 1))
        )
        sWS = st.sDen.get_tensor(cute.make_layout((TM + 2 * TN, 4), stride=(4, 1)))
        sRow = st.sRow.get_tensor(cute.make_layout(1))
        sRed = st.sRed.get_tensor(cute.make_layout(1))
        sCol = st.sCol.get_tensor(cute.make_layout(4))
        sIdx = st.sIdx.get_tensor(cute.make_layout(KIDX))
        sO = st.sQ.get_tensor(cute.make_layout((TM, OLD), stride=(OLD, 1)), dtype=Float32)
        sTap = st.sTap.get_tensor(cute.make_layout(CM_TAP_FLOATS))
        if const_expr(self.only == 2 and self.selfdense):
            if hz < HDN_:
                self.body_dense(
                    qt0,
                    b0,
                    hz,
                    mDCnt,
                    mDIdx,
                    mQ,
                    mK,
                    mV,
                    mAmask,
                    mSid,
                    mHm,
                    mPos,
                    mParams,
                    mTI,
                    mRP,
                    mTC,
                    mTB,
                    mRB,
                    mO,
                    mO32,
                    mLSE,
                    scale,
                    N,
                    nqt_k,
                    Nc,
                    g0,
                    tcw,
                    q_sP,
                    q_sH,
                    q_sN,
                    k_sP,
                    k_sH,
                    k_sN,
                    v_sP,
                    v_sH,
                    v_sN,
                    o_sP,
                    o_sN,
                    o_sH,
                    tiled_mma,
                    atom_cp,
                    tcopy,
                    sQ,
                    sK,
                    sV,
                    sDen,
                    sWS,
                    sCol,
                    sIdx,
                    sO,
                    ks,
                    nks,
                    mO32,
                    mLSE,
                )
            else:
                cute.arch.griddepcontrol_wait()
                own7 = Boolean(True)
                if mode >= 0:
                    own7 = mTI[(Int64(b0) * Int64(nqt_k) + qt0) * TI_W + 7] == mode
                if own7:
                    self.body(
                        qt0,
                        b0,
                        hz,
                        mQ,
                        mK,
                        mV,
                        mAmask,
                        mSid,
                        mHm,
                        mCnt,
                        mWJ,
                        mWLP,
                        mWSC,
                        mWLW,
                        mWD,
                        mD,
                        mTO,
                        mPos,
                        mParams,
                        mTI,
                        mUC,
                        mRP,
                        mTC,
                        mTB,
                        mRB,
                        mO,
                        mO32,
                        mLSE,
                        scale,
                        cubic,
                        N,
                        nqt_k,
                        Nc,
                        slot,
                        q_sP,
                        q_sH,
                        q_sN,
                        k_sP,
                        k_sH,
                        k_sN,
                        v_sP,
                        v_sH,
                        v_sN,
                        o_sP,
                        o_sN,
                        o_sH,
                        ws0,
                        sQ_layout,
                        sKV_layout,
                        tiled_mma,
                        atom_cp,
                        tcopy,
                        tcopy32,
                        Smem,
                        sQ,
                        sK,
                        sV,
                        sDen,
                        sWS,
                        sRow,
                        sRed,
                        sCol,
                        sIdx,
                        sO,
                        sTap,
                        True,
                        ks,
                        nks,
                    )
        elif const_expr(self.only == 2):
            if const_expr(CMP and not self.kpart and self.minb != 2):
                if (
                    is_dense
                    & (mParams[4] < Float32(DC_C1MAX))
                    & (mParams[4] >= Float32(LPT_C1MIN))
                    & (nqd <= 128 * LPT_CH)
                ):
                    cute.arch.griddepcontrol_wait()
                    tid_l, _, _ = cute.arch.thread_idx()
                    qt0 = (
                        self.lpt_tile(
                            dl // HDN_,
                            nqd,
                            tid_l,
                            mDCnt,
                            qoffd,
                            cute.recast_ptr(st.sDen.data_ptr(), dtype=Int32),
                        )
                        + qoffd
                    )
                    b0 = qt0 // nqt_k
                    qt0 = qt0 - b0 * nqt_k
            tir = Int64(b0) * Int64(nqt_k) + qt0
            hd = (hz if hz < HDN_ else hz - HDN_) + HL_
            if const_expr(HMASK_W == 1):
                dlive = (mTI[tir * TI_W + 2] >> hd) & Int32(1)
            else:
                dlive = (mTI[tir * TI_W + 2 + 4 * (hd >> 5)] >> (hd & Int32(31))) & Int32(1)
            if hz < HDN_:
                if const_expr(self.kpart):
                    if dlive == 0:
                        tid_e, _, _ = cute.arch.thread_idx()
                        if tid_e < TM:
                            i_e = qt0 * TM + tid_e
                            if i_e < N:
                                pb_e = (((Int64(b0) * Int64(N) + i_e) * H_ + hd) * nks + ks) * 2
                                mLSE[pb_e] = Float32(float("-inf"))
                                mLSE[pb_e + 1] = Float32(0.0)
                if dlive != 0:
                    if const_expr(CMP):
                        if mParams[4] < Float32(DC_C1MAX if self.minb != 2 else DC_C1MAX_MB2):
                            self.body_dense_c(
                                qt0,
                                b0,
                                hz,
                                mDCnt,
                                mDIdx,
                                mQ,
                                mK,
                                mV,
                                mAmask,
                                mSid,
                                mHm,
                                mPos,
                                mParams,
                                mTI,
                                mRP,
                                mTC,
                                mTB,
                                mRB,
                                mO,
                                mO32,
                                mLSE,
                                scale,
                                N,
                                nqt_k,
                                Nc,
                                g0,
                                tcw,
                                q_sP,
                                q_sH,
                                q_sN,
                                k_sP,
                                k_sH,
                                k_sN,
                                v_sP,
                                v_sH,
                                v_sN,
                                o_sP,
                                o_sN,
                                o_sH,
                                tiled_mma,
                                atom_cp,
                                tcopy,
                                sQ,
                                sK,
                                sV,
                                sDen,
                                sWS,
                                sCol,
                                sIdx,
                                sO,
                                ks,
                                nks,
                                mO32,
                                mLSE,
                            )
                        else:
                            self.body_dense(
                                qt0,
                                b0,
                                hz,
                                mDCnt,
                                mDIdx,
                                mQ,
                                mK,
                                mV,
                                mAmask,
                                mSid,
                                mHm,
                                mPos,
                                mParams,
                                mTI,
                                mRP,
                                mTC,
                                mTB,
                                mRB,
                                mO,
                                mO32,
                                mLSE,
                                scale,
                                N,
                                nqt_k,
                                Nc,
                                g0,
                                tcw,
                                q_sP,
                                q_sH,
                                q_sN,
                                k_sP,
                                k_sH,
                                k_sN,
                                v_sP,
                                v_sH,
                                v_sN,
                                o_sP,
                                o_sN,
                                o_sH,
                                tiled_mma,
                                atom_cp,
                                tcopy,
                                sQ,
                                sK,
                                sV,
                                sDen,
                                sWS,
                                sCol,
                                sIdx,
                                sO,
                                ks,
                                nks,
                                mO32,
                                mLSE,
                            )
                    else:
                        self.body_dense(
                            qt0,
                            b0,
                            hz,
                            mDCnt,
                            mDIdx,
                            mQ,
                            mK,
                            mV,
                            mAmask,
                            mSid,
                            mHm,
                            mPos,
                            mParams,
                            mTI,
                            mRP,
                            mTC,
                            mTB,
                            mRB,
                            mO,
                            mO32,
                            mLSE,
                            scale,
                            N,
                            nqt_k,
                            Nc,
                            g0,
                            tcw,
                            q_sP,
                            q_sH,
                            q_sN,
                            k_sP,
                            k_sH,
                            k_sN,
                            v_sP,
                            v_sH,
                            v_sN,
                            o_sP,
                            o_sN,
                            o_sH,
                            tiled_mma,
                            atom_cp,
                            tcopy,
                            sQ,
                            sK,
                            sV,
                            sDen,
                            sWS,
                            sCol,
                            sIdx,
                            sO,
                            ks,
                            nks,
                            mO32,
                            mLSE,
                        )
            else:
                own = Boolean(True)
                if mode >= 0:
                    own = mTI[(Int64(b0) * Int64(nqt_k) + qt0) * TI_W + 7] == mode
                if own:
                    self.body(
                        qt0,
                        b0,
                        hz,
                        mQ,
                        mK,
                        mV,
                        mAmask,
                        mSid,
                        mHm,
                        mCnt,
                        mWJ,
                        mWLP,
                        mWSC,
                        mWLW,
                        mWD,
                        mD,
                        mTO,
                        mPos,
                        mParams,
                        mTI,
                        mUC,
                        mRP,
                        mTC,
                        mTB,
                        mRB,
                        mO,
                        mO32,
                        mLSE,
                        scale,
                        cubic,
                        N,
                        nqt_k,
                        Nc,
                        slot,
                        q_sP,
                        q_sH,
                        q_sN,
                        k_sP,
                        k_sH,
                        k_sN,
                        v_sP,
                        v_sH,
                        v_sN,
                        o_sP,
                        o_sN,
                        o_sH,
                        ws0,
                        sQ_layout,
                        sKV_layout,
                        tiled_mma,
                        atom_cp,
                        tcopy,
                        tcopy32,
                        Smem,
                        sQ,
                        sK,
                        sV,
                        sDen,
                        sWS,
                        sRow,
                        sRed,
                        sCol,
                        sIdx,
                        sO,
                        sTap,
                        True,
                        ks,
                        nks,
                    )
                if const_expr(not self.kpart):
                    if dlive == 0:
                        self.zero_head(qt0 * TM, b0, hd, N, mO32, mO, mLSE, o_sP, o_sN, o_sH)
        else:
            if mTI[(Int64(b0) * Int64(nqt_k) + qt0) * TI_W + 7] == mode:
                if const_expr(self.hloop == 1):
                    self.body(
                        qt0,
                        b0,
                        hz,
                        mQ,
                        mK,
                        mV,
                        mAmask,
                        mSid,
                        mHm,
                        mCnt,
                        mWJ,
                        mWLP,
                        mWSC,
                        mWLW,
                        mWD,
                        mD,
                        mTO,
                        mPos,
                        mParams,
                        mTI,
                        mUC,
                        mRP,
                        mTC,
                        mTB,
                        mRB,
                        mO,
                        mO32,
                        mLSE,
                        scale,
                        cubic,
                        N,
                        nqt_k,
                        Nc,
                        slot,
                        q_sP,
                        q_sH,
                        q_sN,
                        k_sP,
                        k_sH,
                        k_sN,
                        v_sP,
                        v_sH,
                        v_sN,
                        o_sP,
                        o_sN,
                        o_sH,
                        ws0,
                        sQ_layout,
                        sKV_layout,
                        tiled_mma,
                        atom_cp,
                        tcopy,
                        tcopy32,
                        Smem,
                        sQ,
                        sK,
                        sV,
                        sDen,
                        sWS,
                        sRow,
                        sRed,
                        sCol,
                        sIdx,
                        sO,
                        sTap,
                        True,
                    )
                else:
                    for hh in cutlass.range(self.hloop, unroll=1):
                        self.body(
                            qt0,
                            b0,
                            hz + hh,
                            mQ,
                            mK,
                            mV,
                            mAmask,
                            mSid,
                            mHm,
                            mCnt,
                            mWJ,
                            mWLP,
                            mWSC,
                            mWLW,
                            mWD,
                            mD,
                            mTO,
                            mPos,
                            mParams,
                            mTI,
                            mUC,
                            mRP,
                            mTC,
                            mTB,
                            mRB,
                            mO,
                            mO32,
                            mLSE,
                            scale,
                            cubic,
                            N,
                            nqt_k,
                            Nc,
                            slot,
                            q_sP,
                            q_sH,
                            q_sN,
                            k_sP,
                            k_sH,
                            k_sN,
                            v_sP,
                            v_sH,
                            v_sN,
                            o_sP,
                            o_sN,
                            o_sH,
                            ws0,
                            sQ_layout,
                            sKV_layout,
                            tiled_mma,
                            atom_cp,
                            tcopy,
                            tcopy32,
                            Smem,
                            sQ,
                            sK,
                            sV,
                            sDen,
                            sWS,
                            sRow,
                            sRed,
                            sCol,
                            sIdx,
                            sO,
                            sTap,
                            True,
                        )
                        cute.arch.barrier()
                    if const_expr(self.fuse_d):
                        tidx_d, _, _ = cute.arch.thread_idx()
                        wid_d = tidx_d // 32
                        lane_d = tidx_d % 32
                        pdA = cute.recast_ptr(sQ.iterator, dtype=cutlass.Float16)
                        sA_d = cute.make_tensor(
                            pdA + cute.assume(wid_d * (D_M * DA_LD), divby=8),
                            cute.make_layout((D_M, 16), stride=(DA_LD, 1)),
                        )
                        sB_d = cute.make_tensor(
                            pdA
                            + cute.assume(DK_WARPS * D_M * DA_LD + wid_d * (24 * DA_LD), divby=8),
                            cute.make_layout((24, 16), stride=(1, 24)),
                        )
                        pdL = cute.recast_ptr(pdA + DK_WARPS * (D_M + 24) * DA_LD, dtype=Float32)
                        sL_d = cute.make_tensor(
                            pdL + wid_d * (2 * D_M), cute.make_layout((2, D_M), stride=(D_M, 1))
                        )
                        for rr in cutlass.range(TM // DK_WARPS, unroll=1):
                            i_d = qt0 * TM + wid_d * (TM // DK_WARPS) + rr
                            if i_d < N:
                                _dpair_row(
                                    b0 * N + i_d,
                                    lane_d,
                                    sA_d,
                                    sB_d,
                                    sL_d,
                                    tiled_mma_d,
                                    mCnt,
                                    mWD,
                                    mWLW,
                                    mWLP,
                                    mLSE,
                                    mHm,
                                    mD,
                                    N,
                                    cubic,
                                    ws0,
                                    slot,
                                    Int32(0),
                                    sL_d,
                                    1,
                                )
        cute.arch.griddepcontrol_wait()

    @cute.jit
    def body(
        self,
        qt: Int32,
        b: Int32,
        hz: Int32,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mCnt: cute.Tensor,
        mWJ: cute.Tensor,
        mWLP: cute.Tensor,
        mWSC: cute.Tensor,
        mWLW: cute.Tensor,
        mWD: cute.Tensor,
        mD: cute.Tensor,
        mTO: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mTI: cute.Tensor,
        mUC: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mTB: cute.Tensor,
        mRB: cute.Tensor,
        mO: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        cubic: Float32,
        N: Int32,
        nqt_k: Int32,
        Nc: Int32,
        slot: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int32,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        ws0: Int64,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        tcopy32: cute.TiledCopy,
        Smem: cutlass.Constexpr,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sDen: cute.Tensor,
        sWS: cute.Tensor,
        sRow: cute.Tensor,
        sRed: cute.Tensor,
        sCol: cute.Tensor,
        sIdx: cute.Tensor,
        sO: cute.Tensor,
        sTap: cute.Tensor,
        is_list: cutlass.Constexpr,
        ks=0,
        nks=1,
    ):
        if const_expr(CMP):
            self.body8c(
                qt,
                b,
                hz,
                mQ,
                mK,
                mV,
                mAmask,
                mSid,
                mHm,
                mCnt,
                mWJ,
                mWLP,
                mWSC,
                mWLW,
                mWD,
                mD,
                mTO,
                mPos,
                mParams,
                mTI,
                mUC,
                mRP,
                mTC,
                mTB,
                mRB,
                mO,
                mO32,
                mLSE,
                scale,
                cubic,
                N,
                nqt_k,
                Nc,
                slot,
                q_sP,
                q_sH,
                q_sN,
                k_sP,
                k_sH,
                k_sN,
                v_sP,
                v_sH,
                v_sN,
                o_sP,
                o_sN,
                o_sH,
                ws0,
                sQ_layout,
                sKV_layout,
                tiled_mma,
                atom_cp,
                tcopy,
                tcopy32,
                Smem,
                sQ,
                sK,
                sV,
                sDen,
                sWS,
                sRow,
                sRed,
                sCol,
                sIdx,
                sO,
                sTap,
                is_list,
                ks,
                nks,
            )
        else:
            self.body16(
                qt,
                b,
                hz,
                mQ,
                mK,
                mV,
                mAmask,
                mSid,
                mHm,
                mCnt,
                mWJ,
                mWLP,
                mWSC,
                mWLW,
                mWD,
                mD,
                mTO,
                mPos,
                mParams,
                mTI,
                mUC,
                mRP,
                mTC,
                mTB,
                mRB,
                mO,
                mO32,
                mLSE,
                scale,
                cubic,
                N,
                nqt_k,
                Nc,
                slot,
                q_sP,
                q_sH,
                q_sN,
                k_sP,
                k_sH,
                k_sN,
                v_sP,
                v_sH,
                v_sN,
                o_sP,
                o_sN,
                o_sH,
                ws0,
                sQ_layout,
                sKV_layout,
                tiled_mma,
                atom_cp,
                tcopy,
                tcopy32,
                Smem,
                sQ,
                sK,
                sV,
                sDen,
                sWS,
                sRow,
                sRed,
                sCol,
                sIdx,
                sO,
                sTap,
                is_list,
                ks,
                nks,
            )

    @cute.jit
    def body16(
        self,
        qt: Int32,
        b: Int32,
        hz: Int32,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mCnt: cute.Tensor,
        mWJ: cute.Tensor,
        mWLP: cute.Tensor,
        mWSC: cute.Tensor,
        mWLW: cute.Tensor,
        mWD: cute.Tensor,
        mD: cute.Tensor,
        mTO: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mTI: cute.Tensor,
        mUC: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mTB: cute.Tensor,
        mRB: cute.Tensor,
        mO: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        cubic: Float32,
        N: Int32,
        nqt_k: Int32,
        Nc: Int32,
        slot: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int32,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        ws0: Int64,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        tcopy32: cute.TiledCopy,
        Smem: cutlass.Constexpr,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sDen: cute.Tensor,
        sWS: cute.Tensor,
        sRow: cute.Tensor,
        sRed: cute.Tensor,
        sCol: cute.Tensor,
        sIdx: cute.Tensor,
        sO: cute.Tensor,
        sTap: cute.Tensor,
        is_list: cutlass.Constexpr,
        ks: Int32,
        nks: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        r0 = qt * TM
        bN64 = Int64(b) * Int64(N)
        wraw_e = Int32(0)
        if const_expr(is_list):
            wraw_e = mCnt[bN64 + cute.math.min(r0 + wid * 16 + lane % 16, N - 1)]
        ti = cute.make_tensor(mTI.iterator + Int64(b * nqt_k + qt) * TI_W, cute.make_layout(TI_W))
        jlo = ti[0]
        jhi = ti[1]
        if const_expr(HMASK_W == 1):
            anylive = (ti[2] >> h) & Int32(1)
        else:
            anylive = (ti[2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
        jlo = jlo - jlo % TN
        ntiles = Int32(0)
        umode = Int32(0)
        ucnt = Int32(1)
        nidx = Int32(0)
        if const_expr(is_list):
            U = ti[3]
            if const_expr(self.minb == 2):
                umode = Int32(1)
                jlo = Int32(0)
                ntiles = (U + TN - 1) // TN
                ucnt = cute.math.max(U // CW, Int32(1))
                nidx = U // CW
            else:
                if U >= 0:
                    umode = Int32(1)
                    jlo = Int32(0)
                    ntiles = (U + TN - 1) // TN
                    ucnt = cute.math.max(U // CW, Int32(1))
                    nidx = U // CW
                else:
                    if jhi >= jlo:
                        ntiles = (jhi - jlo + TN) // TN
        t0 = Int32(0)
        t1 = ntiles
        if const_expr(self.kpart):
            t0 = (ntiles * ks) // nks
            t1 = (ntiles * (ks + 1)) // nks
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        qld = cute.make_rmem_tensor(cute.make_layout(1), Int32)
        qld[0] = Int32(0)
        sVt = cute.composition(sV, cute.make_ordered_layout((DH_, TN, 2), order=(1, 0, 2)))
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, DH_)), Float32)
        acc_O.fill(0.0)
        ldsm = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        ldsm_t = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )
        s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(tidx)
        s_thr_K = cute.make_tiled_copy_B(ldsm, tiled_mma).get_slice(tidx)
        tSsQ = s_thr_Q.partition_S(sQ)
        tSsK = s_thr_K.partition_S(sK)
        tSrQ_v = s_thr_Q.retile(tSrQ)
        tSrK_v = s_thr_K.retile(tSrK)
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 0]))
        s_thr_V = cute.make_tiled_copy_B(ldsm_t, tiled_mma).get_slice(tidx)
        tOsVt = s_thr_V.partition_S(sVt)
        tOrVt_v = s_thr_V.retile(tOrVt)
        cS = cute.make_identity_tensor((TM, TN))
        tScS = _mn_view(thr_mma.partition_C(cS))
        cO = cute.make_identity_tensor((TM, DH_))
        tOcO = _mn_view(thr_mma.partition_C(cO))
        acc_O_mn = _mn_view(acc_O)
        NR = cute.size(acc_O_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        NCO = cute.size(acc_O_mn, mode=[1])
        row_max = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        row_sum = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        for r in cutlass.range_constexpr(NR):
            row_max[r] = Float32(32.0)
            row_sum[r] = Float32(0.0)
        wrow = lane % 16
        whalf = lane // 16
        wi = r0 + wid * 16 + wrow
        wcnt = Int32(0)
        wsorted = Int32(1)
        if const_expr(is_list):
            if wi < N:
                wraw = wraw_e
                wcnt = wraw & Int32(0xFFFFF)
                if (wraw & Int32(1 << 20)) != Int32(0):
                    wsorted = Int32(0)
        wgi = bN64 + wi
        to_r = cute.make_tensor(mTO.iterator + wgi * (TMAX + 1), cute.make_layout(TMAX + 1))
        wwi = wgi - ws0
        wj_r = cute.make_tensor(mWJ.iterator + wwi * slot, cute.make_layout(slot))
        wlp_r = cute.make_tensor(
            mWLP.iterator + wwi * (slot * HL_) + Int64(h) * slot, cute.make_layout(slot)
        )
        wsc_r = cute.make_tensor(
            mWLP.iterator + wwi * (slot * HL_) + Int64(h) * slot, cute.make_layout(slot)
        )
        wt_r = cute.make_tensor(mWSC.iterator + wwi * slot, cute.make_layout(slot))
        cm_m2 = mParams[3] * Float32(LOG2E)
        scale2 = scale * Float32(LOG2E)
        ninf = Float32(float("-inf"))
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        vbase = Int64(b) * v_sP + Int64(h) * v_sH
        thr_cp = tcopy.get_slice(tidx)
        if anylive != 0:
            cur_lo = Int32(0)
            cur_hi = wcnt
            nx_hi = wcnt
            if const_expr(is_list):
                if (wsorted != 0) & (wcnt > 0) & (t1 > t0):
                    ta0 = jlo // TN + t0
                    cur_lo = to_r[ta0].to(Int32)
                    cur_hi = to_r[ta0 + 1].to(Int32)
                    if t1 - t0 > 1:
                        nx_hi = to_r[ta0 + 2].to(Int32)
            self.load_rows(
                atom_cp, mQ, qbase, q_sN, r0, N, thr_cp.partition_D(sQ), tidx, Int32(0), sIdx, ucnt
            )
            cute.arch.cp_async_commit_group()
            uc_g = cute.make_tensor(
                mUC.iterator + cute.assume(Int64(b * nqt_k + qt) * UCAP, divby=UCAP),
                cute.make_layout(UCAP),
            )
            uc_r = uc_g
            if const_expr(CW == 32):
                for it_s in cutlass.range((nidx + 127) // 128, unroll=1):
                    e_s = it_s * 128 + tidx
                    if e_s < cute.math.min(nidx, Int32(KIDX)):
                        sIdx[e_s] = uc_g[e_s]
                uc_r = sIdx
            pf_j = cute.make_rmem_tensor(cute.make_layout(NPF), Int32)
            pf_w = cute.make_rmem_tensor(cute.make_layout(NPF), Float32)
            pf_j2 = cute.make_rmem_tensor(cute.make_layout(NPF), Int32)
            pf_w2 = cute.make_rmem_tensor(cute.make_layout(NPF), Float32)
            if const_expr(is_list):
                for u in cutlass.range_constexpr(NPF):
                    k_p = cur_lo + whalf + 2 * u
                    if k_p < cur_hi:
                        pf_j[u] = wj_r[k_p]
            cute.arch.barrier()
            cid = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
            if t1 > t0:
                kb0 = jlo + t0 * TN
                self.fetch_cid(cid, uc_r, kb0, umode, ucnt)
                self.load_kv8(
                    atom_cp,
                    thr_cp,
                    mK,
                    mV,
                    kbase,
                    vbase,
                    k_sN,
                    v_sN,
                    sK,
                    sV,
                    kb0,
                    Int32(0),
                    Nc,
                    tidx,
                    umode,
                    uc_r,
                    ucnt,
                    cid,
                )
            cute.arch.cp_async_commit_group()
            if const_expr(is_list):
                cute.arch.griddepcontrol_wait()
                self.zero_tap(sIdx, sTap, wid, lane)
            if const_expr(is_list):
                for u in cutlass.range_constexpr(NPF):
                    k_p = cur_lo + whalf + 2 * u
                    if k_p < cur_hi:
                        pf_w[u] = wlp_r[k_p]
                        pf_w2[u] = wt_r[k_p]
            for tt in cutlass.range(t1 - t0, unroll=1):
                t = t0 + tt
                stage = tt % 2
                kb = jlo + t * TN
                kbn = kb + TN
                if t + 1 < t1:
                    self.fetch_cid(cid, uc_r, kbn, umode, ucnt)
                nrem = Int32(0)
                if const_expr(is_list):
                    nrem = cute.math.max((cur_hi - cur_lo - whalf + 1) // 2 - NPF, Int32(0))
                    hv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    hv4.fill(ninf)
                    for q in cutlass.range_constexpr(16 * TN // 128):
                        e = (lane + 32 * q) * 4
                        hrow = cute.make_tensor(
                            sDen.iterator
                            + cute.assume(wid * 16 * DEN_LD + (e // TN) * DEN_LD + e % TN, divby=4),
                            cute.make_layout(4),
                        )
                        hrow.store(hv4.load())
                    cute.arch.sync_warp()
                    nlane = (cur_hi - cur_lo - whalf + 1) // 2
                    for u in cutlass.range_constexpr(NPF):
                        jj = pf_j[u] - kb
                        lp = pf_w[u]
                        if (Int32(u) < nlane) & (jj >= 0) & (jj < TN) & (lp == lp):
                            sDen[wid, wrow, jj] = lp
                            cm_tu = pf_w2[u]
                            cute.make_tensor(
                                cm_tptr(sIdx, sTap, wid, wrow, jj, 4), cute.make_layout(1)
                            )[0] = cm_tu
                    for mb in cutlass.range((nrem + NB8 - 1) // NB8, unroll=1):
                        bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                        bw = cute.make_rmem_tensor(cute.make_layout(NB8), Float32)
                        bt = cute.make_rmem_tensor(cute.make_layout(NB8), Float32)
                        for u in cutlass.range_constexpr(NB8):
                            k = cute.math.min(cur_lo + whalf + 2 * (NPF + NB8 * mb + u), cur_hi - 1)
                            bj[u] = wj_r[k]
                            bw[u] = wlp_r[k]
                            bt[u] = wt_r[k]
                        for u in cutlass.range_constexpr(NB8):
                            k = cur_lo + whalf + 2 * (NPF + NB8 * mb + u)
                            jj = bj[u] - kb
                            lp = bw[u]
                            ok = (k < cur_hi) & (jj >= 0) & (jj < TN) & (lp == lp)
                            jjs = jj if ok else Int32(TN + whalf)
                            sDen[wid, wrow, jjs] = lp
                            if ok:
                                cute.make_tensor(
                                    cm_tptr(sIdx, sTap, wid, wrow, jj, 4), cute.make_layout(1)
                                )[0] = bt[u]
                    if t + 1 < t1:
                        nlo = cur_hi
                        if wsorted == 0:
                            nlo = Int32(0)
                        self.prefetch(pf_j2, pf_w, wj_r, wlp_r, nlo + whalf, nx_hi)
                        self.prefetch_t_only(pf_w2, wt_r, nlo + whalf, nx_hi)
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                if t + 1 < t1:
                    self.load_kv8(
                        atom_cp,
                        thr_cp,
                        mK,
                        mV,
                        kbase,
                        vbase,
                        k_sN,
                        v_sN,
                        sK,
                        sV,
                        kbn,
                        1 - stage,
                        Nc,
                        tidx,
                        umode,
                        uc_r,
                        ucnt,
                        cid,
                    )
                cute.arch.cp_async_commit_group()
                act = Int32(1)
                if const_expr(is_list):
                    hasv = Int32(0)
                    if (wsorted == 0) | (cur_hi > cur_lo):
                        hasv = Int32(1)
                    if not cute.arch.vote_any_sync(hasv != 0):
                        act = Int32(0)
                acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), Float32)
                acc_S.fill(0.0)
                tSsK_s = tSsK[None, None, None, stage]
                if act != 0:
                    self.qk_block(
                        acc_S,
                        s_thr_Q,
                        s_thr_K,
                        tSsQ,
                        tSsK_s,
                        tSrQ_v,
                        tSrK_v,
                        tSrQ,
                        tSrK,
                        tiled_mma,
                        qld,
                    )
                acc_S_mn = _mn_view(acc_S)
                if act != 0:
                    if const_expr(self.minb == 3):
                        self.scale_only(acc_S_mn, scale2)
                        self.list_epi(acc_S_mn, tScS, sDen, sIdx, sTap, wid, cm_m2, False)
                    else:
                        self.scale_only(acc_S_mn, scale2)
                        self.list_epi(acc_S_mn, tScS, sDen, sIdx, sTap, wid, cm_m2, False)
                if const_expr(CW == 32):
                    rP = cute.make_rmem_tensor_like(acc_S, self.dtype)
                    rP_mn = _mn_view(rP)
                    p2f = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    if act != 0:
                        for r_sx in cutlass.range_constexpr(NR):
                            ls_sx = row_sum[r_sx]
                            for c2_sx in cutlass.range_constexpr(NCS // 2):
                                pa = cute.math.exp2(
                                    acc_S_mn[r_sx, 2 * c2_sx] - Float32(32.0), fastmath=True
                                )
                                pb = cute.math.exp2(
                                    acc_S_mn[r_sx, 2 * c2_sx + 1] - Float32(32.0), fastmath=True
                                )
                                p2f[0] = pa
                                p2f[1] = pb
                                p2h = p2f.load().to(self.dtype)
                                rP_mn[r_sx, 2 * c2_sx] = p2h[0]
                                rP_mn[r_sx, 2 * c2_sx + 1] = p2h[1]
                                acc_S_mn[r_sx, 2 * c2_sx] = pa
                                acc_S_mn[r_sx, 2 * c2_sx + 1] = pb
                                ls_sx = ls_sx + pa
                                ls_sx = ls_sx + pb
                            row_sum[r_sx] = ls_sx
                    if act != 0:
                        tOrP = cute.make_tensor(rP.iterator, _frgA_layout(rP.layout))
                        rPLo = cute.make_rmem_tensor_like(rP)
                        rPLo.store((acc_S.load() - rP.load().to(Float32)).to(self.dtype))
                        tOrPLo = cute.make_tensor(rPLo.iterator, _frgA_layout(rPLo.layout))
                        tOsVt_s = tOsVt[None, None, None, stage]
                        for kk_pv in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                            cute.copy(
                                s_thr_V, tOsVt_s[None, None, kk_pv], tOrVt_v[None, None, kk_pv]
                            )
                            cute.gemm(
                                tiled_mma,
                                acc_O,
                                tOrP[None, None, kk_pv],
                                tOrVt[None, None, kk_pv],
                                acc_O,
                            )
                            cute.gemm(
                                tiled_mma,
                                acc_O,
                                tOrPLo[None, None, kk_pv],
                                tOrVt[None, None, kk_pv],
                                acc_O,
                            )
                else:
                    if const_expr(CW == 16):
                        rP = cute.make_rmem_tensor_like(acc_S, self.dtype)
                    tOsVt_s = tOsVt[None, None, None, stage]
                    NCH = NCS // 2
                    mxv = cute.make_rmem_tensor(cute.make_layout(NR * NCH), Float32)
                    alv = cute.make_rmem_tensor(cute.make_layout(NR * NCH), Float32)
                    muv = cute.make_rmem_tensor(cute.make_layout(NR * NCH), Float32)
                    lmask = Int32(0)
                    if act != 0:
                        for cj in cutlass.range_constexpr(NCH):
                            for r_sx in cutlass.range_constexpr(NR):
                                mxv[r_sx * NCH + cj] = cute.arch.fmax(
                                    acc_S_mn[r_sx, 2 * cj], acc_S_mn[r_sx, 2 * cj + 1]
                                )
                        for e in cutlass.range_constexpr(NR * NCH):
                            v1 = cute.arch.fmax(
                                mxv[e], cute.arch.shuffle_sync_bfly(mxv[e], offset=1)
                            )
                            mxv[e] = cute.arch.fmax(v1, cute.arch.shuffle_sync_bfly(v1, offset=2))
                        for r_sx in cutlass.range_constexpr(NR):
                            m_run = row_max[r_sx]
                            for cj in cutlass.range_constexpr(NCH):
                                mx_sx = mxv[r_sx * NCH + cj]
                                if mx_sx > ninf:
                                    lmask = lmask | Int32(1 << cj)
                                m_old_sx = m_run
                                alpha_sx = Float32(1.0)
                                if mx_sx > m_old_sx:
                                    m_run = mx_sx
                                    lmask = lmask | Int32(1 << (NCH + cj))
                                m_use_sx = m_run
                                if m_run == ninf:
                                    m_use_sx = Float32(0.0)
                                if const_expr(CW == 16):
                                    alpha_sx = cute.math.exp2(m_old_sx - m_use_sx, fastmath=True)
                                alv[r_sx * NCH + cj] = alpha_sx
                                muv[r_sx * NCH + cj] = m_use_sx
                            row_max[r_sx] = m_run
                        for r_sx in cutlass.range_constexpr(NR):
                            for cj in cutlass.range_constexpr(NCH):
                                acc_S_mn[r_sx, 2 * cj] = cute.math.exp2(
                                    acc_S_mn[r_sx, 2 * cj] - muv[r_sx * NCH + cj], fastmath=True
                                )
                                acc_S_mn[r_sx, 2 * cj + 1] = cute.math.exp2(
                                    acc_S_mn[r_sx, 2 * cj + 1] - muv[r_sx * NCH + cj], fastmath=True
                                )
                        for r_sx in cutlass.range_constexpr(NR):
                            ls_sx = row_sum[r_sx]
                            for cj in cutlass.range_constexpr(NCH):
                                ls_sx = ls_sx * alv[r_sx * NCH + cj]
                                ls_sx = ls_sx + acc_S_mn[r_sx, 2 * cj]
                                ls_sx = ls_sx + acc_S_mn[r_sx, 2 * cj + 1]
                            row_sum[r_sx] = ls_sx
                        if const_expr(CW == 16):
                            for pj in cutlass.range_constexpr(NCH // 2):
                                cj0 = 2 * pj
                                for r_sx in cutlass.range_constexpr(NR):
                                    a1 = alv[r_sx * NCH + cj0 + 1]
                                    acc_S_mn[r_sx, 2 * cj0], acc_S_mn[r_sx, 2 * cj0 + 1] = (
                                        cute.arch.mul_packed_f32x2(
                                            (acc_S_mn[r_sx, 2 * cj0], acc_S_mn[r_sx, 2 * cj0 + 1]),
                                            (a1, a1),
                                        )
                                    )
                        if const_expr(CW == 16):
                            rP.store(acc_S.load().to(self.dtype))
                    wm = cute.arch.warp_redux_sync(lmask, "or")
                    tOrP = cute.make_tensor(rP.iterator, _frgA_layout(rP.layout))
                    rPLo = cute.make_rmem_tensor_like(rP)
                    rPLo.store((acc_S.load() - rP.load().to(Float32)).to(self.dtype))
                    tOrPLo = cute.make_tensor(rPLo.iterator, _frgA_layout(rPLo.layout))
                    for pj in cutlass.range_constexpr(NCH // 2):
                        pmask = Int32((1 << (2 * pj)) | (1 << (2 * pj + 1)))
                        if (wm & (pmask << NCH)) != Int32(0):
                            for r in cutlass.range_constexpr(NR):
                                ap = alv[r * NCH + 2 * pj] * alv[r * NCH + 2 * pj + 1]
                                for c2 in cutlass.range_constexpr(NCO // 2):
                                    acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                        cute.arch.mul_packed_f32x2(
                                            (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]), (ap, ap)
                                        )
                                    )
                        if (wm & pmask) != Int32(0):
                            cute.copy(s_thr_V, tOsVt_s[None, None, pj], tOrVt_v[None, None, pj])
                            cute.gemm(
                                tiled_mma, acc_O, tOrP[None, None, pj], tOrVt[None, None, pj], acc_O
                            )
                            cute.gemm(
                                tiled_mma,
                                acc_O,
                                tOrPLo[None, None, pj],
                                tOrVt[None, None, pj],
                                acc_O,
                            )
                if const_expr(is_list):
                    cute.arch.sync_warp()
                    nlane = (cur_hi - cur_lo - whalf + 1) // 2
                    for u in cutlass.range_constexpr(NPF):
                        jj = pf_j[u] - kb
                        if (Int32(u) < nlane) & (jj >= 0) & (jj < TN):
                            wsc_r[cur_lo + whalf + 2 * u] = sDen[wid, wrow, jj]
                    for mb in cutlass.range((nrem + NB8 - 1) // NB8, unroll=1):
                        bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                        for u in cutlass.range_constexpr(NB8):
                            k = cute.math.min(cur_lo + whalf + 2 * (NPF + NB8 * mb + u), cur_hi - 1)
                            bj[u] = wj_r[k]
                        for u in cutlass.range_constexpr(NB8):
                            k = cur_lo + whalf + 2 * (NPF + NB8 * mb + u)
                            jj = bj[u] - kb
                            ok = (k < cur_hi) & (jj >= 0) & (jj < TN)
                            jjs = jj if ok else Int32(TN + whalf)
                            s2v = sDen[wid, wrow, jjs]
                            if ok:
                                wsc_r[k] = s2v
                    cute.arch.sync_warp()
                    if t + 1 < t1:
                        if (wsorted != 0) & (wcnt > 0):
                            cur_lo = cur_hi
                            cur_hi = nx_hi
                            if t + 2 < t1:
                                nx_hi = to_r[kb // TN + 3].to(Int32)
                        for u in cutlass.range_constexpr(NPF):
                            pf_j[u] = pf_j2[u]
            cute.arch.cp_async_wait_group(0)
        hmv = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        if const_expr(self.kpart):
            self.epilogue_part(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                mO32,
                mLSE,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                ks,
                nks,
            )
        else:
            self.epilogue(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                b,
                mO32,
                mO,
                mLSE,
                mHm,
                o_sP,
                o_sN,
                o_sH,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                hmv,
            )

    @cute.jit
    def fetch_cols(
        self,
        colv: cute.Tensor,
        ua_r: cute.Tensor,
        t: Int32,
        Uc: Int32,
        jbase: Int32,
        N: Int32,
        tidx: Int32,
    ):
        """Columns of this thread's four staged K/V rows of compacted key block t (slot columns of the tile record, or the aligned column sweep when the tile has no compacted record; never in the 2-CTA build)."""
        rr = tidx // 16
        for m in cutlass.range_constexpr(TN // 8):
            sl = t * TN + 8 * m + rr
            if const_expr(self.minb == 2):
                colv[m] = ua_r[sl]
            else:
                c = jbase + sl
                if Uc >= 0:
                    c = ua_r[sl]
                colv[m] = c

    @cute.jit
    def load_kv8c(
        self,
        atom_cp: cute.CopyAtom,
        thr_cp,
        mK: cute.Tensor,
        mV: cute.Tensor,
        kbase: Int64,
        vbase: Int64,
        k_sN: Int32,
        v_sN: Int32,
        sK: cute.Tensor,
        sV: cute.Tensor,
        stage: Int32,
        tidx: Int32,
        colv: cute.Tensor,
        nc1: Int32,
    ):
        tKs = thr_cp.partition_D(sK[None, None, stage])
        tVs = thr_cp.partition_D(sV[None, None, stage])
        c8 = Int64((tidx % 16) * 8)
        kb0 = kbase + c8
        vb0 = vbase + c8
        for m in cutlass.range_constexpr(cute.size(tKs.shape[1])):
            row = cute.math.min(colv[m], nc1)
            offk = kb0 + Int64(row) * Int64(k_sN)
            offv = vb0 + Int64(row) * Int64(v_sN)
            srck = cute.make_tensor(
                mK.iterator + cute.assume(offk, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            srcv = cute.make_tensor(
                mV.iterator + cute.assume(offv, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            cute.copy(atom_cp, srck, tKs[None, m, None])
            cute.copy(atom_cp, srcv, tVs[None, m, None])

    @cute.jit
    def scale_only(self, acc_S_mn: cute.Tensor, scale2: Float32):
        """Scale the score fragment to log2 units in place (the 2-CTA build: no saturation vote / second epilogue)."""
        NR = cute.size(acc_S_mn, mode=[0])
        NCS = cute.size(acc_S_mn, mode=[1])
        for r_sx in cutlass.range_constexpr(NR):
            for c2_sx in cutlass.range_constexpr(NCS // 2):
                acc_S_mn[r_sx, 2 * c2_sx], acc_S_mn[r_sx, 2 * c2_sx + 1] = (
                    cute.arch.mul_packed_f32x2(
                        (acc_S_mn[r_sx, 2 * c2_sx], acc_S_mn[r_sx, 2 * c2_sx + 1]), (scale2, scale2)
                    )
                )

    @cute.jit
    def scale_sat(self, acc_S_mn: cute.Tensor, scale2: Float32) -> Boolean:
        """Scale the score fragment to log2 units in place and vote whether EVERY score of the warp's block lies at / beyond the cap's fp32 saturation (|x| log2 e >= CM_SAT2): there cap(x) = sign(x) 10 bit-exactly (the full formula and 8 + 2 tanh both round to 10), so the epilogue takes the one-op clamp."""
        NR = cute.size(acc_S_mn, mode=[0])
        NCS = cute.size(acc_S_mn, mode=[1])
        all_sat = Boolean(True)
        for r_sx in cutlass.range_constexpr(NR):
            for c2_sx in cutlass.range_constexpr(NCS // 2):
                xa, xb = cute.arch.mul_packed_f32x2(
                    (acc_S_mn[r_sx, 2 * c2_sx], acc_S_mn[r_sx, 2 * c2_sx + 1]), (scale2, scale2)
                )
                acc_S_mn[r_sx, 2 * c2_sx] = xa
                acc_S_mn[r_sx, 2 * c2_sx + 1] = xb
                all_sat = all_sat & (cute.math.absf(xa) >= Float32(CM_SAT2))
                all_sat = all_sat & (cute.math.absf(xb) >= Float32(CM_SAT2))
        return cute.arch.vote_all_sync(all_sat)

    @cute.jit
    def cap_slow(self, acc_S_mn: cute.Tensor, sat: Boolean):
        """The exact smooth cap of every score of the fragment unless the block is saturated (sat: the warp's vote)."""
        NR = cute.size(acc_S_mn, mode=[0])
        NCS = cute.size(acc_S_mn, mode=[1])
        one = Int32(0) - cute.arch.vote_ballot_sync(Boolean(True))
        ncap = one
        if sat:
            ncap = Int32(0)
        for _ in cutlass.range(ncap, unroll=1):
            for r_sx in cutlass.range_constexpr(NR):
                for c_sx in cutlass.range_constexpr(NCS):
                    acc_S_mn[r_sx, c_sx] = cut_cap2(acc_S_mn[r_sx, c_sx])

    @cute.jit
    def zero_tap(self, sIdx: cute.Tensor, sTap: cute.Tensor, wid: Int32, lane: Int32):
        """Zero this warp's 16 x DEN_LD pair-taper words once per CTA, so a column no row of the warp stages reads a finite T (the epilogue's -inf mask then needs no select); later blocks leave finite stale tapers / P there."""
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        for i in cutlass.range_constexpr(5):
            e = lane + 32 * i
            rr = e // 10
            c = (e - rr * 10) * 4
            cute.make_tensor(cm_tptr(sIdx, sTap, wid, rr, c, 16), cute.make_layout(4)).store(
                z4.load()
            )
        cute.arch.sync_warp()

    @cute.jit
    def list_epi(
        self,
        acc_S_mn: cute.Tensor,
        tScS: cute.Tensor,
        sDen: cute.Tensor,
        sIdx: cute.Tensor,
        sTap: cute.Tensor,
        wid: Int32,
        cm_m2: Float32,
        fast: cutlass.Constexpr,
    ):
        """The list score epilogue of one block: z = T cap(x) + max(b, m) (log2 units) on a live pair, -inf on a column the row's list does not stage; the stored share correction z - b (dpair's p = 2^(score + lw log2 e - lse), so the image shares stay w_L / sum w); rmx = the row's max z over this thread's columns."""
        NR = cute.size(acc_S_mn, mode=[0])
        NCS = cute.size(acc_S_mn, mode=[1])
        for r_sx in cutlass.range_constexpr(NR):
            row_sx = tScS[r_sx, 0][0]
            lrow_sx = row_sx - wid * 16
            for c2_sx in cutlass.range_constexpr(NCS // 2):
                for e2 in cutlass.range_constexpr(2):
                    x2 = acc_S_mn[r_sx, 2 * c2_sx + e2]
                    if const_expr(fast):
                        acc_S_mn[r_sx, 2 * c2_sx + e2] = cute.arch.fmin(
                            x2, Float32(CM_CAP10), abs=True
                        )
                    else:
                        acc_S_mn[r_sx, 2 * c2_sx + e2] = cut_cap2(x2)
                col_sx = tScS[r_sx, 2 * c2_sx][1]
                bv_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                bt_sx = cute.make_tensor(
                    sDen.iterator
                    + cute.assume(wid * 16 * DEN_LD + lrow_sx * DEN_LD + col_sx, divby=2),
                    cute.make_layout(2),
                )
                bv_sx.store(bt_sx.load())
                tt_sx = cute.make_tensor(
                    cm_tptr(sIdx, sTap, wid, lrow_sx, col_sx, 8), cute.make_layout(2)
                ).load()
                for e2 in cutlass.range_constexpr(2):
                    bvl = bv_sx[e2]
                    cp = acc_S_mn[r_sx, 2 * c2_sx + e2]
                    fl = cute.arch.fmax(bvl, cute.math.fma(bvl, Float32(0.0), cm_m2))
                    zf = tt_sx[e2] * cp + fl
                    bv_sx[e2] = zf - bvl
                    acc_S_mn[r_sx, 2 * c2_sx + e2] = zf
                bt_sx.store(bv_sx.load())

    @cute.jit
    def dense_epi(
        self,
        acc_S_mn: cute.Tensor,
        tScS: cute.Tensor,
        sWS: cute.Tensor,
        sWKc: cute.Tensor,
        ha1: Float32,
        be1: Float32,
        m2: Float32,
        cm_ta: Float32,
        cm_tb: Float32,
        compact: cutlass.Constexpr,
        fast: cutlass.Constexpr,
    ):
        """The dense score epilogue of one block: z = t(d) cap(x) + bias (log2 units); rmx = the row's max z over this thread's columns."""
        NR = cute.size(acc_S_mn, mode=[0])
        NCS = cute.size(acc_S_mn, mode=[1])
        for r_it in cutlass.range_constexpr(NR):
            r_sx = r_it
            row_sx = tScS[r_sx, 0][0]
            rg_sx = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            rg_sx.store(
                cute.make_tensor(
                    sWS.iterator + cute.assume(row_sx * 4, divby=4), cute.make_layout(4)
                ).load()
            )
            for c2_it in cutlass.range_constexpr(NCS // 2):
                c2_sx = c2_it
                col_sx = tScS[r_sx, 2 * c2_sx][1]
                kx_sx = cute.make_tensor(
                    sWKc.iterator + cute.assume(col_sx, divby=2), cute.make_layout(2)
                ).load()
                ky_sx = cute.make_tensor(
                    sWKc.iterator + cute.assume(TN + col_sx, divby=2), cute.make_layout(2)
                ).load()
                kz_sx = cute.make_tensor(
                    sWKc.iterator + cute.assume(2 * TN + col_sx, divby=2), cute.make_layout(2)
                ).load()
                ks_sx = cute.make_tensor(
                    sWKc.iterator + cute.assume(3 * TN + col_sx, divby=2), cute.make_layout(2)
                ).load()
                if const_expr(compact):
                    bva, bvb, tva, tvb = _dense_bias2x2c(
                        rg_sx[0],
                        rg_sx[1],
                        rg_sx[2],
                        rg_sx[3],
                        kx_sx,
                        ky_sx,
                        kz_sx,
                        ks_sx,
                        ha1,
                        be1,
                        m2,
                        cm_ta,
                        cm_tb,
                        self.minb == 3,
                    )
                else:
                    bva, bvb, tva, tvb = _dense_bias2x2(
                        rg_sx[0],
                        rg_sx[1],
                        rg_sx[2],
                        rg_sx[3],
                        kx_sx,
                        ky_sx,
                        kz_sx,
                        ks_sx,
                        ha1,
                        be1,
                        m2,
                        cm_ta,
                        cm_tb,
                        self.minb == 3,
                    )
                xa = acc_S_mn[r_sx, 2 * c2_sx]
                xb = acc_S_mn[r_sx, 2 * c2_sx + 1]
                if const_expr(fast):
                    ca = cute.arch.fmin(xa, Float32(CM_CAP10), abs=True)
                    cb = cute.arch.fmin(xb, Float32(CM_CAP10), abs=True)
                else:
                    ca = cut_cap2(xa)
                    cb = cut_cap2(xb)
                if const_expr(self.minb == 3):
                    lga_sx, lgb_sx = cute.arch.fma_packed_f32x2((tva, tvb), (ca, cb), (bva, bvb))
                else:
                    lga_sx = tva * ca + bva
                    lgb_sx = tvb * cb + bvb
                acc_S_mn[r_sx, 2 * c2_sx] = lga_sx
                acc_S_mn[r_sx, 2 * c2_sx + 1] = lgb_sx

    @cute.jit
    def pv_chunk(
        self,
        sc: Int32,
        ne: Int32,
        stage: Int32,
        tPcP: cute.Tensor,
        sPb: cute.Tensor,
        tOrPh: cute.Tensor,
        pVs,
        s_thr_V8,
        tOrVw: cute.Tensor,
        tOrVw_v: cute.Tensor,
        tiled_mma8: cute.TiledMma,
        acc_O: cute.Tensor,
    ):
        """One canonical chunk step: slots [sc, sc + ne) of the staged block (one aligned 8-column chunk's used columns) in ONE k8 HMMA group, read through an 8-slot window [s0, s0 + 8) containing them."""
        s0 = cute.math.min(sc, Int32(TN - CW))
        vw = cute.make_tensor(
            pVs + cute.assume(stage * (TN * DH_) + s0 * 64, divby=128),
            cute.make_layout(((64, DH_ // 64), CW), stride=((1, 2048), 64)),
        )
        tVw = s_thr_V8.partition_S(vw)
        cute.copy(s_thr_V8, tVw, tOrVw_v)
        self.load_pa(tOrPh, tPcP, sPb, s0, sc, ne)
        cute.gemm(tiled_mma8, acc_O, tOrPh, tOrVw, acc_O)

    @cute.jit
    def load_pa(
        self, tOrP: cute.Tensor, tPcP: cute.Tensor, sP: cute.Tensor, s0: Int32, sc: Int32, ne: Int32
    ):
        """A fragment of the window [s0, s0 + 8): fragment elements (2u, 2u + 1) are one row's slot pair (even slot first); pairs outside the chunk's slots [sc, sc + ne) are zero."""
        for u in cutlass.range_constexpr(cute.size(tOrP) // 2):
            sl = s0 + tPcP[2 * u][1]
            v2 = cute.make_rmem_tensor(cute.make_layout(2), self.dtype)
            v2.fill(0.0)
            if (sl >= sc) & (sl < sc + ne):
                src = cute.make_tensor(
                    sP.iterator + cute.assume(tPcP[2 * u][0] * LDP + sl, divby=2),
                    cute.make_layout(2),
                )
                v2.store(src.load())
            tOrP[2 * u] = v2[0]
            tOrP[2 * u + 1] = v2[1]

    @cute.jit
    def body8c(
        self,
        qt: Int32,
        b: Int32,
        hz: Int32,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mCnt: cute.Tensor,
        mWJ: cute.Tensor,
        mWLP: cute.Tensor,
        mWSC: cute.Tensor,
        mWLW: cute.Tensor,
        mWD: cute.Tensor,
        mD: cute.Tensor,
        mTO: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mTI: cute.Tensor,
        mUC: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mTB: cute.Tensor,
        mRB: cute.Tensor,
        mO: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        cubic: Float32,
        N: Int32,
        nqt_k: Int32,
        Nc: Int32,
        slot: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int32,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        ws0: Int64,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        tcopy32: cute.TiledCopy,
        Smem: cutlass.Constexpr,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sDen: cute.Tensor,
        sWS: cute.Tensor,
        sRow: cute.Tensor,
        sRed: cute.Tensor,
        sCol: cute.Tensor,
        sIdx: cute.Tensor,
        sO: cute.Tensor,
        sTap: cute.Tensor,
        is_list: cutlass.Constexpr,
        ks=0,
        nks=1,
    ):
        """List head over the tile's COMPACTED key blocks (mWJ = per-image compacted slot, mUC = per-tile slot record)."""
        tidx, _, _ = cute.arch.thread_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        r0 = qt * TM
        bN64 = Int64(b) * Int64(N)
        tile64 = Int64(b * nqt_k + qt)
        wraw_e = mCnt[bN64 + cute.math.min(r0 + wid * 16 + lane % 16, N - 1)]
        ti = cute.make_tensor(mTI.iterator + tile64 * TI_W, cute.make_layout(TI_W))
        jlo = ti[0]
        jhi = ti[1]
        if const_expr(HMASK_W == 1):
            anylive = (ti[2] >> h) & Int32(1)
        else:
            anylive = (ti[2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
        Uc = Int32(-1)
        ntiles = Int32(0)
        jbase = Int32(0)
        cmpd = Boolean(True)
        if anylive != 0:
            Uc = ti[9]
            if const_expr(self.minb == 2):
                ntiles = (Uc + TN - 1) // TN
            else:
                cmpd = Uc >= 0
                if Uc >= 0:
                    ntiles = (Uc + TN - 1) // TN
                else:
                    if jhi >= jlo:
                        jbase = jlo - jlo % TN
                        ntiles = (jhi - jbase + TN) // TN
        t0 = Int32(0)
        t1 = ntiles
        if const_expr(self.kpart):
            t0 = (ntiles * ks) // nks
            t1 = (ntiles * (ks + 1)) // nks
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        qld = cute.make_rmem_tensor(cute.make_layout(1), Int32)
        qld[0] = Int32(0)
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, DH_)), Float32)
        acc_O.fill(0.0)
        ldsm = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        ldsm_t = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )
        s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(tidx)
        s_thr_K = cute.make_tiled_copy_B(ldsm, tiled_mma).get_slice(tidx)
        tSsQ = s_thr_Q.partition_S(sQ)
        tSsK = s_thr_K.partition_S(sK)
        tSrQ_v = s_thr_Q.retile(tSrQ)
        tSrK_v = s_thr_K.retile(tSrK)
        tiled_mma8 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, CW)),
            (4, 1, 1),
            permutation_mnk=(TM, 16, CW),
        )
        thr_mma8 = tiled_mma8.get_slice(tidx)
        pVs = cute.recast_ptr(sV.iterator, swizzle_=cute.make_swizzle(3, 4, 3))
        vw0 = cute.make_tensor(pVs, cute.make_layout(((64, DH_ // 64), CW), stride=((1, 2048), 64)))
        tOrVw = thr_mma8.make_fragment_B(thr_mma8.partition_B(vw0))
        s_thr_V8 = cute.make_tiled_copy_B(ldsm_t, tiled_mma8).get_slice(tidx)
        tOrVw_v = s_thr_V8.retile(tOrVw)
        sVt = cute.composition(sV, cute.make_ordered_layout((DH_, TN, 2), order=(1, 0, 2)))
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 0]))
        s_thr_V = cute.make_tiled_copy_B(ldsm_t, tiled_mma).get_slice(tidx)
        tOsVt = s_thr_V.partition_S(sVt)
        tOrVt_v = s_thr_V.retile(tOrVt)
        pPb = cute.recast_ptr(sIdx.iterator, dtype=self.dtype)
        sPb = cute.make_tensor(pPb, cute.make_layout((TM, LDP), stride=(LDP, 1)))
        sPw = cute.make_tensor(pPb, cute.make_layout((TM, CW), stride=(LDP, 1)))
        sAl = cute.make_tensor(
            cute.recast_ptr(pPb + 2 * TM * LDP, dtype=Float32), cute.make_layout((TN // 2) * TM)
        )
        tOrPh = thr_mma8.make_fragment_A(thr_mma8.partition_A(sPw))
        tPcP = thr_mma8.partition_A(cute.make_identity_tensor((TM, CW)))
        cS = cute.make_identity_tensor((TM, TN))
        tScS = _mn_view(thr_mma.partition_C(cS))
        cO = cute.make_identity_tensor((TM, DH_))
        tOcO = _mn_view(thr_mma.partition_C(cO))
        acc_O_mn = _mn_view(acc_O)
        NR = cute.size(acc_O_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        NCO = cute.size(acc_O_mn, mode=[1])
        row_max = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        row_sum = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        for r in cutlass.range_constexpr(NR):
            row_max[r] = Float32(float("-inf"))
            if N <= Int32(1024):
                row_max[r] = Float32(32.0)
            row_sum[r] = Float32(0.0)
        wrow = lane % 16
        whalf = lane // 16
        wi = r0 + wid * 16 + wrow
        wcnt = Int32(0)
        wsorted = Int32(1)
        if wi < N:
            wraw = wraw_e
            wcnt = wraw & Int32(0xFFFFF)
            if (wraw & Int32(1 << 20)) != Int32(0):
                wsorted = Int32(0)
        wgi = bN64 + wi
        to_r = cute.make_tensor(mTO.iterator + wgi * (TMAX + 1), cute.make_layout(TMAX + 1))
        wwi = wgi - ws0
        wj_r = cute.make_tensor(mWJ.iterator + wwi * slot, cute.make_layout(slot))
        wlp_r = cute.make_tensor(
            mWLP.iterator + wwi * (slot * HL_) + Int64(h) * slot, cute.make_layout(slot)
        )
        wsc_r = cute.make_tensor(
            mWLP.iterator + wwi * (slot * HL_) + Int64(h) * slot, cute.make_layout(slot)
        )
        wt_r = cute.make_tensor(mWSC.iterator + wwi * slot, cute.make_layout(slot))
        cm_m2 = mParams[3] * Float32(LOG2E)
        ua_r = cute.make_tensor(mUC.iterator + tile64 * UA_W, cute.make_layout(UA_W))
        scale2 = scale * Float32(LOG2E)
        ninf = Float32(float("-inf"))
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        vbase = Int64(b) * v_sP + Int64(h) * v_sH
        thr_cp = tcopy.get_slice(tidx)
        if anylive != 0:
            cur_lo = Int32(0)
            cur_hi = wcnt
            nx_hi = wcnt
            if (wsorted != 0) & (wcnt > 0) & (t1 > t0):
                cur_lo = to_r[t0].to(Int32)
                cur_hi = to_r[t0 + 1].to(Int32)
                if t1 - t0 > 1:
                    nx_hi = to_r[t0 + 2].to(Int32)
            self.load_rows(
                atom_cp,
                mQ,
                qbase,
                q_sN,
                r0,
                N,
                thr_cp.partition_D(sQ),
                tidx,
                Int32(0),
                sIdx,
                Int32(1),
            )
            cute.arch.cp_async_commit_group()
            sBP = cute.make_tensor(
                sIdx.iterator + ((2 * TM * LDP) // 2 + (TN // 2) * TM), cute.make_layout(UA_NB + 8)
            )
            if const_expr(self.minb != 3):
                if cmpd:
                    for e in cutlass.range((ntiles + 1 + 127) // 128, unroll=1):
                        eb = e * 128 + tidx
                        if eb <= ntiles:
                            sBP[eb] = ua_r[SLOTCAP + CDCAP + eb]
            colv = cute.make_rmem_tensor(cute.make_layout(TN // 8), Int32)
            if const_expr(self.minb != 3):
                bpa = Int32(0)
                bpb = Int32(CPS)
                cdl = Int32(0)
                if lane < CPS:
                    cdl = (lane * CW) | (CW << 8)
            if t1 > t0:
                self.fetch_cols(colv, ua_r, t0, Uc, jbase, Nc, tidx)
                self.load_kv8c(
                    atom_cp,
                    thr_cp,
                    mK,
                    mV,
                    kbase,
                    vbase,
                    k_sN,
                    v_sN,
                    sK,
                    sV,
                    Int32(0),
                    tidx,
                    colv,
                    Nc - 1,
                )
                if const_expr(self.minb != 3):
                    if cmpd:
                        bpa = ua_r[SLOTCAP + CDCAP + t0]
                        bpb = ua_r[SLOTCAP + CDCAP + t0 + 1]
                        cdl = Int32(0)
                        if lane < bpb - bpa:
                            cdl = ua_r[SLOTCAP + bpa + lane]
            cute.arch.cp_async_commit_group()
            cute.arch.griddepcontrol_wait()
            self.zero_tap(sIdx, sTap, wid, lane)
            pf_j = cute.make_rmem_tensor(cute.make_layout(NPF), Int32)
            pf_w = cute.make_rmem_tensor(cute.make_layout(NPF), Float32)
            pf_t = cute.make_rmem_tensor(cute.make_layout(NPF), Float32)
            self.prefetch_t(pf_j, pf_w, pf_t, wj_r, wlp_r, wt_r, cur_lo + whalf, cur_hi)
            for tt in cutlass.range(t1 - t0, unroll=1):
                t = t0 + tt
                stage = tt % 2
                kb = jbase + t * TN
                if t + 1 < t1:
                    self.fetch_cols(colv, ua_r, t + 1, Uc, jbase, Nc, tidx)
                nrem = cute.math.max((cur_hi - cur_lo - whalf + 1) // 2 - NPF, Int32(0))
                hv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                hv4.fill(ninf)
                for q in cutlass.range_constexpr(16 * TN // 128):
                    e = (lane + 32 * q) * 4
                    hrow = cute.make_tensor(
                        sDen.iterator
                        + cute.assume(wid * 16 * DEN_LD + (e // TN) * DEN_LD + e % TN, divby=4),
                        cute.make_layout(4),
                    )
                    hrow.store(hv4.load())
                cute.arch.sync_warp()
                nlane = (cur_hi - cur_lo - whalf + 1) // 2
                for u in cutlass.range_constexpr(NPF):
                    jj = pf_j[u] - kb
                    lp = pf_w[u]
                    if (Int32(u) < nlane) & (jj >= 0) & (jj < TN) & (lp == lp):
                        sDen[wid, wrow, jj] = lp
                        cute.make_tensor(
                            cm_tptr(sIdx, sTap, wid, wrow, jj, 4), cute.make_layout(1)
                        )[0] = pf_t[u]
                for mb in cutlass.range((nrem + NB8 - 1) // NB8, unroll=1):
                    bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                    bw = cute.make_rmem_tensor(cute.make_layout(NB8), Float32)
                    bt = cute.make_rmem_tensor(cute.make_layout(NB8), Float32)
                    for u in cutlass.range_constexpr(NB8):
                        k = cute.math.min(cur_lo + whalf + 2 * (NPF + NB8 * mb + u), cur_hi - 1)
                        bj[u] = wj_r[k]
                        bw[u] = wlp_r[k]
                        bt[u] = wt_r[k]
                    for u in cutlass.range_constexpr(NB8):
                        k = cur_lo + whalf + 2 * (NPF + NB8 * mb + u)
                        jj = bj[u] - kb
                        lp = bw[u]
                        ok = (k < cur_hi) & (jj >= 0) & (jj < TN) & (lp == lp)
                        jjs = jj if ok else Int32(TN + whalf)
                        sDen[wid, wrow, jjs] = lp
                        if ok:
                            cute.make_tensor(
                                cm_tptr(sIdx, sTap, wid, wrow, jj, 4), cute.make_layout(1)
                            )[0] = bt[u]
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                if t + 1 < t1:
                    self.load_kv8c(
                        atom_cp,
                        thr_cp,
                        mK,
                        mV,
                        kbase,
                        vbase,
                        k_sN,
                        v_sN,
                        sK,
                        sV,
                        1 - stage,
                        tidx,
                        colv,
                        Nc - 1,
                    )
                cute.arch.cp_async_commit_group()
                hasv = Int32(0)
                if (wsorted == 0) | (cur_hi > cur_lo):
                    hasv = Int32(1)
                if cute.arch.vote_any_sync(hasv != 0):
                    acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), Float32)
                    acc_S.fill(0.0)
                    tSsK_s = tSsK[None, None, None, stage]
                    self.qk_block(
                        acc_S,
                        s_thr_Q,
                        s_thr_K,
                        tSsQ,
                        tSsK_s,
                        tSrQ_v,
                        tSrK_v,
                        tSrQ,
                        tSrK,
                        tiled_mma,
                        qld,
                    )
                    acc_S_mn = _mn_view(acc_S)
                    if const_expr(self.minb == 3):
                        sat_l = self.scale_sat(acc_S_mn, scale2)
                        if sat_l:
                            self.list_epi(acc_S_mn, tScS, sDen, sIdx, sTap, wid, cm_m2, True)
                        else:
                            self.list_epi(acc_S_mn, tScS, sDen, sIdx, sTap, wid, cm_m2, False)
                    else:
                        self.scale_only(acc_S_mn, scale2)
                        self.list_epi(acc_S_mn, tScS, sDen, sIdx, sTap, wid, cm_m2, False)
                    need = Int32(0)
                    for r_sx in cutlass.range_constexpr(NR):
                        if N > Int32(1024):
                            mx_l = acc_S_mn[r_sx, 0]
                            for c_sx in cutlass.range_constexpr(1, NCS):
                                mx_l = cute.arch.fmax(mx_l, acc_S_mn[r_sx, c_sx])
                            if mx_l > row_max[r_sx] + Float32(LAZY_C):
                                need = Int32(1)
                    do_rescale = Boolean(False)
                    if cute.arch.vote_any_sync(need != 0):
                        need = Int32(0)
                        for r_sx in cutlass.range_constexpr(NR):
                            bm = ninf
                            fs = Int32(TN)
                            ft = ninf
                            for c2_sx in cutlass.range_constexpr(NCS // 2):
                                col_sx = tScS[r_sx, 2 * c2_sx][1]
                                colb_sx = tScS[r_sx, 2 * c2_sx + 1][1]
                                lga_sx = acc_S_mn[r_sx, 2 * c2_sx]
                                lgb_sx = acc_S_mn[r_sx, 2 * c2_sx + 1]
                                if c2_sx == 0:
                                    bm = lga_sx
                                else:
                                    bm = cute.arch.fmax(bm, lga_sx)
                                bm = cute.arch.fmax(bm, lgb_sx)
                                if (lga_sx > ninf) & (fs == Int32(TN)):
                                    fs = col_sx
                                    ft = lga_sx
                                if (lgb_sx > ninf) & (fs == Int32(TN)):
                                    fs = colb_sx
                                    ft = lgb_sx
                            bm = cute.arch.fmax(bm, cute.arch.shuffle_sync_bfly(bm, offset=1))
                            bm = cute.arch.fmax(bm, cute.arch.shuffle_sync_bfly(bm, offset=2))
                            for o_sx in cutlass.range_constexpr(2):
                                ofs = cute.arch.shuffle_sync_bfly(fs, offset=1 << o_sx)
                                oft = cute.arch.shuffle_sync_bfly(ft, offset=1 << o_sx)
                                if ofs < fs:
                                    fs = ofs
                                    ft = oft
                            if (row_max[r_sx] == ninf) & (fs < Int32(TN)):
                                row_max[r_sx] = ft
                            if bm > row_max[r_sx] + Float32(LAZY_C):
                                need = Int32(1)
                        do_rescale = cute.arch.vote_any_sync(need != 0)
                    cute.arch.sync_warp()
                    nlane = (cur_hi - cur_lo - whalf + 1) // 2
                    for u in cutlass.range_constexpr(NPF):
                        jj = pf_j[u] - kb
                        if (Int32(u) < nlane) & (jj >= 0) & (jj < TN):
                            wsc_r[cur_lo + whalf + 2 * u] = sDen[wid, wrow, jj]
                    for mb in cutlass.range((nrem + NB8 - 1) // NB8, unroll=1):
                        bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                        for u in cutlass.range_constexpr(NB8):
                            k = cute.math.min(cur_lo + whalf + 2 * (NPF + NB8 * mb + u), cur_hi - 1)
                            bj[u] = wj_r[k]
                        for u in cutlass.range_constexpr(NB8):
                            k = cur_lo + whalf + 2 * (NPF + NB8 * mb + u)
                            jj = bj[u] - kb
                            ok = (k < cur_hi) & (jj >= 0) & (jj < TN)
                            jjs = jj if ok else Int32(TN + whalf)
                            s2v = sDen[wid, wrow, jjs]
                            if ok:
                                wsc_r[k] = s2v
                    if t + 1 < t1:
                        nlo = cur_hi
                        if wsorted == 0:
                            nlo = Int32(0)
                        self.prefetch(pf_j, pf_w, wj_r, wlp_r, nlo + whalf, nx_hi)
                    if not do_rescale:
                        rP = cute.make_rmem_tensor_like(acc_S, self.dtype)
                        rP_mn = _mn_view(rP)
                        p2f = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        for r_sx in cutlass.range_constexpr(NR):
                            mr = row_max[r_sx]
                            if mr == ninf:
                                mr = Float32(0.0)
                            ls = row_sum[r_sx]
                            for c2 in cutlass.range_constexpr(NCS // 2):
                                pa = cute.math.exp2(acc_S_mn[r_sx, 2 * c2] - mr, fastmath=True)
                                pb = cute.math.exp2(acc_S_mn[r_sx, 2 * c2 + 1] - mr, fastmath=True)
                                p2f[0] = pa
                                p2f[1] = pb
                                p2h = p2f.load().to(self.dtype)
                                rP_mn[r_sx, 2 * c2] = p2h[0]
                                rP_mn[r_sx, 2 * c2 + 1] = p2h[1]
                                acc_S_mn[r_sx, 2 * c2] = pa
                                acc_S_mn[r_sx, 2 * c2 + 1] = pb
                                ls = ls + pa
                                ls = ls + pb
                            row_sum[r_sx] = ls
                        tOrP = cute.make_tensor(rP.iterator, _frgA_layout(rP.layout))
                        rPLo = cute.make_rmem_tensor_like(rP)
                        rPLo.store((acc_S.load() - rP.load().to(Float32)).to(self.dtype))
                        tOrPLo = cute.make_tensor(rPLo.iterator, _frgA_layout(rPLo.layout))
                        tOsVt_s = tOsVt[None, None, None, stage]
                        for kk_pv in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                            cute.copy(
                                s_thr_V, tOsVt_s[None, None, kk_pv], tOrVt_v[None, None, kk_pv]
                            )
                            cute.gemm(
                                tiled_mma,
                                acc_O,
                                tOrP[None, None, kk_pv],
                                tOrVt[None, None, kk_pv],
                                acc_O,
                            )
                            cute.gemm(
                                tiled_mma,
                                acc_O,
                                tOrPLo[None, None, kk_pv],
                                tOrVt[None, None, kk_pv],
                                acc_O,
                            )
                    else:
                        if const_expr(self.minb == 3):
                            nchunk = Int32(0)
                            rcdl = Int32(0)
                            if cmpd:
                                rbpa = ua_r[SLOTCAP + CDCAP + t]
                                rbpb = ua_r[SLOTCAP + CDCAP + t + 1]
                                nchunk = rbpb - rbpa
                                if lane < nchunk:
                                    rcdl = ua_r[SLOTCAP + rbpa + lane]
                            else:
                                if t == 0:
                                    nchunk = Int32(CPS)
                                    if lane < CPS:
                                        rcdl = (lane * CW) | (CW << 8)
                        else:
                            nchunk = bpb - bpa
                            rcdl = cdl
                        lbits = Int32(0)
                        for ci in cutlass.range(nchunk, unroll=1):
                            dsc = cute.arch.shuffle_sync(rcdl, ci)
                            sc = dsc & Int32(0xFF)
                            ne = (dsc >> 8) & Int32(0xFF)
                            for r_sx in cutlass.range_constexpr(NR):
                                cmx = ninf
                                for c_sx in cutlass.range_constexpr(NCS):
                                    col = tScS[r_sx, c_sx][1]
                                    if (col >= sc) & (col < sc + ne):
                                        cmx = cute.arch.fmax(cmx, acc_S_mn[r_sx, c_sx])
                                cmx = cute.arch.fmax(
                                    cmx, cute.arch.shuffle_sync_bfly(cmx, offset=1)
                                )
                                cmx = cute.arch.fmax(
                                    cmx, cute.arch.shuffle_sync_bfly(cmx, offset=2)
                                )
                                al = Float32(1.0)
                                mo = row_max[r_sx]
                                if cmx > mo + Float32(LAZY_C):
                                    al = Float32(0.0)
                                    if mo > ninf:
                                        al = cute.math.exp2(mo - cmx, fastmath=True)
                                    row_max[r_sx] = cmx
                                ls = row_sum[r_sx] * al
                                prow = tScS[r_sx, 0][0]
                                if (lane % 4) == 0:
                                    sAl[ci * TM + prow] = al
                                mr = row_max[r_sx]
                                if mr == ninf:
                                    mr = Float32(0.0)
                                for c2 in cutlass.range_constexpr(NCS // 2):
                                    pcol = tScS[r_sx, 2 * c2][1]
                                    if (pcol >= sc) & (pcol < sc + ne):
                                        pa = cute.math.exp2(
                                            acc_S_mn[r_sx, 2 * c2] - mr, fastmath=True
                                        )
                                        pb = cute.math.exp2(
                                            acc_S_mn[r_sx, 2 * c2 + 1] - mr, fastmath=True
                                        )
                                        self.store_p(sPb, prow, pcol, pa, pb)
                                        ls = ls + pa
                                        ls = ls + pb
                                        if (pa > Float32(0.0)) | (pb > Float32(0.0)):
                                            lbits = lbits | (Int32(3) << pcol)
                                row_sum[r_sx] = ls
                        wl = cute.arch.warp_redux_sync(lbits, "or")
                        cute.arch.sync_warp()
                        for ci in cutlass.range(nchunk, unroll=1):
                            dsc = cute.arch.shuffle_sync(rcdl, ci)
                            sc = dsc & Int32(0xFF)
                            ne = (dsc >> 8) & Int32(0xFF)
                            alr = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
                            upd = Int32(0)
                            for r in cutlass.range_constexpr(NR):
                                alr[r] = sAl[ci * TM + tScS[r, 0][0]]
                                if alr[r] != Float32(1.0):
                                    upd = Int32(1)
                            if cute.arch.vote_any_sync(upd != 0):
                                for r in cutlass.range_constexpr(NR):
                                    for c2 in cutlass.range_constexpr(NCO // 2):
                                        acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                            cute.arch.mul_packed_f32x2(
                                                (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]),
                                                (alr[r], alr[r]),
                                            )
                                        )
                            if ((wl >> sc) & ((Int32(1) << ne) - Int32(1))) != Int32(0):
                                self.pv_chunk(
                                    sc,
                                    ne,
                                    stage,
                                    tPcP,
                                    sPb,
                                    tOrPh,
                                    pVs,
                                    s_thr_V8,
                                    tOrVw,
                                    tOrVw_v,
                                    tiled_mma8,
                                    acc_O,
                                )
                else:
                    if t + 1 < t1:
                        nlo = cur_hi
                        if wsorted == 0:
                            nlo = Int32(0)
                        self.prefetch(pf_j, pf_w, wj_r, wlp_r, nlo + whalf, nx_hi)
                if t + 1 < t1:
                    nlo = cur_hi
                    if wsorted == 0:
                        nlo = Int32(0)
                    self.prefetch_t_only(pf_t, wt_r, nlo + whalf, nx_hi)
                if const_expr(self.minb != 3):
                    nbpb = bpb
                    ncdl = cdl
                    if t + 1 < t1:
                        if cmpd:
                            nbpb = sBP[t + 2]
                            ncdl = Int32(0)
                            if lane < nbpb - bpb:
                                ncdl = ua_r[SLOTCAP + bpb + lane]
                cute.arch.sync_warp()
                if t + 1 < t1:
                    if (wsorted != 0) & (wcnt > 0):
                        cur_lo = cur_hi
                        cur_hi = nx_hi
                        if t + 2 < t1:
                            nx_hi = to_r[t + 3].to(Int32)
                if const_expr(self.minb != 3):
                    bpa = bpb
                    bpb = nbpb
                    cdl = ncdl
            cute.arch.cp_async_wait_group(0)
        hmv = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        if const_expr(self.kpart):
            self.epilogue_part(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                mO32,
                mLSE,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                ks,
                nks,
            )
        else:
            self.epilogue(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                b,
                mO32,
                mO,
                mLSE,
                mHm,
                o_sP,
                o_sN,
                o_sH,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                hmv,
                True,
            )

    @cute.jit
    def store_p(self, sPb: cute.Tensor, prow: Int32, pcol: Int32, pa: Float32, pb: Float32):
        """p -> the bf16 o operand at slot pair (pcol, pcol + 1); l is accumulated separately in fp32."""
        hv2 = cute.make_rmem_tensor(cute.make_layout(2), self.dtype)
        hv2[0] = pa.to(self.dtype)
        hv2[1] = pb.to(self.dtype)
        dh = cute.make_tensor(
            sPb.iterator + cute.assume(prow * LDP + pcol, divby=2), cute.make_layout(2)
        )
        dh.store(hv2.load())

    @cute.jit
    def zero_head(
        self,
        r0: Int32,
        b: Int32,
        h: Int32,
        N: Int32,
        mO32: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
    ):
        """Rows [r0, r0 + TM) of head h are exact zeros in o32 / o / lse (the epilogue's dead-head path)."""
        tidx, _, _ = cute.arch.thread_idx()
        wid = tidx // 32
        lane = tidx % 32
        bN64 = Int64(b) * Int64(N)
        st32 = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            Float32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        st16 = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            cutlass.BFloat16,
            num_bits_per_copy=64,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        zf.fill(0.0)
        zb = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
        zb.store(zf.load().to(cutlass.BFloat16))
        iw0 = r0 + wid * 16
        o32_off = ((bN64 + Int64(iw0)) * H_ + h) * DH_ + lane * 4
        ob_off = Int64(b) * o_sP + Int64(iw0) * o_sN + Int64(h) * o_sH + lane * 4
        for rr in cutlass.range_constexpr(16):
            i = iw0 + rr
            if i < N:
                o_dst = cute.make_tensor(
                    mO32.iterator + cute.assume(o32_off, divby=4), cute.make_layout(4)
                )
                ob_dst = cute.make_tensor(
                    mO.iterator + cute.assume(ob_off, divby=4), cute.make_layout(4)
                )
                cute.copy(st32, zf, o_dst)
                cute.copy(st16, zb, ob_dst)
            o32_off = o32_off + H_ * DH_
            ob_off = ob_off + o_sN
        if tidx < TM:
            i = r0 + tidx
            if i < N:
                lse_r = cute.make_tensor(mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N))
                lse_r[i] = Float32(0.0)

    @cute.jit
    def load_hm(
        self,
        hmv: cute.Tensor,
        tScS: cute.Tensor,
        r0: Int32,
        N: Int32,
        bN64: Int64,
        h: Int32,
        mHm: cute.Tensor,
    ):
        for r in cutlass.range_constexpr(cute.size(hmv)):
            i = r0 + tScS[r, 0][0]
            hv = Float32(0.0)
            if i < N:
                hv = mHm[(bN64 + i) * H_ + h]
            hmv[r] = hv

    @cute.jit
    def epilogue(
        self,
        anylive: Int32,
        r0: Int32,
        wid: Int32,
        lane: Int32,
        tidx: Int32,
        N: Int32,
        bN64: Int64,
        h: Int32,
        b: Int32,
        mO32: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mHm: cute.Tensor,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        tScS: cute.Tensor,
        tOcO: cute.Tensor,
        row_sum: cute.Tensor,
        row_max: cute.Tensor,
        acc_O_mn: cute.Tensor,
        sO: cute.Tensor,
        hmv: cute.Tensor,
        lred: cutlass.Constexpr = True,
    ):
        NR = cute.size(acc_O_mn, mode=[0])
        NCO = cute.size(acc_O_mn, mode=[1])
        st32 = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            Float32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        st16 = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            cutlass.BFloat16,
            num_bits_per_copy=64,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        if anylive == 0:
            zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zf.fill(0.0)
            zb = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
            zb.store(zf.load().to(cutlass.BFloat16))
            iw0 = r0 + wid * 16
            o32_off = ((bN64 + Int64(iw0)) * H_ + h) * DH_ + lane * 4
            ob_off = Int64(b) * o_sP + Int64(iw0) * o_sN + Int64(h) * o_sH + lane * 4
            for rr in cutlass.range_constexpr(16):
                i = iw0 + rr
                if i < N:
                    o_dst = cute.make_tensor(
                        mO32.iterator + cute.assume(o32_off, divby=4), cute.make_layout(4)
                    )
                    ob_dst = cute.make_tensor(
                        mO.iterator + cute.assume(ob_off, divby=4), cute.make_layout(4)
                    )
                    cute.copy(st32, zf, o_dst)
                    cute.copy(st16, zb, ob_dst)
                o32_off = o32_off + H_ * DH_
                ob_off = ob_off + o_sN
            if tidx < TM:
                i = r0 + tidx
                if i < N:
                    lse_r = cute.make_tensor(
                        mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N)
                    )
                    lse_r[i] = Float32(0.0)
        else:
            self.load_hm(hmv, tScS, r0, N, bN64, h, mHm)
            cute.arch.barrier()
            for r in cutlass.range_constexpr(NR):
                row = tScS[r, 0][0]
                i = r0 + row
                lsum = row_sum[r]
                if const_expr(lred):
                    lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=1)
                    lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=2)
                hm = hmv[r]
                ok = (lsum > Float32(0.0)) & (hm != Float32(0.0))
                inv_l = Float32(0.0)
                lse = Float32(0.0)
                if ok:
                    inv_l = hm * cute.arch.rcp_approx(lsum)
                    lse = (row_max[r] + cute.math.log2(lsum)) * Float32(LN2) * hm
                for c2 in cutlass.range_constexpr(NCO // 2):
                    col = tOcO[r, 2 * c2][1]
                    ov = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ov[0] = Float32(0.0)
                    ov[1] = Float32(0.0)
                    if ok:
                        ov[0], ov[1] = cute.arch.mul_packed_f32x2(
                            (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]), (inv_l, inv_l)
                        )
                    dst = cute.make_tensor(
                        sO.iterator + cute.assume(row * OLD + col, divby=2), cute.make_layout(2)
                    )
                    dst.store(ov.load())
                if i < N:
                    if (lane % 4) == 0:
                        lse_r = cute.make_tensor(
                            mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N)
                        )
                        lse_r[i] = lse
            cute.arch.sync_warp()
            iw0 = r0 + wid * 16
            o32_off = ((bN64 + Int64(iw0)) * H_ + h) * DH_ + lane * 4
            ob_off = Int64(b) * o_sP + Int64(iw0) * o_sN + Int64(h) * o_sH + lane * 4
            for rr in cutlass.range_constexpr(16):
                row = wid * 16 + rr
                i = r0 + row
                if i < N:
                    srco = cute.make_tensor(
                        sO.iterator + cute.assume(row * OLD + lane * 4, divby=4),
                        cute.make_layout(4),
                    )
                    ov4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    ov4.store(srco.load())
                    ob4 = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
                    ob4.store(ov4.load().to(cutlass.BFloat16))
                    o_dst = cute.make_tensor(
                        mO32.iterator + cute.assume(o32_off, divby=4), cute.make_layout(4)
                    )
                    ob_dst = cute.make_tensor(
                        mO.iterator + cute.assume(ob_off, divby=4), cute.make_layout(4)
                    )
                    cute.copy(st32, ov4, o_dst)
                    cute.copy(st16, ob4, ob_dst)
                o32_off = o32_off + H_ * DH_
                ob_off = ob_off + o_sN

    @cute.jit
    def epilogue_part(
        self,
        anylive: Int32,
        r0: Int32,
        wid: Int32,
        lane: Int32,
        tidx: Int32,
        N: Int32,
        bN64: Int64,
        h: Int32,
        mPO: cute.Tensor,
        mPML: cute.Tensor,
        tScS: cute.Tensor,
        tOcO: cute.Tensor,
        row_sum: cute.Tensor,
        row_max: cute.Tensor,
        acc_O_mn: cute.Tensor,
        sO: cute.Tensor,
        ks: Int32,
        nks: Int32,
    ):
        """The k-split epilogue: per row the split's (row max, row sum) and its unnormalised fp32 o, at ((row * H + h) * nks + ks); a tile without a live row writes an empty partial (max -inf, sum 0)."""
        NR = cute.size(acc_O_mn, mode=[0])
        NCO = cute.size(acc_O_mn, mode=[1])
        st32 = cute.make_copy_atom(cute.nvgpu.common.CopyR2GOp(), Float32, num_bits_per_copy=128)
        if anylive == 0:
            if tidx < TM:
                i = r0 + tidx
                if i < N:
                    pb = (((bN64 + i) * H_ + h) * nks + ks) * 2
                    mPML[pb] = Float32(float("-inf"))
                    mPML[pb + 1] = Float32(0.0)
        else:
            cute.arch.barrier()
            for r in cutlass.range_constexpr(NR):
                row = tScS[r, 0][0]
                i = r0 + row
                lsum = row_sum[r]
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=1)
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=2)
                for c2 in cutlass.range_constexpr(NCO // 2):
                    col = tOcO[r, 2 * c2][1]
                    ov = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ov[0] = acc_O_mn[r, 2 * c2]
                    ov[1] = acc_O_mn[r, 2 * c2 + 1]
                    dst = cute.make_tensor(
                        sO.iterator + cute.assume(row * OLD + col, divby=2), cute.make_layout(2)
                    )
                    dst.store(ov.load())
                if i < N:
                    if (lane % 4) == 0:
                        pb = (((bN64 + i) * H_ + h) * nks + ks) * 2
                        mPML[pb] = row_max[r]
                        mPML[pb + 1] = lsum
            cute.arch.sync_warp()
            for rr in cutlass.range_constexpr(16):
                row = wid * 16 + rr
                i = r0 + row
                if i < N:
                    srco = cute.make_tensor(
                        sO.iterator + cute.assume(row * OLD + lane * 4, divby=4),
                        cute.make_layout(4),
                    )
                    ov4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    ov4.store(srco.load())
                    po = (((bN64 + i) * H_ + h) * nks + ks) * DH_ + lane * 4
                    cute.copy(
                        st32,
                        ov4,
                        cute.make_tensor(
                            mPO.iterator + cute.assume(po, divby=4), cute.make_layout(4)
                        ),
                    )

    @cute.jit
    def load_geo_g(
        self,
        mPos: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        sW: cute.Tensor,
        bN64: Int64,
        gsc: Float32,
        sIdx: cute.Tensor,
        k0: Int32,
        fill: Int32,
        N: Int32,
        tidx: Int32,
    ):
        if tidx < TN:
            gv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            self.fetch_geo_g(mPos, mAmask, mSid, gv, bN64, gsc, sIdx, k0, fill, N, tidx)
            for e in cutlass.range_constexpr(4):
                sW[tidx, e] = gv[e]

    @cute.jit
    def fetch_geo_g(
        self,
        mPos: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        gv: cute.Tensor,
        bN64: Int64,
        gsc: Float32,
        sIdx: cute.Tensor,
        k0: Int32,
        fill: Int32,
        N: Int32,
        tidx: Int32,
    ):
        if tidx < TN:
            kk = k0 + tidx
            sub = kk >> 5
            j = sIdx[cute.math.min(sub, fill - 1)] * TN + (kk & Int32(TN - 1))
            gj = bN64 + cute.math.min(j, N - 1)
            sv = Int32(-1).bitcast(Float32)
            si = mSid[gj]
            if (sub < fill) & (j < N) & (si >= 0) & (mAmask[gj] != 0):
                sv = si.bitcast(Float32)
            for e in cutlass.range_constexpr(3):
                gv[e] = mPos[gj * 3 + e] * gsc
            gv[3] = sv

    @cute.jit
    def body_dense_c(
        self,
        qt: Int32,
        b: Int32,
        hz: Int32,
        mDCnt: cute.Tensor,
        mDIdx: cute.Tensor,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mTI: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mTB: cute.Tensor,
        mRB: cute.Tensor,
        mO: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        N: Int32,
        nqt_k: Int32,
        Nc: Int32,
        g0: Int32,
        tcw: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int32,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sDen: cute.Tensor,
        sWS: cute.Tensor,
        sCol: cute.Tensor,
        sIdx: cute.Tensor,
        sO: cute.Tensor,
        ks=0,
        nks=1,
        mPO=None,
        mPML=None,
    ):
        """Dense head over the tile's dense keys COMPACTED per aligned CW-column chunk: a chunk keeps the columns inside the cutoff of some row of the tile (the dense-key masks; every column of a box-kept subtile when the key list overflowed), chunks packed in column order into TN-slot key blocks (never straddling one)."""
        tidx, _, _ = cute.arch.thread_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        sWK = cute.make_tensor(sWS.iterator + TM * 4, cute.make_layout((TN, 4), stride=(1, TN)))
        pRec = cute.recast_ptr(sDen.iterator + (TM + 2 * TN) * 4, dtype=Int32)
        sMisc = cute.make_tensor(pRec, cute.make_layout(8))
        sChId = cute.make_tensor(pRec + 8, cute.make_layout(2 * DC_SEG))
        sChMk = cute.make_tensor(pRec + 8 + 2 * DC_SEG, cute.make_layout(2 * DC_SEG))
        sCD = cute.make_tensor(pRec + 8 + 4 * DC_SEG, cute.make_layout(2 * DC_SEG))
        sBP = cute.make_tensor(pRec + 8 + 6 * DC_SEG, cute.make_layout(DC_SEG + 8))
        sSC = cute.make_tensor(pRec + 16 + 7 * DC_SEG, cute.make_layout(DC_SEG * TN))
        r0 = qt * TM
        bN64 = Int64(b) * Int64(N)
        bC64 = Int64(b) * Int64(Nc)
        ti = cute.make_tensor(mTI.iterator + Int64(b * nqt_k + qt) * TI_W, cute.make_layout(TI_W))
        if const_expr(HMASK_W == 1):
            anylive = (ti[2] >> h) & Int32(1)
        else:
            anylive = (ti[2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
        T = (N + 127) // 128
        ta = r0 // 128
        rp_r = cute.make_tensor(mRP.iterator + Int64(b) * Int64(T + 1), cute.make_layout(T + 1))
        rp0 = rp_r[ta]
        nnz = rp_r[ta + 1] - rp0
        dc1 = mParams[4]
        ic1 = Float32(1.0) / dc1
        ha1 = mParams[5] * Float32(0.5)
        be1 = mParams[6]
        m2 = mParams[7] * Float32(LOG2E)
        d_anc = Float32(CM_CAP10) + cute.arch.fmax(m2, Float32(0.0))
        cm_dl = mParams[CM_DELTA_IDX]
        cm_ta = dc1 * cute.math.rcp(cm_dl, approx=True)
        cm_tb = Float32(1.0) - cm_ta
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        qld = cute.make_rmem_tensor(cute.make_layout(1), Int32)
        qld[0] = Int32(0)
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, DH_)), Float32)
        acc_O.fill(0.0)
        ldsm = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        ldsm_t = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )
        s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(tidx)
        s_thr_K = cute.make_tiled_copy_B(ldsm, tiled_mma).get_slice(tidx)
        tSsQ = s_thr_Q.partition_S(sQ)
        tSsK = s_thr_K.partition_S(sK)
        tSrQ_v = s_thr_Q.retile(tSrQ)
        tSrK_v = s_thr_K.retile(tSrK)
        tiled_mma8 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, CW)),
            (4, 1, 1),
            permutation_mnk=(TM, 16, CW),
        )
        thr_mma8 = tiled_mma8.get_slice(tidx)
        pVs = cute.recast_ptr(sV.iterator, swizzle_=cute.make_swizzle(3, 4, 3))
        vw0 = cute.make_tensor(pVs, cute.make_layout(((64, DH_ // 64), CW), stride=((1, 2048), 64)))
        tOrVw = thr_mma8.make_fragment_B(thr_mma8.partition_B(vw0))
        s_thr_V8 = cute.make_tiled_copy_B(ldsm_t, tiled_mma8).get_slice(tidx)
        tOrVw_v = s_thr_V8.retile(tOrVw)
        sVt = cute.composition(sV, cute.make_ordered_layout((DH_, TN, 2), order=(1, 0, 2)))
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 0]))
        s_thr_V = cute.make_tiled_copy_B(ldsm_t, tiled_mma).get_slice(tidx)
        tOsVt = s_thr_V.partition_S(sVt)
        tOrVt_v = s_thr_V.retile(tOrVt)
        pPb = cute.recast_ptr(sIdx.iterator, dtype=self.dtype)
        sPb = cute.make_tensor(pPb, cute.make_layout((TM, LDP), stride=(LDP, 1)))
        sPw = cute.make_tensor(pPb, cute.make_layout((TM, CW), stride=(LDP, 1)))
        sAl = cute.make_tensor(
            cute.recast_ptr(pPb + 2 * TM * LDP, dtype=Float32), cute.make_layout((TN // 2) * TM)
        )
        tOrPh = thr_mma8.make_fragment_A(thr_mma8.partition_A(sPw))
        tPcP = thr_mma8.partition_A(cute.make_identity_tensor((TM, CW)))
        cS = cute.make_identity_tensor((TM, TN))
        tScS = _mn_view(thr_mma.partition_C(cS))
        cO = cute.make_identity_tensor((TM, DH_))
        tOcO = _mn_view(thr_mma.partition_C(cO))
        acc_O_mn = _mn_view(acc_O)
        NR = cute.size(acc_O_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        NCO = cute.size(acc_O_mn, mode=[1])
        row_max = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        row_sum = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        for r in cutlass.range_constexpr(NR):
            row_max[r] = Float32(float("-inf"))
            row_sum[r] = Float32(0.0)
        scale2 = scale * Float32(LOG2E)
        ninf = Float32(float("-inf"))
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        vbase = Int64(b) * v_sP + Int64(h) * v_sH
        thr_cp = tcopy.get_slice(tidx)
        if anylive != 0:
            tile64 = Int64(b * nqt_k + qt)
            cached = mDCnt[tile64]
            rec_ok = Boolean(False)
            if const_expr(self.minb != 2):
                rec_ok = cached >= Int32(DR_FLAG)
                if rec_ok:
                    cached = cached - Int32(DR_FLAG)
            nseg = (4 * nnz + DC_SEG - 1) // DC_SEG
            if cached >= 0:
                nseg = (cached + DC_SEG - 1) // DC_SEG
            self.load_rows(
                atom_cp,
                mQ,
                qbase,
                q_sN,
                r0,
                N,
                thr_cp.partition_D(sQ),
                tidx,
                Int32(0),
                sIdx,
                Int32(1),
            )
            self.load_geo(
                mPos, mAmask, mSid, sWS, bC64, ic1, g0 + r0, Int32(0), Int32(TM), g0 + N, tidx
            )
            cute.arch.cp_async_commit_group()
            gnext = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gnext.fill(0.0)
            graw = cute.make_rmem_tensor(cute.make_layout(3), Int32)
            graw.fill(0)
            colv = cute.make_rmem_tensor(cute.make_layout(TN // 8), Int32)
            wb = cute.make_rmem_tensor(cute.make_layout(6), Float32)
            for seg in cutlass.range(nseg, unroll=1):
                cute.arch.barrier()
                rgb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rgb.store(
                    cute.make_tensor(
                        sWS.iterator + cute.assume((wid * 16 + lane % 16) * 4, divby=4),
                        cute.make_layout(4),
                    ).load()
                )
                for e in cutlass.range_constexpr(3):
                    wb[e] = rgb[e] if rgb[3].bitcast(Int32) >= Int32(0) else Float32(float("inf"))
                    wb[3 + e] = (
                        rgb[e] if rgb[3].bitcast(Int32) >= Int32(0) else Float32(float("-inf"))
                    )
                for o in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(3):
                        wb[e] = cute.arch.fmin(
                            wb[e], cute.arch.shuffle_sync_bfly(wb[e], offset=1 << o)
                        )
                        wb[3 + e] = cute.arch.fmax(
                            wb[3 + e], cute.arch.shuffle_sync_bfly(wb[3 + e], offset=1 << o)
                        )
                self.stage_seg(
                    rec_ok,
                    cached,
                    seg,
                    tile64,
                    tidx,
                    lane,
                    wid,
                    ti,
                    dc1,
                    rp0,
                    nnz,
                    b,
                    qt,
                    nqt_k,
                    Nc,
                    tcw,
                    mDIdx,
                    mTC,
                    mRB,
                    mTB,
                    sMisc,
                    sChId,
                    sChMk,
                    sCD,
                    sBP,
                    sSC,
                    self.minb != 2,
                )
                nblk = sMisc[1]
                t0 = Int32(0)
                t1 = nblk
                if const_expr(self.kpart):
                    t0 = (nblk * ks) // nks
                    t1 = (nblk * (ks + 1)) // nks
                if t1 > t0:
                    for m in cutlass.range_constexpr(TN // 8):
                        colv[m] = cute.math.min(
                            cute.math.max(sSC[t0 * TN + 8 * m + tidx // 16], Int32(0)), Nc - 1
                        )
                    self.load_kv8c(
                        atom_cp,
                        thr_cp,
                        mK,
                        mV,
                        kbase,
                        vbase,
                        k_sN,
                        v_sN,
                        sK,
                        sV,
                        Int32(0),
                        tidx,
                        colv,
                        Nc - 1,
                    )
                    if tidx < TN:
                        self.fetch_geo_c(
                            mPos, mAmask, mSid, gnext, bC64, ic1, sSC, t0 * TN, Nc, tidx
                        )
                        for e in cutlass.range_constexpr(4):
                            sWK[tidx, e] = gnext[e]
                cute.arch.cp_async_commit_group()
                if const_expr(self.minb != 3):
                    bpa = sBP[t0]
                    bpb = sBP[t0 + 1]
                    cdl = Int32(0)
                    if lane < bpb - bpa:
                        cdl = sCD[bpa + lane]
                for tt in cutlass.range(t1 - t0, unroll=1):
                    t = t0 + tt
                    stage = tt % 2
                    sWKc = cute.make_tensor(
                        sWK.iterator + stage * (4 * TN), cute.make_layout((TN, 4), stride=(1, TN))
                    )
                    sWKn = cute.make_tensor(
                        sWK.iterator + (1 - stage) * (4 * TN),
                        cute.make_layout((TN, 4), stride=(1, TN)),
                    )
                    if t + 1 < t1:
                        for m in cutlass.range_constexpr(TN // 8):
                            colv[m] = cute.math.min(
                                cute.math.max(sSC[(t + 1) * TN + 8 * m + tidx // 16], Int32(0)),
                                Nc - 1,
                            )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    if t + 1 < t1:
                        self.load_kv8c(
                            atom_cp,
                            thr_cp,
                            mK,
                            mV,
                            kbase,
                            vbase,
                            k_sN,
                            v_sN,
                            sK,
                            sV,
                            1 - stage,
                            tidx,
                            colv,
                            Nc - 1,
                        )
                        self.fetch_geo_c_raw(
                            mPos, mAmask, mSid, gnext, graw, bC64, sSC, (t + 1) * TN, Nc, tidx
                        )
                    cute.arch.cp_async_commit_group()
                    kgv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    for e in cutlass.range_constexpr(4):
                        kgv[e] = sWKc[lane, e]
                    g2w = Float32(0.0)
                    for e in cutlass.range_constexpr(3):
                        gpw = cute.arch.fmax(
                            cute.arch.fmax(wb[e] - kgv[e], kgv[e] - wb[3 + e]), Float32(0.0)
                        )
                        g2w = g2w + gpw * gpw
                    if cute.arch.vote_any_sync(
                        (kgv[3].bitcast(Int32) >= Int32(0)) & (g2w < Float32(1.001))
                    ):
                        acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), Float32)
                        acc_S.fill(0.0)
                        tSsK_s = tSsK[None, None, None, stage]
                        self.qk_block(
                            acc_S,
                            s_thr_Q,
                            s_thr_K,
                            tSsQ,
                            tSsK_s,
                            tSrQ_v,
                            tSrK_v,
                            tSrQ,
                            tSrK,
                            tiled_mma,
                            qld,
                        )
                        acc_S_mn = _mn_view(acc_S)
                        if const_expr(self.minb == 3):
                            sat_d = self.scale_sat(acc_S_mn, scale2)
                            self.cap_slow(acc_S_mn, sat_d)
                            self.dense_epi(
                                acc_S_mn, tScS, sWS, sWKc, ha1, be1, m2, cm_ta, cm_tb, True, True
                            )
                        else:
                            self.scale_only(acc_S_mn, scale2)
                            self.dense_epi(
                                acc_S_mn, tScS, sWS, sWKc, ha1, be1, m2, cm_ta, cm_tb, True, False
                            )
                        do_rescale = Boolean(False)
                        need = Int32(0)
                        if const_expr(self.minb != 3):
                            for r_sx in cutlass.range_constexpr(NR):
                                mx_d = acc_S_mn[r_sx, 0]
                                for c_sx in cutlass.range_constexpr(1, NCS):
                                    mx_d = cute.arch.fmax(mx_d, acc_S_mn[r_sx, c_sx])
                                if mx_d > row_max[r_sx] + Float32(LAZY_C):
                                    need = Int32(1)
                        if const_expr(self.minb != 3):
                            if cute.arch.vote_any_sync(need != 0):
                                need = Int32(0)
                                for r_sx in cutlass.range_constexpr(NR):
                                    bm = acc_S_mn[r_sx, 0]
                                    for c_sx in cutlass.range_constexpr(1, NCS):
                                        bm = cute.arch.fmax(bm, acc_S_mn[r_sx, c_sx])
                                    bm = cute.arch.fmax(
                                        bm, cute.arch.shuffle_sync_bfly(bm, offset=1)
                                    )
                                    bm = cute.arch.fmax(
                                        bm, cute.arch.shuffle_sync_bfly(bm, offset=2)
                                    )
                                    fs = Int32(TN)
                                    ft = ninf
                                    for c_sx in cutlass.range_constexpr(NCS):
                                        if (acc_S_mn[r_sx, c_sx] > ninf) & (fs == Int32(TN)):
                                            fs = tScS[r_sx, c_sx][1]
                                            ft = acc_S_mn[r_sx, c_sx]
                                    for o_sx in cutlass.range_constexpr(2):
                                        ofs = cute.arch.shuffle_sync_bfly(fs, offset=1 << o_sx)
                                        oft = cute.arch.shuffle_sync_bfly(ft, offset=1 << o_sx)
                                        if ofs < fs:
                                            fs = ofs
                                            ft = oft
                                    if (row_max[r_sx] == ninf) & (fs < Int32(TN)):
                                        row_max[r_sx] = ft
                                    if bm > row_max[r_sx] + Float32(LAZY_C):
                                        need = Int32(1)
                                do_rescale = cute.arch.vote_any_sync(need != 0)
                        if not do_rescale:
                            rP = cute.make_rmem_tensor_like(acc_S, self.dtype)
                            rP_mn = _mn_view(rP)
                            p2f = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            for r_sx in cutlass.range_constexpr(NR):
                                mr = d_anc
                                if const_expr(self.minb != 3):
                                    mr = row_max[r_sx]
                                    if mr == ninf:
                                        mr = Float32(0.0)
                                ls = row_sum[r_sx]
                                for c2 in cutlass.range_constexpr(NCS // 2):
                                    pa = cute.math.exp2(acc_S_mn[r_sx, 2 * c2] - mr, fastmath=True)
                                    pb = cute.math.exp2(
                                        acc_S_mn[r_sx, 2 * c2 + 1] - mr, fastmath=True
                                    )
                                    p2f[0] = pa
                                    p2f[1] = pb
                                    p2h = p2f.load().to(self.dtype)
                                    rP_mn[r_sx, 2 * c2] = p2h[0]
                                    rP_mn[r_sx, 2 * c2 + 1] = p2h[1]
                                    acc_S_mn[r_sx, 2 * c2] = pa
                                    acc_S_mn[r_sx, 2 * c2 + 1] = pb
                                    ls = ls + pa
                                    ls = ls + pb
                                row_sum[r_sx] = ls
                            tOrP = cute.make_tensor(rP.iterator, _frgA_layout(rP.layout))
                            rPLo = cute.make_rmem_tensor_like(rP)
                            rPLo.store((acc_S.load() - rP.load().to(Float32)).to(self.dtype))
                            tOrPLo = cute.make_tensor(rPLo.iterator, _frgA_layout(rPLo.layout))
                            tOsVt_s = tOsVt[None, None, None, stage]
                            for kk_pv in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                                cute.copy(
                                    s_thr_V, tOsVt_s[None, None, kk_pv], tOrVt_v[None, None, kk_pv]
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc_O,
                                    tOrP[None, None, kk_pv],
                                    tOrVt[None, None, kk_pv],
                                    acc_O,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc_O,
                                    tOrPLo[None, None, kk_pv],
                                    tOrVt[None, None, kk_pv],
                                    acc_O,
                                )
                        else:
                            if const_expr(self.minb == 3):
                                rbpa = sBP[t]
                                rbpb = sBP[t + 1]
                                nchunk = rbpb - rbpa
                                rcdl = Int32(0)
                                if lane < nchunk:
                                    rcdl = sCD[rbpa + lane]
                            else:
                                nchunk = bpb - bpa
                                rcdl = cdl
                            lbits = Int32(0)
                            for ci in cutlass.range(nchunk, unroll=1):
                                dsc = cute.arch.shuffle_sync(rcdl, ci)
                                sc = dsc & Int32(0xFF)
                                ne = (dsc >> 8) & Int32(0xFF)
                                for r_sx in cutlass.range_constexpr(NR):
                                    cmx = ninf
                                    for c_sx in cutlass.range_constexpr(NCS):
                                        col = tScS[r_sx, c_sx][1]
                                        if (col >= sc) & (col < sc + ne):
                                            cmx = cute.arch.fmax(cmx, acc_S_mn[r_sx, c_sx])
                                    cmx = cute.arch.fmax(
                                        cmx, cute.arch.shuffle_sync_bfly(cmx, offset=1)
                                    )
                                    cmx = cute.arch.fmax(
                                        cmx, cute.arch.shuffle_sync_bfly(cmx, offset=2)
                                    )
                                    al = Float32(1.0)
                                    mo = row_max[r_sx]
                                    if cmx > mo + Float32(LAZY_C):
                                        al = Float32(0.0)
                                        if mo > ninf:
                                            al = cute.math.exp2(mo - cmx, fastmath=True)
                                        row_max[r_sx] = cmx
                                    ls = row_sum[r_sx] * al
                                    prow = tScS[r_sx, 0][0]
                                    if (lane % 4) == 0:
                                        sAl[ci * TM + prow] = al
                                    mr = row_max[r_sx]
                                    if mr == ninf:
                                        mr = Float32(0.0)
                                    for c2 in cutlass.range_constexpr(NCS // 2):
                                        pcol = tScS[r_sx, 2 * c2][1]
                                        if (pcol >= sc) & (pcol < sc + ne):
                                            pa = cute.math.exp2(
                                                acc_S_mn[r_sx, 2 * c2] - mr, fastmath=True
                                            )
                                            pb = cute.math.exp2(
                                                acc_S_mn[r_sx, 2 * c2 + 1] - mr, fastmath=True
                                            )
                                            self.store_p(sPb, prow, pcol, pa, pb)
                                            ls = ls + pa
                                            ls = ls + pb
                                            if (pa > Float32(0.0)) | (pb > Float32(0.0)):
                                                lbits = lbits | (Int32(3) << pcol)
                                    row_sum[r_sx] = ls
                            wl = cute.arch.warp_redux_sync(lbits, "or")
                            cute.arch.sync_warp()
                            for ci in cutlass.range(nchunk, unroll=1):
                                dsc = cute.arch.shuffle_sync(rcdl, ci)
                                sc = dsc & Int32(0xFF)
                                ne = (dsc >> 8) & Int32(0xFF)
                                alr = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
                                upd = Int32(0)
                                for r in cutlass.range_constexpr(NR):
                                    alr[r] = sAl[ci * TM + tScS[r, 0][0]]
                                    if alr[r] != Float32(1.0):
                                        upd = Int32(1)
                                if cute.arch.vote_any_sync(upd != 0):
                                    for r in cutlass.range_constexpr(NR):
                                        for c2 in cutlass.range_constexpr(NCO // 2):
                                            acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                                cute.arch.mul_packed_f32x2(
                                                    (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]),
                                                    (alr[r], alr[r]),
                                                )
                                            )
                                if ((wl >> sc) & ((Int32(1) << ne) - Int32(1))) != Int32(0):
                                    self.pv_chunk(
                                        sc,
                                        ne,
                                        stage,
                                        tPcP,
                                        sPb,
                                        tOrPh,
                                        pVs,
                                        s_thr_V8,
                                        tOrVw,
                                        tOrVw_v,
                                        tiled_mma8,
                                        acc_O,
                                    )
                    if const_expr(self.minb != 3):
                        nbpb = bpb
                        ncdl = cdl
                    if t + 1 < t1:
                        if const_expr(self.minb != 3):
                            nbpb = sBP[t + 2]
                            ncdl = Int32(0)
                            if lane < nbpb - bpb:
                                ncdl = sCD[bpb + lane]
                        self.store_geo_c(sWKn, gnext, graw, ic1, tidx)
                    if const_expr(self.minb != 3):
                        bpa = bpb
                        bpb = nbpb
                        cdl = ncdl
                cute.arch.cp_async_wait_group(0)
            cute.arch.cp_async_wait_group(0)
        if const_expr(self.minb == 3):
            for r in cutlass.range_constexpr(NR):
                row_max[r] = d_anc
        hmv = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        if const_expr(self.kpart):
            self.epilogue_part(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                mPO,
                mPML,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                ks,
                nks,
            )
        else:
            self.epilogue(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                b,
                mO32,
                mO,
                mLSE,
                mHm,
                o_sP,
                o_sN,
                o_sH,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                hmv,
                True,
            )

    @cute.jit
    def stage_seg(
        self,
        rec_ok: Boolean,
        cached: Int32,
        seg: Int32,
        tile64: Int64,
        tidx: Int32,
        lane: Int32,
        wid: Int32,
        ti: cute.Tensor,
        dc1: Float32,
        rp0: Int32,
        nnz: Int32,
        b: Int32,
        qt: Int32,
        nqt_k: Int32,
        Nc: Int32,
        tcw: Int32,
        mDIdx: cute.Tensor,
        mTC: cute.Tensor,
        mRB: cute.Tensor,
        mTB: cute.Tensor,
        sMisc: cute.Tensor,
        sChId: cute.Tensor,
        sChMk: cute.Tensor,
        sCD: cute.Tensor,
        sBP: cute.Tensor,
        sSC: cute.Tensor,
        boxfb: cutlass.Constexpr = True,
    ):
        """One segment of the compacted dense class into shared memory (body_dense_c's staging): the dense-key grid's packed record when it has one, else the in-CTA chunk list / greedy block packing / slot columns (warp 0)."""
        if rec_ok:
            if tidx < 128:
                rsg = mDIdx.iterator + cute.assume(
                    tile64 * DKST + DKCAP + Int64(seg) * DR_W, divby=4
                )
                for q4 in cutlass.range_constexpr(DC_SEG * TN // 512):
                    e4 = (q4 * 128 + tidx) * 4
                    cute.make_tensor(
                        sSC.iterator + cute.assume(e4, divby=4), cute.make_layout(4)
                    ).store(
                        cute.make_tensor(
                            rsg + cute.assume(Int64(DR_SC + e4), divby=4), cute.make_layout(4)
                        ).load()
                    )
                if tidx < (2 * DC_SEG) // 4:
                    cute.make_tensor(
                        sCD.iterator + cute.assume(tidx * 4, divby=4), cute.make_layout(4)
                    ).store(
                        cute.make_tensor(
                            rsg + cute.assume(Int64(DR_CD + tidx * 4), divby=4), cute.make_layout(4)
                        ).load()
                    )
                else:
                    if tidx < (2 * DC_SEG) // 4 + (DC_SEG + 8) // 4:
                        tq = tidx - (2 * DC_SEG) // 4
                        cute.make_tensor(
                            sBP.iterator + cute.assume(tq * 4, divby=4), cute.make_layout(4)
                        ).store(
                            cute.make_tensor(
                                rsg + cute.assume(Int64(DR_BP + tq * 4), divby=4),
                                cute.make_layout(4),
                            ).load()
                        )
                    else:
                        if tidx == (2 * DC_SEG) // 4 + (DC_SEG + 8) // 4:
                            cute.make_tensor(sMisc.iterator, cute.make_layout(4)).store(
                                cute.make_tensor(rsg, cute.make_layout(4)).load()
                            )
            cute.arch.barrier()
        else:
            if tidx < 128:
                for e8 in cutlass.range_constexpr(DC_SEG * TN // 128):
                    sSC[e8 * 128 + tidx] = Int32(-1)
            if tidx < 32:
                e = seg * DC_SEG + lane
                sid_e = Int32(0)
                msk_e = Int32(0)
                keep = Boolean(False)
                if cached >= 0:
                    if e < cached:
                        keep = Boolean(True)
                        sid_e = mDIdx[tile64 * DKST + e]
                        msk_e = mDIdx[tile64 * DKST + DKH + e]
                else:
                    if const_expr(boxfb):
                        jlo = ti[4]
                        jhi = ti[5]
                        cut2 = dc1 * dc1 * Float32(1.0001) + Float32(1e-4)
                        tc_r = cute.make_tensor(
                            mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw)
                        )
                        NKT = (Nc + 31) // 32
                        rbv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        rb_r = cute.make_tensor(
                            mRB.iterator + (Int64(b) * Int64(nqt_k) + qt) * 8, cute.make_layout(8)
                        )
                        rbv.store(rb_r.load())
                        if e < 4 * nnz:
                            kbv = tc_r[e >> 2] * 128 + (e & Int32(3)) * TN
                            keep = (kbv <= jhi) & (kbv + TN > jlo) & (kbv < Nc)
                            if keep:
                                tb_r = cute.make_tensor(
                                    mTB.iterator + (Int64(b) * Int64(NKT) + kbv // TN) * 8,
                                    cute.make_layout(8),
                                )
                                kbb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                kbb.store(tb_r.load())
                                g2 = Float32(0.0)
                                for dd in cutlass.range_constexpr(3):
                                    gp = cute.arch.fmax(
                                        kbb[dd] - rbv[3 + dd], rbv[dd] - kbb[3 + dd]
                                    )
                                    gp = cute.arch.fmax(gp, Float32(0.0))
                                    g2 = g2 + gp * gp
                                keep = g2 < cut2
                            sid_e = kbv // TN
                            msk_e = Int32(-1)
                            if kbv + TN > Nc:
                                msk_e = (Int32(1) << (Nc - kbv)) - Int32(1)
                clo = Int32(0)
                chi = Int32(0)
                if keep:
                    if (msk_e & Int32(0xFFFF)) != Int32(0):
                        clo = Int32(1)
                    if ((msk_e >> 16) & Int32(0xFFFF)) != Int32(0):
                        chi = Int32(1)
                cnt2 = clo + chi
                incl2 = _warp_incl_scan(cnt2, lane)
                p0 = incl2 - cnt2
                if clo != 0:
                    sChId[p0] = 2 * sid_e
                    sChMk[p0] = msk_e & Int32(0xFFFF)
                if chi != 0:
                    sChId[p0 + clo] = 2 * sid_e + 1
                    sChMk[p0 + clo] = (msk_e >> 16) & Int32(0xFFFF)
                if lane == 31:
                    sMisc[0] = incl2
            cute.arch.barrier()
            nch = sMisc[0]
            if tidx < 32:
                kc0 = Int32(0)
                blk = Int32(0)
                while kc0 < nch:
                    k = kc0 + lane
                    ne = Int32(64)
                    if k < nch:
                        n = cute.arch.popc(sChMk[k])
                        ne = n + (n & Int32(1))
                    incl = _warp_incl_scan(ne, lane)
                    s = Int32(0)
                    base = Int32(0)
                    more = Int32(1)
                    while more != 0:
                        rel = incl - base
                        fit = (lane >= s) & (rel <= Int32(TN))
                        nfit = cute.arch.popc(cute.arch.vote_ballot_sync(fit))
                        send = s + nfit
                        if (send >= Int32(32)) & (kc0 + Int32(32) < nch) & (s > Int32(0)):
                            more = Int32(0)
                        else:
                            if fit:
                                sCD[k] = (rel - ne) | (ne << 8) | (blk << 16)
                            if lane == 0:
                                sBP[blk] = kc0 + s
                            blk = blk + 1
                            base = cute.arch.shuffle_sync(incl, send - 1)
                            s = send
                            if (s >= Int32(32)) | (kc0 + s >= nch):
                                more = Int32(0)
                    kc0 = kc0 + s
                if lane == 0:
                    sBP[blk] = nch
                    sMisc[1] = blk
            cute.arch.barrier()
            if tidx < nch:
                dsc0 = sCD[tidx]
                s0c = (dsc0 >> 16) * TN + (dsc0 & Int32(0xFF))
                mk16 = sChMk[tidx]
                col0 = sChId[tidx] * (CW if CMP else 16)
                rank = Int32(0)
                for bt in cutlass.range_constexpr(CW):
                    if ((mk16 >> bt) & Int32(1)) != Int32(0):
                        sSC[s0c + rank] = col0 + bt
                        rank = rank + 1
            cute.arch.barrier()

    @cute.jit
    def lpt_tile(self, pr: Int32, ntl: Int32, tidx: Int32, mDCnt: cute.Tensor, qoffd: Int32, pS):
        wid = tidx // 32
        lane = tidx % 32
        sS = cute.make_tensor(pS, cute.make_layout(8 + 5 * LPT_BK))
        cv = cute.make_rmem_tensor(cute.make_layout(LPT_CH), Int32)
        mx = Int32(0)
        for u in cutlass.range_constexpr(LPT_CH):
            i = tidx * LPT_CH + u
            c = Int32(-1)
            if i < ntl:
                c = mDCnt[Int64(qoffd + i)]
                if c >= Int32(DR_FLAG):
                    c = c - Int32(DR_FLAG)
                if c < Int32(0):
                    c = Int32(DKCAP)
            cv[u] = c
            mx = cute.math.max(mx, c)
        mx = _warp_max_i32(mx)
        if lane == 0:
            sS[wid] = mx
        cute.arch.barrier()
        mx = cute.math.max(cute.math.max(sS[0], sS[1]), cute.math.max(sS[2], sS[3]))
        for u in cutlass.range_constexpr(LPT_CH):
            if cv[u] >= Int32(0):
                cv[u] = (cv[u] * Int32(LPT_BK)) // (mx + Int32(1))
        for k in cutlass.range_constexpr(LPT_BK):
            n = Int32(0)
            for u in cutlass.range_constexpr(LPT_CH):
                n = n + cute.arch.popc(cute.arch.vote_ballot_sync(cv[u] == Int32(k)))
            if lane == 0:
                sS[8 + wid * LPT_BK + k] = n
        cute.arch.barrier()
        acc = Int32(0)
        bsel = Int32(-1)
        off = Int32(0)
        for kk in cutlass.range_constexpr(LPT_BK):
            bk = Int32(LPT_BK - 1 - kk)
            hk = (
                sS[8 + bk] + sS[8 + LPT_BK + bk] + sS[8 + 2 * LPT_BK + bk] + sS[8 + 3 * LPT_BK + bk]
            )
            if (bsel < Int32(0)) & (pr < acc + hk):
                bsel = bk
                off = pr - acc
            acc = acc + hk
        nt = Int32(0)
        for u in cutlass.range_constexpr(LPT_CH):
            if cv[u] == bsel:
                nt = nt + Int32(1)
        incl = _warp_incl_scan(nt, lane)
        if lane == 31:
            sS[8 + 4 * LPT_BK + wid] = incl
        cute.arch.barrier()
        e = incl - nt
        for w in cutlass.range_constexpr(4):
            if Int32(w) < wid:
                e = e + sS[8 + 4 * LPT_BK + w]
        if (off >= e) & (off < e + nt):
            r = off - e
            for u in cutlass.range_constexpr(LPT_CH):
                if cv[u] == bsel:
                    if r == Int32(0):
                        sS[4] = tidx * LPT_CH + u
                    r = r - Int32(1)
        cute.arch.barrier()
        res = sS[4]
        cute.arch.barrier()
        return res

    @cute.jit
    def fetch_geo_c(
        self,
        mPos: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        gv: cute.Tensor,
        bN64: Int64,
        gsc: Float32,
        sSC: cute.Tensor,
        s0: Int32,
        N: Int32,
        tidx: Int32,
    ):
        """Geometry of compacted slot s0 + tidx (an empty / pad slot carries id -2: -inf against every row)."""
        if tidx < TN:
            c = sSC[s0 + tidx]
            gj = bN64 + cute.math.min(cute.math.max(c, Int32(0)), N - 1)
            sv = Int32(-2).bitcast(Float32)
            si = mSid[gj]
            if (c >= 0) & (si >= 0) & (mAmask[gj] != 0):
                sv = si.bitcast(Float32)
            for e in cutlass.range_constexpr(3):
                gv[e] = mPos[gj * 3 + e] * gsc
            gv[3] = sv

    @cute.jit
    def fetch_geo_c_raw(
        self,
        mPos: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        gv: cute.Tensor,
        gr: cute.Tensor,
        bN64: Int64,
        sSC: cute.Tensor,
        s0: Int32,
        N: Int32,
        tidx: Int32,
    ):
        if tidx < TN:
            c = sSC[s0 + tidx]
            gj = bN64 + cute.math.min(cute.math.max(c, Int32(0)), N - 1)
            gr[0] = mSid[gj]
            gr[1] = mAmask[gj]
            gr[2] = c
            for e in cutlass.range_constexpr(3):
                gv[e] = mPos[gj * 3 + e]

    @cute.jit
    def store_geo_c(
        self, sW: cute.Tensor, gv: cute.Tensor, gr: cute.Tensor, gsc: Float32, tidx: Int32
    ):
        if tidx < TN:
            sv = Int32(-2).bitcast(Float32)
            if (gr[2] >= 0) & (gr[0] >= 0) & (gr[1] != 0):
                sv = gr[0].bitcast(Float32)
            for e in cutlass.range_constexpr(3):
                sW[tidx, e] = gv[e] * gsc
            sW[tidx, 3] = sv

    @cute.jit
    def fetch_geo_g_raw(
        self,
        mPos: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        gv: cute.Tensor,
        gr: cute.Tensor,
        bN64: Int64,
        sIdx: cute.Tensor,
        k0: Int32,
        fill: Int32,
        N: Int32,
        tidx: Int32,
    ):
        if tidx < TN:
            kk = k0 + tidx
            sub = kk >> 5
            j = sIdx[cute.math.min(sub, fill - 1)] * TN + (kk & Int32(TN - 1))
            gj = bN64 + cute.math.min(j, N - 1)
            gr[0] = mSid[gj]
            gr[1] = mAmask[gj]
            gr[2] = Int32(0)
            if (sub < fill) & (j < N):
                gr[2] = Int32(1)
            for e in cutlass.range_constexpr(3):
                gv[e] = mPos[gj * 3 + e]

    @cute.jit
    def store_geo_g(
        self, sW: cute.Tensor, gv: cute.Tensor, gr: cute.Tensor, gsc: Float32, tidx: Int32
    ):
        if tidx < TN:
            sv = Int32(-1).bitcast(Float32)
            if (gr[2] != 0) & (gr[0] >= 0) & (gr[1] != 0):
                sv = gr[0].bitcast(Float32)
            for e in cutlass.range_constexpr(3):
                sW[tidx, e] = gv[e] * gsc
            sW[tidx, 3] = sv

    @cute.jit
    def body_dense(
        self,
        qt: Int32,
        b: Int32,
        hz: Int32,
        mDCnt: cute.Tensor,
        mDIdx: cute.Tensor,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mTI: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mTB: cute.Tensor,
        mRB: cute.Tensor,
        mO: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        N: Int32,
        nqt_k: Int32,
        Nc: Int32,
        g0: Int32,
        tcw: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int32,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sDen: cute.Tensor,
        sWS: cute.Tensor,
        sCol: cute.Tensor,
        sIdx: cute.Tensor,
        sO: cute.Tensor,
        ks=0,
        nks=1,
        mPO=None,
        mPML=None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        sWK = cute.make_tensor(sWS.iterator + TM * 4, cute.make_layout((TN, 4), stride=(1, TN)))
        sCnt = cute.make_tensor(
            cute.recast_ptr(sDen.iterator + (TM + 2 * TN) * 4, dtype=Int32), cute.make_layout(8)
        )
        sST = cute.make_tensor(
            cute.recast_ptr(sDen.iterator + (TM + 2 * TN) * 4 + 8, dtype=Int16),
            cute.make_layout(STCAP),
        )
        r0 = qt * TM
        bN64 = Int64(b) * Int64(N)
        bC64 = Int64(b) * Int64(Nc)
        am_b = cute.make_tensor(mAmask.iterator + bC64, cute.make_layout(Nc))
        ti = cute.make_tensor(mTI.iterator + Int64(b * nqt_k + qt) * TI_W, cute.make_layout(TI_W))
        if const_expr(self.selfdense):
            jlo = Int32(0)
            jhi = Nc - Int32(1)
            hl0 = Int32(0)
            for hu in cutlass.range_constexpr(TM // 32):
                i_h = r0 + hu * 32 + lane
                if i_h < N:
                    if mHm[(bN64 + i_h) * H_ + h] != Float32(0.0):
                        hl0 = Int32(1)
            anylive = Int32(1) if cute.arch.vote_any_sync(hl0 != Int32(0)) else Int32(0)
        else:
            jlo = ti[4]
            jhi = ti[5]
            if const_expr(HMASK_W == 1):
                anylive = (ti[2] >> h) & Int32(1)
            else:
                anylive = (ti[2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
        T = (N + 127) // 128
        ta = r0 // 128
        rp_r = cute.make_tensor(mRP.iterator + Int64(b) * Int64(T + 1), cute.make_layout(T + 1))
        rp0 = rp_r[ta]
        nnz = rp_r[ta + 1] - rp0
        dc1 = mParams[4]
        ic1 = Float32(1.0) / dc1
        ha1 = mParams[5] * Float32(0.5)
        be1 = mParams[6]
        m2 = mParams[7] * Float32(LOG2E)
        cm_dl = mParams[CM_DELTA_IDX]
        cm_ta = dc1 * cute.math.rcp(cm_dl, approx=True)
        d_anc = Float32(CM_CAP10) + cute.arch.fmax(m2, Float32(0.0))
        nanc = -d_anc
        cm_tb = Float32(1.0) - cm_ta
        cut2 = dc1 * dc1 * Float32(1.0001) + Float32(1e-4)
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        qld = cute.make_rmem_tensor(cute.make_layout(1), Int32)
        qld[0] = Int32(0)
        sVt = cute.composition(sV, cute.make_ordered_layout((DH_, TN, 2), order=(1, 0, 2)))
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 0]))
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, DH_)), Float32)
        acc_O.fill(0.0)
        ldsm = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        ldsm_t = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )
        s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(tidx)
        s_thr_K = cute.make_tiled_copy_B(ldsm, tiled_mma).get_slice(tidx)
        s_thr_V = cute.make_tiled_copy_B(ldsm_t, tiled_mma).get_slice(tidx)
        tSsQ = s_thr_Q.partition_S(sQ)
        tSsK = s_thr_K.partition_S(sK)
        tOsVt = s_thr_V.partition_S(sVt)
        tSrQ_v = s_thr_Q.retile(tSrQ)
        tSrK_v = s_thr_K.retile(tSrK)
        tOrVt_v = s_thr_V.retile(tOrVt)
        cS = cute.make_identity_tensor((TM, TN))
        tScS = _mn_view(thr_mma.partition_C(cS))
        cO = cute.make_identity_tensor((TM, DH_))
        tOcO = _mn_view(thr_mma.partition_C(cO))
        acc_O_mn = _mn_view(acc_O)
        NR = cute.size(acc_O_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        NCO = cute.size(acc_O_mn, mode=[1])
        row_max = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        row_sum = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        row_alpha = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        for r in cutlass.range_constexpr(NR):
            row_max[r] = Float32(float("-inf"))
            row_sum[r] = Float32(0.0)
        scale2 = scale * Float32(LOG2E)
        ninf = Float32(float("-inf"))
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        vbase = Int64(b) * v_sP + Int64(h) * v_sH
        thr_cp = tcopy.get_slice(tidx)
        rbv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        if const_expr(not self.fixed_dense128 and not self.nofb):
            rb_r = cute.make_tensor(
                mRB.iterator + (Int64(b) * Int64(nqt_k) + qt) * 8, cute.make_layout(8)
            )
            rbv.store(rb_r.load())
        if anylive != 0:
            tile64 = Int64(b * nqt_k + qt)
            cached = (Nc + TN - 1) // TN
            if const_expr(not self.fixed_dense128):
                cached = mDCnt[tile64]
            _Tc = (Nc + 127) // 128
            tc_r = cute.make_tensor(
                mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw)
            )
            if const_expr(self.minb != 2 and not self.nofb):
                if (cached < 0) & (wid == 0):
                    NKT = (Nc + 31) // 32
                    nkt = Int32(0)
                    for ch in cutlass.range((4 * nnz + 31) // 32, unroll=1):
                        e = ch * 32 + lane
                        kbv = Int32(0)
                        keep = Boolean(False)
                        if e < 4 * nnz:
                            kbv = tc_r[e >> 2] * 128 + (e & Int32(3)) * TN
                            keep = (kbv <= jhi) & (kbv + TN > jlo) & (kbv < Nc)
                            if keep:
                                tb_r = cute.make_tensor(
                                    mTB.iterator + (Int64(b) * Int64(NKT) + kbv // TN) * 8,
                                    cute.make_layout(8),
                                )
                                kbb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                kbb.store(tb_r.load())
                                g2 = Float32(0.0)
                                for dd in cutlass.range_constexpr(3):
                                    gp = cute.arch.fmax(
                                        kbb[dd] - rbv[3 + dd], rbv[dd] - kbb[3 + dd]
                                    )
                                    gp = cute.arch.fmax(gp, Float32(0.0))
                                    g2 = g2 + gp * gp
                                keep = g2 < cut2
                        bal = cute.arch.vote_ballot_sync(keep)
                        kslot = nkt + cute.arch.popc(bal & cute.arch.lanemask_lt())
                        if keep & (kslot < STCAP):
                            sST[kslot] = (kbv // TN).to(Int16)
                        nkt = cute.math.min(nkt + cute.arch.popc(bal), Int32(STCAP))
                    if lane == 0:
                        sCol[0] = nkt.to(Float32)
            self.load_rows(
                atom_cp,
                mQ,
                qbase,
                q_sN,
                r0,
                N,
                thr_cp.partition_D(sQ),
                tidx,
                Int32(0),
                sIdx,
                Int32(1),
            )
            self.load_geo(
                mPos, mAmask, mSid, sWS, bC64, ic1, g0 + r0, Int32(0), Int32(TM), g0 + N, tidx
            )
            cute.arch.cp_async_commit_group()
            cute.arch.barrier()
            if const_expr(self.minb == 3):
                wb = cute.make_rmem_tensor(cute.make_layout(6), Float32)
                rgb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rgb.store(
                    cute.make_tensor(
                        sWS.iterator + cute.assume((wid * 16 + lane % 16) * 4, divby=4),
                        cute.make_layout(4),
                    ).load()
                )
                for e in cutlass.range_constexpr(3):
                    wb[e] = rgb[e] if rgb[3].bitcast(Int32) >= Int32(0) else Float32(float("inf"))
                    wb[3 + e] = (
                        rgb[e] if rgb[3].bitcast(Int32) >= Int32(0) else Float32(float("-inf"))
                    )
                for o in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(3):
                        wb[e] = cute.arch.fmin(
                            wb[e], cute.arch.shuffle_sync_bfly(wb[e], offset=1 << o)
                        )
                        wb[3 + e] = cute.arch.fmax(
                            wb[3 + e], cute.arch.shuffle_sync_bfly(wb[3 + e], offset=1 << o)
                        )
                sBox = cute.make_tensor(
                    cute.recast_ptr(sIdx.iterator, dtype=Float32) + (DSEG + wid * 8),
                    cute.make_layout(8),
                )
                if lane == 0:
                    for e in cutlass.range_constexpr(3):
                        sBox[e] = wb[e]
                        sBox[4 + e] = wb[3 + e]
                cute.arch.sync_warp()
            nst = Int32(0)
            nseg = Int32(0)
            if cached >= 0:
                nseg = (cached + DSEG - 1) // DSEG
            else:
                if const_expr(self.minb != 2 and not self.nofb):
                    nst = sCol[0].to(Int32)
                    nseg = (nst + 4 * 32 - 1) // (4 * 32)
            gnext = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gnext.fill(0.0)
            graw = cute.make_rmem_tensor(cute.make_layout(3), Int32)
            graw.fill(0)
            for seg in cutlass.range(nseg, unroll=1):
                fill = Int32(0)
                if cached >= 0:
                    start = seg * DSEG
                    fill = cute.math.min(Int32(DSEG), cached - start)
                    if const_expr(self.fixed_dense128):
                        if tidx < fill:
                            sIdx[tidx] = tidx
                    else:
                        self.stage_idx(
                            cute.make_tensor(
                                mDIdx.iterator + (tile64 * DKST + start), cute.make_layout(KIDX)
                            ),
                            fill,
                            sIdx,
                            tidx,
                        )
                else:
                    if const_expr(self.minb != 2 and not self.nofb):
                        for rd in cutlass.range_constexpr(4):
                            st0 = seg * 128 + rd * 32 + wid * 8
                            jv = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                            mk = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                            tot = Int32(0)
                            m1 = Float32(-1.0)
                            for g4 in cutlass.range_constexpr(2):
                                kp = cute.make_rmem_tensor(
                                    cute.make_layout((4, 3), stride=(3, 1)), Float32
                                )
                                md = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for u4 in cutlass.range_constexpr(4):
                                    u = 4 * g4 + u4
                                    st_ = st0 + u
                                    j = sST[cute.math.min(st_, nst - 1)].to(Int32) * TN + lane
                                    jc = cute.math.min(j, Nc - 1)
                                    amj = am_b[jc]
                                    g2 = Float32(0.0)
                                    for dd in cutlass.range_constexpr(3):
                                        pj = mPos[(bC64 + jc) * 3 + dd]
                                        kp[u4, dd] = pj * ic1
                                        gp = cute.arch.fmax(pj - rbv[3 + dd], rbv[dd] - pj)
                                        gp = cute.arch.fmax(gp, Float32(0.0))
                                        g2 = g2 + gp * gp
                                    keep = (
                                        (st_ < nst)
                                        & (j < Nc)
                                        & (j >= jlo)
                                        & (j <= jhi)
                                        & (amj != 0)
                                        & (g2 < cut2)
                                    )
                                    mk[u] = Int32(1) if keep else Int32(0)
                                    jv[u] = j
                                    md[u4] = Float32(1.0e30)
                                for rr in cutlass.range(TM, unroll=4):
                                    rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    rg.store(
                                        cute.make_tensor(
                                            sWS.iterator + cute.assume(rr * 4, divby=4),
                                            cute.make_layout(4),
                                        ).load()
                                    )
                                    rx = (
                                        rg[0]
                                        if rg[3].bitcast(Int32) >= Int32(0)
                                        else Float32(1.0e15)
                                    )
                                    for u2 in cutlass.range_constexpr(2):
                                        dx0, dx1 = cute.arch.fma_packed_f32x2(
                                            (kp[2 * u2, 0], kp[2 * u2 + 1, 0]), (m1, m1), (rx, rx)
                                        )
                                        dy0, dy1 = cute.arch.fma_packed_f32x2(
                                            (kp[2 * u2, 1], kp[2 * u2 + 1, 1]),
                                            (m1, m1),
                                            (rg[1], rg[1]),
                                        )
                                        dz0, dz1 = cute.arch.fma_packed_f32x2(
                                            (kp[2 * u2, 2], kp[2 * u2 + 1, 2]),
                                            (m1, m1),
                                            (rg[2], rg[2]),
                                        )
                                        d20, d21 = cute.arch.mul_packed_f32x2(
                                            (dx0, dx1), (dx0, dx1)
                                        )
                                        d20, d21 = cute.arch.fma_packed_f32x2(
                                            (dy0, dy1), (dy0, dy1), (d20, d21)
                                        )
                                        d20, d21 = cute.arch.fma_packed_f32x2(
                                            (dz0, dz1), (dz0, dz1), (d20, d21)
                                        )
                                        md[2 * u2] = cute.arch.fmin(md[2 * u2], d20)
                                        md[2 * u2 + 1] = cute.arch.fmin(md[2 * u2 + 1], d21)
                                for u4 in cutlass.range_constexpr(4):
                                    u = 4 * g4 + u4
                                    keep = (mk[u] != Int32(0)) & (
                                        (md[u4] < Float32(1.001)) | (Nc <= GST_N)
                                    )
                                    bal = cute.arch.vote_ballot_sync(keep)
                                    mk[u] = Int32(1) if bal != Int32(0) else Int32(0)
                                    tot = tot + mk[u]
                            if lane == 0:
                                sCnt[(rd % 2) * 4 + wid] = tot
                            cute.arch.barrier()
                            base = fill
                            total = Int32(0)
                            for w2 in cutlass.range_constexpr(4):
                                cw = sCnt[(rd % 2) * 4 + w2]
                                total = total + cw
                                if Int32(w2) < wid:
                                    base = base + cw
                            off = base
                            for u in cutlass.range_constexpr(8):
                                if (mk[u] != Int32(0)) & (lane == 0):
                                    sIdx[off] = jv[u] >> 5
                                off = off + mk[u]
                            fill = fill + total
                cute.arch.barrier()
                ntiles = fill
                t0 = Int32(0)
                t1 = ntiles
                if const_expr(self.kpart):
                    t0 = (ntiles * ks) // nks
                    t1 = (ntiles * (ks + 1)) // nks
                if t1 > t0:
                    self.load_kv_ck(
                        atom_cp,
                        thr_cp,
                        mK,
                        mV,
                        kbase,
                        vbase,
                        k_sN,
                        v_sN,
                        sK,
                        sV,
                        t0 * TN,
                        Int32(0),
                        Nc,
                        tidx,
                        Int32(1),
                        sIdx,
                        fill,
                    )
                    self.load_geo_g(
                        mPos, mAmask, mSid, sWK, bC64, ic1, sIdx, t0 * TN, fill, Nc, tidx
                    )
                cute.arch.cp_async_commit_group()
                for tt in cutlass.range(t1 - t0, unroll=1):
                    t = t0 + tt
                    stage = tt % 2
                    kbn = (t + 1) * TN
                    sWKc = cute.make_tensor(
                        sWK.iterator + stage * (4 * TN), cute.make_layout((TN, 4), stride=(1, TN))
                    )
                    sWKn = cute.make_tensor(
                        sWK.iterator + (1 - stage) * (4 * TN),
                        cute.make_layout((TN, 4), stride=(1, TN)),
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    if t + 1 < t1:
                        self.load_kv_ck(
                            atom_cp,
                            thr_cp,
                            mK,
                            mV,
                            kbase,
                            vbase,
                            k_sN,
                            v_sN,
                            sK,
                            sV,
                            kbn,
                            1 - stage,
                            Nc,
                            tidx,
                            Int32(1),
                            sIdx,
                            fill,
                        )
                        self.fetch_geo_g_raw(
                            mPos, mAmask, mSid, gnext, graw, bC64, sIdx, kbn, fill, Nc, tidx
                        )
                    cute.arch.cp_async_commit_group()
                    if const_expr(self.minb == 3):
                        kgv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e in cutlass.range_constexpr(4):
                            kgv[e] = sWKc[lane, e]
                        wbv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        wbv.store(
                            cute.make_tensor(
                                cute.recast_ptr(sIdx.iterator, dtype=Float32)
                                + cute.assume(DSEG + wid * 8, divby=8),
                                cute.make_layout(8),
                            ).load()
                        )
                        g2w = Float32(0.0)
                        for e in cutlass.range_constexpr(3):
                            gpw = cute.arch.fmax(
                                cute.arch.fmax(wbv[e] - kgv[e], kgv[e] - wbv[4 + e]), Float32(0.0)
                            )
                            g2w = g2w + gpw * gpw
                        act_d = Int32(0)
                        if cute.arch.vote_any_sync(
                            (kgv[3].bitcast(Int32) >= Int32(0)) & (g2w < Float32(1.001))
                        ):
                            act_d = Int32(1)
                    else:
                        skb = Int32(1)
                        for r_sk in cutlass.range_constexpr(NR):
                            row_sk = tScS[r_sk, 0][0]
                            rg_sk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            rg_sk.store(
                                cute.make_tensor(
                                    sWS.iterator + cute.assume(row_sk * 4, divby=4),
                                    cute.make_layout(4),
                                ).load()
                            )
                            rlive = (rg_sk[3].bitcast(Int32) < Int32(0)) | (r0 + row_sk >= N)
                            for c2_sk in cutlass.range_constexpr(NCS // 2):
                                col_sk = tScS[r_sk, 2 * c2_sk][1]
                                kx_sk = cute.make_tensor(
                                    sWKc.iterator + cute.assume(col_sk, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                ky_sk = cute.make_tensor(
                                    sWKc.iterator + cute.assume(TN + col_sk, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                kz_sk = cute.make_tensor(
                                    sWKc.iterator + cute.assume(2 * TN + col_sk, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                dx0, dx1 = cute.arch.fma_packed_f32x2(
                                    (kx_sk[0], kx_sk[1]),
                                    (Float32(-1.0), Float32(-1.0)),
                                    (rg_sk[0], rg_sk[0]),
                                )
                                dy0, dy1 = cute.arch.fma_packed_f32x2(
                                    (ky_sk[0], ky_sk[1]),
                                    (Float32(-1.0), Float32(-1.0)),
                                    (rg_sk[1], rg_sk[1]),
                                )
                                dz0, dz1 = cute.arch.fma_packed_f32x2(
                                    (kz_sk[0], kz_sk[1]),
                                    (Float32(-1.0), Float32(-1.0)),
                                    (rg_sk[2], rg_sk[2]),
                                )
                                q0, q1 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
                                q0, q1 = cute.arch.fma_packed_f32x2(
                                    (dy0, dy1), (dy0, dy1), (q0, q1)
                                )
                                q0, q1 = cute.arch.fma_packed_f32x2(
                                    (dz0, dz1), (dz0, dz1), (q0, q1)
                                )
                                if (not rlive) & ((q0 < Float32(1.0)) | (q1 < Float32(1.0))):
                                    skb = Int32(0)
                        act_d = Int32(1)
                        if cute.arch.vote_all_sync(skb != 0):
                            act_d = Int32(0)
                    if act_d != 0:
                        acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), Float32)
                        acc_S.fill(0.0)
                        tSsK_s = tSsK[None, None, None, stage]
                        self.qk_block(
                            acc_S,
                            s_thr_Q,
                            s_thr_K,
                            tSsQ,
                            tSsK_s,
                            tSrQ_v,
                            tSrK_v,
                            tSrQ,
                            tSrK,
                            tiled_mma,
                            qld,
                        )
                        acc_S_mn = _mn_view(acc_S)
                        upd_d = Int32(0)
                        if const_expr(self.minb == 3):
                            sat_d = self.scale_sat(acc_S_mn, scale2)
                            self.cap_slow(acc_S_mn, sat_d)
                            self.dense_epi(
                                acc_S_mn, tScS, sWS, sWKc, ha1, be1, m2, cm_ta, cm_tb, False, True
                            )
                        else:
                            self.scale_only(acc_S_mn, scale2)
                            self.dense_epi(
                                acc_S_mn, tScS, sWS, sWKc, ha1, be1, m2, cm_ta, cm_tb, False, False
                            )
                        if const_expr(self.minb == 2):
                            for r_sx in cutlass.range_constexpr(NR):
                                mx_sx = acc_S_mn[r_sx, 0]
                                for c_sx in cutlass.range_constexpr(1, NCS):
                                    mx_sx = cute.arch.fmax(mx_sx, acc_S_mn[r_sx, c_sx])
                                mx_sx = cute.arch.fmax(
                                    mx_sx, cute.arch.shuffle_sync_bfly(mx_sx, offset=1)
                                )
                                mx_sx = cute.arch.fmax(
                                    mx_sx, cute.arch.shuffle_sync_bfly(mx_sx, offset=2)
                                )
                                m_old_sx = row_max[r_sx]
                                m_new_sx = m_old_sx
                                if mx_sx > m_old_sx:
                                    m_new_sx = mx_sx
                                row_max[r_sx] = m_new_sx
                                m_use_sx = m_new_sx
                                if m_new_sx == ninf:
                                    m_use_sx = Float32(0.0)
                                alpha_sx = cute.math.exp2(m_old_sx - m_use_sx, fastmath=True)
                                row_alpha[r_sx] = alpha_sx
                                if const_expr(self.minb == 3):
                                    if alpha_sx != Float32(1.0):
                                        upd_d = Int32(1)
                                psa_sx = Float32(0.0)
                                psb_sx = Float32(0.0)
                                nm_sx = -m_use_sx
                                for c2_sx in cutlass.range_constexpr(NCS // 2):
                                    ta_sx, tb_sx = cute.arch.add_packed_f32x2(
                                        (acc_S_mn[r_sx, 2 * c2_sx], acc_S_mn[r_sx, 2 * c2_sx + 1]),
                                        (nm_sx, nm_sx),
                                    )
                                    pa_sx = cute.math.exp2(ta_sx, fastmath=True)
                                    pb_sx = cute.math.exp2(tb_sx, fastmath=True)
                                    acc_S_mn[r_sx, 2 * c2_sx] = pa_sx
                                    acc_S_mn[r_sx, 2 * c2_sx + 1] = pb_sx
                                    psa_sx, psb_sx = cute.arch.add_packed_f32x2(
                                        (psa_sx, psb_sx), (pa_sx, pb_sx)
                                    )
                                row_sum[r_sx] = row_sum[r_sx] * alpha_sx + (psa_sx + psb_sx)
                            resc_d = Boolean(True)
                            if const_expr(self.minb == 3):
                                resc_d = cute.arch.vote_any_sync(upd_d != 0)
                            if resc_d:
                                for r in cutlass.range_constexpr(NR):
                                    for c2 in cutlass.range_constexpr(NCO // 2):
                                        acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                            cute.arch.mul_packed_f32x2(
                                                (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]),
                                                (row_alpha[r], row_alpha[r]),
                                            )
                                        )
                        else:
                            for r_sx in cutlass.range_constexpr(NR):
                                psa_sx = Float32(0.0)
                                psb_sx = Float32(0.0)
                                for c2_sx in cutlass.range_constexpr(NCS // 2):
                                    ta_sx, tb_sx = cute.arch.add_packed_f32x2(
                                        (acc_S_mn[r_sx, 2 * c2_sx], acc_S_mn[r_sx, 2 * c2_sx + 1]),
                                        (nanc, nanc),
                                    )
                                    pa_sx = cute.math.exp2(ta_sx, fastmath=True)
                                    pb_sx = cute.math.exp2(tb_sx, fastmath=True)
                                    acc_S_mn[r_sx, 2 * c2_sx] = pa_sx
                                    acc_S_mn[r_sx, 2 * c2_sx + 1] = pb_sx
                                    psa_sx, psb_sx = cute.arch.add_packed_f32x2(
                                        (psa_sx, psb_sx), (pa_sx, pb_sx)
                                    )
                                row_sum[r_sx] = row_sum[r_sx] + (psa_sx + psb_sx)
                        rP = cute.make_rmem_tensor_like(acc_S, self.dtype)
                        rP.store(acc_S.load().to(self.dtype))
                        tOrP = cute.make_tensor(rP.iterator, _frgA_layout(rP.layout))
                        rPLo = cute.make_rmem_tensor_like(rP)
                        rPLo.store((acc_S.load() - rP.load().to(Float32)).to(self.dtype))
                        tOrPLo = cute.make_tensor(rPLo.iterator, _frgA_layout(rPLo.layout))
                        tOsVt_s = tOsVt[None, None, None, stage]
                        cute.copy(s_thr_V, tOsVt_s[None, None, 0], tOrVt_v[None, None, 0])
                        for kk_pv in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                            if kk_pv < cute.size(tOrP.shape[2]) - 1:
                                cute.copy(
                                    s_thr_V,
                                    tOsVt_s[None, None, kk_pv + 1],
                                    tOrVt_v[None, None, kk_pv + 1],
                                )
                            cute.gemm(
                                tiled_mma,
                                acc_O,
                                tOrP[None, None, kk_pv],
                                tOrVt[None, None, kk_pv],
                                acc_O,
                            )
                            cute.gemm(
                                tiled_mma,
                                acc_O,
                                tOrPLo[None, None, kk_pv],
                                tOrVt[None, None, kk_pv],
                                acc_O,
                            )
                    if t + 1 < t1:
                        self.store_geo_g(sWKn, gnext, graw, ic1, tidx)
                cute.arch.cp_async_wait_group(0)
            cute.arch.cp_async_wait_group(0)
        if const_expr(self.minb != 2):
            for r in cutlass.range_constexpr(NR):
                row_max[r] = d_anc
        hmv = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        if const_expr(self.kpart):
            self.epilogue_part(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                mPO,
                mPML,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                ks,
                nks,
            )
        else:
            self.epilogue(
                anylive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                b,
                mO32,
                mO,
                mLSE,
                mHm,
                o_sP,
                o_sN,
                o_sH,
                tScS,
                tOcO,
                row_sum,
                row_max,
                acc_O_mn,
                sO,
                hmv,
            )


DK_WARPS = 4
DA_LD = 24
D_HP = HL_ // 2
D_M = 16 * ((HL_ + 15) // 16)
D_MINB = 6 if HL_ >= 12 else 8
D2_MINB_SHORT = 2
D2_MINB_MID = 8
DSPLIT_ROWS = 2048
DSPLIT_CMIN = 64
DSPLIT2_ROWS = 3072
if not (HL_ % 2 == 0 and HL_ <= 32):
    raise AssertionError("varhead: the D kernel needs an even HL_ <= 32 (one lane per list head)")


@cute.jit
def _dpair_mono_row(
    rv: cute.Tensor,
    ok: Boolean,
    sB: cute.Tensor,
    kl: Int32,
    cubic: Float32,
    part: cutlass.Constexpr = 0,
):
    """The key's 24 channels (19 monomials of -r + 5 zero pads) in one vectorised fp16 row of the (key, channel) tile sB (row kl); a slot past the list gets the monomials of r = 0."""
    vx = Float32(0.0)
    vy = Float32(0.0)
    vz = Float32(0.0)
    if ok:
        vx = -rv[0]
        vy = -rv[1]
        vz = -rv[2]
    fv = _monos(vx, vy, vz, cubic)
    mrow = cute.make_rmem_tensor(cute.make_layout(24), Float32)
    mrow.fill(0.0)
    for c in cutlass.range_constexpr(NCH_):
        mrow[c] = fv[c]
    mh = cute.make_rmem_tensor(cute.make_layout(24), cutlass.Float16)
    mv = mrow.load()
    mhi = mv.to(cutlass.Float16)
    if const_expr(part == 1):
        mhi = (mv - mhi.to(Float32)).to(cutlass.Float16)
    mh.store(mhi)
    mdst = cute.make_tensor(sB.iterator + cute.assume(kl * 24, divby=8), cute.make_layout(24))
    mdst.store(mh.load())


@cute.jit
def _dpair_row(
    gi: Int32,
    lane: Int32,
    sA: cute.Tensor,
    sB: cute.Tensor,
    sL: cute.Tensor,
    tiled_mma: cute.TiledMma,
    mCnt: cute.Tensor,
    mWD: cute.Tensor,
    mWLW: cute.Tensor,
    mWSC: cute.Tensor,
    mLSE: cute.Tensor,
    mHm: cute.Tensor,
    mD: cute.Tensor,
    N: Int32,
    cubic: Float32,
    ws0: Int64,
    slot: Int32,
    wk: Int32,
    sRedD: cute.Tensor,
    wsplit: cutlass.Constexpr[int],
    pdl_wait: cutlass.Constexpr = False,
):
    """D = sum_slots p_slot[h] f(-r_slot) for one row: one warp (wsplit 1, writes D), or warp wk of wsplit warps taking the row's 16-slot groups wk, wk + wsplit, ... (its partial sums go to sRedD, the caller reduces them in warp order): the same arithmetic wherever the row is computed."""
    thr_mma = tiled_mma.get_slice(lane)
    tCsA = thr_mma.partition_A(sA)
    tCsB = thr_mma.partition_B(sB)
    tCrA = thr_mma.make_fragment_A(tCsA)
    tCrB = thr_mma.make_fragment_B(tCsB)
    s_thr_A = cute.make_tiled_copy_A(
        cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float16
        ),
        tiled_mma,
    ).get_slice(lane)
    s_thr_B = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), cutlass.Float16
        ),
        tiled_mma,
    ).get_slice(lane)
    tLsA = s_thr_A.partition_S(sA)
    tLsB = s_thr_B.partition_S(sB)
    tCrA_v = s_thr_A.retile(tCrA)
    tCrB_v = s_thr_B.retile(tCrB)
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((D_M, 24)), Float32)
    acc.fill(0.0)
    tCcC = thr_mma.partition_C(cute.make_identity_tensor((D_M, 24)))
    if True:
        g64 = Int64(gi)
        gw = g64 - ws0
        b = gi // N
        i = gi - b * N
        kl = lane % 16
        hl = lane // 16
        wd_r = cute.make_tensor(
            mWD.iterator + cute.assume(gw * (slot * 4), divby=4),
            cute.make_layout((4, slot), stride=(1, 4)),
        )
        craw = mCnt[gi]
        cnt = craw & Int32(0xFFFFF)
        hraw = Float32(0.0)
        if lane < HL_:
            hraw = mHm[g64 * H_ + lane]
        k0 = wk * 16 + kl
        rvn = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rvn.fill(0.0)
        if (lane < 16) & (k0 < cnt):
            rvn.store(wd_r[None, k0].load())
        hv = Float32(0.0)
        if lane < HL_:
            hv = hraw
        if lane < D_M:
            sL[1, lane] = hv
        live = cute.arch.vote_any_sync(hv != Float32(0.0))
        nks = Int32(0)
        if live:
            nks = (cnt + 15) // 16
        nmine = (nks - wk + (wsplit - 1)) // wsplit
        if const_expr(pdl_wait):
            cute.arch.griddepcontrol_wait()
        lraw = Float32(0.0)
        if lane < HL_:
            lraw = mLSE[(Int64(b) * H_ + lane) * Int64(N) + i]
        s2n = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        lwn = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        s2n.fill(0.0)
        lwn.fill(0.0)
        for t in cutlass.range_constexpr(D_HP):
            if k0 < cnt:
                off = (gw * HL_ + hl + 2 * t) * slot + k0
                s2n[t] = mWSC[off]
                lwn[t] = mWLW[off]
        lv = Float32(0.0)
        if lane < HL_:
            if hv != Float32(0.0):
                lv = lraw / hv
        if lane < D_M:
            sL[0, lane] = lv
        cute.arch.sync_warp()
        rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        s2c = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        lwc = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        for ks in cutlass.range(nmine, unroll=1):
            k = (wk + ks * wsplit) * 16 + kl
            if lane < 16:
                rv.store(rvn.load())
            s2c.store(s2n.load())
            lwc.store(lwn.load())
            if ks + 1 < nmine:
                kn = k + 16 * wsplit
                rvn.fill(0.0)
                s2n.fill(0.0)
                lwn.fill(0.0)
                if (lane < 16) & (kn < cnt):
                    rvn.store(wd_r[None, kn].load())
                for t in cutlass.range_constexpr(D_HP):
                    if kn < cnt:
                        offn = (gw * HL_ + hl + 2 * t) * slot + kn
                        s2n[t] = mWSC[offn]
                        lwn[t] = mWLW[offn]
            pv = cute.make_rmem_tensor(cute.make_layout(D_M // 2), Float32)
            for pp in cutlass.range_constexpr(D_M // 4):
                t0 = 2 * pp
                t1 = t0 + 1
                h0 = hl + 2 * t0
                h1 = hl + 2 * t1
                e0 = Float32(float("-inf"))
                e1 = Float32(float("-inf"))
                if const_expr(t0 < D_HP):
                    z0, z1 = cute.arch.fma_packed_f32x2(
                        (s2c[t0], s2c[t1]), (Float32(LN2), Float32(LN2)), (lwc[t0], lwc[t1])
                    )
                    if (k < cnt) & (sL[1, h0] != Float32(0.0)):
                        e0 = z0 - sL[0, h0]
                    if (k < cnt) & (sL[1, h1] != Float32(0.0)):
                        e1 = z1 - sL[0, h1]
                p0, p1 = cute.arch.exp_packed_f32x2((e0, e1))
                pv[2 * pp] = p0
                pv[2 * pp + 1] = p1
            for ph in cutlass.range_constexpr(3):
                if lane < 16:
                    _dpair_mono_row(rv, k < cnt, sB, kl, cubic, 1 if ph == 1 else 0)
                for pp in cutlass.range_constexpr(D_M // 4):
                    h0 = hl + 2 * (2 * pp)
                    h1 = hl + 2 * (2 * pp + 1)
                    a0 = pv[2 * pp].to(cutlass.Float16)
                    a1 = pv[2 * pp + 1].to(cutlass.Float16)
                    if const_expr(ph == 2):
                        a0 = (pv[2 * pp] - a0.to(Float32)).to(cutlass.Float16)
                        a1 = (pv[2 * pp + 1] - a1.to(Float32)).to(cutlass.Float16)
                    sA[h0, kl] = a0
                    sA[h1, kl] = a1
                cute.arch.sync_warp()
                cute.copy(s_thr_A, tLsA, tCrA_v)
                cute.copy(s_thr_B, tLsB, tCrB_v)
                cute.gemm(tiled_mma, acc, tCrA, tCrB, acc)
                cute.arch.sync_warp()
        if const_expr(wsplit == 1):
            for e in cutlass.range_constexpr(cute.size(acc)):
                m = tCcC[e][0]
                n = tCcC[e][1]
                if m < HL_:
                    mD[(g64 * HL_ + m) * CD_ + n] = acc[e] * sL[1, m]
        else:
            for e in cutlass.range_constexpr(cute.size(acc)):
                sRedD[(wk * cute.size(acc) + e) * 32 + lane] = acc[e]


@cute.kernel
def _dpair_kernel(
    mCnt: cute.Tensor,
    mWD: cute.Tensor,
    mWLW: cute.Tensor,
    mWSC: cute.Tensor,
    mLSE: cute.Tensor,
    mHm: cute.Tensor,
    mD: cute.Tensor,
    N: Int32,
    PN: Int32,
    cubic: Float32,
    row0: Int32,
    ws0: Int64,
    mTI: cute.Tensor,
    slot: Int32,
    mode: Int32,
    tiled_mma: cute.TiledMma,
    wsplit: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    wid = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sAall = smem.allocate_tensor(
        cutlass.Float16, cute.make_layout(DK_WARPS * D_M * DA_LD), byte_alignment=16
    )
    sBall = smem.allocate_tensor(
        cutlass.Float16, cute.make_layout(DK_WARPS * 16 * 24), byte_alignment=16
    )
    sLall = smem.allocate_tensor(Float32, cute.make_layout(DK_WARPS * 2 * D_M), byte_alignment=16)
    sRedD = smem.allocate_tensor(
        Float32,
        cute.make_layout(max(1, (DK_WARPS if wsplit > 1 else 0) * D_M * 24)),
        byte_alignment=16,
    )
    sA = cute.make_tensor(
        sAall.iterator + cute.assume(wid * (D_M * DA_LD), divby=8),
        cute.make_layout((D_M, 16), stride=(DA_LD, 1)),
    )
    sB = cute.make_tensor(
        sBall.iterator + cute.assume(wid * (16 * 24), divby=8),
        cute.make_layout((24, 16), stride=(1, 24)),
    )
    sL = cute.make_tensor(
        sLall.iterator + wid * (2 * D_M), cute.make_layout((2, D_M), stride=(D_M, 1))
    )
    if const_expr(wsplit == 1):
        nbd, _, _ = cute.arch.grid_dim()
        gi = row0 + (nbd - 1 - bidx) * DK_WARPS + wid
    else:
        gi = row0 + bidx
    mine = Boolean(False)
    if gi < PN:
        if mode < 0:
            mine = Boolean(True)
        else:
            bt = gi // N
            it = gi - bt * N
            mine = mTI[(Int64(bt) * Int64((N + TM - 1) // TM) + it // TM) * TI_W + 7] == mode
    if const_expr(wsplit == 1):
        if mine:
            _dpair_row(
                gi,
                lane,
                sA,
                sB,
                sL,
                tiled_mma,
                mCnt,
                mWD,
                mWLW,
                mWSC,
                mLSE,
                mHm,
                mD,
                N,
                cubic,
                ws0,
                slot,
                Int32(0),
                sRedD,
                1,
                True,
            )
    else:
        if mine:
            _dpair_row(
                gi,
                lane,
                sA,
                sB,
                sL,
                tiled_mma,
                mCnt,
                mWD,
                mWLW,
                mWSC,
                mLSE,
                mHm,
                mD,
                N,
                cubic,
                ws0,
                slot,
                wid,
                sRedD,
                wsplit,
                True,
            )
        cute.arch.barrier()
        if mine:
            thr_r = tiled_mma.get_slice(lane)
            tCcR = thr_r.partition_C(cute.make_identity_tensor((D_M, 24)))
            NE = cute.size(tCcR)
            g64 = Int64(gi)
            for e in cutlass.range_constexpr(NE):
                if Int32(e % wsplit) == wid:
                    v = sRedD[e * 32 + lane]
                    for w2 in cutlass.range_constexpr(1, wsplit):
                        v = v + sRedD[(w2 * NE + e) * 32 + lane]
                    m = tCcR[e][0]
                    n = tCcR[e][1]
                    if m < HL_:
                        mD[(g64 * HL_ + m) * CD_ + n] = v * sL[1, m]


KM_NKS = 4
KMD_W = 8
KMD_NKS = 4
KMD_ROWS = 384
KMD_ROWS8 = 512


@cute.kernel
def _kmerge_d_kernel(
    mPO: cute.Tensor,
    mPML: cute.Tensor,
    mHm: cute.Tensor,
    mO: cute.Tensor,
    mO32: cute.Tensor,
    mLSE: cute.Tensor,
    mCnt: cute.Tensor,
    mWD: cute.Tensor,
    mWLW: cute.Tensor,
    mWSC: cute.Tensor,
    mD: cute.Tensor,
    N: Int32,
    nks: Int32,
    cubic: Float32,
    ws0: Int64,
    slot: Int32,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
    tiled_mma: cute.TiledMma,
):
    """Fuse the small-row split-K merge with the deterministic D pass."""
    tidx, _, _ = cute.arch.thread_idx()
    gi, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    wid = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sAall = smem.allocate_tensor(
        cutlass.Float16, cute.make_layout(KMD_W * D_M * DA_LD), byte_alignment=16
    )
    sBall = smem.allocate_tensor(
        cutlass.Float16, cute.make_layout(KMD_W * 16 * 24), byte_alignment=16
    )
    sLall = smem.allocate_tensor(Float32, cute.make_layout(KMD_W * 2 * D_M), byte_alignment=16)
    sRedD = smem.allocate_tensor(Float32, cute.make_layout(KMD_W * D_M * 24), byte_alignment=16)
    sA = cute.make_tensor(
        sAall.iterator + cute.assume(wid * (D_M * DA_LD), divby=8),
        cute.make_layout((D_M, 16), stride=(DA_LD, 1)),
    )
    sB = cute.make_tensor(
        sBall.iterator + cute.assume(wid * (16 * 24), divby=8),
        cute.make_layout((24, 16), stride=(1, 24)),
    )
    sL = cute.make_tensor(
        sLall.iterator + wid * (2 * D_M), cute.make_layout((2, D_M), stride=(D_M, 1))
    )
    NHW = H_ // KMD_W
    hmv = cute.make_rmem_tensor(cute.make_layout(NHW), Float32)
    for hh in cutlass.range_constexpr(NHW):
        hmv[hh] = mHm[Int64(gi) * H_ + wid + hh * KMD_W]
    cute.arch.griddepcontrol_wait()
    b = gi // N
    i = gi - b * N
    ninf = Float32(float("-inf"))
    for hh in cutlass.range_constexpr(NHW):
        h = wid + hh * KMD_W
        rh = Int64(gi) * H_ + h
        hm = hmv[hh]
        lse = Float32(0.0)
        ov4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        ov4.fill(0.0)
        if hm != Float32(0.0):
            pm = cute.make_rmem_tensor(cute.make_layout(KM_NKS), Float32)
            pl = cute.make_rmem_tensor(cute.make_layout(KM_NKS), Float32)
            for s_ in cutlass.range_constexpr(KM_NKS):
                pm[s_] = ninf
                pl[s_] = Float32(0.0)
                if Int32(s_) < nks:
                    pb = (rh * nks + s_) * 2
                    pm[s_] = mPML[pb]
                    pl[s_] = mPML[pb + 1]
            po = cute.make_rmem_tensor(cute.make_layout((4, KM_NKS), stride=(1, 4)), Float32)
            po.fill(0.0)
            for s_ in cutlass.range_constexpr(KM_NKS):
                if pl[s_] > Float32(0.0):
                    pb = rh * nks + s_
                    po[None, s_].store(
                        cute.make_tensor(
                            mPO.iterator + cute.assume(pb * DH_ + lane * 4, divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
            mx = ninf
            for s_ in cutlass.range_constexpr(KM_NKS):
                if pl[s_] > Float32(0.0):
                    mx = cute.arch.fmax(mx, pm[s_])
            lsum = Float32(0.0)
            acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            acc.fill(0.0)
            for s_ in cutlass.range_constexpr(KM_NKS):
                ls = pl[s_]
                if ls > Float32(0.0):
                    sc = cute.math.exp2(pm[s_] - mx, fastmath=True)
                    lsum = lsum + ls * sc
                    for e in cutlass.range_constexpr(4):
                        acc[e] = acc[e] + po[e, s_] * sc
            if lsum > Float32(0.0):
                inv_l = hm * cute.arch.rcp_approx(lsum)
                lse = (mx + cute.math.log2(lsum)) * Float32(LN2) * hm
                for e in cutlass.range_constexpr(4):
                    ov4[e] = acc[e] * inv_l
        ob4 = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
        ob4.store(ov4.load().to(cutlass.BFloat16))
        cute.make_tensor(
            mO32.iterator + cute.assume(rh * DH_ + lane * 4, divby=4), cute.make_layout(4)
        ).store(ov4.load())
        ob_off = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + lane * 4
        cute.make_tensor(mO.iterator + cute.assume(ob_off, divby=4), cute.make_layout(4)).store(
            ob4.load()
        )
        if lane == 0:
            mLSE[(Int64(b) * H_ + h) * Int64(N) + i] = lse
    cute.arch.barrier()
    _dpair_row(
        gi,
        lane,
        sA,
        sB,
        sL,
        tiled_mma,
        mCnt,
        mWD,
        mWLW,
        mWSC,
        mLSE,
        mHm,
        mD,
        N,
        cubic,
        ws0,
        slot,
        wid,
        sRedD,
        KMD_W,
    )
    cute.arch.barrier()
    thr_r = tiled_mma.get_slice(lane)
    tCcR = thr_r.partition_C(cute.make_identity_tensor((D_M, 24)))
    NE = cute.size(tCcR)
    g64 = Int64(gi)
    for e in cutlass.range_constexpr(NE):
        if Int32(e % KMD_W) == wid:
            v = sRedD[e * 32 + lane]
            for w2 in cutlass.range_constexpr(1, KMD_W):
                v = v + sRedD[(w2 * NE + e) * 32 + lane]
            m = tCcR[e][0]
            n = tCcR[e][1]
            if m < HL_:
                mD[(g64 * HL_ + m) * CD_ + n] = v * sL[1, m]
    cute.arch.griddepcontrol_wait()


@cute.kernel
def _kmerge_kernel(
    mPO: cute.Tensor,
    mPML: cute.Tensor,
    mHm: cute.Tensor,
    mO: cute.Tensor,
    mO32: cute.Tensor,
    mLSE: cute.Tensor,
    N: Int32,
    nks: Int32,
    nrh: Int32,
    o_sP: Int64,
    o_sN: Int64,
    o_sH: Int64,
):
    """The k-split attention's combine: per (row, head) the splits' (max, sum, unnormalised o) in split order (a fixed order: bitwise run-to-run), then o / o32 / lse exactly as the one-split epilogue (times head_mask, exact zeros on padding rows and masked heads)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    lane = tidx % 32
    rh = Int64(bidx) * 4 + Int64(tidx // 32)
    hm = Float32(0.0)
    if rh < Int64(nrh):
        hm = mHm[rh]
    cute.arch.griddepcontrol_wait()
    if rh < Int64(nrh):
        g = rh // H_
        h = (rh - g * H_).to(Int32)
        b = (g // Int64(N)).to(Int32)
        i = (g - Int64(b) * Int64(N)).to(Int32)
        ninf = Float32(float("-inf"))
        lse = Float32(0.0)
        ov4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        ov4.fill(0.0)
        if hm != Float32(0.0):
            pm = cute.make_rmem_tensor(cute.make_layout(KM_NKS), Float32)
            pl = cute.make_rmem_tensor(cute.make_layout(KM_NKS), Float32)
            for s_ in cutlass.range_constexpr(KM_NKS):
                pm[s_] = ninf
                pl[s_] = Float32(0.0)
                if Int32(s_) < nks:
                    pb = (rh * nks + s_) * 2
                    pm[s_] = mPML[pb]
                    pl[s_] = mPML[pb + 1]
            po = cute.make_rmem_tensor(cute.make_layout((4, KM_NKS), stride=(1, 4)), Float32)
            po.fill(0.0)
            for s_ in cutlass.range_constexpr(KM_NKS):
                if pl[s_] > Float32(0.0):
                    pb = rh * nks + s_
                    po[None, s_].store(
                        cute.make_tensor(
                            mPO.iterator + cute.assume(pb * DH_ + lane * 4, divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
            mx = ninf
            for s_ in cutlass.range_constexpr(KM_NKS):
                if pl[s_] > Float32(0.0):
                    mx = cute.arch.fmax(mx, pm[s_])
            lsum = Float32(0.0)
            acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            acc.fill(0.0)
            for s_ in cutlass.range_constexpr(KM_NKS):
                ls = pl[s_]
                if ls > Float32(0.0):
                    sc = cute.math.exp2(pm[s_] - mx, fastmath=True)
                    lsum = lsum + ls * sc
                    for e in cutlass.range_constexpr(4):
                        acc[e] = acc[e] + po[e, s_] * sc
            if lsum > Float32(0.0):
                inv_l = hm * cute.arch.rcp_approx(lsum)
                lse = (mx + cute.math.log2(lsum)) * Float32(LN2) * hm
                for e in cutlass.range_constexpr(4):
                    ov4[e] = acc[e] * inv_l
        ob4 = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
        ob4.store(ov4.load().to(cutlass.BFloat16))
        cute.make_tensor(
            mO32.iterator + cute.assume(rh * DH_ + lane * 4, divby=4), cute.make_layout(4)
        ).store(ov4.load())
        ob_off = Int64(b) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + lane * 4
        cute.make_tensor(mO.iterator + cute.assume(ob_off, divby=4), cute.make_layout(4)).store(
            ob4.load()
        )
        if lane == 0:
            mLSE[(Int64(b) * H_ + h) * Int64(N) + i] = lse
    cute.arch.griddepcontrol_wait()


def _vh_al(off, a):
    return -(-off // a) * a


def _vh_seq(items, off=0):
    return off if not items else _vh_seq(items[1:], _vh_al(off, items[0][1]) + items[0][0])


_VH_SMEM_LIMIT = 232448
_VH_SM_SMEM = 233472
_VH_PREP_PW_MAX = 32
_VH_SMEM_BYTES = {
    "_prep_kernel": _vh_seq(
        [
            (UW * 4, 16),
            (UW * 2, 16),
            (TM * 4, 16),
            (SRED_SLOTS * _VH_PREP_PW_MAX * 4, 16),
            (_VH_PREP_PW_MAX * TMAX * 4, 16),
            (UCC_C * 4, 16),
            (UCC_C * 4, 16),
        ]
    ),
    "_gate_bf_kernel": _vh_seq(
        [(GB_CAP * NB_ * 2, 128), (TM * NB_ * 2, 128), (GBK * 4, 16), (TM * 4, 16), (4, 16)]
    ),
    "_Attn.kernel": _vh_al(
        _vh_seq(
            [
                (TM * DH_ * 2, 1024),
                (TN * DH_ * 2 * 2, 1024),
                (TN * DH_ * 2 * 2, 1024),
                (4 * 16 * DEN_LD * 4, 16),
                (4, 16),
                (4, 16),
                (4 * 4, 16),
                (KIDX * 4, 16),
                (CM_TAP_FLOATS * 4, 16),
            ]
        ),
        1024,
    ),
    "_dpair_kernel": _vh_seq(
        [
            (DK_WARPS * D_M * DA_LD * 2, 16),
            (DK_WARPS * 16 * 24 * 2, 16),
            (DK_WARPS * 2 * D_M * 4, 16),
            (DK_WARPS * D_M * 24 * 4, 16),
        ]
    ),
}
for _gh, _gw, _gc, _gm in G4_CFGS:
    _VH_SMEM_BYTES[f"_gate_hn_kernel{_gh}"] = _vh_seq(
        [
            (_gh * _gc * NB_ * 2, 128),
            (TM * _gh * NB_ * 2, 128),
            (GBK * 4, 16),
            (TM * 4, 16),
            (4, 16),
        ]
    )
_VH_MIN_BLOCKS = {
    "_gate_bf_kernel": 3,
    "_Attn.kernel": 3,
    "_dpair_kernel": max(D_MINB, D2_MINB_MID),
    **{f"_gate_hn_kernel{_gh}": _gm for _gh, _gw, _gc, _gm in G4_CFGS},
}
if not (all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values())):
    raise AssertionError(f"varhead: smem over budget {_VH_SMEM_BYTES}")
if not (all(n * (_VH_SMEM_BYTES[k] + 1024) <= _VH_SM_SMEM for k, n in _VH_MIN_BLOCKS.items())):
    raise AssertionError("varhead: a kernel's CTAs-per-SM residency no longer fits")
_cache = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _compile_all():
    if "k" in _cache:
        return _cache["k"]
    f32, i32, i16, bf16, _f16 = Float32, Int32, Int16, cutlass.BFloat16, cutlass.Float16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    I64 = Int64(1)

    @cute.jit
    def bbox_host(
        mAmask, mPos, mTB, mRB, mSid, mHm, mTI, N: Int32, P: Int32, Nc: Int32, g0: Int32, stream
    ):
        nqt = (N + TM - 1) // TM
        ncp = (Nc + TM - 1) // TM
        _bbox_kernel(mAmask, mPos, mTB, mRB, mSid, mHm, mTI, N, nqt, Nc, g0, P).launch(
            grid=[P * (nqt + ncp), 1, 1], block=[TM, 1, 1], stream=stream
        )

    @cute.jit
    def dkey_host(
        mAmask,
        mSid,
        mPos,
        mParams,
        mTI,
        mRP,
        mTC,
        mTB,
        mRB,
        mDCnt,
        mDIdx,
        mHm,
        N: Int32,
        P: Int32,
        Nc: Int32,
        g0: Int32,
        tcw: Int32,
        own: Int32,
        stream,
        pdl: cutlass.Constexpr[bool],
    ):
        nqt = (N + TM - 1) // TM
        _dense_keys_kernel(
            mAmask,
            mSid,
            mPos,
            mParams,
            mTI,
            mRP,
            mTC,
            mTB,
            mRB,
            mDCnt,
            mDIdx,
            mHm,
            N,
            nqt,
            Nc,
            g0,
            tcw,
            own,
            pdl,
        ).launch(grid=[P * nqt, 1, 1], block=[32 * DK_NW, 1, 1], stream=stream, use_pdl=pdl)

    @cute.jit
    def prep_host(
        mDisp,
        mDist,
        mCol,
        mAmask,
        mSid,
        mHm,
        mParams,
        mCnt,
        mWJ,
        mWU,
        mWX,
        mWD,
        mTO,
        mUC,
        mTI,
        mPos,
        mTB,
        mRB,
        mUCC,
        mWA,
        mUA,
        N: Int32,
        P: Int32,
        far: Float32,
        qt0: Int32,
        nqc: Int32,
        ws0: Int64,
        Nc: Int32,
        g0: Int32,
        slot: Int32,
        mode: Int32,
        C: Int32,
        keep_gcol: Int32,
        stream,
        pdl: cutlass.Constexpr[bool],
        pw: cutlass.Constexpr[int],
        dense_range: cutlass.Constexpr[bool],
        uw: cutlass.Constexpr[int],
        pred: cutlass.Constexpr[bool],
        fixed_domain: cutlass.Constexpr[bool],
    ):
        nqt = (N + TM - 1) // TM
        _prep_kernel(
            mDisp,
            mDist,
            mCol,
            mAmask,
            mSid,
            mHm,
            mParams,
            mCnt,
            mWJ,
            mWU,
            mWX,
            mWD,
            mTO,
            mUC,
            mTI,
            mPos,
            mTB,
            mRB,
            mUCC,
            mWA,
            mUA,
            N,
            nqt,
            far,
            qt0,
            nqc,
            ws0,
            Nc,
            g0,
            slot,
            mode,
            C,
            keep_gcol,
            pw,
            dense_range,
            uw,
            pred,
            fixed_domain,
        ).launch(
            grid=[nqc, 1, 1],
            block=[32 * pw, 1, 1],
            stream=stream,
            use_pdl=pdl,
            min_blocks_per_mp=4 if (pw == 8 and uw == UW_S) else (2 if pw == 16 else 1),
        )

    @cute.jit
    def gate_hn_host(
        mGq,
        mGk,
        mCnt,
        mWD,
        mWX,
        mWLW,
        mWLP,
        mWU,
        mUC,
        mTI,
        mWJ,
        mUCC,
        mParams,
        N: Int32,
        P: Int32,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        sw: Float32,
        sinv: Float32,
        gx: Int32,
        gy: Int32,
        hfast: Int32,
        qt0: Int32,
        nqc: Int32,
        ws0: Int64,
        slot: Int32,
        mode: Int32,
        Nc: Int32,
        gh: cutlass.Constexpr[int],
        gbw: cutlass.Constexpr[int],
        gcap: cutlass.Constexpr[int],
        minb: cutlass.Constexpr[int],
        etrig: cutlass.Constexpr[bool],
        stream,
        pdl: cutlass.Constexpr[bool],
    ):
        nqt = (N + TM - 1) // TM
        _gate_hn_kernel(
            mGq,
            mGk,
            mCnt,
            mWD,
            mWX,
            mWLW,
            mWLP,
            mWU,
            mUC,
            mTI,
            mWJ,
            mUCC,
            mParams,
            N,
            nqt,
            gq_sP,
            gq_sN,
            gq_sH,
            gk_sP,
            gk_sN,
            gk_sH,
            sw,
            sinv,
            hfast,
            qt0,
            nqc,
            ws0,
            slot,
            mode,
            Nc,
            gh,
            gbw,
            gcap,
            etrig,
        ).launch(
            grid=[gx, gy, 1],
            block=[32 * gbw, 1, 1],
            stream=stream,
            min_blocks_per_mp=minb,
            use_pdl=pdl,
        )

    @cute.jit
    def gate_full_host(
        mGq,
        mGk,
        mCnt,
        mWJ,
        mWD,
        mWX,
        mWLW,
        mWLP,
        mParams,
        N: Int32,
        P: Int32,
        grs: Int32,
        sw: Float32,
        sinv: Float32,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        slot: Int32,
        stream,
        pdl: cutlass.Constexpr[bool],
    ):
        _gate_full_smem_kernel(
            mGq,
            mGk,
            mCnt,
            mWJ,
            mWD,
            mWX,
            mWLW,
            mWLP,
            mParams,
            N,
            grs,
            sw,
            sinv,
            gq_sP,
            gq_sN,
            gq_sH,
            gk_sP,
            gk_sN,
            gk_sH,
            slot,
        ).launch(
            grid=[GS_GROUPS, P * grs, 1],
            block=[GS_THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=1 if GS_WARPS >= 12 else 2,
            preferred_smem_carveout=100,
            use_pdl=pdl,
        )

    k0 = cute.compile(
        bbox_host,
        _fake1d(i32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(f32),
        _fake1d(i32),
        _fake1d(f32),
        _fake1d(i32),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        stream,
        options="--enable-tvm-ffi",
    )
    _cache["kd"] = {
        pdl: cute.compile(
            dkey_host,
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            Int32(0),
            stream,
            pdl,
            options="--enable-tvm-ffi",
        )
        for pdl in ((False,) if OWN_BOX else (False, True))
    }

    def mk1(pw, uw, dr, pdl, pred, fixed_domain=False):
        return cute.compile(
            prep_host,
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i16),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            Int32(1),
            Int32(1),
            Float32(1.0),
            Int32(0),
            Int32(1),
            I64,
            Int32(1),
            Int32(0),
            Int32(32),
            Int32(0),
            Int32(32),
            Int32(0),
            stream,
            pdl,
            pw,
            dr,
            uw,
            pred,
            fixed_domain,
            options="--enable-tvm-ffi",
        )

    _cache["mk1"] = mk1
    k1 = {
        (pw, uw, dr, pdl): mk1(pw, uw, dr, pdl, pdl, False)
        for (pw, uw) in PREP_CFGS
        for dr in (False, True)
        for pdl in (False, True)
    }

    def mk3(hf, mb, lf, kp=False):
        return cute.compile(
            _Attn(
                only=(2 if hf in (3, 4, 7) else 0),
                hloop=HL_ if hf == 2 else 1,
                fuse_d=hf == 2,
                minb=3 if mb in (ATTN_NOFB, ATTN_NOFB_REG2) else mb,
                reg_minb=2 if mb == ATTN_NOFB_REG2 else 0,
                list_first=lf,
                fixed_dense128=hf in (4, 7),
                kpart=kp,
                selfdense=hf == 7,
                nofb=mb in (ATTN_NOFB, ATTN_NOFB_REG2),
            ),
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i16),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(bf16),
            _fake1d(f32),
            _fake1d(f32),
            Float32(1.0),
            Float32(1.0),
            Int32(1),
            Int32(1),
            I64,
            I64,
            I64,
            I64,
            I64,
            Int32(1),
            I64,
            I64,
            Int32(1),
            I64,
            I64,
            I64,
            Int32(0),
            Int32(1),
            I64,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(32),
            Int32(0),
            Int32(1),
            Int32(1),
            stream,
            options="--enable-tvm-ffi",
        )

    _cache["mk3"] = mk3
    k3 = {
        (hf, mb, lf, False): mk3(hf, mb, lf)
        for hf in (2, 3, 4)
        for mb in ATTN_MINB_VARIANTS
        for lf in (False, True)
        if (hf != 4 or mb == 2) and (not lf or (hf == 3 and mb in ATTN_LIST_FIRST_MINB))
    }

    def mk2h(cfg, etrig, pdl=True):
        return cute.compile(
            gate_hn_host,
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            Float32(1.0),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(1),
            I64,
            Int32(32),
            Int32(0),
            Int32(1),
            cfg[0],
            cfg[1],
            cfg[2],
            cfg[3],
            etrig,
            stream,
            pdl,
            options="--enable-tvm-ffi",
        )

    _cache["mk2h"] = mk2h
    _cache["k2h"] = {cfg: mk2h(cfg, False) for cfg in G4_CFGS if HL_ % cfg[0] == 0}

    def mk2s(pdl=True):
        return cute.compile(
            gate_full_host,
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(1.0),
            Float32(1.0),
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            Int32(32),
            stream,
            pdl,
            options="--enable-tvm-ffi",
        )

    _cache["mk2s"] = mk2s
    _cache["k2s"] = mk2s()

    @cute.jit
    def dpair_host(
        mCnt,
        mWD,
        mWLW,
        mWSC,
        mLSE,
        mHm,
        mD,
        N: Int32,
        row0: Int32,
        row1: Int32,
        ws0: Int64,
        cubic: Float32,
        mTI,
        slot: Int32,
        mode: Int32,
        stream,
        wsplit: cutlass.Constexpr[int],
        minb: cutlass.Constexpr[int],
    ):
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, Float32, (16, 8, 16)), (1, 1, 1)
        )
        rpc = DK_WARPS if wsplit == 1 else 1
        _dpair_kernel(
            mCnt,
            mWD,
            mWLW,
            mWSC,
            mLSE,
            mHm,
            mD,
            N,
            row1,
            cubic,
            row0,
            ws0,
            mTI,
            slot,
            mode,
            tiled_mma,
            wsplit,
        ).launch(
            grid=[(row1 - row0 + rpc - 1) // rpc, 1, 1],
            block=[32 * (wsplit if wsplit > 1 else DK_WARPS), 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=minb,
        )

    _cache["k4"] = {
        (ws, mb): cute.compile(
            dpair_host,
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(0),
            Int32(1),
            I64,
            Float32(1.0),
            _fake1d(i32),
            Int32(32),
            Int32(0),
            stream,
            ws,
            mb,
            options="--enable-tvm-ffi",
        )
        for ws, mb in (
            ((1, D_MINB), (DK_WARPS, D_MINB))
            + (((2, D2_MINB_SHORT), (2, D2_MINB_MID)) if HL_ == 12 else ((2, D2_MINB_MID),))
        )
    }
    _cache["k"] = (k0, k1, k3)
    return _cache["k"]


def _kmerge():
    fn = _cache.get("km")
    if fn is None:
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

        @cute.jit
        def km_host(
            mPO,
            mPML,
            mHm,
            mO,
            mO32,
            mLSE,
            N: Int32,
            nks: Int32,
            nrh: Int32,
            o_sP: Int64,
            o_sN: Int64,
            o_sH: Int64,
            stream,
        ):
            _kmerge_kernel(mPO, mPML, mHm, mO, mO32, mLSE, N, nks, nrh, o_sP, o_sN, o_sH).launch(
                grid=[(nrh + 3) // 4, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True
            )

        f32 = Float32
        fn = _cache["km"] = cute.compile(
            km_host,
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(cutlass.BFloat16),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Int32(1),
            Int64(1),
            Int64(1),
            Int64(1),
            stream,
            options="--enable-tvm-ffi",
        )
    return fn


def _kmerge_d():
    fn = _cache.get("kmd")
    if fn is None:
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

        @cute.jit
        def kmd_host(
            mPO,
            mPML,
            mHm,
            mO,
            mO32,
            mLSE,
            mCnt,
            mWD,
            mWLW,
            mWSC,
            mD,
            N: Int32,
            nks: Int32,
            PN: Int32,
            cubic: Float32,
            ws0: Int64,
            slot: Int32,
            o_sP: Int64,
            o_sN: Int64,
            o_sH: Int64,
            stream,
        ):
            tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(cutlass.Float16, Float32, (16, 8, 16)), (1, 1, 1)
            )
            _kmerge_d_kernel(
                mPO,
                mPML,
                mHm,
                mO,
                mO32,
                mLSE,
                mCnt,
                mWD,
                mWLW,
                mWSC,
                mD,
                N,
                nks,
                cubic,
                ws0,
                slot,
                o_sP,
                o_sN,
                o_sH,
                tiled_mma,
            ).launch(grid=[PN, 1, 1], block=[32 * KMD_W, 1, 1], stream=stream, use_pdl=True)

        f32 = Float32
        fn = _cache["kmd"] = cute.compile(
            kmd_host,
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(cutlass.BFloat16),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(Int32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(1.0),
            Int64(0),
            Int32(32),
            Int64(1),
            Int64(1),
            Int64(1),
            stream,
            options="--enable-tvm-ffi",
        )
    return fn


def _strided_view(t, name):
    st = t.stride()
    if st[-1] != 1 or any(x % 8 != 0 for x in st[:-1]) or t.data_ptr() % 16 != 0 or min(st) < 0:
        raise ValueError(
            f"{name}: need unit last-dim stride, strides % 8 == 0 and 16-byte alignment, got {st}"
        )
    span = 1 + sum((n - 1) * x for n, x in zip(t.shape, st))
    return t.as_strided((span,), (1,))


def _flat(t, name, dtype):
    if t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"{name}: expected a contiguous {dtype} tensor, got {t.dtype} stride {t.stride()}"
        )
    return t.view(-1)


WS_BYTES_PER_ATOM = 15487
ROW_BYTES = (
    4 + 2 * (TMAX + 1) + 4 * UCAP // TM + 4 * TI_W // TM + 64 + (4 * UA_W // TM if CMP else 0)
)
IMG_BYTES = 4 + 4 + 4 + 16 + 6 * HL_ + (4 if CMP else 0) + 4
SLOT_SP_BASE = max(16, ((WS_BYTES_PER_ATOM - ROW_BYTES) // IMG_BYTES) // 8 * 8)
SLOT_SP = max(128 if HL_ == 12 else 16, SLOT_SP_BASE - (16 if HL_ == 12 else 0))


def _pass_tiles(PN, NTL, C):
    r = ((WS_BYTES_PER_ATOM - ROW_BYTES) * PN) // (C * IMG_BYTES)
    return max(1, min(NTL, r // TM))


FULL_PASS_BYTES = 6 << 30


def _gate_rows_split(P, N, nsm, C):
    if _CANON_GSW == 21:
        base = GS_GROUPS * P
        return max(1, min(8, (nsm + base - 1) // base))
    if _CANON_GSW == 20:
        base = GS_GROUPS * P
        if base >= nsm:
            return 1
        return max(1, min(int(round(2.0 * nsm / base)), 16, N // 32))
    if _CANON_GSW == 18:
        base = GS_GROUPS * P
        g = 1
        while C >= 128 and g < 16 and 2 * g * base <= nsm:
            g *= 2
        return g
    if GS_WARPS != 16:
        return 1
    base = GS_GROUPS * P
    gmax = 16 if (GS_N == 1024 and H_ in (8, 16)) else 8
    g = 1
    while C >= 128 and g < gmax and 2 * g * base <= nsm:
        g *= 2
    if g > 1:
        return g
    return 2 if 2 * (-(-2 * base // nsm)) < 4 * (-(-base // nsm)) else 1


ATTN_MINB_VARIANTS = (2, 3)
ATTN_LIST_FIRST_MINB = (2, 3)
ATTN_LIST_FIRST_CMIN = 128
ATTN_LIST_FIRST_CMIN_H24S = 64
ATTN_MINB2_NMAX = 1536 if H_ == 24 else 2000
ATTN_NOFB = 31
ATTN_NOFB_REG2 = 32
ATTN_NOFB_NMAX = DKH * 32
if not (DC_C1MAX > 30.0):
    raise AssertionError(
        "the shipped dense cutoff caps (<= 30 A) must stay below the scan fallback's c1 threshold"
    )
LIST_SLOTS_MAX = 8192


def check_dense_fallback(params, N):
    """Refuse (``NotImplementedError``) a compact-build call whose dense-key prep can overflow into ``body_dense``'s scan fallback: more than ATTN_NOFB_NMAX key columns with the dense cutoff ``params[1, 0]`` >= DC_C1MAX."""
    if not (CMP and int(N) > ATTN_NOFB_NMAX):
        return
    key = (params.data_ptr(), params._version)
    seen = getattr(params, "_chi_c1_seen", None)
    if seen is not None and seen[0] == key:
        c1 = seen[1]
    else:
        if _cm_capturing(params):
            return
        c1 = float(params.reshape(-1)[4])
        params._chi_c1_seen = (key, c1)
    if c1 >= DC_C1MAX:
        raise NotImplementedError(
            f"list_attn_fwd_bf16: dense cutoff {c1:.3f} A >= {DC_C1MAX} A with {int(N)} key columns (> {ATTN_NOFB_NMAX}): the dense-key "
            f"scan fallback holds {STCAP} key tiles and would drop the rest; use a dense cutoff below {DC_C1MAX} A"
        )


def attn_minb(N, NR, P):
    """CTAs / SM the attention launch is compiled for (a host SHAPE decision, no device read): the small and medium classes (N <= 1024: grids under ~1.3 waves at 2 CTAs / SM) run faster with the 255-register budget, the large classes (thousands of CTAs) with 3 CTAs / SM."""
    if H_ == 32 and 1024 < N <= 1536:
        return 3
    return 2 if N <= ATTN_MINB2_NMAX else 3


SD_NMIN, SD_NMAX = 257, 1024
SD_MODE = 2
SD_KCAP = 600 if H_ == 8 else 400


def dense_first_ok(P, N, NR, g0, TR, T, TCW, H, HL, nsm, mb):
    if not (
        P <= 1 and NR == N and g0 == 0 and SD_NMIN <= N <= SD_NMAX and TCW >= TR * T and mb == 2
    ):
        return 0
    if not ((16 < H <= 24 and N <= 512) or (H in (8, 16) and N > 512)):
        return 0
    return SD_MODE


_NSM = {}


def _nsm(dev):
    n = _NSM.get(dev.index)
    if n is None:
        n = _NSM[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n


@_varhead_entry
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
    o,
    o32,
    D,
    lse,
):
    smooth_only_check()
    P, H, NR, Dh = q.shape
    N = int(k.shape[2])
    g0 = int(row0)
    C = int(nbr_dist.shape[2])
    if not (H == H_ and Dh == DH_ and gq.shape[2] == HL_ and gq.shape[3] == NB_):
        raise AssertionError()
    if C < 32 or C % 32 or C > LIST_SLOTS_MAX:
        raise ValueError(f"list capacity C = {C}: need a multiple of 32 in [32, {LIST_SLOTS_MAX}]")
    if tuple(nbr_disp.shape) != (P, NR, C, 3) or tuple(nbr_col.shape) != (P, NR, C):
        raise ValueError("nbr_disp / nbr_col: shapes must match nbr_dist (P, NR, C)")
    if g0 < 0 or g0 % 128 or g0 + NR > N:
        raise ValueError(
            f"row0 = {g0}: need a multiple of 128 with row0 + NR <= N (NR {NR}, N {N})"
        )
    for t, nm in ((q, "q"), (k, "k"), (v, "v"), (gq, "gq"), (gk, "gk"), (o, "o")):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{nm}: expected bf16, got {t.dtype}")
    dev = q.device
    train_nqt = (N + 63) // 64
    train_t = (N + 127) // 128
    if (
        g0 == 0
        and NR == N
        and 256 < N <= 350
        and 768 <= C <= 1024
        and C % 256 == 0
        and tile_cols.dim() == 2
        and int(tile_cols.shape[1]) >= train_t * train_t
        and P * N * HL_ >= 128 * _nsm(dev)
        and (H <= 16 or P * train_nqt * H > 7 * _nsm(dev))
    ):
        return _TINY_MODS["train"].run(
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
            o,
            o32,
            D,
            lse,
        )
    f32, i32 = torch.float32, torch.int32
    PN = P * NR
    NQT = (NR + TM - 1) // TM
    TR = (NR + 127) // 128
    T = (N + 127) // 128
    if (
        tuple(tile_rowptr.shape) != (P, TR + 1)
        or tile_cols.dim() != 2
        or int(tile_cols.shape[0]) != P
    ):
        raise ValueError(
            "tile CSR: expected (P, TR + 1) / (P, W) with TR = ceil(NR / 128), W >= max tile_rowptr[:, -1]"
        )
    TCW = max(1, int(tile_cols.shape[1]))
    lc = float(list_cutoff)
    sw = lc / 4.0
    qv, kv, vv = _strided_view(q, "q"), _strided_view(k, "k"), _strided_view(v, "v")
    gqv, gkv = _strided_view(gq, "gq"), _strided_view(gk, "gk")
    ov = _strided_view(o, "o")
    disp = _flat(nbr_disp, "nbr_disp", f32)
    dist = _flat(nbr_dist, "nbr_dist", f32)
    col = _flat(nbr_col, "nbr_col", i32)
    posf = _flat(pos, "pos", f32)
    am = _flat(amask, "amask", i32)
    sd = _flat(sid, "sid", i32)
    if tuple(params.shape) not in ((2, 4), (16,)) or params.dtype != f32:
        raise ValueError(f"params: expected (2, 4) fp32, got {tuple(params.shape)} {params.dtype}")
    prm = params if params.numel() == 16 else cm_params_tail(params)
    hm = _flat(head_mask, "head_mask", f32)
    rpf = _flat(tile_rowptr, "tile_rowptr", i32)
    tcf = _flat(tile_cols, "tile_cols", i32)
    o32f = _flat(o32, "o32", f32)
    Df = _flat(D, "D", f32)
    lsef = _flat(lse, "lse", f32)
    kernel_tiny, kernel_tiny256 = _TINY_MODS["tiny"], _TINY_MODS["tiny256"]
    if N > 128 and kernel_tiny256.tiny_ok(P, N, NR, C, g0, H_, _nsm(dev)):
        kernel_tiny256.run_tiny(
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
            rpf,
            ov,
            o32f,
            Df,
            lsef,
            q,
            k,
            v,
            gq,
            gk,
            o,
            H_,
            HL_,
            P,
            N,
            C,
            scale,
            list_cutoff,
            dv_cubic_scale,
            _nsm(dev),
        )
        return
    tiny_impl = kernel_tiny
    if tiny_impl.tiny_ok(P, N, NR, C, g0, H_, _nsm(dev)):
        tiny_impl.run_tiny(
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
            rpf,
            ov,
            o32f,
            Df,
            lsef,
            q,
            k,
            v,
            gq,
            gk,
            o,
            H_,
            HL_,
            P,
            N,
            C,
            scale,
            list_cutoff,
            dv_cubic_scale,
            _nsm(dev),
        )
        return
    check_dense_fallback(params, N)
    k0, k1, k3 = _compile_all()
    NTL = P * NQT
    ntl1 = _pass_tiles(PN, NTL, C)
    sp = min(SLOT_SP, C)
    WS = max(PN * sp, ntl1 * TM * C)
    full_small = (N <= 20480) or (C <= sp) or (PN * C * IMG_BYTES <= FULL_PASS_BYTES)
    if full_small:
        ntl1 = NTL
        WS = PN * C
    (cnt, to, uc, ucc, tinfo, tbb, rbb, dcnt, didx, wj, wu, wx, wxt, wd, wlw, wlp, wa, ua) = (
        _call_buffers(dev, P, PN, NQT, N, WS)
    )
    gqs, gks = gq.stride(), gk.stride()
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), o.stride()
    if max(ks[2], vs[2]) >= 2**31:
        raise ValueError(
            "k / v: atom-row strides must be < 2^31 elements (32-bit row-offset products)"
        )
    _run_body(
        P,
        H,
        NR,
        N,
        C,
        g0,
        NQT,
        TR,
        T,
        TCW,
        NTL,
        ntl1,
        sp,
        WS,
        full_small,
        dev,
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
        rpf,
        tcf,
        ov,
        o32f,
        Df,
        lsef,
        cnt,
        to,
        uc,
        ucc,
        tinfo,
        tbb,
        rbb,
        dcnt,
        didx,
        wj,
        wu,
        wx,
        wxt,
        wd,
        wlw,
        wlp,
        wa,
        ua,
        gqs,
        gks,
        qs,
        ks,
        vs,
        os_,
        scale,
        lc,
        sw,
        dv_cubic_scale,
    )


def _call_buffers(dev, P, PN, NQT, N, WS):
    f32, i32 = torch.float32, torch.int32
    cnt = torch.empty(PN, dtype=i32, device=dev)
    to = torch.empty(PN * (TMAX + 1), dtype=torch.int16, device=dev)
    uc = torch.empty(P * NQT * UCAP, dtype=i32, device=dev)
    ucc = torch.empty(P * NQT * UCCAP, dtype=i32, device=dev)
    tinfo = (torch.zeros if N > UW_M * 512 else torch.empty)(P * NQT * TI_W, dtype=i32, device=dev)
    tbb = torch.empty(P * ((N + 31) // 32) * 8, dtype=f32, device=dev)
    rbb = torch.empty(P * NQT * 8, dtype=f32, device=dev)
    dcnt = torch.empty(P * NQT, dtype=i32, device=dev)
    didx = torch.empty(P * NQT * DKST, dtype=i32, device=dev)
    wj = torch.empty(WS, dtype=i32, device=dev)
    wu = torch.empty(WS, dtype=i32, device=dev)
    wx = torch.empty(2 * WS, dtype=f32, device=dev)
    wxt = wx[WS:]
    wd = torch.empty(WS * 4, dtype=f32, device=dev)
    wlw = torch.empty(WS * HL_, dtype=torch.float32, device=dev)
    wlp = torch.empty(WS * HL_, dtype=f32, device=dev)
    wa = torch.empty(WS if CMP else 1, dtype=i32, device=dev)
    ua = torch.empty(P * NQT * UA_W if CMP else 1, dtype=i32, device=dev)
    return cnt, to, uc, ucc, tinfo, tbb, rbb, dcnt, didx, wj, wu, wx, wxt, wd, wlw, wlp, wa, ua


def _run_body(
    P,
    H,
    NR,
    N,
    C,
    g0,
    NQT,
    TR,
    T,
    TCW,
    NTL,
    ntl1,
    sp,
    WS,
    full_small,
    dev,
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
    rpf,
    tcf,
    ov,
    o32f,
    Df,
    lsef,
    cnt,
    to,
    uc,
    ucc,
    tinfo,
    tbb,
    rbb,
    dcnt,
    didx,
    wj,
    wu,
    wx,
    wxt,
    wd,
    wlw,
    wlp,
    wa,
    ua,
    gqs,
    gks,
    qs,
    ks,
    vs,
    os_,
    scale,
    lc,
    sw,
    dv_cubic_scale,
):
    """The launches of one call."""
    f32 = torch.float32
    k0, k1, k3 = _compile_all()
    PN = P * NR
    own_box = OWN_BOX or (N <= OWN_N_MAX)
    fixed_dense128 = NR == N and g0 == 0 and (N <= 128 or (P <= 1 and N <= 256))
    nsm = _nsm(dev)
    dmode = (
        dense_first_ok(P, N, NR, g0, TR, T, TCW, H_, HL_, nsm, attn_minb(N, NR, P))
        if (full_small and not fixed_dense128 and not (g0 == 0 and NR == N and N <= GS_N))
        else 0
    )
    dtrig = dmode == 2
    if not (fixed_dense128 or dtrig):
        if not own_box:
            k0(am, posf, tbb, rbb, sd, hm, tinfo, NR, P, N, g0)
        _cache["kd"][not own_box](
            am,
            sd,
            posf,
            prm,
            tinfo,
            rpf,
            tcf,
            tbb,
            rbb,
            dcnt,
            didx,
            hm,
            NR,
            P,
            N,
            g0,
            TCW,
            1 if own_box else 0,
        )
    pcfg = (
        (PREP_CFGS[4] if N > UW_M * 512 else PREP_CFGS[2])
        if N > 1048576
        else (PREP_CFGS[1] if NTL >= 4 * nsm else (PREP_CFGS[3] if NTL >= nsm else PREP_CFGS[0]))
    )
    small_sq = (
        g0 == 0
        and NR == N
        and N <= GS_N
        and not (P > 2 and N > 256)
        and not (P > 2 and C <= (160 if H_ == 32 else 128) and NTL * (HL_ // 2) >= nsm // 2)
    )
    if (
        H_ >= 24
        and 256 < N <= GS_N
        and NR == N
        and g0 == 0
        and C >= 384
        and NTL * HL_ >= SQ_FULL_WAVES * nsm
    ):
        small_sq = True
    attn_grid = H_ * P * NQT
    fixed_prep = g0 == 0 and NR == N and N <= 2048 and (N > 256 or (P > 1 and P * N <= 2048))
    attn_mb = 3 if P > 1 and not fixed_dense128 and attn_grid >= 4 * nsm else attn_minb(N, NR, P)
    if not (own_box or attn_mb != 2):
        raise AssertionError("dense-key records packed for a consumer that does not decode them")
    if not (attn_mb != 2 or N <= ATTN_NOFB_NMAX):
        raise AssertionError("a 2-CTA attention build has no dense-key scan fallback")

    def list_pass(qt0, nqc, ws0, slot, mode):
        pdl = not (fixed_dense128 or dtrig) or mode != 0
        kp1 = k1.get((pcfg[0], pcfg[1], P > 1, pdl))
        if fixed_prep and mode == 0:
            pred = pdl
            kfd = ("k1fd", pcfg, P > 1, pdl, pred)
            kp1 = _cache.get(kfd)
            if kp1 is None:
                kp1 = _cache[kfd] = _cache["mk1"](pcfg[0], pcfg[1], P > 1, pdl, pred, True)
        kp1(
            disp,
            dist,
            col,
            am,
            sd,
            hm,
            prm,
            cnt,
            wj,
            wu,
            wx,
            wd,
            to,
            uc,
            tinfo,
            posf,
            tbb,
            rbb,
            ucc,
            wa,
            ua,
            NR,
            P,
            2.0 * lc,
            qt0,
            nqc,
            ws0,
            N,
            g0,
            slot,
            mode,
            C,
            1 if small_sq and mode == 0 else 0,
        )
        if small_sq and mode == 0:
            k2s = _cache["k2s"]
            k2s(
                gqv,
                gkv,
                cnt,
                wj,
                wd,
                wx,
                wlw,
                wlp,
                prm,
                N,
                P,
                _gate_rows_split(P, N, nsm, C),
                sw,
                2.0 / sw,
                gqs[0],
                gqs[1],
                gqs[2],
                gks[0],
                gks[1],
                gks[2],
                slot,
            )
        else:
            hfast = 1 if (NR > 768 and 256 <= nqc <= 65535) else 0
            g4 = (
                (
                    G4_CFGS[2]
                    if H_ == 24 and P > 2 and nqc * HL_ > nsm and nqc * (HL_ // 2) <= nsm
                    else (G4_CFGS[0] if P > 1 and nqc * HL_ > nsm else G4_CFGS[1])
                )
                if (not CMP and N > 352)
                else (
                    G4_CFGS[1]
                    if (CMP and N <= 1024 and (H_ == 16 or H_ == 8) and C >= 128)
                    else (
                        G4_CFGS[2]
                        if (CMP and (N <= 1024 or (N <= 2000 and H_ <= 16 and C >= 128)))
                        else G4_CFGS[_G4SEL]
                    )
                )
            )
            if dtrig and H_ == 8:
                g4 = G4_CFGS[1]
            hg = HL_ // g4[0]
            gx, gy = (hg, nqc) if hfast else (nqc, hg)
            kg = _cache["k2h"][g4]
            if dtrig:
                kg = _cache.get(("k2he", g4))
                if kg is None:
                    kg = _cache[("k2he", g4)] = _cache["mk2h"](g4, True)
            kg(
                gqv,
                gkv,
                cnt,
                wd,
                wx,
                wlw,
                wlp,
                wu,
                uc,
                tinfo,
                wj,
                ucc,
                prm,
                NR,
                P,
                gqs[0],
                gqs[1],
                gqs[2],
                gks[0],
                gks[1],
                gks[2],
                sw,
                2.0 / sw,
                gx,
                gy,
                hfast,
                qt0,
                nqc,
                ws0,
                slot,
                mode,
                N,
            )
        wua, uca = (wa, ua) if CMP else (wu, uc)
        kmd = None
        if mode == 0:
            lf_cmin = (
                ATTN_LIST_FIRST_CMIN_H24S
                if H_ in (16, 24, 32) and P <= 1 and N <= 512
                else ATTN_LIST_FIRST_CMIN
            )
            lf = attn_mb in ATTN_LIST_FIRST_MINB and not fixed_dense128 and C >= lf_cmin
            if (
                g0 == 0
                and NR == N
                and P > 1
                and 256 < N <= 512
                and C >= 512
                and NTL * H_ >= 8 * nsm
            ):
                lf = False
            hf = 4 if fixed_dense128 else 3
            ga = H_ * nqc
            nks = 1
            if dtrig:
                hf = 7
                lf = False
                k5 = (hf, attn_mb, False, False)
                if k5 not in k3:
                    k3[k5] = _cache["mk3"](*k5)
            if attn_mb == 2 and slot == C and not dtrig and C > 160:
                nks = 4 if 2 * ga <= 2 * nsm else (2 if ga <= 2 * nsm else 1)
            if dtrig:
                nks = 4 if 4 * ga <= SD_KCAP else (2 if 2 * ga <= SD_KCAP else 1)
            if nks > 1:
                kk = (hf, attn_mb, lf, True)
                if kk not in k3:
                    k3[kk] = _cache["mk3"](*kk)
                po = torch.empty(PN * H_ * nks * DH_, dtype=f32, device=dev)
                pml = torch.empty(PN * H_ * nks * 2, dtype=f32, device=dev)
                k3[kk](
                    qv,
                    kv,
                    vv,
                    am,
                    sd,
                    hm,
                    cnt,
                    wua,
                    wlp,
                    wxt,
                    wlw,
                    wd,
                    Df,
                    to,
                    posf,
                    prm,
                    tinfo,
                    uca,
                    rpf,
                    tcf,
                    tbb,
                    rbb,
                    dcnt,
                    didx,
                    ov,
                    po,
                    pml,
                    float(scale),
                    float(dv_cubic_scale),
                    NR,
                    P,
                    qs[0],
                    qs[1],
                    qs[2],
                    ks[0],
                    ks[1],
                    ks[2],
                    vs[0],
                    vs[1],
                    vs[2],
                    os_[0],
                    os_[1],
                    os_[2],
                    qt0,
                    nqc,
                    ws0,
                    qt0,
                    nqc,
                    N,
                    g0,
                    slot,
                    -1,
                    TCW,
                    nks,
                )
                if dtrig or nks != KMD_NKS or PN > (KMD_ROWS8 if H_ == 8 else KMD_ROWS):
                    _kmerge()(po, pml, hm, ov, o32f, lsef, NR, nks, PN * H_, os_[0], os_[1], os_[2])
                else:
                    kmd = (po, pml, nks)
            else:
                amb = ATTN_NOFB if (attn_mb == 3 and N <= ATTN_NOFB_NMAX) else attn_mb
                if hf == 3 and amb == ATTN_NOFB and HL_ * nqc <= 2 * nsm:
                    amb = ATTN_NOFB_REG2
                kk = (hf, amb, lf, False)
                if kk not in k3:
                    k3[kk] = _cache["mk3"](*kk)
                k3[kk](
                    qv,
                    kv,
                    vv,
                    am,
                    sd,
                    hm,
                    cnt,
                    wua,
                    wlp,
                    wxt,
                    wlw,
                    wd,
                    Df,
                    to,
                    posf,
                    prm,
                    tinfo,
                    uca,
                    rpf,
                    tcf,
                    tbb,
                    rbb,
                    dcnt,
                    didx,
                    ov,
                    o32f,
                    lsef,
                    float(scale),
                    float(dv_cubic_scale),
                    NR,
                    P,
                    qs[0],
                    qs[1],
                    qs[2],
                    ks[0],
                    ks[1],
                    ks[2],
                    vs[0],
                    vs[1],
                    vs[2],
                    os_[0],
                    os_[1],
                    os_[2],
                    qt0,
                    nqc,
                    ws0,
                    qt0,
                    nqc,
                    N,
                    g0,
                    slot,
                    -1 if slot == C else mode,
                    TCW,
                    1,
                )
        else:
            k3[(2, attn_mb, False, False)](
                qv,
                kv,
                vv,
                am,
                sd,
                hm,
                cnt,
                wua,
                wlp,
                wxt,
                wlw,
                wd,
                Df,
                to,
                posf,
                prm,
                tinfo,
                uca,
                rpf,
                tcf,
                tbb,
                rbb,
                dcnt,
                didx,
                ov,
                o32f,
                lsef,
                float(scale),
                float(dv_cubic_scale),
                NR,
                P,
                qs[0],
                qs[1],
                qs[2],
                ks[0],
                ks[1],
                ks[2],
                vs[0],
                vs[1],
                vs[2],
                os_[0],
                os_[1],
                os_[2],
                qt0,
                nqc,
                ws0,
                0,
                0,
                N,
                g0,
                slot,
                mode,
                TCW,
                1,
            )
        if mode != 0:
            return
        r_lo, r_hi = _tile_row(qt0), _tile_row(qt0 + nqc - 1, True)
        drows = r_hi - r_lo
        dsplit2 = C >= DSPLIT_CMIN and (
            (HL_ == 12 and (drows <= 512 or (drows <= 1024 and C < 128)))
            or (D_MINB * nsm < drows <= DSPLIT2_ROWS)
        )
        dsplit = 2 if dsplit2 else (DK_WARPS if drows <= DSPLIT_ROWS and C >= DSPLIT_CMIN else 1)
        dminb = D2_MINB_SHORT if dsplit2 and drows <= 256 else (D2_MINB_MID if dsplit2 else D_MINB)
        if kmd is not None:
            _kmerge_d()(
                kmd[0],
                kmd[1],
                hm,
                ov,
                o32f,
                lsef,
                cnt,
                wd,
                wlw,
                wlp,
                Df,
                NR,
                kmd[2],
                PN,
                float(dv_cubic_scale),
                ws0,
                slot,
                os_[0],
                os_[1],
                os_[2],
            )
            return
        _cache["k4"][(dsplit, dminb)](
            cnt,
            wd,
            wlw,
            wlp,
            lsef,
            hm,
            Df,
            NR,
            r_lo,
            r_hi,
            ws0,
            float(dv_cubic_scale),
            tinfo,
            slot,
            -1 if slot == C else mode,
        )

    def _tile_row(t, end=False):
        b, qt = divmod(t, NQT)
        return b * NR + (min(NR, (qt + 1) * TM) if end else qt * TM)

    if full_small:
        list_pass(0, NTL, 0, C, 0)
    else:
        list_pass(0, NTL, 0, sp, 0)
        for t0 in range(0, NTL, ntl1):
            list_pass(t0, min(ntl1, NTL - t0), _tile_row(t0), C, 1)


if "_TINY_MODS" not in globals():
    import list_fwd_small_n as _lrx_tiny
    import mid_n_long_list as _lrx_train
    import small_n_upper as _lrx_tiny256

    _TINY_MODS = {
        "tiny": _lrx_tiny,
        "tiny256": _lrx_tiny256,
        "train": _lrx_train,
    }
