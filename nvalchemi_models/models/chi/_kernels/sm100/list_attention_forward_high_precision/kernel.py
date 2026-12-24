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
H_, HL_ = varhead_check(_VARHEAD_GEOMETRY[0], _VARHEAD_GEOMETRY[1])
_VH_LOCK = _vh_threading.Lock()


def _varhead_module(H, HL):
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
    @_vh_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        gq = args[6] if len(args) > 6 else kwargs["gq"]
        if q.dim() != 4 or gq.dim() != 4:
            raise ValueError("varhead: q must be (P, H, N, DH) and gq (P, N, HL, NB)")
        H, HL = varhead_check(q.shape[1], gq.shape[2], q.shape[3])
        if (H, HL) == (H_, HL_):
            return fn(*args, **kwargs)
        return getattr(_varhead_module(H, HL), fn.__name__)(*args, **kwargs)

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
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
    y = Float32(_GC_A) + Float32(_GC_W) * ((Float32(1.0) - e) / (Float32(1.0) + e))
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(_GC_A) else ys


ATTN_CUTOFF_SMOOTH = True
CM_DELTA_IDX = 8
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = -2.0 * 1.4426950408889634 / _CM_W


@cute.jit
def cut_taper_r(d, c, rdl):
    """cut_taper(d, c, dl)[0] with rdl = rcp.approx(dl) computed once by the caller (the same bits)."""
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    return Float32(1.0) - (u * u) * (Float32(3.0) - Float32(2.0) * u)


@cute.jit
def cut_taper(d, c, dl):
    """(t, t'), fp32: u = clamp((d - c) / delta + 1, 0, 1), t = 1 - u^2 (3 - 2 u), t' = -6 u (1 - u) / delta."""
    rdl = cute.math.rcp(dl, approx=True)
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - (u * u) * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    return t, tp


@cute.jit
def cut_cap(x):
    """(cap(x), cap'(x)), fp32, natural units: x for |x| <= 8, else sign(x) (8 + 2 tanh((|x| - 8) / 2)); cap' = 1 inside, sech^2 beyond (4 e r^2, e = exp(-2 v), r = 1 / (1 + e))."""
    c = x
    g = Float32(1.0)
    ax = cute.arch.fmax(x, -x)
    if ax > Float32(_CM_KNEE):
        e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K))
        r = cute.math.rcp(Float32(1.0) + e, approx=True)
        y = Float32(_CM_KNEE) + Float32(_CM_W) * ((Float32(1.0) - e) * r)
        c = y if x >= Float32(0.0) else -y
        g = Float32(4.0) * e * (r * r)
    return c, g


_CM_FAR = 26.0
_CM_K2 = _CM_KNEE * 1.4426950408889634
_CM_F2 = _CM_FAR * 1.4426950408889634


@cute.jit
def cut_cap_l2(x2):
    """(cap, cap') of a LOG2-unit score x2 = x log2(e): x2 itself (exactly) for |x2| <= knee log2(e), else (log2(e) cap(x2 ln 2), cap'(x2 ln 2))."""
    ax2 = cute.arch.fmax(x2, -x2)
    c = x2
    g = Float32(1.0)
    if ax2 > Float32(_CM_K2):
        cn, gn = cut_cap(x2 * Float32(0.6931471805599453))
        c = cn * Float32(1.4426950408889634)
        g = gn
    return c, g


@cute.jit
def cut_cap_band(x2: Float32) -> Boolean:
    """Whether the LOG2-unit score x2 lies in the cap's curved band knee < |x| <= _CM_FAR (LOG2-unit edges, the same tests as cut_cap_l2), where cut_cap needs its MUFU exp2 / rcp; outside it cut_cap_l2 is x2 itself or +-10 log2(e) exactly (cut_cap_l2_out)."""
    ax2 = cute.arch.fmax(x2, -x2)
    return (ax2 > Float32(_CM_K2)) & (ax2 <= Float32(_CM_F2))


@cute.jit
def cut_cap_l2_out(x2: Float32) -> Float32:
    """cut_cap_l2(x2)[0], bit for bit, for scores OUTSIDE the curved band: |x2| <= knee log2(e) -> x2; |x| > _CM_FAR -> e < 2^-25 rounds 1 + e and 1 - e to 1, so y = knee + width (1 - e) r = 10 exactly (any rcp / ex2 approximation error is far below half an ulp of 10) and cap = +-10."""
    ax2 = cute.arch.fmax(x2, -x2)
    yl = Float32(_CM_KNEE + _CM_W) * Float32(1.4426950408889634)
    yf = yl if x2 >= Float32(0.0) else -yl
    c = yf if ax2 > Float32(_CM_K2) else x2
    return c


CM_TLD = 26
CM_TPC = 34
CM_TX_FLOATS = 64 * CM_TLD - 1024


@cute.jit
def cm_tptr(sDen: cute.Tensor, pMain, rr, c, align: cutlass.Constexpr[int]):
    """Float32 smem pointer of T(row rr of the CTA tile, column c): the main region (pMain: sIdx recast) or sDen's pad."""
    a_main = (pMain + (rr * CM_TLD + c)).toint()
    a_pad = (sDen.iterator + (rr * DEN_LD + CM_TPC + c - CM_TLD)).toint()
    a = a_main if c < Int32(CM_TLD) else a_pad
    return cute.make_ptr(Float32, a, sDen.memspace, assumed_align=align)


@cute.jit
def cm_tptr16(sDen: cute.Tensor, pMain, rr, c, align: cutlass.Constexpr[int]):
    """The complete row16 taper tile fits inside the list CTA's unused sIdx region."""
    return cute.make_ptr(
        Float32, (pMain + (rr * DEN_LD + c)).toint(), sDen.memspace, assumed_align=align
    )


GST_N = 384
GBK = 128
NPF = 8
NB8 = 8
RS8 = True
TMAX = 256
TPL = TMAX // 32
TM = 64
IDX_U = 8
TN = 32
CW = 8
CPS = TN // CW
DEN_LD = TN + 8
OLD = 136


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
    ln = cute.make_layout(acc_layout.shape)
    shape = ((ln.shape[0][1], ln.shape[1]), (ln.shape[0][0], ln.shape[2]))
    stride = ((ln.stride[0][1], ln.stride[1]), (ln.stride[0][0], ln.stride[2]))
    return cute.composition(acc_layout, cute.make_layout(shape, stride=stride))


def _mn_view(t):
    return cute.make_tensor(t.iterator, _mn_layout(t.layout))


def _frgA_layout(acc_layout):
    ln = cute.logical_divide(acc_layout, (None, None, 2))
    return cute.make_layout(
        ((ln.shape[0], ln.shape[2][0]), ln.shape[1], ln.shape[2][1]),
        stride=((ln.stride[0], ln.stride[2][0]), ln.stride[1], ln.stride[2][1]),
    )


UW = 16384
UW_S = 4096
UW_M = 8192
UW_P = UW_M + 128
PREP_CFGS = (
    (32, UW_S),
    (16, UW_S),
    (8, UW_S),
    (8, UW_M),
    (8, 2),
    (16, 2),
    (32, 2),
    (32, 4),
    (16, 4),
    (8, 4),
    (8, UW_P),
)
NARROW_UW = 4
UCAP = 4096
TI_W = 12
UCC_C = 1536
UCCAP = 768
UCC_MIN = 160


def identity_limit_for(TCW):
    """The largest column count served by the identity prep."""
    return 768 if TCW == 4 else 640


KIDX = 1024
DKCAP = 8192
DK_SCH = 1024
DK_U = 8
STCAP = (4 * 16 * (TN + 8) - (TM + 2 * TN) * 4 - 8) * 2
if not (4 * 32 <= KIDX):
    raise AssertionError("a dense key segment (4 rounds x 32 subtiles) must fit the key list")
HDN_ = H_ - HL_
HMASK_W = (H_ + 31) // 32
SRED_SLOTS = 10 + (HMASK_W - 1)
if not (H_ == 2 * HL_ and HDN_ == HL_):
    raise AssertionError("varhead: dense:list must be 1:1")
if not (HL_ < 32):
    raise AssertionError("varhead: the dense-live test shifts mask word 0 by HL_ (< 32)")
if not (1 <= HMASK_W <= 2):
    raise AssertionError("varhead: the tile live-head mask holds at most 64 heads")
if not (TMAX % 32 == 0):
    raise AssertionError
if not (HMASK_W == 1 or TI_W >= 7):
    raise AssertionError("varhead: mask word 1 is stored in tile-info slot 6")


def _vh_bit(b):
    return (1 << b) if b < 31 else -(1 << 31)


@cute.jit
def _warp_incl_scan(v: Int32, lane: Int32) -> Int32:
    for o in cutlass.range_constexpr(5):
        nb = cute.arch.shuffle_sync_up(v, offset=1 << o)
        if lane >= (1 << o):
            v = v + nb
    return v


PF_MAX_N = 256


@cute.jit
def _l2_prefetch_rows(
    mX: cute.Tensor,
    base: Int64,
    sN: Int64,
    sH: Int64,
    nrows: Int32,
    nh: cutlass.Constexpr[int],
    nlines: cutlass.Constexpr[int],
    tidx: Int32,
    nthr: cutlass.Constexpr[int],
):
    """L2 prefetch of rows [0, nrows) (nh heads at stride sH, nlines 128-byte lines each) of a strided fp32 operand: a cache hint only (no value is read), issued while the grid waits on its predecessor."""
    tot = nrows * (nh * nlines)
    for e in cutlass.range(tidx, tot, nthr, unroll=1):
        r = e // (nh * nlines)
        rem = e - r * (nh * nlines)
        hh = rem // nlines
        ln = rem - hh * nlines
        p = mX.iterator + (base + Int64(r) * sN + Int64(hh) * sH + Int64(ln * 32))
        cute.arch.prefetch(p.llvm_ptr, cache_level="L2")


D_FIRST_MAX_N = 2048
D_FIRST_MAX_PN = 4096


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
    wxt_r: cute.Tensor,
    dl: Float32,
    sBits: cute.Tensor,
    fast_u: cutlass.Constexpr[bool],
    uw: cutlass.Constexpr[int],
    fast_hist: cutlass.Constexpr[bool] = False,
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
    if const_expr(fast_u):
        if inw & ((jl >> 8) < Int32(uw)):
            cute.arch.atomic_or(sBits.iterator + (jl >> 8), Int32(1) << ((jl >> 3) & Int32(31)))
    wb = cute.arch.vote_ballot_sync(inw)
    pos = cnt + cute.arch.popc(wb & cute.arch.lanemask_lt())
    if const_expr(fast_hist):
        b0 = cute.arch.vote_ballot_sync((jl & Int32(TN)) != Int32(0))
        b1 = cute.arch.vote_ballot_sync((jl & Int32(2 * TN)) != Int32(0))
        b2 = cute.arch.vote_ballot_sync((jl & Int32(4 * TN)) != Int32(0))
        hmask = wb & (b0 ^ ((lane & Int32(1)) - Int32(1)))
        hmask = hmask & (b1 ^ (((lane >> Int32(1)) & Int32(1)) - Int32(1)))
        hmask = hmask & (b2 ^ (((lane >> Int32(2)) & Int32(1)) - Int32(1)))
        if lane < Int32(8):
            sBits[0] = sBits[0] + cute.arch.popc(hmask)
    if inw & (pos < slot):
        wj_r[pos] = jl
        rv4[3] = d
        wd_r[None, pos].store(rv4.load())
        wx_r[pos] = mm * (Float32(1.0) - env)
        wxt_r[pos] = cut_taper(d, c0, dl)[0]
    if inw:
        jlo = cute.math.min(jlo, jl)
        jhi = cute.math.max(jhi, jl)
    cnt = cnt + cute.arch.popc(wb)
    return cnt, mono, prevj, go, jlo, jhi


@cute.jit
def _prep_body(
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
    Cin: Int32,
    bidx: Int32,
    pw: cutlass.Constexpr[int],
    dense_range: cutlass.Constexpr[bool],
    uw: cutlass.Constexpr[int],
    segok: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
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
        sBits = smem.allocate_tensor(Int32, cute.make_layout(uw), byte_alignment=16)
        sPre = smem.allocate_tensor(Int16, cute.make_layout(uw), byte_alignment=16)
        sPgB = smem.allocate_tensor(
            Int32, cute.make_layout(PGB_WORDS if uw >= PAGED_MIN_UW else 1), byte_alignment=16
        )
        sPs = smem.allocate_tensor(
            Int16, cute.make_layout(PG_MAX if uw >= PAGED_MIN_UW else 1), byte_alignment=16
        )
        sPgInv = smem.allocate_tensor(
            Int32, cute.make_layout(max(uw // PG_WORDS, 1)), byte_alignment=16
        )
        sPgN = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
        sRowC = smem.allocate_tensor(Int32, cute.make_layout(TM), byte_alignment=16)
        sRed = smem.allocate_tensor(Int32, cute.make_layout(SRED_SLOTS * PW), byte_alignment=16)
        sHist = smem.allocate_tensor(Int32, cute.make_layout(PW * TMAX), byte_alignment=16)
        sCm = smem.allocate_tensor(Int32, cute.make_layout(UCC_C), byte_alignment=16)
        sCpre = smem.allocate_tensor(Int32, cute.make_layout(UCC_C), byte_alignment=16)
        hist_w = cute.make_tensor(sHist.iterator + wid * TMAX, cute.make_layout(TMAX))
        bN64 = Int64(b) * Int64(N)
        bC64 = Int64(b) * Int64(Nc) + Int64(g0)
        c0 = mParams[0]
        a0 = mParams[1]
        be0 = mParams[2]
        mm = mParams[3]
        cm_dlP = mParams[CM_DELTA_IDX]
        am_b = cute.make_tensor(mAmask.iterator + bC64, cute.make_layout(N))
        sid_b = cute.make_tensor(mSid.iterator + bC64, cute.make_layout(N))
        BIG = Int32(0x3FFFFFFF)
        rsmin = BIG
        rsmax = Int32(-1)
        rmask = Int32(0)
        rmask1 = Int32(0)
        dsmin = BIG
        dsmax = Int32(-1)
        jlo = BIG
        jhi = Int32(-1)
        dpre0 = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        for u in cutlass.range_constexpr(3):
            dpre0[u] = far
        if r0 + wid < nact:
            dist_r0 = cute.make_tensor(
                mDist.iterator + (bN64 + r0 + wid) * Int64(Cin), cute.make_layout(Cin)
            )
            for u in cutlass.range_constexpr(3):
                if Int32(u) < Cin // 32:
                    dpre0[u] = dist_r0[u * 32 + lane]
        if tidx < TM:
            i = r0 + tidx
            sRowC[tidx] = Int32(0)
            if i < nact:
                ai = am_b[i]
                sRowC[tidx] = ai
                hm_r = cute.make_tensor(mHm.iterator + (bN64 + i) * H_, cute.make_layout(H_))
                for hh in cutlass.range_constexpr(H_):
                    if hm_r[hh] != Float32(0.0):
                        if const_expr(hh < 32):
                            rmask = rmask | Int32(_vh_bit(hh))
                        else:
                            rmask1 = rmask1 | Int32(_vh_bit(hh - 32))
                si = sid_b[i]
                if (ai != 0) & (si >= 0):
                    rsmin = si
                    rsmax = si
                    if const_expr(dense_range):
                        if const_expr(HMASK_W == 1):
                            if (rmask >> HL_) != Int32(0):
                                dsmin = si
                                dsmax = si
                        else:
                            if ((rmask >> HL_) | rmask1) != Int32(0):
                                dsmin = si
                                dsmax = si
        rsmin = _warp_min_i32(rsmin)
        rsmax = _warp_max_i32(rsmax)
        rmask = _warp_or_i32(rmask)
        if const_expr(HMASK_W > 1):
            rmask1 = _warp_or_i32(rmask1)
        if const_expr(dense_range):
            dsmin = _warp_min_i32(dsmin)
            dsmax = _warp_max_i32(dsmax)
        if lane == 0:
            sRed[wid] = rsmin
            sRed[PW + wid] = rsmax
            sRed[2 * PW + wid] = rmask
            if const_expr(HMASK_W > 1):
                sRed[(SRED_SLOTS - 1) * PW + wid] = rmask1
            if const_expr(dense_range):
                sRed[6 * PW + wid] = dsmin
                sRed[7 * PW + wid] = dsmax
        if const_expr(uw <= NARROW_UW):
            if tidx < Int32(uw):
                sBits[tidx] = Int32(0)
        cute.arch.barrier()
        cmx = Int32(0)
        for rr in cutlass.range(RPW, unroll=1):
            rl = rr * PW + wid
            i = r0 + rl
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
                wxt_r = cute.make_tensor(
                    mWX.iterator + (Int64(cute.size(mWX)) // Int64(2) + gw * slot),
                    cute.make_layout(slot),
                )
                if sRowC[rl] != Int32(0):
                    nchk = Cin // 32
                    dist_r = cute.make_tensor(
                        mDist.iterator + g64 * Int64(Cin), cute.make_layout(Cin)
                    )
                    col_r = cute.make_tensor(
                        mCol.iterator + g64 * Int64(Cin), cute.make_layout(Cin)
                    )
                    disp_r = cute.make_tensor(
                        mDisp.iterator + g64 * Int64(Cin * 3), cute.make_layout(Cin * 3)
                    )
                    go = Int32(1)
                    dpre = cute.make_rmem_tensor(cute.make_layout(3), Float32)
                    cpre = cute.make_rmem_tensor(cute.make_layout(3), Int32)
                    rpre = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), Float32)
                    for u in cutlass.range_constexpr(3):
                        dpre[u] = far
                        cpre[u] = Int32(0)
                        for e in cutlass.range_constexpr(3):
                            rpre[e, u] = Float32(0.0)
                        if Int32(u) < nchk:
                            if rr == 0:
                                dpre[u] = dpre0[u]
                            else:
                                dpre[u] = dist_r[u * 32 + lane]
                    for u in cutlass.range_constexpr(3):
                        if Int32(u) < nchk:
                            if dpre[u] < far:
                                image_s = Int32(u) * 32 + lane
                                cpre[u] = col_r[image_s]
                                for e in cutlass.range_constexpr(3):
                                    rpre[e, u] = disp_r[image_s * 3 + e]
                    ch = Int32(0)
                    for u in cutlass.range_constexpr(3):
                        if (go != 0) & (Int32(u) < nchk):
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
                                wxt_r,
                                cm_dlP,
                                sBits,
                                uw <= NARROW_UW,
                                uw,
                            )
                            ch = ch + 1
                    dn = Float32(0.0)
                    cn = Int32(0)
                    rvp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    rvp.fill(0.0)
                    if (go != 0) & (ch < nchk):
                        dn = dist_r[ch * 32 + lane]
                        if dn < far:
                            image_s = ch * 32 + lane
                            cn = col_r[image_s]
                            for e in cutlass.range_constexpr(3):
                                rvp[e] = disp_r[image_s * 3 + e]
                    while (go != 0) & (ch < nchk):
                        if go != 0:
                            s = ch * 32 + lane
                            d = dn
                            cc = cn
                            rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            rv4.store(rvp.load())
                            if ch + 1 < nchk:
                                dn = dist_r[s + 32]
                                cn = Int32(0)
                                rvp.fill(0.0)
                                if dn < far:
                                    image_s = s + 32
                                    cn = col_r[image_s]
                                    for e in cutlass.range_constexpr(3):
                                        rvp[e] = disp_r[image_s * 3 + e]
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
                                wxt_r,
                                cm_dlP,
                                sBits,
                                uw <= NARROW_UW,
                                uw,
                            )
                            ch = ch + 1
                cute.arch.sync_warp()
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
        rl_w = Int32(0)
        if lane < Int32(PW):
            rl_w = lane
        ovf = Int32(0)
        if cute.arch.vote_any_sync(sRed[8 * PW + rl_w] > slot):
            ovf = Int32(1)
        if ovf != 0:
            nact = Int32(0)
        smin = _warp_min_i32(sRed[rl_w])
        smax = _warp_max_i32(sRed[PW + rl_w])
        tmaskv = _warp_or_i32(sRed[2 * PW + rl_w])
        jmin = _warp_min_i32(sRed[3 * PW + rl_w])
        jmax = _warp_max_i32(sRed[4 * PW + rl_w])
        tmaskv1 = Int32(0)
        if const_expr(HMASK_W > 1):
            tmaskv1 = _warp_or_i32(sRed[(SRED_SLOTS - 1) * PW + rl_w])
        dmin = BIG
        dmax = Int32(-1)
        if const_expr(dense_range):
            dmin = _warp_min_i32(sRed[6 * PW + rl_w])
            dmax = _warp_max_i32(sRed[7 * PW + rl_w])
        wbase = Int32(0)
        NW = Int32(0)
        if (jmax >= jmin) & (nact > 0):
            if const_expr(uw <= NARROW_UW):
                NW = (jmax >> 8) + Int32(1)
            else:
                wbase = jmin >> 8
                NW = (jmax >> 8) - wbase + Int32(1)
        fits = NW <= Int32(uw)
        pg = False
        pbase = Int32(0)
        pgovf = Int32(0)
        if const_expr(uw >= PAGED_MIN_UW):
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
                            cnt = sRowC[rl] & Int32(0xFFFFF)
                            gw = bN64 + i - ws0
                            wj_r = cute.make_tensor(
                                mWJ.iterator + gw * slot, cute.make_layout(slot)
                            )
                            for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                                k = kb * 32 + lane
                                if k < cnt:
                                    j = wj_r[k]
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
        if const_expr(not (uw <= NARROW_UW)):
            for it in cutlass.range((NW + PT - 1) // PT, unroll=1):
                wr = it * PT + tidx
                if wr < NW:
                    sBits[wr] = Int32(0)
            cute.arch.barrier()
            for rr in cutlass.range(RPW, unroll=1):
                rl = rr * PW + wid
                i = r0 + rl
                if i < nact:
                    cnt = sRowC[rl] & Int32(0xFFFFF)
                    gw = bN64 + i - ws0
                    wj_r = cute.make_tensor(mWJ.iterator + gw * slot, cute.make_layout(slot))
                    if fits:
                        for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                            k = kb * 32 + lane
                            if k < cnt:
                                j = wj_r[k]
                                cute.arch.atomic_or(
                                    sBits.iterator + _widx(j, pg, wbase, pbase, sPs),
                                    Int32(1) << ((j >> 3) & Int32(31)),
                                )
            cute.arch.barrier()
        per = (NW + PT - 1) // PT
        w0 = tidx * per
        tot = Int32(0)
        for e in cutlass.range(per, unroll=1):
            w = w0 + e
            if w < NW:
                tot = tot + cute.arch.popc(sBits[w])
        incl = _warp_incl_scan(tot, lane)
        if lane == 31:
            sRed[5 * PW + wid] = incl
        cute.arch.barrier()
        vv_l = Int32(0)
        if lane < Int32(PW):
            vv_l = sRed[5 * PW + lane]
        incl_l = _warp_incl_scan(vv_l, lane)
        U = cute.arch.shuffle_sync(incl_l, 31)
        wsum = cute.arch.shuffle_sync(incl_l, wid) - cute.arch.shuffle_sync(vv_l, wid)
        U = U * CW
        umode = fits & (U <= Int32(UCAP * CW))
        run_ = wsum + incl - tot
        uc_r = cute.make_tensor(mUC.iterator + tile64 * UCAP, cute.make_layout(UCAP))
        for e in cutlass.range(per, unroll=1):
            w = w0 + e
            if w < NW:
                bits = sBits[w]
                if umode & (bits != Int32(0)):
                    sPre[w] = run_.to(Int16)
                    for bt in cutlass.range_constexpr(32):
                        if ((bits >> bt) & Int32(1)) != Int32(0):
                            uc_r[run_ + cute.arch.popc(bits & Int32((1 << bt) - 1))] = (
                                _group_of(w, pg, wbase, sPgInv) + bt
                            )
                run_ = run_ + cute.arch.popc(bits)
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
            if smax >= smin:
                jl = Int32(0)
                jh = Nc - 1
            jld = jl
            jhd = jh
            if const_expr(dense_range):
                jld = BIG
                jhd = Int32(-1)
                if dmax >= dmin:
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
            rl = rr * PW + wid
            i = r0 + rl
            if i < nact:
                g64 = bN64 + i
                rc = sRowC[rl]
                cnt = rc & Int32(0xFFFFF)
                mono = rc >> 24
                srt = Int32(0)
                if umode & (mono != 0) & (U <= Int32(TMAX * TN)):
                    srt = Int32(1)
                nhist = ((U + Int32(TN - 1)) // TN) if srt != 0 else Int32(0)
                gw = g64 - ws0
                wj_r = cute.make_tensor(mWJ.iterator + gw * slot, cute.make_layout(slot))
                wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
                jq0 = Int32(0)
                jq1 = Int32(0)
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
                        if kb == 1:
                            j = jq1
                        if kb > 1:
                            j = wj_r[k]
                        up = j
                        if umode:
                            wd_ = _widx(j, pg, wbase, pbase, sPs)
                            bt_ = (j >> 3) & Int32(31)
                            up = (
                                sPre[wd_].to(Int32)
                                + cute.arch.popc(sBits[wd_] & ((Int32(1) << bt_) - Int32(1)))
                            ) * CW + (j & Int32(CW - 1))
                        wu_r[k] = up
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
        for it in cutlass.range((nchk + PT - 1) // PT, unroll=1):
            u = it * PT + tidx
            if u < nchk:
                sCm[u] = Int32(0)
        cute.arch.barrier()
        for rr in cutlass.range(RPW, unroll=1):
            rl = rr * PW + wid
            i = r0 + rl
            if (i < nact) & cfit:
                cnt = sRowC[rl] & Int32(0xFFFFF)
                gw = bN64 + i - ws0
                wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
                for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                    k = kb * 32 + lane
                    if k < cnt:
                        up = wu_r[k]
                        cute.arch.atomic_or(sCm.iterator + (up >> 5), Int32(1) << (up & Int32(31)))
        cute.arch.barrier()
        per2 = (nchk + PT - 1) // PT
        c0 = tidx * per2
        tot2 = Int32(0)
        for e in cutlass.range(per2, unroll=1):
            c = c0 + e
            if c < nchk:
                tot2 = tot2 + cute.arch.popc(sCm[c])
        incl2 = _warp_incl_scan(tot2, lane)
        if lane == 31:
            sRed[5 * PW + wid] = incl2
        cute.arch.barrier()
        vv2_l = Int32(0)
        if lane < Int32(PW):
            vv2_l = sRed[5 * PW + lane]
        incl2_l = _warp_incl_scan(vv2_l, lane)
        Ucq = cute.arch.shuffle_sync(incl2_l, 31)
        wsum2 = cute.arch.shuffle_sync(incl2_l, wid) - cute.arch.shuffle_sync(vv2_l, wid)
        run2 = wsum2 + incl2 - tot2
        ucc_r = cute.make_tensor(mUCC.iterator + tile64 * UCCAP, cute.make_layout(UCCAP))
        for e in cutlass.range(per2, unroll=1):
            c = c0 + e
            if c < nchk:
                bits2 = sCm[c]
                sCpre[c] = run2
                if run2 < Int32(UCCAP):
                    for bt in cutlass.range_constexpr(32):
                        if ((bits2 >> bt) & Int32(1)) != Int32(0):
                            pos2 = run2 + cute.arch.popc(bits2 & Int32((1 << bt) - 1))
                            if pos2 < Int32(UCCAP):
                                ucc_r[pos2] = uc_r[c * CPS + (bt // CW)] * CW + Int32(bt % CW)
                run2 = run2 + cute.arch.popc(bits2)
        if tidx == 0:
            ucv = Int32(-1)
            if cfit:
                ucv = Ucq
            mTI[tile64 * TI_W + 8] = ucv
        cute.arch.barrier()
        for rr in cutlass.range(RPW, unroll=1):
            rl = rr * PW + wid
            i = r0 + rl
            if (i < nact) & cfit:
                cnt = sRowC[rl] & Int32(0xFFFFF)
                gw = bN64 + i - ws0
                wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
                wj_r = cute.make_tensor(mWJ.iterator + gw * slot, cute.make_layout(slot))
                if const_expr(segok):
                    half_c = (Ucq + Int32(1)) >> 1
                    nlo = Int32(0)
                    for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                        k = kb * 32 + lane
                        cpos = Int32(0x7FFFFFFF)
                        if k < cnt:
                            up = wu_r[k]
                            rch = up >> 5
                            cpos = sCpre[rch] + cute.arch.popc(
                                sCm[rch] & ((Int32(1) << (up & Int32(31))) - Int32(1))
                            )
                            wj_r[k] = cpos
                        below = cute.arch.vote_ballot_sync(cpos < half_c)
                        if lane == 0:
                            nlo = nlo + cute.arch.popc(below)
                    if (lane == 0) & (cnt <= Int32(511)):
                        mCnt[bN64 + i] = mCnt[bN64 + i] | (nlo << 22)
                else:
                    for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                        k = kb * 32 + lane
                        if k < cnt:
                            up = wu_r[k]
                            rch = up >> 5
                            wj_r[k] = sCpre[rch] + cute.arch.popc(
                                sCm[rch] & ((Int32(1) << (up & Int32(31))) - Int32(1))
                            )


WORD_SHIFT = 8
PG_WORDS = 128
PAGED_MIN_UW = UW_P
PG_SHIFT = WORD_SHIFT + 7
PG_MAX = 1024
PGB_WORDS = PG_MAX // 32
PGW_PER_LANE = PGB_WORDS // 32
PG_BASE_G = PG_SHIFT - 3


@cute.jit
def _widx(j: Int32, pg: Boolean, wbase: Int32, pbase: Int32, sPs: cute.Tensor) -> Int32:
    w = (j >> WORD_SHIFT) - wbase
    if pg:
        w = sPs[(j >> PG_SHIFT) - pbase].to(Int32) * Int32(PG_WORDS) + (
            (j >> WORD_SHIFT) & Int32(PG_WORDS - 1)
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
    Cin: Int32,
    pw: cutlass.Constexpr[int],
    dense_range: cutlass.Constexpr[bool],
    uw: cutlass.Constexpr[int],
    segok: cutlass.Constexpr[bool],
):
    bidx, _, _ = cute.arch.block_idx()
    _prep_body(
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
        N,
        NQT,
        far,
        qt0,
        nqc,
        ws0,
        Nc,
        g0,
        slot,
        mode,
        Cin,
        bidx,
        pw,
        dense_range,
        uw,
        segok,
    )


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
    wid = tidx // 32
    lane = tidx % 32
    cute.arch.griddepcontrol_launch_dependents()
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
            if mAmask[bC0 + jc_] != 0:
                for e in cutlass.range_constexpr(3):
                    pv = mPos[(bC0 + jc_) * 3 + e]
                    bbc[e] = pv
                    bbc[3 + e] = pv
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
    if ir < N:
        hm_r = cute.make_tensor(mHm.iterator + (bN64 + ir) * H_, cute.make_layout(H_))
        for hh in cutlass.range_constexpr(H_):
            if hm_r[hh] != Float32(0.0):
                if const_expr(hh < 32):
                    rmask = rmask | Int32(_vh_bit(hh))
                else:
                    rmask1 = rmask1 | Int32(_vh_bit(hh - 32))
        if (mAmask[bC64 + ir] != 0) & (mSid[bC64 + ir] >= 0):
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
        if mAmask[bC64 + i] != 0:
            for e in cutlass.range_constexpr(3):
                pv = mPos[(bC64 + i) * 3 + e]
                bbv[e] = pv
                bbv[3 + e] = pv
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
    i = N
    if pidx < nloc:
        i = r0 + sOrd[pidx]
    return i


G4_CFGS = ((2, 8, 160, 2), (1, 16, 304, 1), (2, 16, 384, 1))
if not (all(c[0] * c[2] <= UCCAP for c in G4_CFGS)):
    raise AssertionError(
        "the gate stages at most gh * gcap rows of the per-tile UCCAP list ``ucc``"
    )
GATE_OWN = True
_G4SEL = 0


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
    gbw: cutlass.Constexpr[int],
    gh: cutlass.Constexpr[int],
    gcap: cutlass.Constexpr[int],
    staged: cutlass.Constexpr,
    gqh: cutlass.Constexpr[int],
    hq: Int32,
    soft_knee: cutlass.Constexpr,
    segm: cutlass.Constexpr,
    sgi: Int32,
    pos0: Int32,
    own_t: cutlass.Constexpr[bool] = False,
    pair_off: cutlass.Constexpr[int] = 0,
    bmr=None,
):
    cnt_b = cute.make_tensor(mCnt.iterator + bN64, cute.make_layout(N))
    sr = lane // 8
    sl = lane % 8
    (sl & Int32(1)) != Int32(0)
    (sl & Int32(2)) != Int32(0)
    (sl >> 2) & Int32(1)
    ngl = (nloc + 3) // 4
    if const_expr(own_t):
        sPair = cute.make_tensor(sGk.iterator + pair_off, cute.make_layout(32 * gcap))
    gsl = (sl >> 2) & Int32(1)
    gsr = sl & Int32(3)
    gsel = gsl != Int32(0)
    gcen = sw * (Float32(0.5) + gsr.to(Float32))
    gcen4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    if const_expr(gh == 1 and GATE_OWN and own_t):
        for t in cutlass.range_constexpr(4):
            ct = Float32(0.5) + (gsr ^ Int32(t)).to(Float32)
            gcen4[t] = cute.arch.mul_packed_f32x2((sw, sw), (ct, ct))[0]
    goffs = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    goffg = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    for s in cutlass.range_constexpr(4):
        gq_ = Int32(s) ^ gsl
        goffg[s] = 16 * gsr + 4 * gq_
        goffs[s] = 16 * gsr + 4 * ((gq_ + gsr) & Int32(3))
    gqr = cute.make_rmem_tensor(
        cute.make_layout(64 if (gh == 1 and GATE_OWN and own_t) else 16 * gh), Float32
    )
    kf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    yq = cute.make_rmem_tensor(cute.make_layout(16), Float32)
    cute.make_rmem_tensor(cute.make_layout(4), Float32)
    acc = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    lwv = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    wv = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    cw = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    sv = cute.make_rmem_tensor(cute.make_layout(gh), Float32)
    ngw = (ngl + gbw - 1) // gbw
    i_n = _gate_bf_row(sOrd, Int32(0), wid, sr, nloc, r0, N, gbw)
    ic_n = i_n
    if i_n >= N:
        ic_n = r0
    gi_n = bN64 + ic_n - ws0
    craw_n = cnt_b[ic_n]
    cn_n = craw_n & Int32(0xFFFFF)
    kb_n = Int32(0)
    if const_expr(segm):
        if sgi != Int32(0):
            kb_n = (craw_n >> 22) & Int32(0x1F8)
    sl_n = cute.math.min(kb_n + sl, cute.math.max(cn_n - 1, Int32(0)))
    jn_n = Int32(0)
    xn_n = Float32(0.0)
    rvn_n = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    rvn_n.fill(0.0)
    if cn_n > Int32(0):
        jn_n = mWU[gi_n * slot + sl_n]
        xn_n = mWX[gi_n * slot + sl_n]
        rvn_n.store(
            cute.make_tensor(
                mWD.iterator + cute.assume((gi_n * slot + sl_n) * 4, divby=4), cute.make_layout(4)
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
            i_n = _gate_bf_row(sOrd, gg + 1, wid, sr, nloc, r0, N, gbw)
            ic_n = i_n
            if i_n >= N:
                ic_n = r0
            gi_n = bN64 + ic_n - ws0
            craw_n = cnt_b[ic_n]
            cn_n = craw_n & Int32(0xFFFFF)
            kb_n = Int32(0)
            if const_expr(segm):
                if sgi != Int32(0):
                    kb_n = (craw_n >> 22) & Int32(0x1F8)
            sl_n = cute.math.min(kb_n + sl, cute.math.max(cn_n - 1, Int32(0)))
            if cn_n > Int32(0):
                jn_n = mWU[gi_n * slot + sl_n]
                xn_n = mWX[gi_n * slot + sl_n]
                rvn_n.store(
                    cute.make_tensor(
                        mWD.iterator + cute.assume((gi_n * slot + sl_n) * 4, divby=4),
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
        slo = Int32(0)
        shi = cnt
        kbeg = Int32(0)
        if const_expr(segm):
            ks = Int32(0)
            if i < N:
                ks = (craw >> 22) & Int32(0x1FF)
            if sgi == Int32(0):
                shi = ks
            else:
                slo = ks
                kbeg = ks & Int32(0x1F8)
        npass = _warp_max_i32((shi - kbeg + 7) // 8)
        gq4 = cute.make_tensor(
            sGq.iterator + cute.assume(ilc * (gqh * NB_) + hq * NB_, divby=NB_),
            cute.make_layout(gh * NB_),
        )
        if const_expr(gh == 1 and GATE_OWN and own_t):
            for t in cutlass.range_constexpr(4):
                rt = gsr ^ Int32(t)
                for s in cutlass.range_constexpr(4):
                    gqw = cute.make_tensor(
                        gq4.iterator + cute.assume(16 * rt + 4 * (Int32(s) ^ gsl), divby=4),
                        cute.make_layout(4),
                    )
                    cute.make_tensor(gqr.iterator + (16 * t + 4 * s), cute.make_layout(4)).store(
                        gqw.load()
                    )
        else:
            for hp in cutlass.range_constexpr(gh):
                for s in cutlass.range_constexpr(4):
                    gqw = cute.make_tensor(
                        gq4.iterator + cute.assume(hp * NB_ + goffg[s], divby=4),
                        cute.make_layout(4),
                    )
                    cute.make_tensor(gqr.iterator + (hp * 16 + 4 * s), cute.make_layout(4)).store(
                        gqw.load()
                    )
        wj_r = cute.make_tensor(mWU.iterator + gi * slot, cute.make_layout(slot))
        wx_r = cute.make_tensor(mWX.iterator + gi * slot, cute.make_layout(slot))
        wd_r = cute.make_tensor(
            mWD.iterator + cute.assume(gi * (slot * 4), divby=4),
            cute.make_layout((4, slot), stride=(1, 4)),
        )
        lwb = gi * (slot * HL_) + Int64(h0) * Int64(slot)
        cj = Int32(-1)
        if const_expr(segm):
            if kbeg > Int32(0):
                cj = wj_r[kbeg - 1]
        cw.fill(0.0)
        cm_hx = Int64(cute.size(mWX)) // Int64(2)
        cm_hp = Int64(cute.size(mWLW))
        tkr = cute.make_rmem_tensor(cute.make_layout(1), Float32)
        tsr = cute.make_rmem_tensor(cute.make_layout(1), Float32)
        cmT = cute.make_rmem_tensor(cute.make_layout(1), Float32)
        cmT.fill(0.0)
        cm_write = h0 == Int32(0)
        cm_row = gi * slot
        if const_expr(own_t):
            cm_write = Boolean(True)
            cm_row = lwb
        wxt_g = cute.make_tensor(mWX.iterator + (cm_hx + gi * slot), cute.make_layout(slot))
        for p in cutlass.range(npass, unroll=1):
            k = 8 * p + sl
            if const_expr(segm):
                k = kbeg + 8 * p + sl
            j = jn
            xlog = xn
            tkr[0] = Float32(0.0)
            if k < cnt:
                tkr[0] = wxt_g[k]
            rv = rvn.load()
            if k + 8 < cnt:
                jn = wj_r[k + 8]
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
            wv.fill(0.0)
            lwv.fill(0.0)
            vk = k < cnt
            if const_expr(segm):
                vk = (k >= slo) & (k < shi)
            d_o = rv[3]
            rdd = cute.arch.rcp_approx(cute.arch.fmax(d_o, Float32(1e-6)))
            ux_o = -rv[0] * rdd
            uy_o = -rv[1] * rdd
            uz_o = -rv[2] * rdd
            jo = Int32(0)
            if vk:
                jo = j
                if const_expr(segm):
                    jo = j - pos0
                if const_expr(not staged):
                    if U >= 0:
                        jo = uc_r[j >> 3] * CW + (j & Int32(CW - 1))
            else:
                ux_o = Float32(0.0)
                uy_o = Float32(0.0)
                uz_o = Float32(0.0)
                d_o = Float32(0.0)
            acc.fill(0.0)
            if const_expr(gh == 1 and GATE_OWN and own_t):
                x2 = ux_o * ux_o
                y2 = uy_o * uy_o
                z2 = uz_o * uz_o
                sh = (
                    Float32(1.0),
                    ux_o,
                    uy_o,
                    uz_o,
                    ux_o * uy_o,
                    uy_o * uz_o,
                    Float32(2.0) * z2 - x2 - y2,
                    ux_o * uz_o,
                    x2 - y2,
                    uy_o * (Float32(3.0) * x2 - y2),
                    ux_o * uy_o * uz_o,
                    uy_o * (Float32(4.0) * z2 - x2 - y2),
                    uz_o * (Float32(2.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2),
                    ux_o * (Float32(4.0) * z2 - x2 - y2),
                    uz_o * (x2 - y2),
                    ux_o * (x2 - Float32(3.0) * y2),
                )
                for s in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(4):
                        yq[4 * s + e] = _sel(gsel, sh[4 * (s ^ 1) + e], sh[4 * s + e])
                vt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for t in cutlass.range_constexpr(4):
                    rt = gsr ^ Int32(t)
                    zr = (d_o - gcen4[t]) * sinv
                    shv = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, fastmath=True)
                    px = Float32(0.0)
                    py = Float32(0.0)
                    if const_expr(staged):
                        krow = jo * NB_
                    else:
                        krow64 = gk_b0 + Int64(jo) * gk_sN
                    for s in cutlass.range_constexpr(4):
                        gq_ = Int32(s) ^ gsl
                        if const_expr(staged):
                            kw = cute.make_tensor(
                                sGk.iterator
                                + cute.assume(
                                    krow + 16 * rt + 4 * ((gq_ + rt) & Int32(3)), divby=4
                                ),
                                cute.make_layout(4),
                            )
                        else:
                            kw = cute.make_tensor(
                                mGk.iterator
                                + cute.assume(krow64 + Int64(16 * rt + 4 * gq_), divby=4),
                                cute.make_layout(4),
                            )
                        kf.store(kw.load())
                        for e in cutlass.range_constexpr(2):
                            tl, th = cute.arch.mul_packed_f32x2(
                                (gqr[16 * t + 4 * s + 2 * e], gqr[16 * t + 4 * s + 2 * e + 1]),
                                (kf[2 * e], kf[2 * e + 1]),
                            )
                            px, py = cute.arch.fma_packed_f32x2(
                                (tl, th), (yq[4 * s + 2 * e], yq[4 * s + 2 * e + 1]), (px, py)
                            )
                    pq = px + py
                    vt[t] = cute.arch.mul_packed_f32x2((pq, pq), (shv, shv))[0]
                acc[0] = (vt[0] + vt[1]) + (vt[2] + vt[3])
            else:
                acc.fill(0.0)
                for i4 in cutlass.range_constexpr(4):
                    srcl = (lane & Int32(-4)) | Int32(i4)
                    jq = cute.arch.shuffle_sync(jo, srcl)
                    ux = cute.arch.shuffle_sync(ux_o, srcl)
                    uy = cute.arch.shuffle_sync(uy_o, srcl)
                    uz = cute.arch.shuffle_sync(uz_o, srcl)
                    dq = cute.arch.shuffle_sync(d_o, srcl)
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
                    for s in cutlass.range_constexpr(4):
                        for e in cutlass.range_constexpr(4):
                            yq[4 * s + e] = _sel(gsel, sh[4 * (s ^ 1) + e], sh[4 * s + e])
                    zr = (dq - gcen) * sinv
                    shv = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, fastmath=True)
                    for hp in cutlass.range_constexpr(gh):
                        px = Float32(0.0)
                        py = Float32(0.0)
                        if const_expr(staged):
                            krow = jq * NB_ + hp * (gcap * NB_)
                        else:
                            krow64 = gk_b0 + Int64(jq) * gk_sN + Int64(hp) * gk_sH
                        for s in cutlass.range_constexpr(4):
                            if const_expr(staged):
                                kw = cute.make_tensor(
                                    sGk.iterator + cute.assume(krow + goffs[s], divby=4),
                                    cute.make_layout(4),
                                )
                            else:
                                kw = cute.make_tensor(
                                    mGk.iterator + cute.assume(krow64 + Int64(goffg[s]), divby=4),
                                    cute.make_layout(4),
                                )
                            kf.store(kw.load())
                            for e in cutlass.range_constexpr(2):
                                tl, th = cute.arch.mul_packed_f32x2(
                                    (
                                        gqr[hp * 16 + 4 * s + 2 * e],
                                        gqr[hp * 16 + 4 * s + 2 * e + 1],
                                    ),
                                    (kf[2 * e], kf[2 * e + 1]),
                                )
                                px, py = cute.arch.fma_packed_f32x2(
                                    (tl, th), (yq[4 * s + 2 * e], yq[4 * s + 2 * e + 1]), (px, py)
                                )
                        vg = (px + py) * shv
                        vg = vg + cute.arch.shuffle_sync_bfly(vg, offset=1)
                        vg = vg + cute.arch.shuffle_sync_bfly(vg, offset=2)
                        if gsr == Int32(i4):
                            acc[hp] = vg
            for hp in cutlass.range_constexpr(gh):
                aa = cute.arch.fmax(acc[hp], -acc[hp])
                soft_sat = cute.arch.vote_any_sync(vk & (aa > Float32(RAD_CLAMP_SOFT_KNEE)))
                if vk:
                    sgate = acc[hp]
                    if soft_sat:
                        sgate = gate_soft(acc[hp])
                    lw = xlog + tkr[0] * sgate
                    mWLW[lwb + Int64(hp * slot + k)] = lw
                    lwv[hp] = lw
                    if not single:
                        wv[hp] = cute.math.exp2(lw * Float32(LOG2E), fastmath=True)
            if single:
                if vk:
                    for hp in cutlass.range_constexpr(gh):
                        if const_expr(own_t):
                            if nmono == Int32(0):
                                sPair[il * gcap + (j ^ ((il & Int32(3)) * Int32(8)))] = lwv[
                                    hp
                                ] * Float32(LOG2E)
                                sPair[
                                    16 * gcap + il * gcap + (j ^ ((il & Int32(3)) * Int32(8)))
                                ] = tkr[0]
                                if const_expr(bmr is not None):
                                    bmr[0] = bmr[0] | (Int32(1) << (j >> 5))
                        else:
                            mWLP[lwb + Int64(hp * slot + k)] = lwv[hp] * Float32(LOG2E)
                    if const_expr(not own_t):
                        if cm_write:
                            mWLP[cm_hp + cm_row + Int64(k)] = tkr[0]
                cw.fill(0.0)
                cmT[0] = Float32(0.0)
            else:
                hd = hd0
                tsr[0] = Float32(0.0)
                if cm_write:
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
                    tsr[0] = tsc
                    cmT[0] = cute.arch.shuffle_sync(tsc, (lane // 8) * 8 + 7)
                for hp in cutlass.range_constexpr(gh):
                    sv[hp] = wv[hp]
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
                    if vk:
                        lp = Float32(float("nan"))
                        if rend:
                            lp = cute.math.log2(sv[hp], fastmath=True)
                        if gsingle:
                            lp = lwv[hp] * Float32(LOG2E)
                        if const_expr(own_t):
                            if (nmono == Int32(0)) & (lp == lp):
                                sPair[il * gcap + (j ^ ((il & Int32(3)) * Int32(8)))] = lp
                                sPair[
                                    16 * gcap + il * gcap + (j ^ ((il & Int32(3)) * Int32(8)))
                                ] = tsr[0]
                                if const_expr(bmr is not None):
                                    bmr[0] = bmr[0] | (Int32(1) << (j >> 5))
                        else:
                            mWLP[lwb + Int64(hp * slot + k)] = lp
                    cw[hp] = cute.arch.shuffle_sync(sv[hp], (lane // 8) * 8 + 7)
                if const_expr(not own_t):
                    if vk & cm_write:
                        mWLP[cm_hp + cm_row + Int64(k)] = tsr[0]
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
                        if cm_write:
                            tsr[0] = cute.arch.fmax(tsr[0], wxt_g[k2])
                        for hp in cutlass.range_constexpr(gh):
                            sv[hp] = sv[hp] + cute.math.exp2(
                                mWLW[lwb + Int64(hp * slot + k2)] * Float32(LOG2E), fastmath=True
                            )
                for hp in cutlass.range_constexpr(gh):
                    lp = Float32(float("nan"))
                    if first != 0:
                        lp = cute.math.log2(sv[hp], fastmath=True)
                    if const_expr(own_t):
                        if first != Int32(0):
                            sPair[il * gcap + (jk ^ ((il & Int32(3)) * Int32(8)))] = lp
                            sPair[16 * gcap + il * gcap + (jk ^ ((il & Int32(3)) * Int32(8)))] = (
                                tsr[0]
                            )
                            if const_expr(bmr is not None):
                                bmr[0] = bmr[0] | (Int32(1) << (jk >> 5))
                    else:
                        mWLP[lwb + Int64(hp * slot + k)] = lp
                if const_expr(not own_t):
                    if cm_write:
                        mWLP[cm_hp + cm_row + Int64(k)] = tsr[0]


@cute.kernel
def _gate_native_hn_kernel(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mCnt: cute.Tensor,
    mWD: cute.Tensor,
    mWX: cute.Tensor,
    mWLW: cute.Tensor,
    mWLP: cute.Tensor,
    mWJ: cute.Tensor,
    mUC: cute.Tensor,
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
    ws0: Int64,
    slot: Int32,
    Nc: Int32,
    gh: cutlass.Constexpr[int],
    gbw: cutlass.Constexpr[int],
    gcap: cutlass.Constexpr[int],
    soft_knee: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    b0, b1, _ = cute.arch.block_idx()
    bx, hg = b0, b1
    if hfast != 0:
        bx, hg = b1, b0
    tl = qt0 + bx
    b = tl // NQT
    qt = tl - b * NQT
    r0 = qt * TM
    h0 = hg * gh
    nloc = cute.math.max(cute.math.min(Int32(TM), N - r0), Int32(0))
    wid, lane = tidx // 32, tidx % 32
    nthr = 32 * gbw
    bN64 = Int64(b) * Int64(N)
    gq_b0 = Int64(b) * gq_sP + Int64(h0) * gq_sH
    gk_b0 = Int64(b) * gk_sP + Int64(h0) * gk_sH
    atom_g2s = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float32, num_bits_per_copy=128
    )
    smem = cutlass.utils.SmemAllocator()
    sGkq = smem.allocate_tensor(
        Float32, cute.make_layout((gh * gcap + TM * gh) * NB_), byte_alignment=128
    )
    sGk = cute.make_tensor(sGkq.iterator, cute.make_layout(gh * gcap * NB_))
    sGq = cute.make_tensor(sGkq.iterator + gh * gcap * NB_, cute.make_layout(TM * gh * NB_))
    sOrd = smem.allocate_tensor(Int32, cute.make_layout(TM), byte_alignment=16)
    if tidx < TM:
        sOrd[tidx] = tidx
    if nloc > Int32(0):
        for it in cutlass.range((TM * gh * 16 + nthr - 1) // nthr, unroll=2):
            c = it * nthr + tidx
            rl = c // (gh * 16)
            rem = c - rl * (gh * 16)
            hp, q = rem // 16, rem % 16
            if rl < Int32(TM):
                rq = cute.math.min(rl, nloc - Int32(1))
                srcq = cute.make_tensor(
                    mGq.iterator
                    + cute.assume(
                        gq_b0 + Int64(hp) * gq_sH + Int64(r0 + rq) * gq_sN + Int64(q * 4), divby=4
                    ),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                dstq = cute.make_tensor(
                    sGq.iterator + cute.assume(c * 4, divby=4),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                cute.copy(atom_g2s, srcq, dstq)
        for it in cutlass.range((gcap * gh * 16 + nthr - 1) // nthr, unroll=1):
            c = it * nthr + tidx
            j = c // (gh * 16)
            rem = c - j * (gh * 16)
            hp, q = rem // 16, rem % 16
            if j < Nc:
                srck = cute.make_tensor(
                    mGk.iterator
                    + cute.assume(
                        gk_b0 + Int64(hp) * gk_sH + Int64(j) * gk_sN + Int64(q * 4), divby=4
                    ),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                qz = (q & Int32(12)) | (((q & Int32(3)) + (q >> 2)) & Int32(3))
                dstk = cute.make_tensor(
                    sGk.iterator + cute.assume((hp * gcap + j) * NB_ + qz * 4, divby=4),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                cute.copy(atom_g2s, srck, dstk)
    cute.arch.cp_async_commit_group()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()
    if nloc > Int32(0):
        uc_r = cute.make_tensor(mUC.iterator, cute.make_layout(1))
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
            nloc,
            h0,
            bN64,
            gk_b0,
            gk_sH,
            gk_sN,
            Int32(-1),
            sw,
            sinv,
            wid,
            lane,
            ws0,
            slot,
            gbw,
            gh,
            gcap,
            True,
            gh,
            Int32(0),
            soft_knee,
            False,
            Int32(0),
            Int32(0),
        )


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
    soft_knee: cutlass.Constexpr,
    segok: cutlass.Constexpr[bool],
    prest: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    b0, b1, _ = cute.arch.block_idx()
    bx = b0
    hg = b1
    if hfast != 0:
        bx = b1
        hg = b0
    tl = qt0 + bx
    b = tl // NQT
    qt = tl - b * NQT
    r0 = qt * TM
    h0 = hg * gh
    wid = tidx // 32
    lane = tidx % 32
    nthr = 32 * gbw
    atom_g2s = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float32, num_bits_per_copy=128
    )
    smem = cutlass.utils.SmemAllocator()
    sGkq = smem.allocate_tensor(
        Float32, cute.make_layout((gh * gcap + TM * gh) * NB_), byte_alignment=128
    )
    sGk = cute.make_tensor(sGkq.iterator, cute.make_layout(gh * gcap * NB_))
    sGq = cute.make_tensor(sGkq.iterator + gh * gcap * NB_, cute.make_layout(TM * gh * NB_))
    reuse_gq = const_expr(gh == 2 and gcap == 160)
    bigcap = gh * gcap + (32 * (gh - 1) if reuse_gq else 0)
    sGqb = cute.make_tensor(sGkq.iterator + bigcap * NB_, cute.make_layout(TM * NB_))
    sGkA = sGk
    if const_expr(prest):
        sGkA = smem.allocate_tensor(Float32, cute.make_layout(gh * gcap * NB_), byte_alignment=128)
    sHist = smem.allocate_tensor(Int32, cute.make_layout(GBK), byte_alignment=16)
    sOrd = smem.allocate_tensor(Int32, cute.make_layout(TM), byte_alignment=16)
    sAct = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)
    sNm = sAct
    if const_expr(segok):
        sNm = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)
    bN64 = Int64(b) * Int64(N)
    gq_b0 = Int64(b) * gq_sP + Int64(h0) * gq_sH
    gk_b0 = Int64(b) * gk_sP + Int64(h0) * gk_sH
    cnt_b = cute.make_tensor(mCnt.iterator + bN64, cute.make_layout(N))
    nloc = cute.math.max(cute.math.min(Int32(TM), N - r0), Int32(0))
    if tidx < GBK:
        sHist[tidx] = Int32(0)
    if const_expr(segok):
        if tidx == 0:
            sNm[0] = Int32(0)
    pre = Boolean(True)
    if mode != 0:
        pre = mTI[Int64(b * NQT + qt) * TI_W + 7] == mode
    if pre:
        for it in cutlass.range((TM * gh * 16 + nthr - 1) // nthr, unroll=2):
            c = it * nthr + tidx
            rl = c // (gh * 16)
            rem = c - rl * (gh * 16)
            hp = rem // 16
            q = rem - hp * 16
            if (rl < nloc) & pre:
                srcq = cute.make_tensor(
                    mGq.iterator
                    + cute.assume(
                        gq_b0 + Int64(hp) * gq_sH + Int64(r0 + rl) * gq_sN + Int64(q * 4), divby=4
                    ),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                dstq = cute.make_tensor(
                    sGq.iterator + cute.assume(c * 4, divby=4),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                cute.copy(atom_g2s, srcq, dstq)
        if const_expr(prest):
            for it in cutlass.range((gcap * gh * 16 + nthr - 1) // nthr, unroll=1):
                c = it * nthr + tidx
                jA = c // (gh * 16)
                remA = c - jA * (gh * 16)
                hpA = remA // 16
                qA = remA - hpA * 16
                if jA < Nc:
                    srcA = cute.make_tensor(
                        mGk.iterator
                        + cute.assume(
                            gk_b0 + Int64(hpA) * gk_sH + Int64(jA) * gk_sN + Int64(qA * 4), divby=4
                        ),
                        cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                    )
                    dstA = cute.make_tensor(
                        sGkA.iterator + cute.assume((hpA * gcap + jA) * NB_ + qA * 4, divby=4),
                        cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                    )
                    cute.copy(atom_g2s, srcA, dstA)
        cute.arch.cp_async_commit_group()
        if const_expr(not prest):
            if Nc <= Int32(PF_MAX_N):
                _l2_prefetch_rows(mGk, gk_b0, gk_sN, gk_sH, Nc, gh, 2, tidx, nthr)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        tile64 = Int64(b * NQT + qt)
        craw_s = Int32(0)
        if tidx < nloc:
            craw_s = cnt_b[r0 + tidx]
        U = mTI[tile64 * TI_W + 3]
        mine = mTI[tile64 * TI_W + 7] == mode
        Ucq = mTI[tile64 * TI_W + 8]
        ci_s = Int32(0)
        nm_s = Int32(0)
        if (tidx < nloc) & mine:
            ci_s = craw_s & Int32(0xFFFFF)
            if const_expr(segok):
                nm_s = (craw_s >> 21) & Int32(1)
        uc_r = cute.make_tensor(mUC.iterator + tile64 * UCAP, cute.make_layout(UCAP))
        ucc_r = cute.make_tensor(mUCC.iterator + tile64 * UCCAP, cute.make_layout(UCCAP))
        useu = (U >= 0) & (Ucq < 0)
        Us = Ucq
        if useu:
            Us = U
        staged = (Us >= 0) & (Us <= Int32(gcap)) & mine
        jrv = cute.make_rmem_tensor(cute.make_layout((gcap * gh * 16 + nthr - 1) // nthr), Int32)
        if staged:
            nchunk = Us * (gh * 16)
            if Us > 0:
                if useu:
                    for it in cutlass.range_constexpr((gcap * gh * 16 + nthr - 1) // nthr):
                        urv = cute.math.min((it * nthr + tidx) // (gh * 16), Us - 1)
                        jrv[it] = uc_r[urv >> 3]
                    for it in cutlass.range_constexpr((gcap * gh * 16 + nthr - 1) // nthr):
                        urv = cute.math.min((it * nthr + tidx) // (gh * 16), Us - 1)
                        jrv[it] = cute.math.min(jrv[it] * CW + (urv & Int32(CW - 1)), Nc - 1)
                else:
                    for it in cutlass.range_constexpr((gcap * gh * 16 + nthr - 1) // nthr):
                        urv = cute.math.min((it * nthr + tidx) // (gh * 16), Us - 1)
                        jrv[it] = ucc_r[urv]
            if const_expr(not prest):
                for it in cutlass.range_constexpr((gcap * gh * 16 + nthr - 1) // nthr):
                    c = it * nthr + tidx
                    if c < nchunk:
                        ur = c // (gh * 16)
                        rem = c - ur * (gh * 16)
                        hp = rem // 16
                        q = rem - hp * 16
                        jr = jrv[it]
                        srck = cute.make_tensor(
                            mGk.iterator
                            + cute.assume(
                                gk_b0 + Int64(hp) * gk_sH + Int64(jr) * gk_sN + Int64(q * 4),
                                divby=4,
                            ),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        qz = (q & Int32(12)) | (((q & Int32(3)) + (q >> 2)) & Int32(3))
                        dstk = cute.make_tensor(
                            sGk.iterator + cute.assume((hp * gcap + ur) * NB_ + qz * 4, divby=4),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        cute.copy(atom_g2s, srck, dstk)
        cute.arch.cp_async_commit_group()
        bk_s = Int32(GBK - 1) - cute.math.min(ci_s, Int32(GBK - 1))
        if const_expr(prest):
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if const_expr(prest):
            if staged:
                nchunkA = Us * (gh * 16)
                for it in cutlass.range_constexpr((gcap * gh * 16 + nthr - 1) // nthr):
                    c = it * nthr + tidx
                    if c < nchunkA:
                        ur = c // (gh * 16)
                        rem = c - ur * (gh * 16)
                        hp = rem // 16
                        q = rem - hp * 16
                        jr = jrv[it]
                        qz = (q & Int32(12)) | (((q & Int32(3)) + (q >> 2)) & Int32(3))
                        srcs = cute.make_tensor(
                            sGkA.iterator + cute.assume((hp * gcap + jr) * NB_ + q * 4, divby=4),
                            cute.make_layout(4),
                        )
                        dsts = cute.make_tensor(
                            sGk.iterator + cute.assume((hp * gcap + ur) * NB_ + qz * 4, divby=4),
                            cute.make_layout(4),
                        )
                        dsts.store(srcs.load())
        if (tidx < nloc) & (ci_s > 0):
            cute.arch.atomic_add(sHist.iterator + bk_s, Int32(1))
        if const_expr(segok):
            if nm_s != Int32(0):
                cute.arch.atomic_or(sNm.iterator, Int32(1))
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
            sOrd[pos] = tidx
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
                    gbw,
                    gh,
                    gcap,
                    True,
                    gh,
                    Int32(0),
                    soft_knee,
                    False,
                    Int32(0),
                    Int32(0),
                )
        big = (Us > Int32(gcap)) & (Us <= Int32(bigcap)) & mine
        segm = Boolean(False)
        if const_expr(segok and gh == 2):
            segm = (
                (Ucq >= Int32(0))
                & (Us > Int32(gcap))
                & (Us <= Int32(2 * gcap))
                & mine
                & (sNm[0] == Int32(0))
                & (slot <= Int32(511))
            )
        if segm:
            half = (Us + Int32(1)) >> 1
            for sg in cutlass.range_constexpr(2):
                pos0 = Int32(0)
                seglen = half
                if const_expr(sg == 1):
                    pos0 = half
                    seglen = Us - half
                nchs = seglen * (gh * 16)
                jrs = cute.make_rmem_tensor(
                    cute.make_layout((gcap * gh * 16 + nthr - 1) // nthr), Int32
                )
                for it in cutlass.range_constexpr((gcap * gh * 16 + nthr - 1) // nthr):
                    urs = cute.math.min(
                        (it * nthr + tidx) // (gh * 16), cute.math.max(seglen - 1, Int32(0))
                    )
                    jrs[it] = ucc_r[pos0 + urs]
                for it in cutlass.range_constexpr((gcap * gh * 16 + nthr - 1) // nthr):
                    c = it * nthr + tidx
                    if c < nchs:
                        ur = c // (gh * 16)
                        rem = c - ur * (gh * 16)
                        hp = rem // 16
                        q = rem - hp * 16
                        jr = jrs[it]
                        srck = cute.make_tensor(
                            mGk.iterator
                            + cute.assume(
                                gk_b0 + Int64(hp) * gk_sH + Int64(jr) * gk_sN + Int64(q * 4),
                                divby=4,
                            ),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        qz = (q & Int32(12)) | (((q & Int32(3)) + (q >> 2)) & Int32(3))
                        dstk = cute.make_tensor(
                            sGk.iterator + cute.assume((hp * gcap + ur) * NB_ + qz * 4, divby=4),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        cute.copy(atom_g2s, srck, dstk)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                if nactive > 0:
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
                        gbw,
                        gh,
                        gcap,
                        True,
                        gh,
                        Int32(0),
                        soft_knee,
                        True,
                        Int32(sg),
                        pos0,
                    )
                cute.arch.barrier()
        elif not staged:
            for hh in cutlass.range(gh, unroll=1):
                if big:
                    if const_expr(reuse_gq):
                        for it in cutlass.range_constexpr((TM * 16 + nthr - 1) // nthr):
                            c = it * nthr + tidx
                            rl = c // 16
                            qg = c - rl * 16
                            if rl < nloc:
                                srcq = cute.make_tensor(
                                    mGq.iterator
                                    + cute.assume(
                                        gq_b0
                                        + Int64(hh) * gq_sH
                                        + Int64(r0 + rl) * gq_sN
                                        + Int64(qg * 4),
                                        divby=4,
                                    ),
                                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                                )
                                dstq = cute.make_tensor(
                                    sGqb.iterator + cute.assume(c * 4, divby=4),
                                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                                )
                                cute.copy(atom_g2s, srcq, dstq)
                    nchunk1 = Us * 16
                    jrb = cute.make_rmem_tensor(
                        cute.make_layout((bigcap * 16 + nthr - 1) // nthr), Int32
                    )
                    for it in cutlass.range_constexpr((bigcap * 16 + nthr - 1) // nthr):
                        urb = cute.math.min(
                            (it * nthr + tidx) // 16, cute.math.max(Us - 1, Int32(0))
                        )
                        jcb = Int32(0)
                        if useu:
                            jcb = cute.math.min(uc_r[urb >> 3] * CW + (urb & Int32(CW - 1)), Nc - 1)
                        else:
                            jcb = ucc_r[urb]
                        jrb[it] = jcb
                    for it in cutlass.range_constexpr((bigcap * 16 + nthr - 1) // nthr):
                        c = it * nthr + tidx
                        if c < nchunk1:
                            ur = c // 16
                            q = c - ur * 16
                            jr = jrb[it]
                            srck = cute.make_tensor(
                                mGk.iterator
                                + cute.assume(
                                    gk_b0 + Int64(hh) * gk_sH + Int64(jr) * gk_sN + Int64(q * 4),
                                    divby=4,
                                ),
                                cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                            )
                            qz = (q & Int32(12)) | (((q & Int32(3)) + (q >> 2)) & Int32(3))
                            dstk = cute.make_tensor(
                                sGk.iterator + cute.assume((ur * 16 + qz) * 4, divby=4),
                                cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                            )
                            cute.copy(atom_g2s, srck, dstk)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                if nactive > 0:
                    if big:
                        if const_expr(reuse_gq):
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
                                sGqb,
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
                                gbw,
                                1,
                                bigcap,
                                True,
                                1,
                                Int32(0),
                                soft_knee,
                                False,
                                Int32(0),
                                Int32(0),
                            )
                        else:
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
                                gbw,
                                1,
                                bigcap,
                                True,
                                gh,
                                hh,
                                soft_knee,
                                False,
                                Int32(0),
                                Int32(0),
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
                            gbw,
                            1,
                            gh * gcap,
                            False,
                            gh,
                            hh,
                            soft_knee,
                            False,
                            Int32(0),
                            Int32(0),
                        )
                if big:
                    cute.arch.barrier()


@cute.jit
def _dense_bias2x2(
    pix: Float32,
    piy: Float32,
    piz: Float32,
    si: Int32,
    kx: cute.TensorSSA,
    ky: cute.TensorSSA,
    kz: cute.TensorSSA,
    ks: cute.TensorSSA,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
):
    m1 = Float32(-1.0)
    dx0, dx1 = cute.arch.fma_packed_f32x2((kx[0], kx[1]), (m1, m1), (pix, pix))
    dy0, dy1 = cute.arch.fma_packed_f32x2((ky[0], ky[1]), (m1, m1), (piy, piy))
    dz0, dz1 = cute.arch.fma_packed_f32x2((kz[0], kz[1]), (m1, m1), (piz, piz))
    d20, d21 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
    d20, d21 = cute.arch.fma_packed_f32x2((dy0, dy1), (dy0, dy1), (d20, d21))
    d20, d21 = cute.arch.fma_packed_f32x2((dz0, dz1), (dz0, dz1), (d20, d21))
    x20 = cute.arch.fmin(d20, Float32(1.0))
    x21 = cute.arch.fmin(d21, Float32(1.0))
    e0, e1 = cute.arch.mul_packed_f32x2(
        (cute.math.log2(x20, fastmath=True), cute.math.log2(x21, fastmath=True)), (ha1, ha1)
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
    b0 = b0 if ks[0] == si else ninf
    b1 = b1 if ks[1] == si else ninf
    return b0, b1


@cute.jit
def _dense_bias2x2_d2(
    pix: Float32,
    piy: Float32,
    piz: Float32,
    si: Int32,
    kx: cute.TensorSSA,
    ky: cute.TensorSSA,
    kz: cute.TensorSSA,
    ks: cute.TensorSSA,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
):
    """_dense_bias2x2 (bit-identical bias) plus the two squared scaled distances it is computed from."""
    m1 = Float32(-1.0)
    dx0, dx1 = cute.arch.fma_packed_f32x2((kx[0], kx[1]), (m1, m1), (pix, pix))
    dy0, dy1 = cute.arch.fma_packed_f32x2((ky[0], ky[1]), (m1, m1), (piy, piy))
    dz0, dz1 = cute.arch.fma_packed_f32x2((kz[0], kz[1]), (m1, m1), (piz, piz))
    d20, d21 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
    d20, d21 = cute.arch.fma_packed_f32x2((dy0, dy1), (dy0, dy1), (d20, d21))
    d20, d21 = cute.arch.fma_packed_f32x2((dz0, dz1), (dz0, dz1), (d20, d21))
    x20 = cute.arch.fmin(d20, Float32(1.0))
    x21 = cute.arch.fmin(d21, Float32(1.0))
    e0, e1 = cute.arch.mul_packed_f32x2(
        (cute.math.log2(x20, fastmath=True), cute.math.log2(x21, fastmath=True)), (ha1, ha1)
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
    b0 = b0 if ks[0] == si else ninf
    b1 = b1 if ks[1] == si else ninf
    return b0, b1, d20, d21


@cute.jit
def _cm_dense_t2(b0: Float32, b1: Float32, d20: Float32, d21: Float32, c1: Float32, dl: Float32):
    """The taper t(d) of two dense pairs from their (log2-unit) biases and squared SCALED distances d2 = (d / c1)^2: t(sqrt(d2) c1) on in-cutoff pairs, 0 on HARD / cross-sample pairs (whose score keeps the bias alone)."""
    hard = Float32(HARD * LOG2E)
    ninf = Float32(float("-inf"))
    t0 = Float32(0.0)
    t1 = Float32(0.0)
    if (b0 != hard) & (b0 > ninf):
        x0 = d20 * cute.math.rsqrt(d20, fastmath=True) if d20 > Float32(0.0) else Float32(0.0)
        t0 = cut_taper(x0 * c1, c1, dl)[0]
    if (b1 != hard) & (b1 > ninf):
        x1 = d21 * cute.math.rsqrt(d21, fastmath=True) if d21 > Float32(0.0) else Float32(0.0)
        t1 = cut_taper(x1 * c1, c1, dl)[0]
    return t0, t1


@cute.jit
def _cm_dense_t2r(b0: Float32, b1: Float32, d20: Float32, d21: Float32, c1: Float32, rdl: Float32):
    """_cm_dense_t2 with the taper width's reciprocal hoisted by the caller (rdl = rcp.approx(delta)): the same bits."""
    hard = Float32(HARD * LOG2E)
    ninf = Float32(float("-inf"))
    t0 = Float32(0.0)
    t1 = Float32(0.0)
    if (b0 != hard) & (b0 > ninf):
        x0 = d20 * cute.math.rsqrt(d20, fastmath=True) if d20 > Float32(0.0) else Float32(0.0)
        t0 = cut_taper_r(x0 * c1, c1, rdl)
    if (b1 != hard) & (b1 > ninf):
        x1 = d21 * cute.math.rsqrt(d21, fastmath=True) if d21 > Float32(0.0) else Float32(0.0)
        t1 = cut_taper_r(x1 * c1, c1, rdl)
    return t0, t1


@cute.jit
def cut_cap_l2_clamp(x2: Float32) -> Float32:
    """cut_cap_l2_out(x2), bit for bit, for a score outside the curved band (|x2| <= knee or |x| > _CM_FAR): the identity region lies below the far value (knee + width) log2(e) and the far region above it, so one clamp gives both."""
    yl = Float32(_CM_KNEE + _CM_W) * Float32(1.4426950408889634)
    return cute.arch.fmin(cute.arch.fmax(x2, -yl), yl)


@cute.jit
def _dense_bias2x2_fd2(
    d20: Float32,
    d21: Float32,
    si: Int32,
    ks: cute.TensorSSA,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
):
    """_dense_bias2x2_d2's bias from its two squared scaled distances (computed by _cm_pair_d2: the same bits)."""
    m1 = Float32(-1.0)
    x20 = cute.arch.fmin(d20, Float32(1.0))
    x21 = cute.arch.fmin(d21, Float32(1.0))
    e0, e1 = cute.arch.mul_packed_f32x2(
        (cute.math.log2(x20, fastmath=True), cute.math.log2(x21, fastmath=True)), (ha1, ha1)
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
    b0 = b0 if ks[0] == si else ninf
    b1 = b1 if ks[1] == si else ninf
    return b0, b1


@cute.jit
def _cm_pair_d2(
    pix: Float32,
    piy: Float32,
    piz: Float32,
    kx: cute.TensorSSA,
    ky: cute.TensorSSA,
    kz: cute.TensorSSA,
):
    """The two squared scaled distances, the same packed arithmetic as _dense_bias2x2."""
    m1 = Float32(-1.0)
    dx0, dx1 = cute.arch.fma_packed_f32x2((kx[0], kx[1]), (m1, m1), (pix, pix))
    dy0, dy1 = cute.arch.fma_packed_f32x2((ky[0], ky[1]), (m1, m1), (piy, piy))
    dz0, dz1 = cute.arch.fma_packed_f32x2((kz[0], kz[1]), (m1, m1), (piz, piz))
    d20, d21 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
    d20, d21 = cute.arch.fma_packed_f32x2((dy0, dy1), (dy0, dy1), (d20, d21))
    d20, d21 = cute.arch.fma_packed_f32x2((dz0, dz1), (dz0, dz1), (d20, d21))
    return d20, d21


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


@cute.jit
def _dk_bar(merged: cutlass.Constexpr[bool]):
    """The dense-key pass's CTA barrier: its 8 warps only (named barrier) when it shares a launch with the prep CTAs."""
    if const_expr(merged):
        cute.arch.barrier(barrier_id=1, number_of_threads=256)
    else:
        cute.arch.barrier()


@cute.jit
def _dkeys_body(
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
    bidx: Int32,
    fine_prune: cutlass.Constexpr[bool],
    DK_U: cutlass.Constexpr[int],
    merged: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    wid = tidx // 32
    lane = tidx % 32
    b = bidx // NQT
    qt = bidx - b * NQT
    r0 = qt * TM
    bN64 = Int64(b) * Int64(Nc)
    smem = cutlass.utils.SmemAllocator()
    sRows = smem.allocate_tensor(
        Float32, cute.make_layout((TM, 4), stride=(4, 1)), byte_alignment=16
    )
    sRowsI = cute.make_tensor(cute.recast_ptr(sRows.iterator, dtype=Int32), sRows.layout)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(16), byte_alignment=16)
    sCntA = smem.allocate_tensor(Int32, cute.make_layout(16), byte_alignment=16)
    sSub = smem.allocate_tensor(Int32, cute.make_layout(DK_SCH), byte_alignment=16)
    dense_live = Int32(0)
    jlo = Int32(0x3FFFFFFF)
    jhi = Int32(-1)
    if const_expr(merged):
        sLv = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
        sRbw = smem.allocate_tensor(Float32, cute.make_layout(2 * 8), byte_alignment=16)
        sTB = smem.allocate_tensor(Float32, cute.make_layout(DKB_MAX * 8), byte_alignment=16)
        dl = Int32(0)
        rre = Int32(0)
        rbv = cute.make_rmem_tensor(cute.make_layout(6), Float32)
        for e in cutlass.range_constexpr(3):
            rbv[e] = Float32(float("inf"))
            rbv[3 + e] = Float32(float("-inf"))
        if tidx < TM:
            ir = r0 + tidx
            if ir < N:
                gr = Int64(b) * Int64(N) + Int64(ir)
                for hh in cutlass.range_constexpr(HL_, H_):
                    if mHm[gr * H_ + hh] != Float32(0.0):
                        dl = Int32(1)
                gc = bN64 + Int64(g0 + ir)
                if mAmask[gc] != 0:
                    for e in cutlass.range_constexpr(3):
                        pv = mPos[gc * 3 + e]
                        rbv[e] = pv
                        rbv[3 + e] = pv
                    if mSid[gc] >= 0:
                        rre = Int32(1)
        dl = _warp_or_i32(dl)
        rre = _warp_or_i32(rre)
        for o in cutlass.range_constexpr(5):
            for e in cutlass.range_constexpr(3):
                rbv[e] = cute.arch.fmin(rbv[e], cute.arch.shuffle_sync_bfly(rbv[e], offset=1 << o))
                rbv[3 + e] = cute.arch.fmax(
                    rbv[3 + e], cute.arch.shuffle_sync_bfly(rbv[3 + e], offset=1 << o)
                )
        if (lane == 0) & (wid < TM // 32):
            sLv[wid] = dl | (rre << 1)
            for e in cutlass.range_constexpr(6):
                sRbw[wid * 8 + e] = rbv[e]
        NKTm = (Nc + 31) // 32
        for blk in cutlass.range(wid, NKTm, 8, unroll=1):
            bbc = cute.make_rmem_tensor(cute.make_layout(6), Float32)
            for e in cutlass.range_constexpr(3):
                bbc[e] = Float32(float("inf"))
                bbc[3 + e] = Float32(float("-inf"))
            jc_ = blk * 32 + lane
            if jc_ < Nc:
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
            if lane == 0:
                for e in cutlass.range_constexpr(6):
                    sTB[blk * 8 + e] = bbc[e]
                sTB[blk * 8 + 6] = Float32(0.0)
                sTB[blk * 8 + 7] = Float32(0.0)
        _dk_bar(merged)
        if tidx < 8:
            rbo = Float32(0.0)
            if tidx < 3:
                rbo = cute.arch.fmin(sRbw[tidx], sRbw[8 + tidx])
            elif tidx < 6:
                rbo = cute.arch.fmax(sRbw[tidx], sRbw[8 + tidx])
            mRB[Int64(bidx) * 8 + tidx] = rbo
        lv = Int32(0)
        for w_ in cutlass.range_constexpr(TM // 32):
            lv = lv | sLv[w_]
        dense_live = lv & Int32(1)
        if (lv & Int32(2)) != Int32(0):
            jlo = Int32(0)
            jhi = Nc - 1
    else:
        ti = cute.make_tensor(mTI.iterator + Int64(bidx) * TI_W, cute.make_layout(TI_W))
        for hh in cutlass.range_constexpr(HL_, H_):
            if const_expr(hh < 32):
                dense_live = dense_live | ((ti[2] >> hh) & Int32(1))
            else:
                dense_live = dense_live | ((ti[6] >> (hh - 32)) & Int32(1))
        jlo = ti[4]
        jhi = ti[5]
    if (dense_live != 0) & (tidx < TM):
        i = r0 + tidx
        ic = cute.math.min(i, N - 1) + g0
        sid_i = mSid[bN64 + ic]
        valid = (i < N) & (mAmask[bN64 + ic] != 0) & (sid_i >= 0)
        for dd in cutlass.range_constexpr(3):
            pv = mPos[(bN64 + ic) * 3 + dd]
            sRows[tidx, dd] = pv if valid else Float32(1.0e18)
        sRowsI[tidx, 3] = sid_i if valid else Int32(-1)
    _dk_bar(merged)
    fill = Int32(0)
    if dense_live != 0:
        T = (N + 127) // 128
        (Nc + 127) // 128
        ta = r0 // 128
        rp = cute.make_tensor(mRP.iterator + Int64(b) * Int64(T + 1), cute.make_layout(T + 1))
        rp0 = rp[ta]
        nnz = rp[ta + 1] - rp0
        tc = cute.make_tensor(mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw))
        rb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        if const_expr(merged):
            for e in cutlass.range_constexpr(3):
                rb[e] = cute.arch.fmin(sRbw[e], sRbw[8 + e])
                rb[3 + e] = cute.arch.fmax(sRbw[3 + e], sRbw[8 + 3 + e])
            rb[6] = Float32(0.0)
            rb[7] = Float32(0.0)
        else:
            rb.store(cute.make_tensor(mRB.iterator + Int64(bidx) * 8, cute.make_layout(8)).load())
        dc1 = mParams[4]
        cut2 = dc1 * dc1 * Float32(1.0001) + Float32(1e-4)
        keycut2 = dc1 * dc1 * Float32(1.001)
        NKT = (Nc + 31) // 32
        nsub = 4 * nnz
        for ch in cutlass.range((nsub + DK_SCH - 1) // DK_SCH, unroll=1):
            if fill <= DKCAP:
                nsv = Int32(0)
                for rd in cutlass.range(DK_SCH // 256, unroll=1):
                    st = ch * DK_SCH + rd * 256 + tidx
                    kb = Int32(0)
                    boxkeep = Boolean(False)
                    if st < nsub:
                        kb = tc[st >> 2] * 128 + (st & Int32(3)) * TN
                        boxkeep = (kb <= jhi) & (kb + TN > jlo) & (kb < Nc)
                        if boxkeep:
                            tb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            if const_expr(merged):
                                tb.store(
                                    cute.make_tensor(
                                        sTB.iterator + (kb // TN) * 8, cute.make_layout(8)
                                    ).load()
                                )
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
                        sCntA[(rd % 2) * 8 + wid] = cute.arch.popc(bal)
                    _dk_bar(merged)
                    base = nsv
                    total = Int32(0)
                    for ww in cutlass.range_constexpr(8):
                        cw = sCntA[(rd % 2) * 8 + ww]
                        total = total + cw
                        if Int32(ww) < wid:
                            base = base + cw
                    if boxkeep:
                        sSub[base + cute.arch.popc(bal & cute.arch.lanemask_lt())] = kb
                    nsv = nsv + total
                _dk_bar(merged)
                for it in cutlass.range((nsv + 8 * DK_U - 1) // (8 * DK_U), unroll=1):
                    sv0 = it * (8 * DK_U) + wid * DK_U
                    jj = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    kk = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    pk = cute.make_rmem_tensor(cute.make_layout((DK_U, 3), stride=(3, 1)), Float32)
                    md = cute.make_rmem_tensor(cute.make_layout(DK_U), Float32)
                    if const_expr(fine_prune):
                        ksd = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    anyk = Int32(0)
                    for u in cutlass.range_constexpr(DK_U):
                        su = sv0 + u
                        kbu = sSub[cute.math.min(su, nsv - 1)]
                        j = kbu + lane
                        jc = cute.math.min(j, Nc - 1)
                        jj[u] = j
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
                        md[u] = Float32(1.0e30)
                        if const_expr(fine_prune):
                            ksd[u] = mSid[bN64 + jc]
                    if anyk != Int32(0):
                        m1 = Float32(-1.0)
                        for rr in cutlass.range(TM // 2, unroll=2):
                            ra = cute.make_tensor(
                                sRows.iterator + cute.assume(8 * rr, divby=8), cute.make_layout(8)
                            ).load()
                            rsa = sRowsI[2 * rr, 3]
                            rsb = sRowsI[2 * rr + 1, 3]
                            for u in cutlass.range_constexpr(DK_U):
                                dx0, dx1 = cute.arch.fma_packed_f32x2(
                                    (ra[0], ra[4]), (m1, m1), (pk[u, 0], pk[u, 0])
                                )
                                dy0, dy1 = cute.arch.fma_packed_f32x2(
                                    (ra[1], ra[5]), (m1, m1), (pk[u, 1], pk[u, 1])
                                )
                                dz0, dz1 = cute.arch.fma_packed_f32x2(
                                    (ra[2], ra[6]), (m1, m1), (pk[u, 2], pk[u, 2])
                                )
                                q0, q1 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
                                q0, q1 = cute.arch.fma_packed_f32x2(
                                    (dy0, dy1), (dy0, dy1), (q0, q1)
                                )
                                q0, q1 = cute.arch.fma_packed_f32x2(
                                    (dz0, dz1), (dz0, dz1), (q0, q1)
                                )
                                if const_expr(fine_prune):
                                    q0 = q0 if rsa == ksd[u] else Float32(1.0e30)
                                    q1 = q1 if rsb == ksd[u] else Float32(1.0e30)
                                md[u] = cute.arch.fmin(md[u], cute.arch.fmin(q0, q1))
                    bal = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    cw_tot = Int32(0)
                    for u in cutlass.range_constexpr(DK_U):
                        keepu = (kk[u] != Int32(0)) & (md[u] < keycut2)
                        bq = cute.arch.vote_ballot_sync(keepu)
                        bal[u] = Int32(1) if bq != Int32(0) else Int32(0)
                        cw_tot = cw_tot + bal[u]
                    if lane == 0:
                        sCnt[(it % 2) * 8 + wid] = cw_tot
                    _dk_bar(merged)
                    base = fill
                    total = Int32(0)
                    for ww in cutlass.range_constexpr(8):
                        cw = sCnt[(it % 2) * 8 + ww]
                        total = total + cw
                        if Int32(ww) < wid:
                            base = base + cw
                    for u in cutlass.range_constexpr(DK_U):
                        if (bal[u] != Int32(0)) & (lane == 0) & (base < DKCAP):
                            mDIdx[Int64(bidx) * DKCAP + base] = jj[u] >> 5
                        base = base + bal[u]
                    fill = fill + total
                _dk_bar(merged)
    if tidx == 0:
        mDCnt[bidx] = fill if fill <= DKCAP else Int32(-1)


@cute.jit
def _prep16_body(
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
    N: Int32,
    NQT: Int32,
    far: Float32,
    qt0: Int32,
    ws0: Int64,
    Nc: Int32,
    g0: Int32,
    slot: Int32,
    Cin: Int32,
    bidx: Int32,
    dense_range: cutlass.Constexpr[bool],
    prep_rows: cutlass.Constexpr[int],
    hist_bins: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_launch_dependents()
    wid = tidx // 32
    lane = tidx % 32
    tl = qt0 + bidx // (64 // prep_rows)
    owner = bidx % (64 // prep_rows)
    b = tl // NQT
    qt = tl - b * NQT
    tile64 = Int64(b * NQT + qt)
    rbase = qt * TM
    r0 = rbase + owner * prep_rows
    bN64 = Int64(b) * Int64(N)
    bC64 = Int64(b) * Int64(Nc) + Int64(g0)
    smem = cutlass.utils.SmemAllocator()
    sRowC = smem.allocate_tensor(Int32, cute.make_layout(prep_rows), byte_alignment=16)
    sMeta = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    sHist = smem.allocate_tensor(Int32, cute.make_layout(8 * hist_bins), byte_alignment=16)
    hist_w = cute.make_tensor(sHist.iterator + wid * hist_bins, cute.make_layout(hist_bins))
    hist_reg = cute.make_rmem_tensor(cute.make_layout(1), Int32)
    c0 = mParams[0]
    a0 = mParams[1]
    be0 = mParams[2]
    mm = mParams[3]
    cm_dlP = mParams[CM_DELTA_IDX]
    BIG = Int32(0x3FFFFFFF)
    jlo = BIG
    jhi = Int32(-1)
    dpre0 = cute.make_rmem_tensor(cute.make_layout(3), Float32)
    for u in cutlass.range_constexpr(3):
        dpre0[u] = far
    if r0 + wid < N:
        dist_r0 = cute.make_tensor(
            mDist.iterator + (bN64 + r0 + wid) * Int64(Cin), cute.make_layout(Cin)
        )
        for u in cutlass.range_constexpr(3):
            if Int32(u) < Cin // 32:
                dpre0[u] = dist_r0[u * 32 + lane]
    if tidx < prep_rows:
        ai = Int32(0)
        if r0 + tidx < N:
            ai = mAmask[bC64 + r0 + tidx]
        sRowC[tidx] = ai
    if owner == Int32(0):
        rmask = Int32(0)
        rmask1 = Int32(0)
        real = Int32(0)
        dreal = Int32(0)
        if tidx < TM:
            i = rbase + tidx
            if i < N:
                hm_r = cute.make_tensor(mHm.iterator + (bN64 + i) * H_, cute.make_layout(H_))
                for hh in cutlass.range_constexpr(H_):
                    if hm_r[hh] != Float32(0.0):
                        if const_expr(hh < 32):
                            rmask = rmask | Int32(_vh_bit(hh))
                        else:
                            rmask1 = rmask1 | Int32(_vh_bit(hh - 32))
                if (mAmask[bC64 + i] != Int32(0)) & (mSid[bC64 + i] >= Int32(0)):
                    real = Int32(1)
                    if const_expr(HMASK_W == 1):
                        if (rmask >> HL_) != Int32(0):
                            dreal = Int32(1)
                    else:
                        if ((rmask >> HL_) | rmask1) != Int32(0):
                            dreal = Int32(1)
        rmask = _warp_or_i32(rmask)
        rmask1 = _warp_or_i32(rmask1)
        real = _warp_or_i32(real)
        dreal = _warp_or_i32(dreal)
        if (lane == Int32(0)) & (wid < Int32(2)):
            sMeta[wid * 4] = rmask
            sMeta[wid * 4 + 1] = rmask1
            sMeta[wid * 4 + 2] = real
            sMeta[wid * 4 + 3] = dreal
    cute.arch.barrier()
    U = ((Nc + Int32(CW - 1)) // Int32(CW)) * Int32(CW)
    nhist = (U + Int32(TN - 1)) // Int32(TN)
    if owner == Int32(0):
        if tidx < U // Int32(CW):
            mUC[tile64 * UCAP + tidx] = tidx
        if tidx == Int32(0):
            jl = BIG
            jh = Int32(-1)
            if (sMeta[2] | sMeta[6]) != Int32(0):
                jl = Int32(0)
                jh = Nc - Int32(1)
            jld = jl
            jhd = jh
            if const_expr(dense_range):
                jld = BIG
                jhd = Int32(-1)
                if (sMeta[3] | sMeta[7]) != Int32(0):
                    jld = Int32(0)
                    jhd = Nc - Int32(1)
            ti = cute.make_tensor(mTI.iterator + tile64 * TI_W, cute.make_layout(TI_W))
            ti[0] = jl
            ti[1] = jh
            ti[2] = sMeta[0] | sMeta[4]
            ti[3] = U
            ti[4] = jld
            ti[5] = jhd
            if const_expr(HMASK_W > 1):
                ti[6] = sMeta[1] | sMeta[5]
            ti[7] = Int32(0)
            ti[8] = Int32(-1)
            ti[10] = Int32(0)
    for rr in cutlass.range(prep_rows // 8, unroll=1):
        rl = rr * 8 + wid
        i = r0 + rl
        if i < N:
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
            wxt_r = cute.make_tensor(
                mWX.iterator + (Int64(cute.size(mWX)) // Int64(2) + gw * slot),
                cute.make_layout(slot),
            )
            if const_expr(hist_bins == 8):
                hist_reg[0] = Int32(0)
            if sRowC[rl] != Int32(0):
                nchk = Cin // 32
                dist_r = cute.make_tensor(mDist.iterator + g64 * Int64(Cin), cute.make_layout(Cin))
                col_r = cute.make_tensor(mCol.iterator + g64 * Int64(Cin), cute.make_layout(Cin))
                disp_r = cute.make_tensor(
                    mDisp.iterator + g64 * Int64(Cin * 3), cute.make_layout(Cin * 3)
                )
                go = Int32(1)
                dpre = cute.make_rmem_tensor(cute.make_layout(3), Float32)
                cpre = cute.make_rmem_tensor(cute.make_layout(3), Int32)
                rpre = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), Float32)
                for u in cutlass.range_constexpr(3):
                    dpre[u] = far
                    cpre[u] = Int32(0)
                    for e in cutlass.range_constexpr(3):
                        rpre[e, u] = Float32(0.0)
                    if Int32(u) < nchk:
                        if rr == 0:
                            dpre[u] = dpre0[u]
                        else:
                            dpre[u] = dist_r[u * 32 + lane]
                for u in cutlass.range_constexpr(3):
                    if Int32(u) < nchk:
                        if dpre[u] < far:
                            image_s = Int32(u) * 32 + lane
                            cpre[u] = col_r[image_s]
                            for e in cutlass.range_constexpr(3):
                                rpre[e, u] = disp_r[image_s * 3 + e]
                ch = Int32(0)
                for u in cutlass.range_constexpr(3):
                    if (go != 0) & (Int32(u) < nchk):
                        rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e in cutlass.range_constexpr(3):
                            rv4[e] = rpre[e, u]
                        if const_expr(hist_bins == 8):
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
                                wxt_r,
                                cm_dlP,
                                hist_reg,
                                False,
                                1,
                                True,
                            )
                        else:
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
                                wxt_r,
                                cm_dlP,
                                sHist,
                                False,
                                1,
                            )
                        ch = ch + 1
                dn = Float32(0.0)
                cn = Int32(0)
                rvp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rvp.fill(0.0)
                if (go != 0) & (ch < nchk):
                    dn = dist_r[ch * 32 + lane]
                    if dn < far:
                        image_s = ch * 32 + lane
                        cn = col_r[image_s]
                        for e in cutlass.range_constexpr(3):
                            rvp[e] = disp_r[image_s * 3 + e]
                while (go != 0) & (ch < nchk):
                    if go != 0:
                        s = ch * 32 + lane
                        d = dn
                        cc = cn
                        rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        rv4.store(rvp.load())
                        if ch + 1 < nchk:
                            dn = dist_r[s + 32]
                            cn = Int32(0)
                            rvp.fill(0.0)
                            if dn < far:
                                image_s = s + 32
                                cn = col_r[image_s]
                                for e in cutlass.range_constexpr(3):
                                    rvp[e] = disp_r[image_s * 3 + e]
                        if const_expr(hist_bins == 8):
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
                                wxt_r,
                                cm_dlP,
                                hist_reg,
                                False,
                                1,
                                True,
                            )
                        else:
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
                                wxt_r,
                                cm_dlP,
                                sHist,
                                False,
                                1,
                            )
                        ch = ch + 1
            cute.arch.sync_warp()
            srt = mono
            hv = Int32(0)
            if const_expr(hist_bins == 8):
                if (srt != Int32(0)) & (lane < nhist):
                    hv = hist_reg[0]
            else:
                if lane < nhist:
                    hist_w[lane] = Int32(0)
                cute.arch.sync_warp()
                wu_r = cute.make_tensor(mWU.iterator + gw * slot, cute.make_layout(slot))
                for kb in cutlass.range((cnt + Int32(31)) // Int32(32), unroll=1):
                    k = kb * Int32(32) + lane
                    if k < cnt:
                        j = wj_r[k]
                        wu_r[k] = j
                        if srt != Int32(0):
                            cute.arch.atomic_add(hist_w.iterator + (j // Int32(TN)), Int32(1))
                cute.arch.sync_warp()
                hv = Int32(0)
                if (srt != Int32(0)) & (lane < nhist):
                    hv = hist_w[lane]
            excl = _warp_incl_scan(hv, lane) - hv
            if srt != Int32(0):
                to_r = cute.make_tensor(mTO.iterator + g64 * (TMAX + 1), cute.make_layout(TMAX + 1))
                if lane < nhist:
                    to_r[lane] = excl.to(Int16)
                if lane == Int32(0):
                    to_r[nhist] = cnt.to(Int16)
            if lane == Int32(0):
                mCnt[g64] = cnt | ((Int32(1) - srt) << 20) | ((Int32(1) - mono) << 21)
            cute.arch.sync_warp()


@cute.kernel
def _prep16_dkeys_kernel(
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
    Cin: Int32,
    mRP: cute.Tensor,
    mTC: cute.Tensor,
    mDCnt: cute.Tensor,
    mDIdx: cute.Tensor,
    tcw: Int32,
    dense_range: cutlass.Constexpr[bool],
    fine_prune: cutlass.Constexpr[bool],
    DK_U: cutlass.Constexpr[int],
    prep_rows: cutlass.Constexpr[int],
    hist_bins: cutlass.Constexpr[int],
):
    bidx, _, _ = cute.arch.block_idx()
    if bidx < nqc * Int32(64 // prep_rows):
        _prep16_body(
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
            N,
            NQT,
            far,
            qt0,
            ws0,
            Nc,
            g0,
            slot,
            Cin,
            bidx,
            dense_range,
            prep_rows,
            hist_bins,
        )
    else:
        _dkeys_body(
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
            NQT,
            Nc,
            g0,
            tcw,
            bidx - nqc * Int32(64 // prep_rows),
            fine_prune,
            DK_U,
            True,
        )


@cute.kernel
def _prep16_dkeys3_kernel(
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
    Cin: Int32,
    mRP: cute.Tensor,
    mTC: cute.Tensor,
    mDCnt: cute.Tensor,
    mDIdx: cute.Tensor,
    tcw: Int32,
    NT2: Int32,
    dense_range: cutlass.Constexpr[bool],
    prep_rows: cutlass.Constexpr[int],
    hist_bins: cutlass.Constexpr[int],
    DKW: cutlass.Constexpr[int],
    local_boxes: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    nprep = nqc * Int32(64 // prep_rows)
    if bidx < nprep:
        _prep16_body(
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
            N,
            NQT,
            far,
            qt0,
            ws0,
            Nc,
            g0,
            slot,
            Cin,
            bidx,
            dense_range,
            prep_rows,
            hist_bins,
        )
    else:
        if tidx < 32 * DKW:
            _dkeys3_body(
                mAmask,
                mSid,
                mPos,
                mParams,
                mTI,
                mRP,
                mTC,
                mTB,
                mDCnt,
                mDIdx,
                mHm,
                N,
                NQT,
                NT2,
                Nc,
                g0,
                tcw,
                bidx - nprep,
                4,
                DKW,
                True,
                local_boxes,
            )


@cute.kernel
def _prep_dkeys3_kernel(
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
    Cin: Int32,
    mRP: cute.Tensor,
    mTC: cute.Tensor,
    mDCnt: cute.Tensor,
    mDIdx: cute.Tensor,
    tcw: Int32,
    NT2: Int32,
    pw: cutlass.Constexpr[int],
    dense_range: cutlass.Constexpr[bool],
    uw: cutlass.Constexpr[int],
    segok: cutlass.Constexpr[bool],
    DKW: cutlass.Constexpr[int],
    local_boxes: cutlass.Constexpr[bool],
):
    """The prep pass (CTAs [0, nqc)) and the per-key dense-key pass of the tcgen05 dense heads (CTAs nqc + segment) in one launch."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if bidx < nqc:
        _prep_body(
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
            N,
            NQT,
            far,
            qt0,
            nqc,
            ws0,
            Nc,
            g0,
            slot,
            mode,
            Cin,
            bidx,
            pw,
            dense_range,
            uw,
            segok,
        )
    else:
        if tidx < 32 * DKW:
            _dkeys3_body(
                mAmask,
                mSid,
                mPos,
                mParams,
                mTI,
                mRP,
                mTC,
                mTB,
                mDCnt,
                mDIdx,
                mHm,
                N,
                NQT,
                NT2,
                Nc,
                g0,
                tcw,
                bidx - nqc,
                4,
                DKW,
                True,
                local_boxes,
            )


PLD = DH_ + 8
SQP = TM * PLD
SKP = TN * PLD
STG = TN * DH_
PB6 = (2, 1, 0)
PAIR_QK = True
LATE_WSC = True
LATE_WSC_MIN_CAP = 64
BLK_SKIP = True
DPATH_H8 = True
BLK_SKIP2 = True
BLK_SKIP2_MIN_N = 385
BLK_SKIP2_MAX_N = 2048
VPROD = True
VP_FULL, VP_EMPTY = 3, 4
PSCAT = True
SMPROD = True
PB_FLOATS = 16 * (TN + 8)
LW_U = 8
PAIRQK_MIN_N = 384
PAIRED_PV = True
QHI_CACHE = True
QHI_DENSE = True
KSP = DH_ + 8
PA6 = ((0,), (1, 0), (2, 1, 0))


def _split3_ssa_ref(x):
    """x (fp32 TensorSSA) = hi + mid + lo: hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid) (exact residuals)."""
    hi = x.to(cutlass.BFloat16)
    r1 = x - hi.to(Float32)
    mid = r1.to(cutlass.BFloat16)
    lo = (r1 - mid.to(Float32)).to(cutlass.BFloat16)
    return hi, mid, lo


def _unpack_bf16x2(pk, n):
    w32 = cute.make_tensor(cute.recast_ptr(pk.iterator, dtype=Int32), cute.make_layout(n // 2))
    f = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    fi = cute.make_tensor(cute.recast_ptr(f.iterator, dtype=Int32), cute.make_layout(n))
    for p in range(n // 2):
        w = w32[p]
        fi[2 * p] = w << 16
        fi[2 * p + 1] = w & Int32(-65536)
    return f.load()


def _sub_packed(a, b, n):
    ar = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    br = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    rr = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    ar.store(a)
    br.store(b)
    m1 = Float32(-1.0)
    for p in range(n // 2):
        rr[2 * p], rr[2 * p + 1] = cute.arch.fma_packed_f32x2(
            (br[2 * p], br[2 * p + 1]), (m1, m1), (ar[2 * p], ar[2 * p + 1])
        )
    return rr.load()


def _split3_ssa(x):
    """Bit-identical three-piece split using packed BF16 converts and exact shift/mask widening."""
    n = cute.size(x.shape)
    if n % 2 != 0:
        return _split3_ssa_ref(x)
    lay = cute.make_layout(n)
    xf = x.reshape((n,)) if hasattr(x, "reshape") else x
    hb = cute.make_rmem_tensor(lay, cutlass.BFloat16)
    hb.store(xf.to(cutlass.BFloat16))
    r1 = _sub_packed(xf, _unpack_bf16x2(hb, n), n)
    mb = cute.make_rmem_tensor(lay, cutlass.BFloat16)
    mb.store(r1.to(cutlass.BFloat16))
    r2 = _sub_packed(r1, _unpack_bf16x2(mb, n), n)
    lo = r2.to(cutlass.BFloat16)
    hi = hb.load()
    mid = mb.load()
    if xf is not x:
        hi, mid, lo = hi.reshape(x.shape), mid.reshape(x.shape), lo.reshape(x.shape)
    return hi, mid, lo


def _r3(t):
    """A one-atom fragment slice (V) as (V, 1, 1) for the rank-3 gemm dispatch."""
    return cute.make_tensor(t.iterator, cute.append(t.layout, cute.make_layout(1), up_to_rank=3))


def _r2(t):
    """A one-atom fragment slice (V) as (V, 1) for the rank-2 operand dispatch."""
    return cute.make_tensor(t.iterator, cute.append(t.layout, cute.make_layout(1), up_to_rank=2))


def _split3_rmem(src, d0, d1, d2):
    hi, mid, lo = _split3_ssa(src.load())
    d0.store(hi)
    d1.store(mid)
    d2.store(lo)


def _split_rows_read(sF, tidx, hsel=None):
    """Read this thread's OWN staged fp32 chunks of the TN-row staging block into registers (the first half of _split_rows): after this the staging buffer may be refilled by this thread's next cp.async."""
    rq = tidx // 16
    c4 = (tidx % 16) * 4
    if hsel is not None:
        xh = cute.make_rmem_tensor(cute.make_layout(4 * (TN // 8)), Float32)
        for it in range(TN // 8):
            rr = 8 * it + rq
            cute.make_tensor(xh.iterator + 4 * it, cute.make_layout(4)).store(
                cute.make_tensor(
                    sF.iterator + cute.assume(rr * DH_ + c4 + 64 * hsel, divby=4),
                    cute.make_layout(4),
                ).load()
            )
        return xh
    xa = cute.make_rmem_tensor(cute.make_layout(8 * (TN // 8)), Float32)
    for it in range(TN // 8):
        rr = 8 * it + rq
        for hc in range(2):
            cute.make_tensor(xa.iterator + 8 * it + 4 * hc, cute.make_layout(4)).store(
                cute.make_tensor(
                    sF.iterator + cute.assume(rr * DH_ + c4 + 64 * hc, divby=4), cute.make_layout(4)
                ).load()
            )
    return xa


def _split_rows_store(xa, dst, drow0, pst, tidx, hsel=None):
    """Split the registers read by _split_rows_read into the three bf16 pieces (the second half of _split_rows)."""
    rq = tidx // 16
    c4 = (tidx % 16) * 4
    if hsel is not None:
        for it2 in range(TN // 16):
            x = cute.make_tensor(xa.iterator + 8 * it2, cute.make_layout(8)).load()
            pcs = _split3_ssa(x)
            for pc in range(3):
                pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                pr.store(pcs[pc])
                for e in range(2):
                    rr = 8 * (2 * it2 + e) + rq
                    d = cute.make_tensor(
                        dst.iterator
                        + cute.assume(pc * pst + (drow0 + rr) * PLD + c4 + 64 * hsel, divby=4),
                        cute.make_layout(4),
                    )
                    d.store(cute.make_tensor(pr.iterator + 4 * e, cute.make_layout(4)).load())
        return
    for it in range(TN // 8):
        rr = 8 * it + rq
        x = cute.make_tensor(xa.iterator + 8 * it, cute.make_layout(8)).load()
        pcs = _split3_ssa(x)
        for pc in range(3):
            pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            pr.store(pcs[pc])
            for hc in range(2):
                d = cute.make_tensor(
                    dst.iterator
                    + cute.assume(pc * pst + (drow0 + rr) * PLD + c4 + 64 * hc, divby=4),
                    cute.make_layout(4),
                )
                d.store(cute.make_tensor(pr.iterator + 4 * hc, cute.make_layout(4)).load())


def _split_rows(sF, dst, drow0, pst, tidx, hsel=None):
    if hsel is not None:
        _split_rows_half(sF, dst, drow0, pst, tidx, hsel)
        return
    """Split this thread's OWN staged fp32 chunks of the TN-row staging block (rows 8 it + tidx // 16, columns
    4 (tidx % 16) + 64 hc .. + 3, hc = 0 / 1) into the three bf16 pieces dst[drow0 + row, :, 0 / 1 / 2] (row pitch
    PLD, piece stride pst; one 8-byte store per piece and chunk). The chunks are the ones this thread cp.async'd, so
    no barrier is needed between its wait_group and this split."""
    rq = tidx // 16
    c4 = (tidx % 16) * 4
    xa = cute.make_rmem_tensor(cute.make_layout(8 * (TN // 8)), Float32)
    for it in range(TN // 8):
        rr = 8 * it + rq
        for hc in range(2):
            cute.make_tensor(xa.iterator + 8 * it + 4 * hc, cute.make_layout(4)).store(
                cute.make_tensor(
                    sF.iterator + cute.assume(rr * DH_ + c4 + 64 * hc, divby=4), cute.make_layout(4)
                ).load()
            )
    for it in range(TN // 8):
        rr = 8 * it + rq
        x = cute.make_tensor(xa.iterator + 8 * it, cute.make_layout(8)).load()
        pcs = _split3_ssa(x)
        for pc in range(3):
            pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            pr.store(pcs[pc])
            for hc in range(2):
                d = cute.make_tensor(
                    dst.iterator
                    + cute.assume(pc * pst + (drow0 + rr) * PLD + c4 + 64 * hc, divby=4),
                    cute.make_layout(4),
                )
                d.store(cute.make_tensor(pr.iterator + 4 * hc, cute.make_layout(4)).load())


def _split_rows_half(sF, dst, drow0, pst, tidx, hsel):
    """_split_rows restricted to this thread's DH half hsel (the elementwise split: the same pieces)."""
    rq = tidx // 16
    c4 = (tidx % 16) * 4
    xa = cute.make_rmem_tensor(cute.make_layout(4 * (TN // 8)), Float32)
    for it in range(TN // 8):
        rr = 8 * it + rq
        cute.make_tensor(xa.iterator + 4 * it, cute.make_layout(4)).store(
            cute.make_tensor(
                sF.iterator + cute.assume(rr * DH_ + c4 + 64 * hsel, divby=4), cute.make_layout(4)
            ).load()
        )
    for it2 in range(TN // 16):
        x = cute.make_tensor(xa.iterator + 8 * it2, cute.make_layout(8)).load()
        pcs = _split3_ssa(x)
        for pc in range(3):
            pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            pr.store(pcs[pc])
            for e in range(2):
                rr = 8 * (2 * it2 + e) + rq
                d = cute.make_tensor(
                    dst.iterator
                    + cute.assume(pc * pst + (drow0 + rr) * PLD + c4 + 64 * hsel, divby=4),
                    cute.make_layout(4),
                )
                d.store(cute.make_tensor(pr.iterator + 4 * e, cute.make_layout(4)).load())


def _qk6_balanced(
    tiled_mma, s_thr_Q, s_thr_K, tSsQ, tSsK, tSrQ, tSrK, tSrQ_v, tSrK_v, acc_S, acc_P
):
    """S = Q K^T, six_term: issue the six ordered products alternately into two independent, balanced fp32 chains."""
    nk = cute.size(tSsQ.shape[2])
    for kk in range(nk):
        for pc in range(3):
            cute.copy(s_thr_Q, tSsQ[None, None, kk, pc], tSrQ_v[pc][None, None, kk])
        term = 0
        for gi in range(3):
            pb = PB6[gi]
            cute.copy(s_thr_K, tSsK[None, None, kk, pb], tSrK_v[pb][None, None, kk])
            for pa in PA6[gi]:
                chain = (term ^ (kk & 1)) & 1
                acc = acc_S if chain == 0 else acc_P
                cute.gemm(tiled_mma, acc, tSrQ[pa][None, None, kk], tSrK[pb][None, None, kk], acc)
                term += 1
    acc_S.store(acc_S.load() + acc_P.load())


def _qk6_balanced_hiq(
    tiled_mma, s_thr_Q, s_thr_K, tSsQ, tSsK, tSrQ, tSrK, tSrQ_v, tSrK_v, acc_S, acc_P
):
    """_qk6_balanced with the Q hi-piece fragments resident in registers (loaded once per CTA): only the mid / lo pieces are reloaded per block; the same products into the same chains in the same order."""
    nk = cute.size(tSsQ.shape[2])
    for kk in range(nk):
        for pc in range(1, 3):
            cute.copy(s_thr_Q, tSsQ[None, None, kk, pc], tSrQ_v[pc][None, None, kk])
        term = 0
        for gi in range(3):
            pb = PB6[gi]
            cute.copy(s_thr_K, tSsK[None, None, kk, pb], tSrK_v[pb][None, None, kk])
            for pa in PA6[gi]:
                chain = (term ^ (kk & 1)) & 1
                acc = acc_S if chain == 0 else acc_P
                cute.gemm(tiled_mma, acc, tSrQ[pa][None, None, kk], tSrK[pb][None, None, kk], acc)
                term += 1
    acc_S.store(acc_S.load() + acc_P.load())


def _qk6_kreg_cachedq(tiled_mma, tSrQ, tCsKf, tSrK, acc_S, acc_P):
    """_qk6_balanced_cachedq with the K B fragments read from the fp32 K staging in fragment order and split in registers (the exact hi / mid / lo pieces of _split_rows); the same products, chains and order."""
    nk = cute.size(tCsKf.shape[2])
    for kk in range(nk):
        kh, km, kl = _split3_ssa(tCsKf[None, None, kk].load())
        tSrK[0][None, None, kk].store(kh)
        tSrK[1][None, None, kk].store(km)
        tSrK[2][None, None, kk].store(kl)
        term = 0
        for gi in range(3):
            pb = PB6[gi]
            for pa in PA6[gi]:
                chain = (term ^ (kk & 1)) & 1
                acc = acc_S if chain == 0 else acc_P
                cute.gemm(tiled_mma, acc, tSrQ[pa][None, None, kk], tSrK[pb][None, None, kk], acc)
                term += 1
    acc_S.store(acc_S.load() + acc_P.load())


def _qk6_balanced_cachedq(tiled_mma, s_thr_K, tSsK, tSrQ, tSrK, tSrK_v, acc_S, acc_P):
    """The canonical balanced chains with immutable Q fragments already resident in registers."""
    nk = cute.size(tSsK.shape[2])
    for kk in range(nk):
        term = 0
        for gi in range(3):
            pb = PB6[gi]
            cute.copy(s_thr_K, tSsK[None, None, kk, pb], tSrK_v[pb][None, None, kk])
            for pa in PA6[gi]:
                chain = (term ^ (kk & 1)) & 1
                acc = acc_S if chain == 0 else acc_P
                cute.gemm(tiled_mma, acc, tSrQ[pa][None, None, kk], tSrK[pb][None, None, kk], acc)
                term += 1
    acc_S.store(acc_S.load() + acc_P.load())


def _qk6_nt(tiled_mma, s_thr_Q, s_thr_K, tSsQ, tSsK, tSrQ, tSrK, tSrQ_v, tSrK_v, acc_S, acc_P, nts):
    """Balanced QK restricted to a compile-time 16-column half whose omitted logits are all masked."""
    nk = cute.size(tSsQ.shape[2])
    for kk in range(nk):
        for pc in range(3):
            cute.copy(s_thr_Q, tSsQ[None, None, kk, pc], tSrQ_v[pc][None, None, kk])
        term = 0
        for gi in range(3):
            pb = PB6[gi]
            cute.copy(s_thr_K, tSsK[None, None, kk, pb], tSrK_v[pb][None, None, kk])
            for pa in PA6[gi]:
                chain = (term ^ (kk & 1)) & 1
                acc = acc_S if chain == 0 else acc_P
                for nt in nts:
                    cute.gemm(
                        tiled_mma,
                        _r3(acc[None, None, nt]),
                        tSrQ[pa][None, None, kk],
                        _r2(tSrK[pb][None, nt, kk]),
                        _r3(acc[None, None, nt]),
                    )
                term += 1
    for nt in nts:
        dst = _r3(acc_S[None, None, nt])
        src = _r3(acc_P[None, None, nt])
        dst.store(dst.load() + src.load())


def _qk6(tiled_mma, s_thr_Q, s_thr_K, tSsQ, tSsK, tSrQ, tSrK, tSrQ_v, tSrK_v, acc_S, acc_P):
    """Original two contiguous 64-k partials, retained for the large-N specialization."""
    nk = cute.size(tSsQ.shape[2])
    for kh in range(2):
        acc = acc_S if kh == 0 else acc_P
        for k4 in range(nk // 2):
            kk = kh * (nk // 2) + k4
            for pc in range(3):
                cute.copy(s_thr_Q, tSsQ[None, None, kk, pc], tSrQ_v[pc][None, None, kk])
            for gi in range(3):
                pb = PB6[gi]
                cute.copy(s_thr_K, tSsK[None, None, kk, pb], tSrK_v[pb][None, None, kk])
                for pa in PA6[gi]:
                    cute.gemm(
                        tiled_mma, acc, tSrQ[pa][None, None, kk], tSrK[pb][None, None, kk], acc
                    )
    acc_S.store(acc_S.load() + acc_P.load())


def _pv6(tiled_mma, s_thr_V, tOsVt, tOrVt, tOrVt_v, rA, accP, kk):
    """accP += (six piece products of) A[:, k-step kk] V[k-step kk, :]."""
    for pb in range(3):
        cute.copy(s_thr_V, tOsVt[None, None, kk, pb], tOrVt_v[pb][None, None, kk])
    for gi in range(3):
        pb = PB6[gi]
        for pa in PA6[gi]:
            cute.gemm(tiled_mma, accP, rA[pa][None, None, kk], tOrVt[pb][None, None, kk], accP)


def _pv6_paired(tiled_mma16, s_thr_V16, tOsV, tOrV, tOrV_v, tOrP16, accP, kk):
    """accP += the six piece products of the 8-key chunk kk, as THREE m16n8k16 MMAs: each k16 step is two k8 piece products side by side (k 0-7 = product 1, k 8-15 = product 2)."""
    for pr in range(2):
        cute.copy(s_thr_V16, tOsV[pr][None, None, kk], tOrV_v[pr][None, None, kk])
    cute.gemm(tiled_mma16, accP, tOrP16[None, None, 0, 0], tOrV[0][None, None, kk], accP)
    cute.gemm(tiled_mma16, accP, tOrP16[None, None, 0, 1], tOrV[1][None, None, kk], accP)
    cute.gemm(tiled_mma16, accP, tOrP16[None, None, 0, 2], tOrV[1][None, None, kk], accP)


class _Attn:
    def __init__(
        self,
        only: int = 0,
        hloop: int = 1,
        fuse_d: bool = False,
        fine_prune: bool = True,
        dhs: int = 1,
        dhsd: int = 1,
        early_kv: bool = False,
        pair_qk: bool = True,
        nowait: bool = False,
        dws: bool = False,
        row_split: bool = False,
        skip_dense_zero: bool = False,
        gate_cap: int = 0,
        gate_ws: bool = False,
        mask_handoff: bool = False,
        csr_keys: bool = False,
    ):
        self.csr_keys = csr_keys and dhsd == 4
        self.dbuf = self.csr_keys and only in (1, 2)
        self.mask_handoff = mask_handoff and gate_ws and row_split and gate_cap == 128
        self.gate_cap = gate_cap
        self.gate_ws = gate_ws and row_split and only == 3 and 0 < gate_cap <= 256
        self.skip_dense_zero = skip_dense_zero
        self.row_split = row_split
        self.dws = dws
        self.nowait = nowait
        self.pair_qk = pair_qk and PAIR_QK and not row_split
        self.dhsd = dhsd
        self.dhs = dhs
        self.early_kv = early_kv
        self.fuse_d = fuse_d
        self.fine_prune = fine_prune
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
        k_sN,
        v_sP: Int64,
        v_sH: Int64,
        v_sN,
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
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mWX: cute.Tensor,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        sw: Float32,
        sinv: Float32,
        stream,
    ):
        RT = 16 if self.row_split else TM
        QSP = RT * PLD
        sQ_layout = cute.make_layout((RT, DH_, 3), stride=(PLD, 1, QSP))
        sKV_layout = cute.make_layout((TN, DH_, 3), stride=(PLD, 1, SKP))
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
            (1, 4, 1) if self.row_split else (4, 1, 1),
            permutation_mnk=(RT, 32 if self.row_split else 16, 16),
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
            warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)), (1, 1, 1)
        )
        tcopy32 = cute.make_tiled_copy_tv(
            atom_cp32,
            cute.make_ordered_layout((128 // (TN // 4), TN // 4), order=(1, 0)),
            cute.make_layout((1, 4)),
        )

        @cute.struct
        class Smem:
            sQ: cute.struct.Align[cute.struct.MemRange[self.dtype, 3 * QSP], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[self.dtype, 3 * SKP], 128]
            sF: cute.struct.Align[
                cute.struct.MemRange[
                    Float32, (TN * KSP if self.gate_ws else STG) + (STG if self.dbuf else 0)
                ],
                128,
            ]
            sDen: cute.struct.Align[cute.struct.MemRange[Float32, RT * DEN_LD], 16]
            sRow: cute.struct.Align[
                cute.struct.MemRange[Float32, RT * (TN + 8) if self.row_split else 1], 16
            ]
            sRed: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            sCol: cute.struct.Align[cute.struct.MemRange[Float32, 4], 16]
            sIdx: cute.struct.Align[cute.struct.MemRange[Int32, KIDX], 16]
            sTapX: cute.struct.Align[
                cute.struct.MemRange[Float32, 1 if self.row_split else CM_TX_FLOATS], 16
            ]

        nqt = (N + TM - 1) // TM
        hgrid = HL_ if self.hloop == 1 else 1
        PN = P * N
        d_ctas = PN if self.dws else (PN + DK_WARPS - 1) // DK_WARPS
        grid = (
            [hgrid * self.dhs * nqc, 1, 1]
            if const_expr(self.only == 3)
            else (
                [d_ctas + HDN_ * self.dhsd * nqd, 1, 1]
                if const_expr(self.only == 4)
                else [HDN_ * self.dhsd * nqd + hgrid * self.dhs * nqc, 1, 1]
            )
        )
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
            mO32,
            mLSE,
            scale,
            cubic,
            N,
            PN,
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
            qoff,
            nqc,
            ws0,
            qoffd,
            nqd,
            mGq,
            mGk,
            mWX,
            gq_sP,
            gq_sN,
            gq_sH,
            gk_sP,
            gk_sN,
            gk_sH,
            sw,
            sinv,
            sQ_layout,
            sKV_layout,
            tiled_mma,
            atom_cp32,
            tcopy,
            tcopy32,
            Smem,
            tiled_mma_d,
        ).launch(
            grid=grid,
            block=[256 if self.gate_ws else 128, 1, 1],
            smem=(
                (
                    (Smem.size_in_bytes() + 15) // 16 * 16
                    + (self.gate_cap + 16) * NB_ * 4
                    + 16 * 4
                    + (self.gate_cap // TN) * 128 * 4 * 4
                    + 32 * self.gate_cap * 4
                    + ((STG + 2 * PB_FLOATS) * 4 if VPROD else 0)
                )
                if self.gate_ws
                else max(
                    Smem.size_in_bytes(),
                    (
                        (
                            (
                                max(
                                    (self.gate_cap + 16) * NB_ + 16, (Smem.size_in_bytes() + 3) // 4
                                )
                                + 31
                            )
                            // 32
                        )
                        * 32
                        + 32 * self.gate_cap
                    )
                    * 4
                    + 3 * QSP * 2
                    + 16
                    if self.gate_cap
                    else 0,
                )
            ),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1 if self.gate_ws else 2,
        )

    @cute.jit
    def attn_sync(self):
        if const_expr(self.gate_ws):
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
        else:
            cute.arch.barrier()

    @cute.jit
    def pre_qk_ws(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        b: Int32,
        h: Int32,
        r0: Int32,
        N: Int32,
        Nc: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN,
        v_sP: Int64,
        v_sH: Int64,
        v_sN,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sF: cute.Tensor,
        sPre: cute.Tensor,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        sF2: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        nidx = (Nc + Int32(CW - 1)) // Int32(CW)
        ntiles = (Nc + Int32(TN - 1)) // Int32(TN)
        cbs = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ0 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 0]))
        tSrQ1 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 1]))
        tSrQ2 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 2]))
        tSrK0 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        tSrK1 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 1]))
        tSrK2 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 2]))
        ldsm = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(tidx)
        tSsQ = s_thr_Q.partition_S(sQ)
        tSrQ = (tSrQ0, tSrQ1, tSrQ2)
        tSrK = (tSrK0, tSrK1, tSrK2)
        tSrQ_v = (s_thr_Q.retile(tSrQ0), s_thr_Q.retile(tSrQ1), s_thr_Q.retile(tSrQ2))
        KST_D = (3 * SKP * 2) // 4
        pk0 = cute.recast_ptr(sK.iterator, dtype=Float32)
        for m in cutlass.range_constexpr(CPS):
            cbs[m] = cute.math.min(Int32(m), nidx - Int32(1)) * Int32(CW)
        self.load_blk32(
            atom_cp,
            mK,
            kbase,
            Int64(k_sN),
            cute.make_tensor(pk0, cute.make_layout(TN * KSP)),
            cbs,
            Nc,
            tidx,
            None,
            KSP,
        )
        cute.arch.cp_async_commit_group()
        self.load_q_rows16(mQ, qbase, q_sN, r0, N, sQ, tidx)
        for tp in cutlass.range(ntiles, unroll=1):
            cute.arch.cp_async_wait_group(0)
            self.attn_sync()
            if tp + Int32(1) < ntiles:
                for m in cutlass.range_constexpr(CPS):
                    cbs[m] = cute.math.min(
                        (tp + Int32(1)) * Int32(CPS) + Int32(m), nidx - Int32(1)
                    ) * Int32(CW)
                pkn = pk0 + cute.assume(((tp + Int32(1)) % Int32(2)) * Int32(KST_D), divby=4)
                self.load_blk32(
                    atom_cp,
                    mK,
                    kbase,
                    Int64(k_sN),
                    cute.make_tensor(pkn, cute.make_layout(TN * KSP)),
                    cbs,
                    Nc,
                    tidx,
                    None,
                    KSP,
                )
            cute.arch.cp_async_commit_group()
            if tp == Int32(0):
                for kk_q in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                    for pc_q in cutlass.range_constexpr(3):
                        cute.copy(
                            s_thr_Q, tSsQ[None, None, kk_q, pc_q], tSrQ_v[pc_q][None, None, kk_q]
                        )
            pkc = pk0 + cute.assume((tp % Int32(2)) * Int32(KST_D), divby=4)
            tCsKf = thr_mma.partition_B(
                cute.make_tensor(pkc, cute.make_layout((TN, DH_), stride=(KSP, 1)))
            )
            acc_q = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, TN)), Float32)
            acc_q.fill(0.0)
            acc_q2 = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, TN)), Float32)
            acc_q2.fill(0.0)
            _qk6_kreg_cachedq(tiled_mma, tSrQ, tCsKf, tSrK, acc_q, acc_q2)
            sp_q = cute.make_tensor(
                sPre.iterator + cute.assume((tp * Int32(128) + tidx) * Int32(4), divby=4),
                cute.make_layout(4),
            )
            for e_q in cutlass.range_constexpr(4):
                sp_q[e_q] = acc_q[e_q]
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def vprod_plan(
        self, mTI: cute.Tensor, b0: Int32, qt0: Int32, nqt_k: Int32, h: Int32, mode: Int32
    ):
        """The attention warps' key-block loop extent (body), replicated from the same tile record for the V producers: (1 when the body runs its block loop, block count, union chunk count)."""
        ti = cute.make_tensor(mTI.iterator + Int64(b0 * nqt_k + qt0) * TI_W, cute.make_layout(TI_W))
        if const_expr(HMASK_W == 1):
            alive = (ti[2] >> h) & Int32(1)
        else:
            alive = (ti[2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
        jlo = ti[0]
        jhi = ti[1]
        jlo = jlo - jlo % TN
        nt = Int32(0)
        ucnt = Int32(1)
        U = ti[3]
        if U >= 0:
            nt = (U + TN - 1) // TN
            ucnt = cute.math.max(U // CW, Int32(1))
        else:
            if jhi >= jlo:
                nt = (jhi - jlo + TN) // TN
        run = Int32(0)
        if (ti[7] == mode) & (alive != 0) & (nt > 0):
            run = Int32(1)
        return run, nt, ucnt

    @cute.jit
    def vprod_issue(
        self,
        atom_cp: cute.CopyAtom,
        mV: cute.Tensor,
        vbase: Int64,
        v_sN: Int64,
        sVS: cute.Tensor,
        t: Int32,
        ucnt: Int32,
        Nc: Int32,
        ptid: Int32,
    ):
        """Stage V block t of the small-column identity union (the pre-QK K blocks' columns) into sVS."""
        cbv = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
        for m in cutlass.range_constexpr(CPS):
            cbv[m] = cute.math.min(t * Int32(CPS) + Int32(m), ucnt - Int32(1)) * Int32(CW)
        self.load_blk32(atom_cp, mV, vbase, v_sN, sVS, cbv, Nc, ptid)

    @cute.jit
    def softmax_ws(
        self,
        t: Int32,
        ptid: Int32,
        tiled_mma: cute.TiledMma,
        sPre: cute.Tensor,
        sPair: cute.Tensor,
        pPb: cute.Pointer,
        scale2: Float32,
        m_refL: Float32,
        cm_m2: Float32,
    ):
        """Block t's probabilities exactly as the attention warp of thread ptid computes them (fused-gate row16, post-loop score scatter): raw QK from sPre, scale / cap, pair bias + taper, final-score retention in the pair plane, exp2 against the fixed reference, into probability buffer t % 2."""
        thr_mma = tiled_mma.get_slice(ptid)
        tScS = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((16, TN))))
        acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, TN)), Float32)
        sp_t = cute.make_tensor(
            sPre.iterator + cute.assume((t * Int32(128) + ptid) * Int32(4), divby=4),
            cute.make_layout(4),
        )
        for e_q in cutlass.range_constexpr(4):
            acc_S[e_q] = sp_t[e_q]
        acc_S_mn = _mn_view(acc_S)
        NR = cute.size(acc_S_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        kb = t * Int32(TN)
        cm_ninf = Float32(float("-inf"))
        pmask_p = Int32(0)
        kband_c = Boolean(False)
        for r_c in cutlass.range_constexpr(NR):
            for c2_c in cutlass.range_constexpr(NCS // 2):
                xa_c, xb_c = cute.arch.mul_packed_f32x2(
                    (acc_S_mn[r_c, 2 * c2_c], acc_S_mn[r_c, 2 * c2_c + 1]), (scale2, scale2)
                )
                acc_S_mn[r_c, 2 * c2_c] = xa_c
                acc_S_mn[r_c, 2 * c2_c + 1] = xb_c
                kband_c = kband_c | cut_cap_band(xa_c) | cut_cap_band(xb_c)
        if cute.arch.vote_any_sync(kband_c):
            for r_c in cutlass.range_constexpr(NR):
                for c_c in cutlass.range_constexpr(NCS):
                    acc_S_mn[r_c, c_c] = cut_cap_l2(acc_S_mn[r_c, c_c])[0]
        else:
            for r_c in cutlass.range_constexpr(NR):
                for c_c in cutlass.range_constexpr(NCS):
                    acc_S_mn[r_c, c_c] = cut_cap_l2_clamp(acc_S_mn[r_c, c_c])
        for r_sx in cutlass.range_constexpr(NR):
            row_sx = tScS[r_sx, 0][0]
            for c2_sx in cutlass.range_constexpr(NCS // 2):
                col_sx = tScS[r_sx, 2 * c2_sx][1]
                bv_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                bp_sx = cute.make_tensor(
                    sPair.iterator
                    + cute.assume(
                        row_sx * self.gate_cap + ((kb + col_sx) ^ ((row_sx & Int32(3)) * Int32(8))),
                        divby=2,
                    ),
                    cute.make_layout(2),
                )
                bv_sx.store(bp_sx.load())
                tt_sx = cute.make_tensor(
                    sPair.iterator
                    + cute.assume(
                        16 * self.gate_cap
                        + row_sx * self.gate_cap
                        + ((kb + col_sx) ^ ((row_sx & Int32(3)) * Int32(8))),
                        divby=2,
                    ),
                    cute.make_layout(2),
                ).load()
                sc_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                lg_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                for e2 in cutlass.range_constexpr(2):
                    bvl = bv_sx[e2]
                    live2 = bvl > cm_ninf
                    if const_expr(self.mask_handoff):
                        if live2:
                            pmask_p = pmask_p | (Int32(1) << ((col_sx + Int32(e2)) >> 3))
                    bvf = cute.arch.fmax(bvl, cm_m2) if live2 else bvl
                    tx_sx = tt_sx[e2]
                    tx_sx = cute.arch.fmax(tx_sx, Float32(0.0))
                    zc = tx_sx * acc_S_mn[r_sx, 2 * c2_sx + e2]
                    sc_sx[e2] = zc + (bvf - bvl) if live2 else zc
                    lg_sx[e2] = zc + bvf
                bp_sx.store(sc_sx.load())
                lga_sx = lg_sx[0]
                lgb_sx = lg_sx[1]
                acc_S_mn[r_sx, 2 * c2_sx] = lga_sx
                acc_S_mn[r_sx, 2 * c2_sx + 1] = lgb_sx
        for r_sx in cutlass.range_constexpr(NR):
            for cj in cutlass.range_constexpr(NCS // 2):
                acc_S_mn[r_sx, 2 * cj] = cute.math.exp2(
                    acc_S_mn[r_sx, 2 * cj] - m_refL, fastmath=True
                )
                acc_S_mn[r_sx, 2 * cj + 1] = cute.math.exp2(
                    acc_S_mn[r_sx, 2 * cj + 1] - m_refL, fastmath=True
                )
        sPb = cute.make_tensor(
            pPb + (t % Int32(2)) * Int32(PB_FLOATS), cute.make_layout((16, TN), stride=(TN + 8, 1))
        )
        for r_sx in cutlass.range_constexpr(NR):
            for c_sx in cutlass.range_constexpr(NCS):
                sPb[tScS[r_sx, c_sx][0], tScS[r_sx, c_sx][1]] = acc_S_mn[r_sx, c_sx]
        if const_expr(self.mask_handoff):
            pmask_p = cute.arch.warp_redux_sync(pmask_p, "or")
            if (ptid & Int32(31)) == Int32(0):
                sPbI = cute.make_tensor(cute.recast_ptr(sPb.iterator, dtype=Int32), sPb.layout)
                sPbI[ptid >> 5, TN] = pmask_p

    @cute.jit
    def vprod_scatter(
        self,
        mCnt: cute.Tensor,
        mWJ: cute.Tensor,
        mWSC: cute.Tensor,
        sPair: cute.Tensor,
        b0: Int32,
        r0: Int32,
        N: Int32,
        ws0: Int64,
        slot: Int32,
        h: Int32,
        ptid: Int32,
    ):
        """Run the attention warps' ordered post-loop slot-score scatter on the producer warps."""
        lane = ptid % 32
        wrow = lane // 8 + 4 * (ptid // 32)
        whalf = lane % 8
        bN64 = Int64(b0) * Int64(N)
        wi = r0 + wrow
        wcnt = Int32(0)
        if wi < N:
            wcnt = mCnt[bN64 + Int64(wi)] & Int32(0xFFFFF)
        wwi = bN64 + Int64(wi) - ws0
        wj_r = cute.make_tensor(mWJ.iterator + wwi * slot, cute.make_layout(slot))
        wsc_r = cute.make_tensor(
            mWSC.iterator + wwi * (slot * HL_) + Int64(h) * slot, cute.make_layout(slot)
        )
        for mb in cutlass.range((wcnt + 8 * LW_U - 1) // (8 * LW_U), unroll=1):
            bj = cute.make_rmem_tensor(cute.make_layout(LW_U), Int32)
            for u in cutlass.range_constexpr(LW_U):
                k = cute.math.min(mb * (8 * LW_U) + whalf + 8 * u, wcnt - 1)
                bj[u] = wj_r[k]
            for u in cutlass.range_constexpr(LW_U):
                k = mb * (8 * LW_U) + whalf + 8 * u
                if k < wcnt:
                    wsc_r[k] = sPair[
                        wrow * self.gate_cap + (bj[u] ^ ((wrow & Int32(3)) * Int32(8)))
                    ]

    @cute.jit
    def vprod_loop(
        self,
        atom_cp: cute.CopyAtom,
        mV: cute.Tensor,
        vbase: Int64,
        v_sN: Int64,
        sVS: cute.Tensor,
        sV: cute.Tensor,
        xv: cute.Tensor,
        run: Int32,
        nt: Int32,
        ucnt: Int32,
        Nc: Int32,
        ptid: Int32,
        smp: cutlass.Constexpr[bool],
        tiled_mma: cute.TiledMma,
        sPre: cute.Tensor,
        sPair: cute.Tensor,
        pPb: cute.Pointer,
        scale2: Float32,
        m_refL: Float32,
        cm_m2: Float32,
        mCnt: cute.Tensor,
        mWJ: cute.Tensor,
        mWSC: cute.Tensor,
        b0: Int32,
        r0: Int32,
        N: Int32,
        ws0: Int64,
        slot: Int32,
        h: Int32,
    ):
        """Retired gate warps after the joint handoff: V(0) is already in registers (xv) and V(1) in flight."""
        if run != 0:
            if const_expr(smp):
                self.softmax_ws(Int32(0), ptid, tiled_mma, sPre, sPair, pPb, scale2, m_refL, cm_m2)
            _split_rows_store(xv, sV, 0, SKP, ptid)
            cute.arch.barrier_arrive(barrier_id=VP_FULL, number_of_threads=256)
            for t in cutlass.range(1, nt, unroll=1):
                cute.arch.cp_async_wait_group(0)
                xv.store(_split_rows_read(sVS, ptid).load())
                if t + 1 < nt:
                    self.vprod_issue(atom_cp, mV, vbase, v_sN, sVS, t + 1, ucnt, Nc, ptid)
                cute.arch.cp_async_commit_group()
                if const_expr(smp):
                    self.softmax_ws(t, ptid, tiled_mma, sPre, sPair, pPb, scale2, m_refL, cm_m2)
                cute.arch.barrier(barrier_id=VP_EMPTY, number_of_threads=256)
                _split_rows_store(xv, sV, 0, SKP, ptid)
                cute.arch.barrier_arrive(barrier_id=VP_FULL, number_of_threads=256)
            if const_expr(smp and PSCAT):
                cute.arch.barrier(barrier_id=2, number_of_threads=128)
                self.vprod_scatter(mCnt, mWJ, mWSC, sPair, b0, r0, N, ws0, slot, h, ptid)
        cute.arch.cp_async_wait_group(0)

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
    def block_bases(
        self,
        cb4: cute.Tensor,
        kb: Int32,
        gat: Int32,
        idx_src: cute.Tensor,
        ucnt: Int32,
        ck: cutlass.Constexpr,
        ident: cutlass.Constexpr = False,
    ):
        """The CPS eight-row bases of key block kb (block row rr = cb4[rr // CW] + rr % CW)."""
        if const_expr(ck):
            cb = kb
            if gat != 0:
                cb = idx_src[cute.math.min(kb >> 5, ucnt - 1)] * TN
            for m in cutlass.range_constexpr(CPS):
                cb4[m] = cb + CW * m
        else:
            kc = kb // CW
            umax = ucnt - 1
            for m in cutlass.range_constexpr(CPS):
                c = kc + m
                if const_expr(ident):
                    c = cute.math.min(kc + m, umax)
                else:
                    if gat != 0:
                        c = idx_src[cute.math.min(kc + m, umax)]
                cb4[m] = c

    @cute.jit
    def cw_bases(self, cid: cute.Tensor, cb4: cute.Tensor):
        """Scale raw CW-chunk IDs at the point where a K/V block load consumes them."""
        for m in cutlass.range_constexpr(CPS):
            cb4[m] = cid[m] * CW

    @cute.jit
    def load_blk32(
        self,
        atom_cp: cute.CopyAtom,
        mX: cute.Tensor,
        xbase: Int64,
        x_sN: Int64,
        sF: cute.Tensor,
        cb4: cute.Tensor,
        N: Int32,
        tidx: Int32,
        hsel=None,
        pitch: cutlass.Constexpr[int] = DH_,
    ):
        """TN rows (row rr = cb4[rr // CW] + rr % CW, clamped to N) of a strided fp32 operand -> the fp32 staging, row-major (TN, DH)."""
        rq = tidx // 16
        c4 = (tidx % 16) * 4
        for it in cutlass.range_constexpr(TN // 8):
            rr = 8 * it + rq
            row = cute.math.min(cb4[it] + rq, N - 1)
            if const_expr(hsel is None):
                for hc in cutlass.range_constexpr(2):
                    src = cute.make_tensor(
                        mX.iterator
                        + cute.assume(xbase + Int64(row) * x_sN + Int64(c4 + 64 * hc), divby=4),
                        cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                    )
                    dst = cute.make_tensor(
                        sF.iterator + cute.assume(rr * pitch + c4 + 64 * hc, divby=4),
                        cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                    )
                    cute.copy(atom_cp, src, dst)
            else:
                src = cute.make_tensor(
                    mX.iterator
                    + cute.assume(xbase + Int64(row) * x_sN + Int64(c4 + 64 * hsel), divby=4),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                dst = cute.make_tensor(
                    sF.iterator + cute.assume(rr * DH_ + c4 + 64 * hsel, divby=4),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                cute.copy(atom_cp, src, dst)

    @cute.jit
    def load_q_pieces(
        self,
        atom_cp: cute.CopyAtom,
        mQ: cute.Tensor,
        qbase: Int64,
        q_sN: Int64,
        r0: Int32,
        N: Int32,
        sF: cute.Tensor,
        sQ: cute.Tensor,
        tidx: Int32,
    ):
        """Overlap the first TN rows' cp.async with direct split/store of the second TN rows."""
        qcb = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
        for m in cutlass.range_constexpr(CPS):
            qcb[m] = r0 + CW * m
        self.load_blk32(atom_cp, mQ, qbase, q_sN, sF, qcb, N, tidx)
        cute.arch.cp_async_commit_group()
        rq = tidx // 16
        c4 = (tidx % 16) * 4
        for it in cutlass.range_constexpr(TN // 8):
            rr = 8 * it + rq
            row = cute.math.min(r0 + TN + rr, N - 1)
            xv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            for hc in cutlass.range_constexpr(2):
                src = cute.make_tensor(
                    mQ.iterator
                    + cute.assume(qbase + Int64(row) * q_sN + Int64(c4 + 64 * hc), divby=4),
                    cute.make_layout(4),
                )
                cute.make_tensor(xv.iterator + 4 * hc, cute.make_layout(4)).store(src.load())
            pcs = _split3_ssa(xv.load())
            for pc in cutlass.range_constexpr(3):
                pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                pr.store(pcs[pc])
                for hc in cutlass.range_constexpr(2):
                    doff = pc * SQP + (TN + rr) * PLD + c4 + 64 * hc
                    cute.make_tensor(
                        sQ.iterator + cute.assume(doff, divby=4), cute.make_layout(4)
                    ).store(cute.make_tensor(pr.iterator + 4 * hc, cute.make_layout(4)).load())
        cute.arch.cp_async_wait_group(0)
        _split_rows(sF, sQ, 0, SQP, tidx)

    @cute.jit
    def load_q_hi_rows(
        self,
        mQ: cute.Tensor,
        qbase: Int64,
        q_sN: Int64,
        r0: Int32,
        N: Int32,
        sQ: cute.Tensor,
        tidx: Int32,
    ):
        """Q rows [r0 + TN, r0 + 2 TN): direct 16-byte loads, split in registers, three 16-byte piece stores."""
        rq = tidx // 16
        c4 = (tidx % 16) * 4
        for it in cutlass.range_constexpr(TN // 8):
            rr = 8 * it + rq
            row = cute.math.min(r0 + TN + rr, N - 1)
            xv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            for hc in cutlass.range_constexpr(2):
                src = cute.make_tensor(
                    mQ.iterator
                    + cute.assume(qbase + Int64(row) * q_sN + Int64(c4 + 64 * hc), divby=4),
                    cute.make_layout(4),
                )
                cute.make_tensor(xv.iterator + 4 * hc, cute.make_layout(4)).store(src.load())
            pcs = _split3_ssa(xv.load())
            for pc in cutlass.range_constexpr(3):
                pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                pr.store(pcs[pc])
                for hc in cutlass.range_constexpr(2):
                    doff = pc * SQP + (TN + rr) * PLD + c4 + 64 * hc
                    cute.make_tensor(
                        sQ.iterator + cute.assume(doff, divby=4), cute.make_layout(4)
                    ).store(cute.make_tensor(pr.iterator + 4 * hc, cute.make_layout(4)).load())

    @cute.jit
    def load_q_rows16(
        self,
        mQ: cute.Tensor,
        qbase: Int64,
        q_sN: Int64,
        r0: Int32,
        N: Int32,
        sQ: cute.Tensor,
        tidx: Int32,
    ):
        rq = tidx // 16
        c4 = (tidx % 16) * 4
        for it in cutlass.range_constexpr(2):
            rr = 8 * it + rq
            row = cute.math.min(r0 + rr, N - 1)
            xv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            for hc in cutlass.range_constexpr(2):
                src = cute.make_tensor(
                    mQ.iterator
                    + cute.assume(qbase + Int64(row) * q_sN + Int64(c4 + 64 * hc), divby=4),
                    cute.make_layout(4),
                )
                cute.make_tensor(xv.iterator + 4 * hc, cute.make_layout(4)).store(src.load())
            pcs = _split3_ssa(xv.load())
            for pc in cutlass.range_constexpr(3):
                pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                pr.store(pcs[pc])
                for hc in cutlass.range_constexpr(2):
                    doff = pc * (16 * PLD) + rr * PLD + c4 + 64 * hc
                    cute.make_tensor(
                        sQ.iterator + cute.assume(doff, divby=4), cute.make_layout(4)
                    ).store(cute.make_tensor(pr.iterator + 4 * hc, cute.make_layout(4)).load())

    @cute.jit
    def prefetch(
        self,
        pf_j: cute.Tensor,
        pf_w: cute.Tensor,
        wj_r: cute.Tensor,
        wlw_r: cute.Tensor,
        k0: Int32,
        khi: Int32,
        pf_t: cute.Tensor,
        wlt_r: cute.Tensor,
        sst: cutlass.Constexpr[int] = 2,
    ):
        for u in cutlass.range_constexpr(cute.size(pf_j)):
            k = k0 + sst * u
            pf_t[u] = Float32(0.0)
            if const_expr(sst == 8):
                pf_j[u] = Int32(-1)
                pf_w[u] = Float32(0.0)
            if k < khi:
                pf_j[u] = wj_r[k]
                if const_expr(self.gate_cap == 0):
                    pf_w[u] = wlw_r[k]
                    pf_t[u] = wlt_r[k]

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
        sWSi = cute.make_tensor(cute.recast_ptr(sWS.iterator, dtype=Int32), sWS.layout)
        if tidx < nrow:
            i = i0 + tidx
            ic = cute.math.min(i, N - 1)
            gi = bN64 + ic
            sv = Int32(-1)
            if i < N:
                si = mSid[gi]
                if (mAmask[gi] != 0) & (si >= 0):
                    sv = si
            for e in cutlass.range_constexpr(3):
                sWS[row0 + tidx, e] = mPos[gi * 3 + e] * gsc
            sWSi[row0 + tidx, 3] = sv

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
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        cubic: Float32,
        N: Int32,
        PN: Int32,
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
        k_sN,
        v_sP: Int64,
        v_sH: Int64,
        v_sN,
        qoff: Int32,
        nqc: Int32,
        ws0: Int64,
        qoffd: Int32,
        nqd: Int32,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mWX: cute.Tensor,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        sw: Float32,
        sinv: Float32,
        sQ_layout: cute.Layout,
        sKV_layout: cute.Layout,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        tcopy32: cute.TiledCopy,
        Smem: cutlass.Constexpr,
        tiled_mma_d: cute.TiledMma,
    ):
        RT = 16 if self.row_split else TM
        QSP = RT * PLD
        lin, _, _ = cute.arch.block_idx()
        if const_expr(self.gate_cap == 0):
            cute.arch.griddepcontrol_launch_dependents()
        qt0 = Int32(0)
        hz = Int32(0)
        dsel = Int32(0)
        d_role = Boolean(False)
        PN if self.dws else (PN + DK_WARPS - 1) // DK_WARPS
        dense_n4 = HDN_ * self.dhsd * nqd
        if const_expr(self.only == 4):
            d_role = lin >= dense_n4
            if not d_role:
                ld = lin
                if const_expr(self.dhsd == 2):
                    dsel = ld & Int32(1)
                    ld = ld >> 1
                if const_expr(self.dhsd == 4):
                    dsel = ld & Int32(3)
                    ld = ld >> 2
                qt0 = ld // HDN_
                hz = ld - qt0 * HDN_
                qt0 = qt0 + qoffd
        elif const_expr(self.only == 3):
            ll = lin
            if const_expr(self.dhs == 2):
                dsel = ll & Int32(1)
                ll = ll >> 1
            if const_expr(self.dhs == 4):
                dsel = ll & Int32(3)
                ll = ll >> 2
            lh = Int32(0)
            qtl = ll
            if const_expr(self.hloop == 1):
                qtl = ll // HL_
                lh = ll - qtl * HL_
            qt0 = qtl + qoff
            hz = HDN_ + lh
        else:
            dense_n = HDN_ * self.dhsd * nqd
            if lin < dense_n:
                ld = lin
                if const_expr(self.dhsd == 2):
                    dsel = ld & Int32(1)
                    ld = ld >> 1
                if const_expr(self.dhsd == 4):
                    dsel = ld & Int32(3)
                    ld = ld >> 2
                qt0 = ld // HDN_
                hz = ld - qt0 * HDN_
                qt0 = qt0 + qoffd
            else:
                ll = lin - dense_n
                if const_expr(self.dhs == 2):
                    dsel = ll & Int32(1)
                    ll = ll >> 1
                if const_expr(self.dhs == 4):
                    dsel = ll & Int32(3)
                    ll = ll >> 2
                lh = Int32(0)
                qtl = ll
                if const_expr(self.hloop == 1):
                    qtl = ll // HL_
                    lh = ll - qtl * HL_
                qt0 = qtl + qoff
                hz = HDN_ + lh
        b0 = qt0 // nqt_k
        qt0 = qt0 - b0 * nqt_k
        hz + HL_
        if hz >= H_ - HL_:
            hz - (H_ - HL_)
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(Smem)
        sQ = st.sQ.get_tensor(sQ_layout)
        sK = st.sK.get_tensor(sKV_layout)
        sV = st.sK.get_tensor(sKV_layout)
        sF = st.sF.get_tensor(cute.make_layout(STG))
        sDen = st.sDen.get_tensor(
            cute.make_layout((RT // 16, 16, DEN_LD), stride=(16 * DEN_LD, DEN_LD, 1))
        )
        sWS = st.sDen.get_tensor(cute.make_layout((TM + 2 * TN, 4), stride=(4, 1)))
        sRow = st.sRow.get_tensor(cute.make_layout(1))
        sRed = st.sRed.get_tensor(cute.make_layout(4))
        sCol = st.sCol.get_tensor(cute.make_layout(4))
        sIdx = st.sIdx.get_tensor(cute.make_layout(KIDX))
        sO = st.sQ.get_tensor(cute.make_layout((RT, OLD), stride=(OLD, 1)), dtype=Float32)
        if const_expr(self.gate_ws):
            GATE_BASE = (Smem.size_in_bytes() + 15) // 16 * 16
            SCORE_BASE = GATE_BASE + (self.gate_cap + 16) * NB_ * 4 + 16 * 4
            PAIR_BASE = SCORE_BASE + (self.gate_cap // TN) * 128 * 4 * 4
            PAIR_N = 16 * self.gate_cap
            sPair = cute.make_tensor(
                cute.recast_ptr(sQ.iterator, dtype=Float32) + PAIR_BASE // 4,
                cute.make_layout(32 * self.gate_cap),
            )
            gt, _, _ = cute.arch.thread_idx()
            tgate = gt - Int32(128)
            gw, gl = tgate // Int32(32), tgate % Int32(32)
            gh0 = hz - HDN_
            gr0 = qt0 * TM + dsel * 16
            gnloc = cute.math.max(cute.math.min(Int32(16), N - gr0), Int32(0))
            gbN = Int64(b0) * Int64(N)
            gqb = Int64(b0) * gq_sP + Int64(gh0) * gq_sH
            gkb = Int64(b0) * gk_sP + Int64(gh0) * gk_sH
            gp = cute.recast_ptr(sQ.iterator, dtype=Float32) + GATE_BASE // 4
            sGk_g = cute.make_tensor(gp, cute.make_layout(self.gate_cap * NB_))
            sGq_g = cute.make_tensor(gp + self.gate_cap * NB_, cute.make_layout(16 * NB_))
            sOrd_g = cute.make_tensor(
                cute.recast_ptr(gp + (self.gate_cap + 16) * NB_, dtype=Int32), cute.make_layout(16)
            )
            sPre = cute.make_tensor(
                cute.recast_ptr(sQ.iterator, dtype=Float32) + SCORE_BASE // 4,
                cute.make_layout((self.gate_cap // TN) * 128 * 4),
            )
            sVS = cute.make_tensor(
                cute.recast_ptr(sQ.iterator, dtype=Float32)
                + (PAIR_BASE + 32 * self.gate_cap * 4) // 4,
                cute.make_layout(STG),
            )
            xv = cute.make_rmem_tensor(cute.make_layout(8 * (TN // 8)), Float32)
            vbp = Int64(b0) * v_sP + Int64(gh0) * v_sH
            vp_uc0 = cute.math.max((Nc + Int32(CW - 1)) // Int32(CW), Int32(1))
            if gt >= Int32(128):
                if const_expr(VPROD):
                    self.vprod_issue(
                        atom_cp, mV, vbp, Int64(v_sN), sVS, Int32(0), vp_uc0, Nc, tgate
                    )
                if tgate < 16:
                    sOrd_g[tgate] = tgate
                pb_init = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                pt_init = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                pb_init.fill(Float32(float("-inf")))
                pt_init.fill(Float32(-1.0))
                for itp in cutlass.range((PAIR_N + 511) // 512, unroll=1):
                    ep = (itp * 128 + tgate) * 4
                    if ep < PAIR_N:
                        cute.make_tensor(
                            sPair.iterator + cute.assume(ep, divby=4), cute.make_layout(4)
                        ).store(pb_init.load())
                        cute.make_tensor(
                            sPair.iterator + cute.assume(PAIR_N + ep, divby=4), cute.make_layout(4)
                        ).store(pt_init.load())
                if gnloc > Int32(0):
                    for itg in cutlass.range(2, unroll=2):
                        gc = itg * 128 + tgate
                        grl, gquad = gc // 16, gc % 16
                        grq = cute.math.min(grl, gnloc - Int32(1))
                        gsrcq = cute.make_tensor(
                            mGq.iterator
                            + cute.assume(
                                gqb + Int64(gr0 + grq) * gq_sN + Int64(gquad * 4), divby=4
                            ),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        gdstq = cute.make_tensor(
                            sGq_g.iterator + cute.assume(gc * 4, divby=4),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        cute.copy(atom_cp, gsrcq, gdstq)
                    for itg in cutlass.range((self.gate_cap * 16 + 127) // 128, unroll=1):
                        gc = itg * 128 + tgate
                        gj, gquad = gc // 16, gc % 16
                        if gj < Nc:
                            gsrck = cute.make_tensor(
                                mGk.iterator
                                + cute.assume(gkb + Int64(gj) * gk_sN + Int64(gquad * 4), divby=4),
                                cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                            )
                            gqz = (gquad & Int32(12)) | (
                                ((gquad & Int32(3)) + (gquad >> 2)) & Int32(3)
                            )
                            gdstk = cute.make_tensor(
                                sGk_g.iterator + cute.assume(gj * NB_ + gqz * 4, divby=4),
                                cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                            )
                            cute.copy(atom_cp, gsrck, gdstk)
                cute.arch.cp_async_commit_group()
            if gt >= Int32(128):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier(barrier_id=2, number_of_threads=128)
                if gnloc > Int32(0):
                    guc = cute.make_tensor(mUC.iterator, cute.make_layout(1))
                    _gate_rows_hn(
                        mGk,
                        mCnt,
                        mWD,
                        mWX,
                        mWLW,
                        mWLP,
                        mWJ,
                        guc,
                        sGk_g,
                        sGq_g,
                        sOrd_g,
                        N,
                        gr0,
                        gnloc,
                        gh0,
                        gbN,
                        gkb,
                        gk_sH,
                        gk_sN,
                        Int32(-1),
                        sw,
                        sinv,
                        gw,
                        gl,
                        ws0,
                        slot,
                        4,
                        1,
                        self.gate_cap,
                        True,
                        1,
                        Int32(0),
                        RAD_CLAMP_SOFT_KNEE,
                        False,
                        Int32(0),
                        Int32(0),
                        True,
                        (PAIR_BASE - GATE_BASE) // 4,
                    )
                if const_expr(VPROD):
                    vp_run, vp_nt, vp_uc = self.vprod_plan(mTI, b0, qt0, nqt_k, gh0, mode)
                    if vp_run != 0:
                        xv.store(_split_rows_read(sVS, tgate).load())
                        if vp_nt > 1:
                            self.vprod_issue(
                                atom_cp, mV, vbp, Int64(v_sN), sVS, Int32(1), vp_uc0, Nc, tgate
                            )
                    cute.arch.cp_async_commit_group()
            else:
                self.pre_qk_ws(
                    mQ,
                    mK,
                    mV,
                    b0,
                    gh0,
                    gr0,
                    N,
                    Nc,
                    q_sP,
                    q_sH,
                    q_sN,
                    k_sP,
                    k_sH,
                    k_sN,
                    v_sP,
                    v_sH,
                    v_sN,
                    sQ,
                    sK,
                    sF,
                    sPre,
                    tiled_mma,
                    atom_cp,
                    cute.make_tensor(
                        cute.recast_ptr(sQ.iterator, dtype=Float32)
                        + (PAIR_BASE + 32 * self.gate_cap * 4 + STG * 4 + 2 * PB_FLOATS * 4) // 4,
                        cute.make_layout(STG),
                    ),
                )
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.barrier()
        elif const_expr(self.gate_cap > 0):
            gt, _, _ = cute.arch.thread_idx()
            gw, gl = gt // 32, gt % 32
            gh0 = hz - HDN_
            gr0 = qt0 * TM + dsel * 16
            gnloc = cute.math.max(cute.math.min(Int32(16), N - gr0), Int32(0))
            gbN = Int64(b0) * Int64(N)
            gqb = Int64(b0) * gq_sP + Int64(gh0) * gq_sH
            gkb = Int64(b0) * gk_sP + Int64(gh0) * gk_sH
            gp = cute.recast_ptr(sQ.iterator, dtype=Float32)
            sGk_g = cute.make_tensor(gp, cute.make_layout(self.gate_cap * NB_))
            sGq_g = cute.make_tensor(gp + self.gate_cap * NB_, cute.make_layout(16 * NB_))
            sOrd_g = cute.make_tensor(
                cute.recast_ptr(gp + (self.gate_cap + 16) * NB_, dtype=Int32), cute.make_layout(16)
            )
            if gt < 16:
                sOrd_g[gt] = gt
            if gnloc > Int32(0):
                for itg in cutlass.range(2, unroll=2):
                    gc = itg * 128 + gt
                    grl, gquad = gc // 16, gc % 16
                    grq = cute.math.min(grl, gnloc - Int32(1))
                    gsrcq = cute.make_tensor(
                        mGq.iterator
                        + cute.assume(gqb + Int64(gr0 + grq) * gq_sN + Int64(gquad * 4), divby=4),
                        cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                    )
                    gdstq = cute.make_tensor(
                        sGq_g.iterator + cute.assume(gc * 4, divby=4),
                        cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                    )
                    cute.copy(atom_cp, gsrcq, gdstq)
                for itg in cutlass.range((self.gate_cap * 16 + 127) // 128, unroll=1):
                    gc = itg * 128 + gt
                    gj, gquad = gc // 16, gc % 16
                    if gj < Nc:
                        gsrck = cute.make_tensor(
                            mGk.iterator
                            + cute.assume(gkb + Int64(gj) * gk_sN + Int64(gquad * 4), divby=4),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        gqz = (gquad & Int32(12)) | (((gquad & Int32(3)) + (gquad >> 2)) & Int32(3))
                        gdstk = cute.make_tensor(
                            sGk_g.iterator + cute.assume(gj * NB_ + gqz * 4, divby=4),
                            cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                        )
                        cute.copy(atom_cp, gsrck, gdstk)
            cute.arch.cp_async_commit_group()
            gpair_off = (
                (max((self.gate_cap + 16) * NB_ + 16, (Smem.size_in_bytes() + 3) // 4) + 31) // 32
            ) * 32
            gqpiece_off = gpair_off + 32 * self.gate_cap
            sQ_early = cute.make_tensor(
                cute.recast_ptr(gp + gqpiece_off, dtype=self.dtype), sQ_layout
            )
            self.load_q_rows16(mQ, Int64(b0) * q_sP + Int64(gh0) * q_sH, q_sN, gr0, N, sQ_early, gt)
            sPair_g = cute.make_tensor(gp + gpair_off, cute.make_layout(32 * self.gate_cap))
            for pp in cutlass.range_constexpr(16 * self.gate_cap // 128):
                pc = gt + 128 * pp
                sPair_g[pc] = Float32(float("-inf"))
                sPair_g[16 * self.gate_cap + pc] = Float32(-1.0)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            gbm = cute.make_rmem_tensor(cute.make_layout(1), Int32)
            gbm[0] = Int32(0)
            if gnloc > Int32(0):
                guc = cute.make_tensor(mUC.iterator, cute.make_layout(1))
                _gate_rows_hn(
                    mGk,
                    mCnt,
                    mWD,
                    mWX,
                    mWLW,
                    mWLP,
                    mWJ,
                    guc,
                    sGk_g,
                    sGq_g,
                    sOrd_g,
                    N,
                    gr0,
                    gnloc,
                    gh0,
                    gbN,
                    gkb,
                    gk_sH,
                    gk_sN,
                    Int32(-1),
                    sw,
                    sinv,
                    gw,
                    gl,
                    ws0,
                    slot,
                    4,
                    1,
                    self.gate_cap,
                    True,
                    1,
                    Int32(0),
                    RAD_CLAMP_SOFT_KNEE,
                    False,
                    Int32(0),
                    Int32(0),
                    True,
                    gpair_off,
                    gbm,
                )
            if const_expr(BLK_SKIP):
                gbw_ = cute.arch.warp_redux_sync(gbm[0], "or")
                if gl == Int32(0):
                    cute.make_tensor(
                        cute.recast_ptr(sQ_early.iterator + 3 * QSP, dtype=Int32),
                        cute.make_layout(4),
                    )[gw] = gbw_
            cute.arch.barrier()
            sQ = sQ_early
        if const_expr(self.gate_ws):
            if gt < Int32(128):
                tir = Int64(b0) * Int64(nqt_k) + qt0
                hd = hz - HDN_ + HL_
                if const_expr(HMASK_W == 1):
                    dlive = (mTI[tir * TI_W + 2] >> hd) & Int32(1)
                else:
                    dlive = (mTI[tir * TI_W + 2 + 4 * (hd >> 5)] >> (hd & Int32(31))) & Int32(1)
                if const_expr(not self.skip_dense_zero):
                    if const_expr(self.row_split):
                        if dlive == 0:
                            self.zero_head(qt0 * TM + dsel * 16, b0, hd, N, mO32, mLSE)
                    else:
                        if (dlive == 0) & (dsel == 0):
                            self.zero_head(qt0 * TM, b0, hd, N, mO32, mLSE)
                if mTI[tir * TI_W + 7] == mode:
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
                        sF,
                        True,
                        dsel,
                    )
            else:
                if const_expr(VPROD):
                    vq_run, vq_nt, vq_uc = self.vprod_plan(mTI, b0, qt0, nqt_k, gh0, mode)
                    vq_m2 = mParams[3] * Float32(LOG2E)
                    vq_mref = Float32(20.0 * LOG2E + 13.0) + cute.arch.fmax(
                        mParams[3] * Float32(LOG2E), Float32(0.0)
                    )
                    self.vprod_loop(
                        atom_cp,
                        mV,
                        vbp,
                        Int64(v_sN),
                        sVS,
                        sV,
                        xv,
                        vq_run,
                        vq_nt,
                        vp_uc0,
                        Nc,
                        tgate,
                        SMPROD and LATE_WSC and self.gate_cap >= LATE_WSC_MIN_CAP,
                        tiled_mma,
                        sPre,
                        sPair,
                        cute.recast_ptr(sQ.iterator, dtype=Float32)
                        + (PAIR_BASE + 32 * self.gate_cap * 4 + STG * 4) // 4,
                        scale * Float32(LOG2E),
                        vq_mref,
                        vq_m2,
                        mCnt,
                        mWJ,
                        mWSC,
                        b0,
                        gr0,
                        N,
                        ws0,
                        slot,
                        gh0,
                    )
        elif const_expr(self.only == 4):
            if d_role:
                tidx_d, _, _ = cute.arch.thread_idx()
                wid_d = tidx_d // 32
                lane_d = tidx_d % 32
                pdA = cute.recast_ptr(sQ.iterator, dtype=cutlass.BFloat16)
                sA_d = cute.make_tensor(
                    pdA + wid_d * (3 * D_M * DA_LD),
                    cute.make_layout((D_M, 16, 3), stride=(DA_LD, 1, D_M * DA_LD)),
                )
                sB_d = cute.make_tensor(
                    pdA + (DK_WARPS * 3 * D_M * DA_LD + wid_d * (3 * 24 * DA_LD)),
                    cute.make_layout((24, 16, 3), stride=(DA_LD, 1, 24 * DA_LD)),
                )
                pdL = cute.recast_ptr(pdA + DK_WARPS * 3 * (D_M + 24) * DA_LD, dtype=Float32)
                sL_d = cute.make_tensor(
                    pdL + wid_d * (2 * D_M), cute.make_layout((2, D_M), stride=(D_M, 1))
                )
                gi_d = (lin - dense_n4) * DK_WARPS + wid_d
                if const_expr(self.dws):
                    gi_d = lin - dense_n4
                mine_d = Boolean(False)
                craw_d = Int32(0)
                bt_d = Int32(0)
                it_d = Int32(0)
                if gi_d < PN:
                    bt_d = gi_d // N
                    it_d = gi_d - bt_d * N
                    craw_d = mCnt[gi_d]
                    mine_d = mTI[(Int64(bt_d) * Int64(nqt_k) + it_d // TM) * TI_W + 7] == mode
                if const_expr(self.dws):
                    sP_d = cute.make_tensor(
                        pdL + DK_WARPS * 2 * D_M, cute.make_layout(DK_WARPS * 32 * D_PLD)
                    )
                    if const_expr(self.dhs > 1):
                        _dpair_row_ws(
                            gi_d,
                            wid_d,
                            lane_d,
                            sA_d,
                            sB_d,
                            sL_d,
                            sP_d,
                            tiled_mma_d,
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
                            mine_d,
                            craw_d,
                            bt_d,
                            it_d,
                        )
                    else:
                        _dpair_row_ws(
                            gi_d,
                            wid_d,
                            lane_d,
                            sA_d,
                            sB_d,
                            sL_d,
                            sP_d,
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
                            mine_d,
                            craw_d,
                            bt_d,
                            it_d,
                        )
                else:
                    if mine_d:
                        if const_expr(self.dhs > 1):
                            _dpair_row(
                                gi_d,
                                lane_d,
                                sA_d,
                                sB_d,
                                sL_d,
                                tiled_mma_d,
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
                                True,
                                craw_d,
                                bt_d,
                                it_d,
                            )
                        else:
                            _dpair_row(
                                gi_d,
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
                                True,
                                craw_d,
                                bt_d,
                                it_d,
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
                    sF,
                    dsel,
                )
        elif const_expr(self.only == 1):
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
                sF,
                dsel,
            )
        elif const_expr(self.only == 3):
            tir = Int64(b0) * Int64(nqt_k) + qt0
            hd = hz - HDN_ + HL_
            if const_expr(HMASK_W == 1):
                dlive = (mTI[tir * TI_W + 2] >> hd) & Int32(1)
            else:
                dlive = (mTI[tir * TI_W + 2 + 4 * (hd >> 5)] >> (hd & Int32(31))) & Int32(1)
            if const_expr(not self.skip_dense_zero):
                if const_expr(self.row_split):
                    if dlive == 0:
                        self.zero_head(qt0 * TM + dsel * 16, b0, hd, N, mO32, mLSE)
                else:
                    if (dlive == 0) & (dsel == 0):
                        self.zero_head(qt0 * TM, b0, hd, N, mO32, mLSE)
            if mTI[tir * TI_W + 7] == mode:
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
                    sF,
                    True,
                    dsel,
                )
        elif const_expr(self.only == 2):
            tir = Int64(b0) * Int64(nqt_k) + qt0
            hd = (hz if hz < HDN_ else hz - HDN_) + HL_
            if const_expr(HMASK_W == 1):
                dlive = (mTI[tir * TI_W + 2] >> hd) & Int32(1)
            else:
                dlive = (mTI[tir * TI_W + 2 + 4 * (hd >> 5)] >> (hd & Int32(31))) & Int32(1)
            if hz < HDN_:
                if dlive != 0:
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
                        sF,
                        dsel,
                    )
            else:
                if (dlive == 0) & (dsel == 0):
                    self.zero_head(qt0 * TM, b0, hd, N, mO32, mLSE)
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
                        sF,
                        True,
                        dsel,
                    )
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
                        sF,
                        True,
                        dsel,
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
                            sF,
                            True,
                            dsel,
                        )
                        cute.arch.barrier()
                    if const_expr(self.fuse_d):
                        tidx_d, _, _ = cute.arch.thread_idx()
                        wid_d = tidx_d // 32
                        lane_d = tidx_d % 32
                        pdA = cute.recast_ptr(sQ.iterator, dtype=cutlass.BFloat16)
                        sA_d = cute.make_tensor(
                            pdA + wid_d * (3 * D_M * DA_LD),
                            cute.make_layout((D_M, 16, 3), stride=(DA_LD, 1, D_M * DA_LD)),
                        )
                        sB_d = cute.make_tensor(
                            pdA + (DK_WARPS * 3 * D_M * DA_LD + wid_d * (3 * 24 * DA_LD)),
                            cute.make_layout((24, 16, 3), stride=(DA_LD, 1, 24 * DA_LD)),
                        )
                        pdL = cute.recast_ptr(
                            pdA + DK_WARPS * 3 * (D_M + 24) * DA_LD, dtype=Float32
                        )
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
                                    False,
                                    None,
                                    b0,
                                    i_d,
                                )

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
        k_sN,
        v_sP: Int64,
        v_sH: Int64,
        v_sN,
        ws0: Int64,
        sQ_layout: cute.Layout,
        sKV_layout: cute.Layout,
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
        sF: cute.Tensor,
        is_list: cutlass.Constexpr,
        dsel: Int32,
    ):
        RT = 16 if self.row_split else TM
        QSP = RT * PLD
        smp = self.gate_ws and VPROD and SMPROD and LATE_WSC and self.gate_cap >= LATE_WSC_MIN_CAP
        smask = smp and self.mask_handoff
        bsk = (
            bool(is_list)
            and self.row_split
            and self.gate_cap >= LATE_WSC_MIN_CAP
            and LATE_WSC
            and BLK_SKIP
            and not (self.gate_ws and VPROD)
        )
        bsk2 = bool(is_list) and self.gate_cap == 0 and self.row_split and BLK_SKIP2
        qhi = (
            QHI_CACHE and bool(is_list) and self.row_split and not self.gate_ws and not self.pair_qk
        )
        DHS = DH_ if self.row_split else DH_ // self.dhs
        hsel = None
        hsel_e = None
        if const_expr(self.dhs > 1 and not self.row_split):
            hsel_e = dsel
        pV0 = sV.iterator
        if const_expr(self.dhs == 2 and not self.row_split):
            hsel = dsel
            pV0 = sV.iterator + cute.assume(dsel * DHS, divby=DHS)
        if const_expr(self.dhs == 4 and not self.row_split):
            hsel = dsel >> 1
            pV0 = sV.iterator + cute.assume(dsel * DHS, divby=DHS)
        tidx, _, _ = cute.arch.thread_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        r0 = qt * TM + (dsel * 16 if self.row_split else 0)
        bN64 = Int64(b) * Int64(N)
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
        if const_expr(is_list and self.gate_cap > 0):
            umode = Int32(1)
            jlo = Int32(0)
            ntiles = Int32(self.gate_cap // TN)
            ucnt = cute.math.max((Nc + Int32(CW - 1)) // Int32(CW), Int32(1))
        elif const_expr(is_list):
            U = ti[3]
            if U >= 0:
                umode = Int32(1)
                jlo = Int32(0)
                ntiles = (U + TN - 1) // TN
                ucnt = cute.math.max(U // CW, Int32(1))
            else:
                if jhi >= jlo:
                    ntiles = (jhi - jlo + TN) // TN
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ0 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 0]))
        tSrQ1 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 1]))
        tSrQ2 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 2]))
        tSrK0 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        tSrK1 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 1]))
        tSrK2 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 2]))
        sVt = cute.composition(sV, cute.make_ordered_layout((DH_, TN, 3), order=(1, 0, 2)))
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT, DHS)), Float32)
        acc_O.fill(0.0)
        accP = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT, DHS)), Float32)
        accP_mn = _mn_view(accP)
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
        tSrQ = (tSrQ0, tSrQ1, tSrQ2)
        tSrK = (tSrK0, tSrK1, tSrK2)
        tSrQ_v = (s_thr_Q.retile(tSrQ0), s_thr_Q.retile(tSrQ1), s_thr_Q.retile(tSrQ2))
        tSrK_v = (s_thr_K.retile(tSrK0), s_thr_K.retile(tSrK1), s_thr_K.retile(tSrK2))
        if const_expr(not self.row_split):
            sKp_st = cute.make_tensor(
                sK.iterator, cute.make_layout((2 * CW, DH_, 3), stride=(PLD, 1, SKP))
            )
            tSrKp0 = thr_mma.make_fragment_B(thr_mma.partition_B(sKp_st[None, None, 0]))
            tSrKp1 = thr_mma.make_fragment_B(thr_mma.partition_B(sKp_st[None, None, 1]))
            tSrKp2 = thr_mma.make_fragment_B(thr_mma.partition_B(sKp_st[None, None, 2]))
            tSrKp = (tSrKp0, tSrKp1, tSrKp2)
            tSrKp_v = (s_thr_K.retile(tSrKp0), s_thr_K.retile(tSrKp1), s_thr_K.retile(tSrKp2))
        tiled_mma8 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, CW)),
            (1, 4, 1) if self.row_split else (4, 1, 1),
            permutation_mnk=(RT, 32 if self.row_split else 16, CW),
        )
        thr_mma8 = tiled_mma8.get_slice(tidx)
        tOrVt80 = thr_mma8.make_fragment_B(thr_mma8.partition_B(sVt[None, None, 0]))
        tOrVt81 = thr_mma8.make_fragment_B(thr_mma8.partition_B(sVt[None, None, 1]))
        tOrVt82 = thr_mma8.make_fragment_B(thr_mma8.partition_B(sVt[None, None, 2]))
        s_thr_V8 = cute.make_tiled_copy_B(ldsm_t, tiled_mma8).get_slice(tidx)
        tOsVt8 = s_thr_V8.partition_S(sVt)
        tOrVt8 = (tOrVt80, tOrVt81, tOrVt82)
        tOrVt8_v = (s_thr_V8.retile(tOrVt80), s_thr_V8.retile(tOrVt81), s_thr_V8.retile(tOrVt82))
        pv_kl = ((CW, 2), CPS)
        sVt_HL = cute.make_tensor(
            pV0, cute.make_layout((DHS, pv_kl), stride=(1, ((PLD, 2 * SKP), CW * PLD)))
        )
        sVt_HM = cute.make_tensor(
            pV0, cute.make_layout((DHS, pv_kl), stride=(1, ((PLD, SKP), CW * PLD)))
        )
        s_thr_V16 = cute.make_tiled_copy_B(ldsm_t, tiled_mma).get_slice(tidx)
        tOsV16 = (s_thr_V16.partition_S(sVt_HL), s_thr_V16.partition_S(sVt_HM))
        tOrV16 = (
            thr_mma.make_fragment_B(thr_mma.partition_B(sVt_HL)),
            thr_mma.make_fragment_B(thr_mma.partition_B(sVt_HM)),
        )
        tOrV16_v = (s_thr_V16.retile(tOrV16[0]), s_thr_V16.retile(tOrV16[1]))
        cS = cute.make_identity_tensor((RT, TN))
        tScS = _mn_view(thr_mma.partition_C(cS))
        cO = cute.make_identity_tensor((RT, DHS))
        tOcO = _mn_view(thr_mma.partition_C(cO))
        acc_O_mn = _mn_view(acc_O)
        if const_expr(self.row_split):
            canonical_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
                (1, 1, 1),
                permutation_mnk=(16, 16, 16),
            )
            canonical_thr = canonical_mma.get_slice(lane)
            pv_scores = cute.make_rmem_tensor(canonical_thr.partition_shape_C((16, TN)), Float32)
            canonical_c = _mn_view(canonical_thr.partition_C(cute.make_identity_tensor((16, TN))))
            pv_scores_mn = _mn_view(pv_scores)
            sProb = cute.make_tensor(sRow.iterator, cute.make_layout((16, TN), stride=(TN + 8, 1)))
        NR = cute.size(acc_O_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        NCO = cute.size(acc_O_mn, mode=[1])
        row_sum = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        m_refL = Float32(20.0 * LOG2E + 13.0) + cute.arch.fmax(
            mParams[3] * Float32(LOG2E), Float32(0.0)
        )
        for r in cutlass.range_constexpr(NR):
            row_sum[r] = Float32(0.0)
        hmv = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        for r in cutlass.range_constexpr(NR):
            i_hp = r0 + tScS[r, 0][0]
            hv_hp = Float32(0.0)
            if i_hp < N:
                hv_hp = mHm[(bN64 + i_hp) * H_ + h]
            hmv[r] = hv_hp
        META_NPF = 2 if (self.row_split and RS8) else NPF
        wrow = lane % 16
        whalf = lane // 16
        SST = 2
        sdw = wid
        if const_expr(self.row_split and RS8):
            SST = 8
            wrow = lane // 8 + 4 * wid
            whalf = lane % 8
            sdw = 0
        srow = wid * 16 + wrow
        if const_expr(self.row_split):
            srow = wrow
        wi = r0 + (0 if self.row_split else wid * 16) + wrow
        wcnt = Int32(0)
        wsorted = Int32(1)
        if const_expr(is_list):
            if wi < N:
                cnt_b = cute.make_tensor(mCnt.iterator + bN64, cute.make_layout(N))
                wraw = cnt_b[wi]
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
        if const_expr(self.dhs > 1):
            wsc_r = cute.make_tensor(
                mWSC.iterator + wwi * (slot * HL_) + Int64(h) * slot, cute.make_layout(slot)
            )
        cm_toff = Int64(cute.size(mWLW)) + wwi * slot
        if const_expr(self.gate_cap > 0):
            cm_toff = Int64(cute.size(mWLW)) + wwi * (slot * HL_) + Int64(h) * slot
        wlpT_r = cute.make_tensor(mWLP.iterator + cm_toff, cute.make_layout(slot))
        cm_pT = cute.recast_ptr(sIdx.iterator, dtype=Float32)
        if const_expr(self.gate_cap > 0):
            if const_expr(self.gate_ws):
                gate_ws_off = (Smem.size_in_bytes() + 15) // 16 * 4
                score_ws_off = gate_ws_off + (self.gate_cap + 16) * NB_ + 16
                pair_ws_off = score_ws_off + (self.gate_cap // TN) * 128 * 4
                sPre = cute.make_tensor(
                    cute.recast_ptr(sQ.iterator, dtype=Float32) + score_ws_off,
                    cute.make_layout((self.gate_cap // TN) * 128 * 4),
                )
                sPair = cute.make_tensor(
                    cute.recast_ptr(sQ.iterator, dtype=Float32) + pair_ws_off,
                    cute.make_layout(32 * self.gate_cap),
                )
                pPb_c = cute.recast_ptr(sQ.iterator, dtype=Float32) + (
                    pair_ws_off + 32 * self.gate_cap + STG
                )
            else:
                sPair = cute.make_tensor(
                    cute.recast_ptr(sQ.iterator, dtype=Float32) + (-32 * self.gate_cap),
                    cute.make_layout(32 * self.gate_cap),
                )
        cm_m2 = mParams[3] * Float32(LOG2E)
        cm_ninf = Float32(float("-inf"))
        scale2 = scale * Float32(LOG2E)
        ninf = Float32(float("-inf"))
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        vbase = Int64(b) * v_sP + Int64(h) * v_sH
        tcopy.get_slice(tidx)
        if anylive != 0:
            tcur = Int32(0)
            brem = Int32(0)
            nlive = ntiles
            useb = Boolean(False)
            if const_expr(bsk2):
                if (
                    (ntiles <= Int32(31))
                    & (Nc >= Int32(BLK_SKIP2_MIN_N))
                    & (Nc <= Int32(BLK_SKIP2_MAX_N))
                ):
                    bm2 = Int32(0)
                    if wcnt > Int32(0):
                        if wsorted != Int32(0):
                            ta0b = jlo // TN
                            for u_b in cutlass.range((ntiles - whalf + (SST - 1)) // SST, unroll=1):
                                tb_b = whalf + SST * u_b
                                if to_r[ta0b + tb_b + 1] != to_r[ta0b + tb_b]:
                                    bm2 = bm2 | (Int32(1) << tb_b)
                        else:
                            bm2 = (Int32(1) << ntiles) - Int32(1)
                    bm2 = cute.arch.warp_redux_sync(bm2, "or")
                    sColB = cute.make_tensor(
                        cute.recast_ptr(sCol.iterator, dtype=Int32), cute.make_layout(4)
                    )
                    if lane == 0:
                        sColB[wid] = bm2
                    self.attn_sync()
                    bm2 = (sColB[0] | sColB[1] | sColB[2] | sColB[3]) & (
                        (Int32(1) << ntiles) - Int32(1)
                    )
                    nlive = cute.arch.popc(bm2)
                    tcur = cute.arch.popc((bm2 & (Int32(0) - bm2)) - Int32(1))
                    brem = bm2 & (bm2 - Int32(1))
                    useb = Boolean(True)
            cur_lo = Int32(0)
            cur_hi = wcnt
            nx_lo = Int32(0)
            nx_hi = wcnt
            if const_expr(is_list and bsk2):
                t1b = Int32(1)
                if useb:
                    t1b = cute.arch.popc((brem & (Int32(0) - brem)) - Int32(1))
                if (wsorted != Int32(0)) & (wcnt > 0) & (ntiles > 0):
                    ta0 = jlo // TN
                    cur_lo = to_r[ta0 + tcur].to(Int32)
                    cur_hi = to_r[ta0 + tcur + 1].to(Int32)
                    nx_lo = cur_hi
                    if nlive > 1:
                        nx_lo = to_r[ta0 + t1b].to(Int32)
                        nx_hi = to_r[ta0 + t1b + 1].to(Int32)
            elif const_expr(is_list):
                if (wsorted != 0) & (wcnt > 0) & (ntiles > 0):
                    ta0 = jlo // TN
                    cur_lo = to_r[ta0].to(Int32)
                    cur_hi = to_r[ta0 + 1].to(Int32)
                    if ntiles > 1:
                        nx_hi = to_r[ta0 + 2].to(Int32)
            lwj = cute.make_rmem_tensor(cute.make_layout(LW_U), Int32)
            if const_expr(
                is_list and self.gate_cap >= LATE_WSC_MIN_CAP and LATE_WSC and not (smp and PSCAT)
            ):
                if wcnt > 0:
                    for u in cutlass.range_constexpr(LW_U):
                        lwj[u] = wj_r[cute.math.min(whalf + SST * u, wcnt - 1)]
            uc_r = cute.make_tensor(
                mUC.iterator + Int64(b * nqt_k + qt) * UCAP, cute.make_layout(UCAP)
            )
            cbk = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
            cbn = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
            cbs = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
            pf_j = cute.make_rmem_tensor(cute.make_layout(META_NPF), Int32)
            pf_w = cute.make_rmem_tensor(cute.make_layout(META_NPF), Float32)
            pf_j2 = cute.make_rmem_tensor(cute.make_layout(META_NPF), Int32)
            pf_w2 = cute.make_rmem_tensor(cute.make_layout(META_NPF), Float32)
            pf_t = cute.make_rmem_tensor(cute.make_layout(META_NPF), Float32)
            pf_t2 = cute.make_rmem_tensor(cute.make_layout(META_NPF), Float32)
            if const_expr(bsk):
                sBmw = cute.make_tensor(
                    cute.recast_ptr(sQ.iterator + 3 * QSP, dtype=Int32), cute.make_layout(4)
                )
                bm = (sBmw[0] | sBmw[1] | sBmw[2] | sBmw[3]) & ((Int32(1) << ntiles) - Int32(1))
                nlive = cute.arch.popc(bm)
                tcur = cute.arch.popc((bm & (Int32(0) - bm)) - Int32(1))
                brem = bm & (bm - Int32(1))
            if const_expr(self.gate_ws):
                if const_expr(not smask):
                    self.prefetch(
                        pf_j, pf_w, wj_r, wlp_r, cur_lo + whalf, cur_hi, pf_t, wlpT_r, SST
                    )
            elif const_expr(self.row_split):
                if nlive > 0:
                    self.block_bases(
                        cbk, jlo + tcur * TN, umode, uc_r, ucnt, False, self.gate_cap > 0
                    )
                    self.cw_bases(cbk, cbs)
                    self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbs, Nc, tidx)
                cute.arch.cp_async_commit_group()
                if const_expr(self.gate_cap == 0):
                    self.load_q_rows16(mQ, qbase, q_sN, r0, N, sQ, tidx)
                cute.arch.griddepcontrol_wait()
                self.prefetch(pf_j, pf_w, wj_r, wlp_r, cur_lo + whalf, cur_hi, pf_t, wlpT_r, SST)
            elif const_expr(self.hloop == 1):
                sQst = cute.make_tensor(
                    cute.recast_ptr(sK.iterator, dtype=Float32), cute.make_layout(STG)
                )
                qcb = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
                for m in cutlass.range_constexpr(CPS):
                    qcb[m] = r0 + CW * m
                self.load_blk32(atom_cp, mQ, qbase, q_sN, sQst, qcb, N, tidx)
                cute.arch.cp_async_commit_group()
                if nlive > 0:
                    self.block_bases(
                        cbk, jlo + tcur * TN, umode, uc_r, ucnt, False, self.gate_cap > 0
                    )
                    self.cw_bases(cbk, cbs)
                    self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbs, Nc, tidx)
                cute.arch.cp_async_commit_group()
                self.load_q_hi_rows(mQ, qbase, q_sN, r0, N, sQ, tidx)
                cute.arch.cp_async_wait_group(1)
                _split_rows(sQst, sQ, 0, SQP, tidx)
                if const_expr(is_list):
                    cute.arch.griddepcontrol_wait()
                    self.prefetch(pf_j, pf_w, wj_r, wlp_r, cur_lo + whalf, cur_hi, pf_t, wlpT_r)
            else:
                self.load_q_pieces(atom_cp, mQ, qbase, q_sN, r0, N, sF, sQ, tidx)
                if nlive > 0:
                    self.block_bases(
                        cbk, jlo + tcur * TN, umode, uc_r, ucnt, False, self.gate_cap > 0
                    )
                    self.cw_bases(cbk, cbs)
                    self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbs, Nc, tidx)
                cute.arch.cp_async_commit_group()
                if const_expr(is_list):
                    cute.arch.griddepcontrol_wait()
                    self.prefetch(pf_j, pf_w, wj_r, wlp_r, cur_lo + whalf, cur_hi, pf_t, wlpT_r)
            for it_b in cutlass.range(nlive, unroll=1):
                t = it_b
                hasn = it_b + 1 < nlive
                tn = it_b + 1
                if const_expr(bsk):
                    t = tcur
                    hasn = brem != Int32(0)
                    tn = cute.arch.popc((brem & (Int32(0) - brem)) - Int32(1))
                elif const_expr(bsk2):
                    if useb:
                        t = tcur
                        hasn = brem != Int32(0)
                        tn = cute.arch.popc((brem & (Int32(0) - brem)) - Int32(1))
                t % 2
                kb = jlo + t * TN
                kbn = jlo + tn * TN
                if hasn:
                    self.block_bases(cbn, kbn, umode, uc_r, ucnt, False, self.gate_cap > 0)
                if const_expr(is_list and not bsk and not smask):
                    if hasn:
                        nlo = nx_lo if const_expr(bsk2) else cur_hi
                        if wsorted == 0:
                            nlo = Int32(0)
                        self.prefetch(
                            pf_j2, pf_w2, wj_r, wlp_r, nlo + whalf, nx_hi, pf_t2, wlpT_r, SST
                        )
                nrem = Int32(0)
                pmask = Int32(0)
                if const_expr(is_list and not smask):
                    if const_expr(self.gate_cap > 0):
                        nrem = cute.math.max(
                            (cur_hi - cur_lo - whalf + (SST - 1)) // SST - META_NPF, Int32(0)
                        )
                        for cc in cutlass.range_constexpr(TN // 8):
                            pc = kb + whalf + 8 * cc
                            tp = sPair[
                                16 * self.gate_cap
                                + srow * self.gate_cap
                                + (pc ^ ((srow & Int32(3)) * Int32(8)))
                            ]
                            if tp >= Float32(0.0):
                                pmask = pmask | (Int32(1) << cc)
                    else:
                        if (not self.row_split) or RS8 or wid == 0:
                            nrem = cute.math.max(
                                (cur_hi - cur_lo - whalf + (SST - 1)) // SST - META_NPF, Int32(0)
                            )
                            hv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            hv4.fill(ninf)
                            IR0 = 4 * wid if const_expr(self.row_split and RS8) else wid * 16
                            for q in cutlass.range_constexpr(
                                (4 if (self.row_split and RS8) else 16) * TN // 128
                            ):
                                e = (lane + 32 * q) * 4
                                hrow = cute.make_tensor(
                                    sDen.iterator
                                    + cute.assume((IR0 + e // TN) * DEN_LD + e % TN, divby=4),
                                    cute.make_layout(4),
                                )
                                hrow.store(hv4.load())
                                hz2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                hz2.fill(0.0)
                                for cm_h in cutlass.range_constexpr(2):
                                    if const_expr(self.row_split):
                                        cute.make_tensor(
                                            cm_tptr16(
                                                sDen, cm_pT, IR0 + e // TN, e % TN + 2 * cm_h, 8
                                            ),
                                            cute.make_layout(2),
                                        ).store(hz2.load())
                                    else:
                                        cute.make_tensor(
                                            cm_tptr(
                                                sDen, cm_pT, IR0 + e // TN, e % TN + 2 * cm_h, 8
                                            ),
                                            cute.make_layout(2),
                                        ).store(hz2.load())
                            cute.arch.sync_warp()
                            nlane = (cur_hi - cur_lo - whalf + (SST - 1)) // SST
                            for u in cutlass.range_constexpr(META_NPF):
                                jj = pf_j[u] - kb
                                lp = pf_w[u]
                                cm_tu = pf_t[u]
                                if (Int32(u) < nlane) & (jj >= 0) & (jj < TN) & (lp == lp):
                                    sDen[sdw, wrow, jj] = lp
                                    if const_expr(self.row_split):
                                        cute.make_tensor(
                                            cm_tptr16(sDen, cm_pT, srow, jj, 4), cute.make_layout(1)
                                        )[0] = cm_tu
                                    else:
                                        cute.make_tensor(
                                            cm_tptr(sDen, cm_pT, srow, jj, 4), cute.make_layout(1)
                                        )[0] = cm_tu
                                    pmask = pmask | (Int32(1) << (jj >> 3))
                            for mb in cutlass.range((nrem + NB8 - 1) // NB8, unroll=1):
                                bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                                bw = cute.make_rmem_tensor(cute.make_layout(NB8), Float32)
                                bt = cute.make_rmem_tensor(cute.make_layout(NB8), Float32)
                                for u in cutlass.range_constexpr(NB8):
                                    k = cute.math.min(
                                        cur_lo + whalf + SST * (META_NPF + NB8 * mb + u), cur_hi - 1
                                    )
                                    bj[u] = wj_r[k]
                                    bw[u] = wlp_r[k]
                                    bt[u] = wlpT_r[k]
                                for u in cutlass.range_constexpr(NB8):
                                    k = cur_lo + whalf + SST * (META_NPF + NB8 * mb + u)
                                    jj = bj[u] - kb
                                    lp = bw[u]
                                    ok = (k < cur_hi) & (jj >= 0) & (jj < TN) & (lp == lp)
                                    if const_expr(self.row_split and RS8):
                                        if ok:
                                            sDen[sdw, wrow, jj] = lp
                                    else:
                                        jjs = jj if ok else Int32(TN + whalf)
                                        sDen[sdw, wrow, jjs] = lp
                                    if ok:
                                        if const_expr(self.row_split):
                                            cute.make_tensor(
                                                cm_tptr16(sDen, cm_pT, srow, jj, 4),
                                                cute.make_layout(1),
                                            )[0] = bt[u]
                                        else:
                                            cute.make_tensor(
                                                cm_tptr(sDen, cm_pT, srow, jj, 4),
                                                cute.make_layout(1),
                                            )[0] = bt[u]
                                    if ok:
                                        pmask = pmask | (Int32(1) << (jj >> 3))
                            cute.arch.sync_warp()
                if const_expr(self.row_split and not smask):
                    if const_expr(RS8):
                        cm0 = cute.arch.warp_redux_sync(pmask, "or")
                        if lane == 0:
                            sRed[wid] = cm0
                    else:
                        if wid == 0:
                            cm0 = cute.arch.warp_redux_sync(pmask, "or")
                            if lane == 0:
                                sRed[0] = cm0
                cute.arch.cp_async_wait_group(0)
                if const_expr(self.gate_ws):
                    if const_expr(not smask):
                        self.attn_sync()
                    if const_expr(not VPROD):
                        _split_rows(sF, sV, 0, SKP, tidx, hsel)
                        if t + 1 < ntiles:
                            self.cw_bases(cbn, cbs)
                            self.load_blk32(
                                atom_cp, mV, vbase, Int64(v_sN), sF, cbs, Nc, tidx, hsel
                            )
                        cute.arch.cp_async_commit_group()
                elif const_expr(self.early_kv):
                    xk_reg = _split_rows_read(sF, tidx)
                    self.load_blk32(atom_cp, mV, vbase, Int64(v_sN), sF, cbs, Nc, tidx, hsel)
                    cute.arch.cp_async_commit_group()
                    self.attn_sync()
                    _split_rows_store(xk_reg, sK, 0, SKP, tidx)
                else:
                    self.attn_sync()
                    _split_rows(sF, sK, 0, SKP, tidx)
                    self.load_blk32(atom_cp, mV, vbase, Int64(v_sN), sF, cbs, Nc, tidx, hsel)
                    cute.arch.cp_async_commit_group()
                if const_expr(not self.gate_ws):
                    self.attn_sync()
                if const_expr(qhi):
                    if it_b == Int32(0):
                        for kk_q in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                            cute.copy(
                                s_thr_Q, tSsQ[None, None, kk_q, 0], tSrQ_v[0][None, None, kk_q]
                            )
                act = Int32(1)
                cmask = cute.arch.warp_redux_sync(pmask, "or")
                if const_expr(smask):
                    cmask = Int32(0)
                elif const_expr(self.row_split):
                    cmask = sRed[0]
                    if const_expr(RS8):
                        cmask = sRed[0] | sRed[1] | sRed[2] | sRed[3]
                if const_expr(is_list):
                    if cmask == Int32(0):
                        act = Int32(0)
                acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT, TN)), Float32)
                acc_S.fill(0.0)
                if const_expr(self.gate_ws):
                    if const_expr(not smp):
                        if act != 0:
                            sp_t = cute.make_tensor(
                                sPre.iterator
                                + cute.assume((t * Int32(128) + tidx) * Int32(4), divby=4),
                                cute.make_layout(4),
                            )
                            for e_q in cutlass.range_constexpr(4):
                                acc_S[e_q] = sp_t[e_q]
                elif act != 0:
                    acc_S2 = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT, TN)), Float32)
                    acc_S2.fill(0.0)
                    cm4 = cmask
                    nlv = cute.arch.popc(cm4)
                    if const_expr(self.pair_qk):
                        if nlv <= Int32(2):
                            c0 = Int32(0)
                            if (cm4 & Int32(1)) == Int32(0):
                                c0 = Int32(1)
                                if (cm4 & Int32(2)) == Int32(0):
                                    c0 = Int32(2)
                                    if (cm4 & Int32(4)) == Int32(0):
                                        c0 = Int32(3)
                            cr = cm4 & (cm4 - Int32(1))
                            c1 = c0
                            if cr != Int32(0):
                                c1 = Int32(1)
                                if (cr & Int32(2)) == Int32(0):
                                    c1 = Int32(2)
                                    if (cr & Int32(4)) == Int32(0):
                                        c1 = Int32(3)
                            dstr = cute.assume((c1 - c0) * Int32(CW * PLD), divby=CW * PLD)
                            sKp = cute.make_tensor(
                                sK.iterator + cute.assume(c0 * Int32(CW * PLD), divby=CW * PLD),
                                cute.make_layout(((CW, 2), DH_, 3), stride=((PLD, dstr), 1, SKP)),
                            )
                            tSsKp = s_thr_K.partition_S(sKp)
                            accp = cute.make_rmem_tensor(
                                thr_mma.partition_shape_C((RT, 2 * CW)), Float32
                            )
                            accp.fill(0.0)
                            accp2 = cute.make_rmem_tensor(
                                thr_mma.partition_shape_C((RT, 2 * CW)), Float32
                            )
                            accp2.fill(0.0)
                            if cr == Int32(0):
                                _qk6_nt(
                                    tiled_mma,
                                    s_thr_Q,
                                    s_thr_K,
                                    tSsQ,
                                    tSsKp,
                                    tSrQ,
                                    tSrKp,
                                    tSrQ_v,
                                    tSrKp_v,
                                    accp,
                                    accp2,
                                    (0,),
                                )
                            else:
                                _qk6_balanced(
                                    tiled_mma,
                                    s_thr_Q,
                                    s_thr_K,
                                    tSsQ,
                                    tSsKp,
                                    tSrQ,
                                    tSrKp,
                                    tSrQ_v,
                                    tSrKp_v,
                                    accp,
                                    accp2,
                                )
                            nvp = cute.size(accp) // 2
                            for cj_p in cutlass.range_constexpr(CPS):
                                if c0 == Int32(cj_p):
                                    for e_p in cutlass.range_constexpr(nvp):
                                        acc_S[cj_p * nvp + e_p] = accp[e_p]
                                if (cr != Int32(0)) & (c1 == Int32(cj_p)):
                                    for e_p in cutlass.range_constexpr(nvp):
                                        acc_S[cj_p * nvp + e_p] = accp[nvp + e_p]
                        else:
                            _qk6_balanced(
                                tiled_mma,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                            )
                    elif const_expr(not self.fine_prune and not self.row_split):
                        if (cmask & Int32(0xC)) == Int32(0):
                            _qk6_nt(
                                tiled_mma,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                                (0, 1),
                            )
                        elif (cmask & Int32(0x3)) == Int32(0):
                            _qk6_nt(
                                tiled_mma,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                                (2, 3),
                            )
                        else:
                            _qk6_balanced(
                                tiled_mma,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                            )
                    elif const_expr(qhi):
                        _qk6_balanced_hiq(
                            tiled_mma,
                            s_thr_Q,
                            s_thr_K,
                            tSsQ,
                            tSsK,
                            tSrQ,
                            tSrK,
                            tSrQ_v,
                            tSrK_v,
                            acc_S,
                            acc_S2,
                        )
                    else:
                        _qk6_balanced(
                            tiled_mma,
                            s_thr_Q,
                            s_thr_K,
                            tSsQ,
                            tSsK,
                            tSrQ,
                            tSrK,
                            tSrQ_v,
                            tSrK_v,
                            acc_S,
                            acc_S2,
                        )
                acc_S_mn = _mn_view(acc_S)
                act_sm = act
                if const_expr(smp):
                    act_sm = Int32(0)
                if act_sm != 0:
                    kband_c = Boolean(False)
                    for r_c in cutlass.range_constexpr(NR):
                        for c2_c in cutlass.range_constexpr(NCS // 2):
                            xa_c, xb_c = cute.arch.mul_packed_f32x2(
                                (acc_S_mn[r_c, 2 * c2_c], acc_S_mn[r_c, 2 * c2_c + 1]),
                                (scale2, scale2),
                            )
                            acc_S_mn[r_c, 2 * c2_c] = xa_c
                            acc_S_mn[r_c, 2 * c2_c + 1] = xb_c
                            kband_c = kband_c | cut_cap_band(xa_c) | cut_cap_band(xb_c)
                    if cute.arch.vote_any_sync(kband_c):
                        for r_c in cutlass.range_constexpr(NR):
                            for c_c in cutlass.range_constexpr(NCS):
                                acc_S_mn[r_c, c_c] = cut_cap_l2(acc_S_mn[r_c, c_c])[0]
                    else:
                        for r_c in cutlass.range_constexpr(NR):
                            for c_c in cutlass.range_constexpr(NCS):
                                acc_S_mn[r_c, c_c] = cut_cap_l2_clamp(acc_S_mn[r_c, c_c])
                    for r_sx in cutlass.range_constexpr(NR):
                        row_sx = tScS[r_sx, 0][0]
                        for c2_sx in cutlass.range_constexpr(NCS // 2):
                            col_sx = tScS[r_sx, 2 * c2_sx][1]
                            bv_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            bt_sx = cute.make_tensor(
                                sDen.iterator + cute.assume(row_sx * DEN_LD + col_sx, divby=2),
                                cute.make_layout(2),
                            )
                            if const_expr(self.gate_cap > 0):
                                bp_sx = cute.make_tensor(
                                    sPair.iterator
                                    + cute.assume(
                                        row_sx * self.gate_cap
                                        + ((kb + col_sx) ^ ((row_sx & Int32(3)) * Int32(8))),
                                        divby=2,
                                    ),
                                    cute.make_layout(2),
                                )
                                bv_sx.store(bp_sx.load())
                            else:
                                bv_sx.store(bt_sx.load())
                            if const_expr(self.gate_cap > 0):
                                tt_sx = cute.make_tensor(
                                    sPair.iterator
                                    + cute.assume(
                                        16 * self.gate_cap
                                        + row_sx * self.gate_cap
                                        + ((kb + col_sx) ^ ((row_sx & Int32(3)) * Int32(8))),
                                        divby=2,
                                    ),
                                    cute.make_layout(2),
                                ).load()
                            elif const_expr(self.row_split):
                                tt_sx = cute.make_tensor(
                                    cm_tptr16(sDen, cm_pT, row_sx, col_sx, 8), cute.make_layout(2)
                                ).load()
                            else:
                                tt_sx = cute.make_tensor(
                                    cm_tptr(sDen, cm_pT, row_sx, col_sx, 8), cute.make_layout(2)
                                ).load()
                            sc_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            lg_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            for e2 in cutlass.range_constexpr(2):
                                bvl = bv_sx[e2]
                                live2 = bvl > cm_ninf
                                bvf = cute.arch.fmax(bvl, cm_m2) if live2 else bvl
                                tx_sx = tt_sx[e2]
                                if const_expr(self.gate_cap > 0):
                                    tx_sx = cute.arch.fmax(tx_sx, Float32(0.0))
                                zc = tx_sx * acc_S_mn[r_sx, 2 * c2_sx + e2]
                                sc_sx[e2] = zc + (bvf - bvl) if live2 else zc
                                lg_sx[e2] = zc + bvf
                            bt_sx.store(sc_sx.load())
                            if const_expr(self.gate_cap >= LATE_WSC_MIN_CAP and LATE_WSC):
                                bp_sx.store(sc_sx.load())
                            lga_sx = lg_sx[0]
                            lgb_sx = lg_sx[1]
                            acc_S_mn[r_sx, 2 * c2_sx] = lga_sx
                            acc_S_mn[r_sx, 2 * c2_sx + 1] = lgb_sx
                NCH = CPS if self.row_split else NCS // 2
                if act_sm != 0:
                    for r_sx in cutlass.range_constexpr(NR):
                        for cj in cutlass.range_constexpr(NCS // 2):
                            acc_S_mn[r_sx, 2 * cj] = cute.math.exp2(
                                acc_S_mn[r_sx, 2 * cj] - m_refL, fastmath=True
                            )
                            acc_S_mn[r_sx, 2 * cj + 1] = cute.math.exp2(
                                acc_S_mn[r_sx, 2 * cj + 1] - m_refL, fastmath=True
                            )
                if const_expr(self.row_split and not smp):
                    for r_sx in cutlass.range_constexpr(NR):
                        for c_sx in cutlass.range_constexpr(NCS):
                            sProb[tScS[r_sx, c_sx][0], tScS[r_sx, c_sx][1]] = (
                                acc_S_mn[r_sx, c_sx] if act != 0 else Float32(0.0)
                            )
                else:
                    if act != 0:
                        for r_sx in cutlass.range_constexpr(NR):
                            ls_sx = row_sum[r_sx]
                            for cj in cutlass.range_constexpr(NCH):
                                ls_sx = ls_sx + acc_S_mn[r_sx, 2 * cj]
                                ls_sx = ls_sx + acc_S_mn[r_sx, 2 * cj + 1]
                            row_sum[r_sx] = ls_sx
                wm = cmask
                if const_expr(not self.gate_ws):
                    cute.arch.cp_async_wait_group(0)
                if const_expr(self.gate_ws):
                    if const_expr(not smp):
                        self.attn_sync()
                elif const_expr(self.early_kv):
                    xv_reg = _split_rows_read(sF, tidx, hsel)
                    if hasn:
                        self.cw_bases(cbn, cbs)
                        self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbs, Nc, tidx)
                    cute.arch.cp_async_commit_group()
                    self.attn_sync()
                    _split_rows_store(xv_reg, sV, 0, SKP, tidx, hsel)
                else:
                    self.attn_sync()
                    _split_rows(sF, sV, 0, SKP, tidx, hsel)
                    if hasn:
                        self.cw_bases(cbn, cbs)
                        self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbs, Nc, tidx)
                    cute.arch.cp_async_commit_group()
                if const_expr(smp):
                    cute.arch.barrier(barrier_id=VP_FULL, number_of_threads=256)
                    sProb_t = cute.make_tensor(
                        pPb_c + (t % Int32(2)) * Int32(PB_FLOATS),
                        cute.make_layout((16, TN), stride=(TN + 8, 1)),
                    )
                    if const_expr(smask):
                        sProb_i = cute.make_tensor(
                            cute.recast_ptr(sProb_t.iterator, dtype=Int32), sProb_t.layout
                        )
                        wm = sProb_i[0, TN] | sProb_i[1, TN] | sProb_i[2, TN] | sProb_i[3, TN]
                        act = Int32(1) if wm != Int32(0) else Int32(0)
                    for r_sx in cutlass.range_constexpr(NR):
                        for c_sx in cutlass.range_constexpr(2 * CPS):
                            pv_scores_mn[r_sx, c_sx] = sProb_t[
                                canonical_c[r_sx, c_sx][0], canonical_c[r_sx, c_sx][1]
                            ]
                    if act != 0:
                        for r_sx in cutlass.range_constexpr(NR):
                            ls_sx = row_sum[r_sx]
                            for cj in cutlass.range_constexpr(CPS):
                                ls_sx = ls_sx + pv_scores_mn[r_sx, 2 * cj]
                                ls_sx = ls_sx + pv_scores_mn[r_sx, 2 * cj + 1]
                            row_sum[r_sx] = ls_sx
                elif const_expr(self.row_split):
                    for r_sx in cutlass.range_constexpr(NR):
                        for c_sx in cutlass.range_constexpr(2 * CPS):
                            pv_scores_mn[r_sx, c_sx] = sProb[
                                canonical_c[r_sx, c_sx][0], canonical_c[r_sx, c_sx][1]
                            ]
                    if act != 0:
                        for r_sx in cutlass.range_constexpr(NR):
                            ls_sx = row_sum[r_sx]
                            for cj in cutlass.range_constexpr(CPS):
                                ls_sx = ls_sx + pv_scores_mn[r_sx, 2 * cj]
                                ls_sx = ls_sx + pv_scores_mn[r_sx, 2 * cj + 1]
                            row_sum[r_sx] = ls_sx
                if const_expr(not self.gate_ws):
                    self.attn_sync()
                if const_expr(self.gate_ws and VPROD and not smp):
                    cute.arch.barrier(barrier_id=VP_FULL, number_of_threads=256)
                tOrP16 = cute.make_rmem_tensor(
                    cute.make_layout(((2, 2, 2), 1, 1, 3), stride=((1, 2, 4), 0, 8, 8)), self.dtype
                )
                rPst = cute.make_tensor(
                    tOrP16.iterator,
                    cute.make_layout(((2, 2), 1, 2, 1, 3), stride=((1, 2), 0, 4, 8, 8)),
                )
                for cj in cutlass.range_constexpr(NCH):
                    if (wm & Int32(1 << cj)) != Int32(0):
                        if const_expr(self.row_split):
                            p_hi, p_mid, p_lo = _split3_ssa(pv_scores[None, None, cj].load())
                        else:
                            p_hi, p_mid, p_lo = _split3_ssa(acc_S[None, None, cj].load())
                        rPst[None, None, 0, 0, 0].store(p_lo)
                        rPst[None, None, 1, 0, 0].store(p_hi)
                        rPst[None, None, 0, 0, 1].store(p_mid)
                        rPst[None, None, 1, 0, 1].store(p_mid)
                        rPst[None, None, 0, 0, 2].store(p_hi)
                        rPst[None, None, 1, 0, 2].store(p_hi)
                        accP.fill(0.0)
                        if const_expr(PAIRED_PV):
                            _pv6_paired(
                                tiled_mma, s_thr_V16, tOsV16, tOrV16, tOrV16_v, tOrP16, accP, cj
                            )
                        else:
                            _pv6(
                                tiled_mma8,
                                s_thr_V8,
                                tOsVt8,
                                tOrVt8,
                                tOrVt8_v,
                                (
                                    rPst[None, None, 0, None, 2],
                                    rPst[None, None, 0, None, 1],
                                    rPst[None, None, 0, None, 0],
                                ),
                                accP,
                                cj,
                            )
                        for r in cutlass.range_constexpr(NR):
                            for c2 in cutlass.range_constexpr(NCO // 2):
                                acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                    cute.arch.fma_packed_f32x2(
                                        (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]),
                                        (Float32(1.0), Float32(1.0)),
                                        (accP_mn[r, 2 * c2], accP_mn[r, 2 * c2 + 1]),
                                    )
                                )
                if const_expr(self.gate_ws and VPROD):
                    if t + 1 < ntiles:
                        cute.arch.barrier_arrive(barrier_id=VP_EMPTY, number_of_threads=256)
                if const_expr(is_list and not bsk and not smask):
                    if (not self.row_split) or RS8 or wid == 0:
                        cute.arch.sync_warp()
                        nlane = (cur_hi - cur_lo - whalf + (SST - 1)) // SST
                        if const_expr(self.gate_cap >= LATE_WSC_MIN_CAP and LATE_WSC):
                            nlane = Int32(0)
                            nrem = Int32(0)
                        for u in cutlass.range_constexpr(META_NPF):
                            jj = pf_j[u] - kb
                            if (
                                (Int32(u) < nlane)
                                & (jj >= 0)
                                & (jj < TN)
                                & (True if self.row_split else dsel == 0)
                            ):
                                wsc_r[cur_lo + whalf + SST * u] = sDen[sdw, wrow, jj]
                        for mb in cutlass.range((nrem + NB8 - 1) // NB8, unroll=1):
                            bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                            for u in cutlass.range_constexpr(NB8):
                                k = cute.math.min(
                                    cur_lo + whalf + SST * (META_NPF + NB8 * mb + u), cur_hi - 1
                                )
                                bj[u] = wj_r[k]
                            for u in cutlass.range_constexpr(NB8):
                                k = cur_lo + whalf + SST * (META_NPF + NB8 * mb + u)
                                jj = bj[u] - kb
                                ok = (k < cur_hi) & (jj >= 0) & (jj < TN)
                                if const_expr(self.row_split and RS8):
                                    if ok:
                                        wsc_r[k] = sDen[sdw, wrow, jj]
                                else:
                                    jjs = jj if ok else Int32(TN + (whalf & Int32(1)))
                                    s2v = sDen[sdw, wrow, jjs]
                                    if ok & (True if self.row_split else dsel == 0):
                                        wsc_r[k] = s2v
                        cute.arch.sync_warp()
                        if hasn:
                            if (wsorted != 0) & (wcnt > 0):
                                if const_expr(bsk2):
                                    cur_lo = nx_lo
                                    cur_hi = nx_hi
                                    t2b = t + 2
                                    hasnn = t + 2 < ntiles
                                    if useb:
                                        bnn = brem & (brem - Int32(1))
                                        hasnn = bnn != Int32(0)
                                        t2b = cute.arch.popc((bnn & (Int32(0) - bnn)) - Int32(1))
                                    if hasnn:
                                        ta0n = jlo // TN
                                        nx_lo = to_r[ta0n + t2b].to(Int32)
                                        nx_hi = to_r[ta0n + t2b + 1].to(Int32)
                                else:
                                    cur_lo = cur_hi
                                    cur_hi = nx_hi
                                    if t + 2 < ntiles:
                                        nx_hi = to_r[kb // TN + 3].to(Int32)
                            for u in cutlass.range_constexpr(META_NPF):
                                pf_j[u] = pf_j2[u]
                                pf_w[u] = pf_w2[u]
                                pf_t[u] = pf_t2[u]
                if const_expr(bsk):
                    tcur = tn
                    brem = brem & (brem - Int32(1))
                elif const_expr(bsk2):
                    if useb:
                        tcur = tn
                        brem = brem & (brem - Int32(1))
            cute.arch.cp_async_wait_group(0)
            if const_expr(
                is_list and self.gate_cap >= LATE_WSC_MIN_CAP and LATE_WSC and not (smp and PSCAT)
            ):
                if ntiles > 0:
                    self.attn_sync()
                    for u in cutlass.range_constexpr(LW_U):
                        k = whalf + SST * u
                        if k < wcnt:
                            wsc_r[k] = sPair[
                                srow * self.gate_cap + (lwj[u] ^ ((srow & Int32(3)) * Int32(8)))
                            ]
                    for mb in cutlass.range(1, (wcnt + SST * LW_U - 1) // (SST * LW_U), unroll=1):
                        bj = cute.make_rmem_tensor(cute.make_layout(LW_U), Int32)
                        for u in cutlass.range_constexpr(LW_U):
                            k = cute.math.min(mb * (SST * LW_U) + whalf + SST * u, wcnt - 1)
                            bj[u] = wj_r[k]
                        for u in cutlass.range_constexpr(LW_U):
                            k = mb * (SST * LW_U) + whalf + SST * u
                            if k < wcnt:
                                wsc_r[k] = sPair[
                                    srow * self.gate_cap + (bj[u] ^ ((srow & Int32(3)) * Int32(8)))
                                ]
        olive = anylive
        if ntiles == Int32(0):
            olive = Int32(0)
        if const_expr(self.row_split):
            self.epilogue_rows16(
                olive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                b,
                mO32,
                mLSE,
                tScS,
                tOcO,
                row_sum,
                m_refL,
                acc_O_mn,
                sO,
                hmv,
            )
        else:
            self.epilogue(
                olive,
                r0,
                wid,
                lane,
                tidx,
                N,
                bN64,
                h,
                b,
                mO32,
                mLSE,
                mHm,
                tScS,
                tOcO,
                row_sum,
                m_refL,
                acc_O_mn,
                sO,
                hmv,
                True,
                False,
                hsel_e,
                DH_ // self.dhs,
            )

    @cute.jit
    def zero_head(
        self, r0: Int32, b: Int32, h: Int32, N: Int32, mO32: cute.Tensor, mLSE: cute.Tensor
    ):
        """Rows [r0, r0 + TM) of head h are exact zeros in o32 / lse (the epilogue's dead-head path)."""
        if const_expr(self.row_split):
            self.zero_rows16(r0, b, h, N, mO32, mLSE)
        else:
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
            zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zf.fill(0.0)
            i0z = r0 + wid * 16
            o32z = ((bN64 + i0z) * H_ + h) * DH_ + lane * 4
            for rr in cutlass.range_constexpr(16):
                i = i0z + rr
                if i < N:
                    o_dst = cute.make_tensor(
                        mO32.iterator + cute.assume(o32z + rr * (H_ * DH_), divby=4),
                        cute.make_layout(4),
                    )
                    cute.copy(st32, zf, o_dst)
            if tidx < TM:
                i = r0 + tidx
                if i < N:
                    lse_r = cute.make_tensor(
                        mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N)
                    )
                    lse_r[i] = Float32(0.0)

    @cute.jit
    def zero_rows16(
        self, r0: Int32, b: Int32, h: Int32, N: Int32, mO32: cute.Tensor, mLSE: cute.Tensor
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bN64 = Int64(b) * Int64(N)
        st32 = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            Float32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        zf.fill(0.0)
        for step in cutlass.range_constexpr(4):
            e = tidx + 128 * step
            i = r0 + e // 32
            if i < N:
                dst = cute.make_tensor(
                    mO32.iterator
                    + cute.assume(((bN64 + i) * H_ + h) * DH_ + 4 * (e % 32), divby=4),
                    cute.make_layout(4),
                )
                cute.copy(st32, zf, dst)
        if tidx < 16:
            i = r0 + tidx
            if i < N:
                mLSE[(Int64(b) * H_ + h) * Int64(N) + i] = Float32(0.0)

    @cute.jit
    def epilogue_rows16(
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
        mLSE: cute.Tensor,
        tScS: cute.Tensor,
        tOcO: cute.Tensor,
        row_sum: cute.Tensor,
        row_ref: Float32,
        acc_O_mn: cute.Tensor,
        sO: cute.Tensor,
        hmv: cute.Tensor,
    ):
        NR = cute.size(acc_O_mn, mode=[0])
        NCO = cute.size(acc_O_mn, mode=[1])
        if anylive == 0:
            self.zero_rows16(r0, b, h, N, mO32, mLSE)
        else:
            for r in cutlass.range_constexpr(NR):
                row = tScS[r, 0][0]
                i = r0 + row
                lsum = row_sum[r]
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=1)
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=2)
                hm = hmv[r]
                ok = (lsum > Float32(0.0)) & (hm != Float32(0.0))
                inv_l = Float32(0.0)
                lse = Float32(0.0)
                if ok:
                    inv_l = hm / lsum
                    lse = (row_ref + cute.math.log2(lsum)) * Float32(LN2) * hm
                for c2 in cutlass.range_constexpr(NCO // 2):
                    col = tOcO[r, 2 * c2][1]
                    ov = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ov.fill(0.0)
                    if ok:
                        ov[0], ov[1] = cute.arch.mul_packed_f32x2(
                            (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]), (inv_l, inv_l)
                        )
                    cute.make_tensor(
                        sO.iterator + cute.assume(row * OLD + col, divby=2), cute.make_layout(2)
                    ).store(ov.load())
                if (wid == 0) & (i < N) & ((lane % 4) == 0):
                    mLSE[(Int64(b) * H_ + h) * Int64(N) + i] = lse
            self.attn_sync()
            st32 = cute.make_copy_atom(
                cute.nvgpu.common.CopyR2GOp(),
                Float32,
                num_bits_per_copy=128,
                store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
            )
            for step in cutlass.range_constexpr(4):
                rr = 4 * step + lane // 8
                i = r0 + rr
                col = wid * 32 + (lane % 8) * 4
                if i < N:
                    ov4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    ov4.store(
                        cute.make_tensor(
                            sO.iterator + cute.assume(rr * OLD + col, divby=4), cute.make_layout(4)
                        ).load()
                    )
                    dst = cute.make_tensor(
                        mO32.iterator + cute.assume(((bN64 + i) * H_ + h) * DH_ + col, divby=4),
                        cute.make_layout(4),
                    )
                    cute.copy(st32, ov4, dst)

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
        mLSE: cute.Tensor,
        mHm: cute.Tensor,
        tScS: cute.Tensor,
        tOcO: cute.Tensor,
        row_sum: cute.Tensor,
        row_ref: Float32,
        acc_O_mn: cute.Tensor,
        sO: cute.Tensor,
        hmv: cute.Tensor,
        hm_pre: cutlass.Constexpr,
        sync_o: cutlass.Constexpr = True,
        dsel=None,
        ncols=64,
    ):
        NR = cute.size(acc_O_mn, mode=[0])
        NCO = cute.size(acc_O_mn, mode=[1])
        st32 = cute.make_copy_atom(
            cute.nvgpu.common.CopyR2GOp(),
            Float32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.STREAMING,
        )
        zown = Boolean(True)
        if const_expr(dsel is not None):
            zown = dsel == Int32(0)
        if (anylive == 0) & zown:
            zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zf.fill(0.0)
            i0z = r0 + wid * 16
            o32z = ((bN64 + i0z) * H_ + h) * DH_ + lane * 4
            for rr in cutlass.range_constexpr(16):
                i = i0z + rr
                if i < N:
                    o_dst = cute.make_tensor(
                        mO32.iterator + cute.assume(o32z + rr * (H_ * DH_), divby=4),
                        cute.make_layout(4),
                    )
                    cute.copy(st32, zf, o_dst)
            if tidx < TM:
                i = r0 + tidx
                if i < N:
                    lse_r = cute.make_tensor(
                        mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N)
                    )
                    lse_r[i] = Float32(0.0)
        elif anylive != 0:
            if const_expr(sync_o):
                cute.arch.barrier()
            for r in cutlass.range_constexpr(NR):
                row = tScS[r, 0][0]
                i = r0 + row
                lsum = row_sum[r]
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=1)
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=2)
                hm = Float32(0.0)
                if const_expr(hm_pre):
                    hm = hmv[r]
                else:
                    if i < N:
                        hm_r = cute.make_tensor(
                            mHm.iterator + (bN64 + i) * H_, cute.make_layout(H_)
                        )
                        hm = hm_r[h]
                ok = (lsum > Float32(0.0)) & (hm != Float32(0.0))
                inv_l = Float32(0.0)
                lse = Float32(0.0)
                if ok:
                    inv_l = hm / lsum
                    lse = (row_ref + cute.math.log2(lsum)) * Float32(LN2) * hm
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
                if (i < N) & zown:
                    if (lane % 4) == 0:
                        lse_r = cute.make_tensor(
                            mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N)
                        )
                        lse_r[i] = lse
            cute.arch.sync_warp()
            i0e = r0 + wid * 16
            if const_expr(dsel is not None):
                lpr = ncols // 4
                rps = 32 // lpr
                lh16 = lane % lpr
                rsub = lane // lpr
                o32h = ((bN64 + i0e) * H_ + h) * DH_ + dsel * ncols + lh16 * 4
                for rq2 in cutlass.range_constexpr(16 // rps):
                    rr = rps * rq2 + rsub
                    row = wid * 16 + rr
                    i = r0 + row
                    if i < N:
                        srco = cute.make_tensor(
                            sO.iterator + cute.assume(row * OLD + lh16 * 4, divby=4),
                            cute.make_layout(4),
                        )
                        ov4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        ov4.store(srco.load())
                        o_dst = cute.make_tensor(
                            mO32.iterator + cute.assume(o32h + rr * (H_ * DH_), divby=4),
                            cute.make_layout(4),
                        )
                        cute.copy(st32, ov4, o_dst)
        if const_expr(dsel is None):
            if anylive != 0:
                i0e = r0 + wid * 16
                o32e = ((bN64 + i0e) * H_ + h) * DH_ + lane * 4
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
                        o_dst = cute.make_tensor(
                            mO32.iterator + cute.assume(o32e + rr * (H_ * DH_), divby=4),
                            cute.make_layout(4),
                        )
                        cute.copy(st32, ov4, o_dst)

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
        sWi = cute.make_tensor(cute.recast_ptr(sW.iterator, dtype=Int32), sW.layout)
        if tidx < TN:
            gv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            sv = self.fetch_geo_g(mPos, mAmask, mSid, gv, bN64, gsc, sIdx, k0, fill, N, tidx)
            for e in cutlass.range_constexpr(3):
                sW[tidx, e] = gv[e]
            sWi[tidx, 3] = sv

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
        sv = Int32(-1)
        if tidx < TN:
            kk = k0 + tidx
            sub = kk >> 5
            j = sIdx[cute.math.min(sub, fill - 1)] * TN + (kk & Int32(TN - 1))
            gj = bN64 + cute.math.min(j, N - 1)
            si = mSid[gj]
            if (sub < fill) & (j < N) & (si >= 0) & (mAmask[gj] != 0):
                sv = si
            for e in cutlass.range_constexpr(3):
                gv[e] = mPos[gj * 3 + e] * gsc
        return sv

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
        k_sN,
        v_sP: Int64,
        v_sH: Int64,
        v_sN,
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
        sF: cute.Tensor,
        dsel: Int32,
    ):
        if const_expr(self.dhsd == 4):
            self.body_dense_rs(
                qt,
                b,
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
                sF,
                dsel,
            )
        else:
            self.body_dense64(
                qt,
                b,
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
                sF,
                dsel,
            )

    @cute.jit
    def body_dense_rs(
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
        k_sN,
        v_sP: Int64,
        v_sH: Int64,
        v_sN,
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
        sF: cute.Tensor,
        dsel: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        sWK = cute.make_tensor(sWS.iterator + TM * 4, cute.make_layout((TN, 4), stride=(1, TN)))
        sWSi = cute.make_tensor(cute.recast_ptr(sWS.iterator, dtype=Int32), sWS.layout)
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
        cut2 = dc1 * dc1 * Float32(1.0001) + Float32(1e-4)
        cm_dlD = mParams[CM_DELTA_IDX]
        cm_c1D = dc1
        cm_rdlD = cute.math.rcp(cm_dlD, approx=True)
        RS = 16
        r16 = qt * TM + dsel * RS
        tiled_rs = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
            (1, 4, 1),
            permutation_mnk=(RS, 32, 16),
        )
        thr_mma = tiled_rs.get_slice(tidx)
        sQ16 = cute.make_tensor(
            sQ.iterator, cute.make_layout((RS, DH_, 3), stride=(PLD, 1, RS * PLD))
        )
        tSrQ0 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ16[None, None, 0]))
        tSrQ1 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ16[None, None, 1]))
        tSrQ2 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ16[None, None, 2]))
        tSrK0 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        tSrK1 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 1]))
        tSrK2 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 2]))
        sVt = cute.composition(sV, cute.make_ordered_layout((DH_, TN, 3), order=(1, 0, 2)))
        tOrVt0 = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 0]))
        tOrVt1 = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 1]))
        tOrVt2 = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 2]))
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((RS, DH_)), Float32)
        acc_O.fill(0.0)
        accP = cute.make_rmem_tensor(thr_mma.partition_shape_C((RS, DH_)), Float32)
        accP_mn = _mn_view(accP)
        ldsm = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        ldsm_t = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )
        s_thr_Q = cute.make_tiled_copy_A(ldsm, tiled_rs).get_slice(tidx)
        s_thr_K = cute.make_tiled_copy_B(ldsm, tiled_rs).get_slice(tidx)
        s_thr_V = cute.make_tiled_copy_B(ldsm_t, tiled_rs).get_slice(tidx)
        tSsQ = s_thr_Q.partition_S(sQ16)
        tSsK = s_thr_K.partition_S(sK)
        tOsVt = s_thr_V.partition_S(sVt)
        tSrQ = (tSrQ0, tSrQ1, tSrQ2)
        tSrK = (tSrK0, tSrK1, tSrK2)
        tOrVt = (tOrVt0, tOrVt1, tOrVt2)
        tSrQ_v = (s_thr_Q.retile(tSrQ0), s_thr_Q.retile(tSrQ1), s_thr_Q.retile(tSrQ2))
        tSrK_v = (s_thr_K.retile(tSrK0), s_thr_K.retile(tSrK1), s_thr_K.retile(tSrK2))
        tOrVt_v = (s_thr_V.retile(tOrVt0), s_thr_V.retile(tOrVt1), s_thr_V.retile(tOrVt2))
        cS = cute.make_identity_tensor((RS, TN))
        tScS = _mn_view(thr_mma.partition_C(cS))
        cO = cute.make_identity_tensor((RS, DH_))
        tOcO = _mn_view(thr_mma.partition_C(cO))
        acc_O_mn = _mn_view(acc_O)
        canonical_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 16, 16),
        )
        canonical_thr = canonical_mma.get_slice(lane)
        pv_scores = cute.make_rmem_tensor(canonical_thr.partition_shape_C((16, TN)), Float32)
        canonical_c = _mn_view(canonical_thr.partition_C(cute.make_identity_tensor((16, TN))))
        pv_scores_mn = _mn_view(pv_scores)
        pSP = cute.recast_ptr(sQ.iterator, dtype=Float32) + (3 * RS * PLD) // 2
        sProb = cute.make_tensor(pSP, cute.make_layout((16, TN), stride=(TN + 8, 1)))
        sSkp = cute.make_tensor(
            cute.recast_ptr(pSP + 16 * (TN + 8), dtype=Int32), cute.make_layout(4)
        )
        NR = cute.size(acc_O_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        NCC = cute.size(pv_scores_mn, mode=[1])
        NCO = cute.size(acc_O_mn, mode=[1])
        row_sum = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        m_refD = Float32(_CM_KNEE + _CM_W) * Float32(LOG2E) + cute.arch.fmax(m2, Float32(0.0))
        for r in cutlass.range_constexpr(NR):
            row_sum[r] = Float32(0.0)
        scale2 = scale * Float32(LOG2E)
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        vbase = Int64(b) * v_sP + Int64(h) * v_sH
        rbv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        if const_expr(self.csr_keys):
            for e in cutlass.range_constexpr(3):
                rbv[e] = Float32(float("-inf"))
                rbv[3 + e] = Float32(float("inf"))
            rbv[6] = Float32(0.0)
            rbv[7] = Float32(0.0)
        else:
            rb_r = cute.make_tensor(
                mRB.iterator + (Int64(b) * Int64(nqt_k) + qt) * 8, cute.make_layout(8)
            )
            rbv.store(rb_r.load())
        hmr = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        for r_hm in cutlass.range_constexpr(NR):
            i_hm = r16 + tScS[r_hm, 0][0]
            hv_hm = Float32(0.0)
            if i_hm < N:
                hv_hm = mHm[(bN64 + i_hm) * H_ + h]
            hmr[r_hm] = hv_hm
        if anylive != 0:
            tile64 = Int64(b * nqt_k + qt)
            cached = Int32(-1)
            if const_expr(not self.csr_keys):
                cached = mDCnt[tile64]
            (Nc + 127) // 128
            tc_r = cute.make_tensor(
                mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw)
            )
            k0_early = Int32(0)
            if const_expr(self.csr_keys):
                if nnz > 0:
                    kb0e = tc_r[0] * 128
                    if (kb0e <= jhi) & (kb0e + TN > jlo) & (kb0e < Nc):
                        k0_early = Int32(1)
                        cbk0 = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
                        self.block_bases(cbk0, kb0e, Int32(0), sIdx, Int32(1), True)
                        self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbk0, Nc, tidx)
                cute.arch.cp_async_commit_group()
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
                        if const_expr(not self.csr_keys):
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
                        if const_expr(self.csr_keys):
                            sIdx[kslot] = kbv // TN
                    nkt = cute.math.min(nkt + cute.arch.popc(bal), Int32(STCAP))
                if lane == 0:
                    sCol[0] = nkt.to(Float32)
            self.load_geo(
                mPos, mAmask, mSid, sWS, bC64, ic1, g0 + r0, Int32(0), Int32(TM), g0 + N, tidx
            )
            self.load_q_rows16(mQ, qbase, q_sN, r16, N, sQ, tidx)
            cute.arch.barrier()
            if const_expr(QHI_DENSE):
                for kk_q in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                    cute.copy(s_thr_Q, tSsQ[None, None, kk_q, 0], tSrQ_v[0][None, None, kk_q])
            cbk = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
            rP0 = cute.make_rmem_tensor(canonical_thr.partition_shape_C((16, TN)), self.dtype)
            rP1 = cute.make_rmem_tensor(canonical_thr.partition_shape_C((16, TN)), self.dtype)
            rP2 = cute.make_rmem_tensor(canonical_thr.partition_shape_C((16, TN)), self.dtype)
            nst = Int32(0)
            nseg = Int32(0)
            if cached >= 0:
                nseg = (cached + KIDX - 1) // KIDX
            else:
                nst = sCol[0].to(Int32)
                nseg = (nst + 4 * 32 - 1) // (4 * 32)
            gnext = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gnext.fill(0.0)
            gnext_sid = Int32(-1)
            for seg in cutlass.range(nseg, unroll=1):
                fill = Int32(0)
                if cached >= 0:
                    start = seg * KIDX
                    fill = cute.math.min(Int32(KIDX), cached - start)
                    self.stage_idx(
                        cute.make_tensor(
                            mDIdx.iterator + (tile64 * DKCAP + start), cute.make_layout(KIDX)
                        ),
                        fill,
                        sIdx,
                        tidx,
                    )
                else:
                    if const_expr(self.csr_keys):
                        fill = nst
                    for rd in cutlass.range_constexpr(0 if self.csr_keys else 4):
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
                                if const_expr(not self.csr_keys):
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
                            if const_expr(not self.csr_keys):
                                for rr in cutlass.range(TM, unroll=4):
                                    rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    rg.store(
                                        cute.make_tensor(
                                            sWS.iterator + cute.assume(rr * 4, divby=4),
                                            cute.make_layout(4),
                                        ).load()
                                    )
                                    rsi = sWSi[rr, 3]
                                    rx = rg[0] if rsi >= Int32(0) else Float32(1.0e15)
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
                if const_expr(not self.csr_keys):
                    cute.arch.barrier()
                ntiles = fill
                if ntiles > 0:
                    self.block_bases(cbk, Int32(0), Int32(1), sIdx, fill, True)
                    if k0_early == 0:
                        self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbk, Nc, tidx)
                    self.load_geo_g(
                        mPos, mAmask, mSid, sWK, bC64, ic1, sIdx, Int32(0), fill, Nc, tidx
                    )
                cute.arch.cp_async_commit_group()
                sF2 = cute.make_tensor(
                    sF.iterator + (STG if self.dbuf else 0), cute.make_layout(STG)
                )
                if const_expr(self.dbuf):
                    if ntiles > 0:
                        self.load_blk32(atom_cp, mV, vbase, Int64(v_sN), sF2, cbk, Nc, tidx)
                    cute.arch.cp_async_commit_group()
                for t in cutlass.range(ntiles, unroll=1):
                    stage = t % 2
                    kbn = (t + 1) * TN
                    sWKc = cute.make_tensor(
                        sWK.iterator + stage * (4 * TN), cute.make_layout((TN, 4), stride=(1, TN))
                    )
                    sWKn = cute.make_tensor(
                        sWK.iterator + (1 - stage) * (4 * TN),
                        cute.make_layout((TN, 4), stride=(1, TN)),
                    )
                    sWKci = cute.make_tensor(
                        cute.recast_ptr(sWKc.iterator, dtype=Int32), sWKc.layout
                    )
                    sWKni = cute.make_tensor(
                        cute.recast_ptr(sWKn.iterator, dtype=Int32), sWKn.layout
                    )
                    if const_expr(self.dbuf):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    _split_rows(sF, sK, 0, SKP, tidx)
                    if const_expr(self.dbuf):
                        if t + 1 < ntiles:
                            self.block_bases(cbk, kbn, Int32(1), sIdx, fill, True)
                            self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbk, Nc, tidx)
                    else:
                        self.load_blk32(atom_cp, mV, vbase, Int64(v_sN), sF, cbk, Nc, tidx)
                    cute.arch.cp_async_commit_group()
                    if t + 1 < ntiles:
                        gnext_sid = self.fetch_geo_g(
                            mPos, mAmask, mSid, gnext, bC64, ic1, sIdx, kbn, fill, Nc, tidx
                        )
                    skb = Int32(1)
                    for r_sk in cutlass.range_constexpr(NR):
                        row_sk = tScS[r_sk, 0][0]
                        rg_sk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        rg_sk.store(
                            cute.make_tensor(
                                sWS.iterator + cute.assume((dsel * RS + row_sk) * 4, divby=4),
                                cute.make_layout(4),
                            ).load()
                        )
                        rsi_sk = sWSi[dsel * RS + row_sk, 3]
                        rlive = (
                            (rsi_sk < Int32(0)) | (r16 + row_sk >= N) | (hmr[r_sk] == Float32(0.0))
                        )
                        for c2_sk in cutlass.range_constexpr(NCS // 2):
                            col_sk = tScS[r_sk, 2 * c2_sk][1]
                            kx_sk = cute.make_tensor(
                                sWKc.iterator + cute.assume(col_sk, divby=2), cute.make_layout(2)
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
                            q0, q1 = cute.arch.fma_packed_f32x2((dy0, dy1), (dy0, dy1), (q0, q1))
                            q0, q1 = cute.arch.fma_packed_f32x2((dz0, dz1), (dz0, dz1), (q0, q1))
                            ks_sk = cute.make_tensor(
                                sWKci.iterator + cute.assume(3 * TN + col_sk, divby=2),
                                cute.make_layout(2),
                            ).load()
                            in0 = (q0 < Float32(1.0)) & (ks_sk[0] == rsi_sk)
                            in1 = (q1 < Float32(1.0)) & (ks_sk[1] == rsi_sk)
                            if (not rlive) & (in0 | in1):
                                skb = Int32(0)
                    wskip = cute.arch.vote_all_sync(skb != 0)
                    if lane == 0:
                        sSkp[wid] = Int32(1) if wskip else Int32(0)
                    cute.arch.barrier()
                    act_d = Int32(1)
                    if (sSkp[0] & sSkp[1] & sSkp[2] & sSkp[3]) != Int32(0):
                        act_d = Int32(0)
                    if act_d != 0:
                        acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((RS, TN)), Float32)
                        acc_S.fill(0.0)
                        acc_S2 = cute.make_rmem_tensor(thr_mma.partition_shape_C((RS, TN)), Float32)
                        acc_S2.fill(0.0)
                        if const_expr(QHI_DENSE):
                            _qk6_balanced_hiq(
                                tiled_rs,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                            )
                        else:
                            _qk6_balanced(
                                tiled_rs,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                            )
                        acc_S_mn = _mn_view(acc_S)
                        kband_c = Boolean(False)
                        for r_c in cutlass.range_constexpr(NR):
                            for c2_c in cutlass.range_constexpr(NCS // 2):
                                xa_c, xb_c = cute.arch.mul_packed_f32x2(
                                    (acc_S_mn[r_c, 2 * c2_c], acc_S_mn[r_c, 2 * c2_c + 1]),
                                    (scale2, scale2),
                                )
                                acc_S_mn[r_c, 2 * c2_c] = xa_c
                                acc_S_mn[r_c, 2 * c2_c + 1] = xb_c
                                kband_c = kband_c | cut_cap_band(xa_c) | cut_cap_band(xb_c)
                        if cute.arch.vote_any_sync(kband_c):
                            for r_c in cutlass.range_constexpr(NR):
                                for c_c in cutlass.range_constexpr(NCS):
                                    acc_S_mn[r_c, c_c] = cut_cap_l2(acc_S_mn[r_c, c_c])[0]
                        else:
                            for r_c in cutlass.range_constexpr(NR):
                                for c_c in cutlass.range_constexpr(NCS):
                                    acc_S_mn[r_c, c_c] = cut_cap_l2_clamp(acc_S_mn[r_c, c_c])
                        nm_sx = -m_refD
                        for r_sx in cutlass.range_constexpr(NR):
                            row_sx = tScS[r_sx, 0][0]
                            rg_sx = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            rg_sx.store(
                                cute.make_tensor(
                                    sWS.iterator + cute.assume((dsel * RS + row_sx) * 4, divby=4),
                                    cute.make_layout(4),
                                ).load()
                            )
                            rsi_sx = sWSi[dsel * RS + row_sx, 3]
                            for c2_sx in cutlass.range_constexpr(NCS // 2):
                                col_sx = tScS[r_sx, 2 * c2_sx][1]
                                bv_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                kx_sx = cute.make_tensor(
                                    sWKc.iterator + cute.assume(col_sx, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                ky_sx = cute.make_tensor(
                                    sWKc.iterator + cute.assume(TN + col_sx, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                kz_sx = cute.make_tensor(
                                    sWKc.iterator + cute.assume(2 * TN + col_sx, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                ks_sx = cute.make_tensor(
                                    sWKci.iterator + cute.assume(3 * TN + col_sx, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                bv_sx[0], bv_sx[1], fq0, fq1 = _dense_bias2x2_d2(
                                    rg_sx[0],
                                    rg_sx[1],
                                    rg_sx[2],
                                    rsi_sx,
                                    kx_sx,
                                    ky_sx,
                                    kz_sx,
                                    ks_sx,
                                    ha1,
                                    be1,
                                    m2,
                                )
                                tw_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                tw_sx[0], tw_sx[1] = _cm_dense_t2r(
                                    bv_sx[0], bv_sx[1], fq0, fq1, cm_c1D, cm_rdlD
                                )
                                lga_sx = tw_sx[0] * acc_S_mn[r_sx, 2 * c2_sx] + bv_sx[0]
                                lgb_sx = tw_sx[1] * acc_S_mn[r_sx, 2 * c2_sx + 1] + bv_sx[1]
                                ta_sx, tb_sx = cute.arch.add_packed_f32x2(
                                    (lga_sx, lgb_sx), (nm_sx, nm_sx)
                                )
                                pst = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                pst[0] = cute.math.exp2(ta_sx, fastmath=True)
                                pst[1] = cute.math.exp2(tb_sx, fastmath=True)
                                cute.make_tensor(
                                    sProb.iterator
                                    + cute.assume(row_sx * (TN + 8) + col_sx, divby=2),
                                    cute.make_layout(2),
                                ).store(pst.load())
                    if const_expr(self.dbuf):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    if const_expr(self.dbuf):
                        _split_rows(sF2, sV, 0, SKP, tidx)
                        if t + 1 < ntiles:
                            self.load_blk32(atom_cp, mV, vbase, Int64(v_sN), sF2, cbk, Nc, tidx)
                    else:
                        _split_rows(sF, sV, 0, SKP, tidx)
                        if t + 1 < ntiles:
                            self.block_bases(cbk, kbn, Int32(1), sIdx, fill, True)
                            self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbk, Nc, tidx)
                    cute.arch.cp_async_commit_group()
                    if act_d != 0:
                        for r_sx in cutlass.range_constexpr(NR):
                            for c_sx in cutlass.range_constexpr(NCC):
                                pv_scores_mn[r_sx, c_sx] = sProb[
                                    canonical_c[r_sx, c_sx][0], canonical_c[r_sx, c_sx][1]
                                ]
                        for r_sx in cutlass.range_constexpr(NR):
                            psa_sx = Float32(0.0)
                            psb_sx = Float32(0.0)
                            for c2_sx in cutlass.range_constexpr(NCC // 2):
                                psa_sx, psb_sx = cute.arch.add_packed_f32x2(
                                    (psa_sx, psb_sx),
                                    (
                                        pv_scores_mn[r_sx, 2 * c2_sx],
                                        pv_scores_mn[r_sx, 2 * c2_sx + 1],
                                    ),
                                )
                            row_sum[r_sx] = row_sum[r_sx] + (psa_sx + psb_sx)
                        _split3_rmem(pv_scores, rP0, rP1, rP2)
                    cute.arch.barrier()
                    if act_d != 0:
                        tOrPs = (
                            cute.make_tensor(rP0.iterator, _frgA_layout(rP0.layout)),
                            cute.make_tensor(rP1.iterator, _frgA_layout(rP1.layout)),
                            cute.make_tensor(rP2.iterator, _frgA_layout(rP2.layout)),
                        )
                        accP.fill(0.0)
                        for kk_pv in cutlass.range_constexpr(cute.size(tOrPs[0].shape[2])):
                            _pv6(tiled_rs, s_thr_V, tOsVt, tOrVt, tOrVt_v, tOrPs, accP, kk_pv)
                        for r in cutlass.range_constexpr(NR):
                            for c2 in cutlass.range_constexpr(NCO // 2):
                                acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                    cute.arch.fma_packed_f32x2(
                                        (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]),
                                        (Float32(1.0), Float32(1.0)),
                                        (accP_mn[r, 2 * c2], accP_mn[r, 2 * c2 + 1]),
                                    )
                                )
                    if t + 1 < ntiles:
                        if tidx < TN:
                            for e in cutlass.range_constexpr(3):
                                sWKn[tidx, e] = gnext[e]
                            sWKni[tidx, 3] = gnext_sid
                cute.arch.cp_async_wait_group(0)
            if nseg == Int32(0):
                cute.arch.barrier()
        self.epilogue_rows16(
            anylive,
            r16,
            wid,
            lane,
            tidx,
            N,
            bN64,
            h,
            b,
            mO32,
            mLSE,
            tScS,
            tOcO,
            row_sum,
            m_refD,
            acc_O_mn,
            sO,
            hmr,
        )

    @cute.jit
    def body_dense64(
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
        k_sN,
        v_sP: Int64,
        v_sH: Int64,
        v_sN,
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
        sF: cute.Tensor,
        dsel: Int32,
    ):
        DHS = DH_ // self.dhsd
        hsel = None
        if const_expr(self.dhsd == 2):
            hsel = dsel
        tidx, _, _ = cute.arch.thread_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        sWK = cute.make_tensor(sWS.iterator + TM * 4, cute.make_layout((TN, 4), stride=(1, TN)))
        sWSi = cute.make_tensor(cute.recast_ptr(sWS.iterator, dtype=Int32), sWS.layout)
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
        cut2 = dc1 * dc1 * Float32(1.0001) + Float32(1e-4)
        cm_dlD = mParams[CM_DELTA_IDX]
        cm_c1D = dc1
        cm_rdlD = cute.math.rcp(cm_dlD, approx=True)
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ0 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 0]))
        tSrQ1 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 1]))
        tSrQ2 = thr_mma.make_fragment_A(thr_mma.partition_A(sQ[None, None, 2]))
        tSrK0 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
        tSrK1 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 1]))
        tSrK2 = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 2]))
        sVt = cute.composition(sV, cute.make_ordered_layout((DH_, TN, 3), order=(1, 0, 2)))
        if const_expr(self.dhsd == 2):
            sVt = cute.make_tensor(
                sV.iterator + cute.assume(dsel * DHS, divby=DHS),
                cute.make_layout((DHS, TN, 3), stride=(1, PLD, SKP)),
            )
        tOrVt0 = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 0]))
        tOrVt1 = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 1]))
        tOrVt2 = thr_mma.make_fragment_B(thr_mma.partition_B(sVt[None, None, 2]))
        acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, DHS)), Float32)
        acc_O.fill(0.0)
        accP = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, DHS)), Float32)
        accP_mn = _mn_view(accP)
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
        tSrQ = (tSrQ0, tSrQ1, tSrQ2)
        tSrK = (tSrK0, tSrK1, tSrK2)
        tOrVt = (tOrVt0, tOrVt1, tOrVt2)
        tSrQ_v = (s_thr_Q.retile(tSrQ0), s_thr_Q.retile(tSrQ1), s_thr_Q.retile(tSrQ2))
        tSrK_v = (s_thr_K.retile(tSrK0), s_thr_K.retile(tSrK1), s_thr_K.retile(tSrK2))
        tOrVt_v = (s_thr_V.retile(tOrVt0), s_thr_V.retile(tOrVt1), s_thr_V.retile(tOrVt2))
        cS = cute.make_identity_tensor((TM, TN))
        tScS = _mn_view(thr_mma.partition_C(cS))
        cO = cute.make_identity_tensor((TM, DHS))
        tOcO = _mn_view(thr_mma.partition_C(cO))
        acc_O_mn = _mn_view(acc_O)
        NR = cute.size(acc_O_mn, mode=[0])
        NCS = cute.size(tScS, mode=[1])
        NCO = cute.size(acc_O_mn, mode=[1])
        row_sum = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
        m_refD = Float32(_CM_KNEE + _CM_W) * Float32(LOG2E) + cute.arch.fmax(m2, Float32(0.0))
        for r in cutlass.range_constexpr(NR):
            row_sum[r] = Float32(0.0)
        scale2 = scale * Float32(LOG2E)
        Float32(float("-inf"))
        qbase = Int64(b) * q_sP + Int64(h) * q_sH
        kbase = Int64(b) * k_sP + Int64(h) * k_sH
        vbase = Int64(b) * v_sP + Int64(h) * v_sH
        tcopy.get_slice(tidx)
        rbv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        if const_expr(self.csr_keys):
            for e in cutlass.range_constexpr(3):
                rbv[e] = Float32(float("-inf"))
                rbv[3 + e] = Float32(float("inf"))
            rbv[6] = Float32(0.0)
            rbv[7] = Float32(0.0)
        else:
            rb_r = cute.make_tensor(
                mRB.iterator + (Int64(b) * Int64(nqt_k) + qt) * 8, cute.make_layout(8)
            )
            rbv.store(rb_r.load())
        if const_expr(self.fine_prune):
            hmr = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
            for r_hm in cutlass.range_constexpr(NR):
                i_hm = r0 + tScS[r_hm, 0][0]
                hv_hm = Float32(0.0)
                if i_hm < N:
                    hv_hm = mHm[(bN64 + i_hm) * H_ + h]
                hmr[r_hm] = hv_hm
        if anylive != 0:
            tile64 = Int64(b * nqt_k + qt)
            cached = Int32(-1)
            if const_expr(not self.csr_keys):
                cached = mDCnt[tile64]
            (Nc + 127) // 128
            tc_r = cute.make_tensor(
                mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw)
            )
            k0_early = Int32(0)
            if const_expr(self.csr_keys):
                if nnz > 0:
                    kb0e = tc_r[0] * 128
                    if (kb0e <= jhi) & (kb0e + TN > jlo) & (kb0e < Nc):
                        k0_early = Int32(1)
                        cbk0 = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
                        self.block_bases(cbk0, kb0e, Int32(0), sIdx, Int32(1), True)
                        self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbk0, Nc, tidx)
                cute.arch.cp_async_commit_group()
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
                        if const_expr(not self.csr_keys):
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
                        if const_expr(self.csr_keys):
                            sIdx[kslot] = kbv // TN
                    nkt = cute.math.min(nkt + cute.arch.popc(bal), Int32(STCAP))
                if lane == 0:
                    sCol[0] = nkt.to(Float32)
            self.load_geo(
                mPos, mAmask, mSid, sWS, bC64, ic1, g0 + r0, Int32(0), Int32(TM), g0 + N, tidx
            )
            self.load_q_pieces(atom_cp, mQ, qbase, q_sN, r0, N, sF, sQ, tidx)
            cute.arch.barrier()
            cbk = cute.make_rmem_tensor(cute.make_layout(CPS), Int32)
            rP0 = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), self.dtype)
            rP1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), self.dtype)
            rP2 = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), self.dtype)
            nst = Int32(0)
            nseg = Int32(0)
            if cached >= 0:
                nseg = (cached + KIDX - 1) // KIDX
            else:
                nst = sCol[0].to(Int32)
                nseg = (nst + 4 * 32 - 1) // (4 * 32)
            gnext = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gnext.fill(0.0)
            gnext_sid = Int32(-1)
            for seg in cutlass.range(nseg, unroll=1):
                fill = Int32(0)
                if cached >= 0:
                    start = seg * KIDX
                    fill = cute.math.min(Int32(KIDX), cached - start)
                    self.stage_idx(
                        cute.make_tensor(
                            mDIdx.iterator + (tile64 * DKCAP + start), cute.make_layout(KIDX)
                        ),
                        fill,
                        sIdx,
                        tidx,
                    )
                else:
                    if const_expr(self.csr_keys):
                        fill = nst
                    for rd in cutlass.range_constexpr(0 if self.csr_keys else 4):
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
                                if const_expr(not self.csr_keys):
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
                            if const_expr(not self.csr_keys):
                                for rr in cutlass.range(TM, unroll=4):
                                    rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    rg.store(
                                        cute.make_tensor(
                                            sWS.iterator + cute.assume(rr * 4, divby=4),
                                            cute.make_layout(4),
                                        ).load()
                                    )
                                    rsi = sWSi[rr, 3]
                                    rx = rg[0] if rsi >= Int32(0) else Float32(1.0e15)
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
                if const_expr(not self.csr_keys):
                    cute.arch.barrier()
                ntiles = fill
                if ntiles > 0:
                    self.block_bases(cbk, Int32(0), Int32(1), sIdx, fill, True)
                    if k0_early == 0:
                        self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbk, Nc, tidx)
                    self.load_geo_g(
                        mPos, mAmask, mSid, sWK, bC64, ic1, sIdx, Int32(0), fill, Nc, tidx
                    )
                cute.arch.cp_async_commit_group()
                for t in cutlass.range(ntiles, unroll=1):
                    stage = t % 2
                    kbn = (t + 1) * TN
                    sWKc = cute.make_tensor(
                        sWK.iterator + stage * (4 * TN), cute.make_layout((TN, 4), stride=(1, TN))
                    )
                    sWKn = cute.make_tensor(
                        sWK.iterator + (1 - stage) * (4 * TN),
                        cute.make_layout((TN, 4), stride=(1, TN)),
                    )
                    sWKci = cute.make_tensor(
                        cute.recast_ptr(sWKc.iterator, dtype=Int32), sWKc.layout
                    )
                    sWKni = cute.make_tensor(
                        cute.recast_ptr(sWKn.iterator, dtype=Int32), sWKn.layout
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    _split_rows(sF, sK, 0, SKP, tidx)
                    self.load_blk32(atom_cp, mV, vbase, Int64(v_sN), sF, cbk, Nc, tidx, hsel)
                    cute.arch.cp_async_commit_group()
                    if t + 1 < ntiles:
                        gnext_sid = self.fetch_geo_g(
                            mPos, mAmask, mSid, gnext, bC64, ic1, sIdx, kbn, fill, Nc, tidx
                        )
                    cute.arch.barrier()
                    skb = Int32(1)
                    if const_expr(not self.fine_prune):
                        bvv = cute.make_rmem_tensor(cute.make_layout(NR * NCS), Float32)
                        tvv = cute.make_rmem_tensor(cute.make_layout(NR * NCS), Float32)
                    for r_sk in cutlass.range_constexpr(NR):
                        row_sk = tScS[r_sk, 0][0]
                        rg_sk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        rg_sk.store(
                            cute.make_tensor(
                                sWS.iterator + cute.assume(row_sk * 4, divby=4), cute.make_layout(4)
                            ).load()
                        )
                        rsi_sk = sWSi[row_sk, 3]
                        if const_expr(self.fine_prune):
                            rlive = (
                                (rsi_sk < Int32(0))
                                | (r0 + row_sk >= N)
                                | (hmr[r_sk] == Float32(0.0))
                            )
                        else:
                            rlive = (rsi_sk < Int32(0)) | (r0 + row_sk >= N)
                        for c2_sk in cutlass.range_constexpr(NCS // 2):
                            col_sk = tScS[r_sk, 2 * c2_sk][1]
                            kx_sk = cute.make_tensor(
                                sWKc.iterator + cute.assume(col_sk, divby=2), cute.make_layout(2)
                            ).load()
                            ky_sk = cute.make_tensor(
                                sWKc.iterator + cute.assume(TN + col_sk, divby=2),
                                cute.make_layout(2),
                            ).load()
                            kz_sk = cute.make_tensor(
                                sWKc.iterator + cute.assume(2 * TN + col_sk, divby=2),
                                cute.make_layout(2),
                            ).load()
                            if const_expr(self.fine_prune):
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
                                ks_sk = cute.make_tensor(
                                    sWKci.iterator + cute.assume(3 * TN + col_sk, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                in0 = (q0 < Float32(1.0)) & (ks_sk[0] == rsi_sk)
                                in1 = (q1 < Float32(1.0)) & (ks_sk[1] == rsi_sk)
                                if (not rlive) & (in0 | in1):
                                    skb = Int32(0)
                            else:
                                ks_sk = cute.make_tensor(
                                    sWKci.iterator + cute.assume(3 * TN + col_sk, divby=2),
                                    cute.make_layout(2),
                                ).load()
                                b0_sk, b1_sk, q0, q1 = _dense_bias2x2_d2(
                                    rg_sk[0],
                                    rg_sk[1],
                                    rg_sk[2],
                                    rsi_sk,
                                    kx_sk,
                                    ky_sk,
                                    kz_sk,
                                    ks_sk,
                                    ha1,
                                    be1,
                                    m2,
                                )
                                bvv[r_sk * NCS + 2 * c2_sk] = b0_sk
                                bvv[r_sk * NCS + 2 * c2_sk + 1] = b1_sk
                                tvv[r_sk * NCS + 2 * c2_sk], tvv[r_sk * NCS + 2 * c2_sk + 1] = (
                                    _cm_dense_t2r(b0_sk, b1_sk, q0, q1, cm_c1D, cm_rdlD)
                                )
                                if (not rlive) & ((q0 < Float32(1.0)) | (q1 < Float32(1.0))):
                                    skb = Int32(0)
                    act_d = Int32(1)
                    if cute.arch.vote_all_sync(skb != 0):
                        act_d = Int32(0)
                    if act_d != 0:
                        acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), Float32)
                        acc_S.fill(0.0)
                        acc_S2 = cute.make_rmem_tensor(thr_mma.partition_shape_C((TM, TN)), Float32)
                        acc_S2.fill(0.0)
                        if const_expr(self.fine_prune):
                            _qk6_balanced(
                                tiled_mma,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                            )
                        else:
                            _qk6(
                                tiled_mma,
                                s_thr_Q,
                                s_thr_K,
                                tSsQ,
                                tSsK,
                                tSrQ,
                                tSrK,
                                tSrQ_v,
                                tSrK_v,
                                acc_S,
                                acc_S2,
                            )
                        acc_S_mn = _mn_view(acc_S)
                        kband_c = Boolean(False)
                        for r_c in cutlass.range_constexpr(NR):
                            for c2_c in cutlass.range_constexpr(NCS // 2):
                                xa_c, xb_c = cute.arch.mul_packed_f32x2(
                                    (acc_S_mn[r_c, 2 * c2_c], acc_S_mn[r_c, 2 * c2_c + 1]),
                                    (scale2, scale2),
                                )
                                acc_S_mn[r_c, 2 * c2_c] = xa_c
                                acc_S_mn[r_c, 2 * c2_c + 1] = xb_c
                                kband_c = kband_c | cut_cap_band(xa_c) | cut_cap_band(xb_c)
                        if cute.arch.vote_any_sync(kband_c):
                            for r_c in cutlass.range_constexpr(NR):
                                for c_c in cutlass.range_constexpr(NCS):
                                    acc_S_mn[r_c, c_c] = cut_cap_l2(acc_S_mn[r_c, c_c])[0]
                        else:
                            for r_c in cutlass.range_constexpr(NR):
                                for c_c in cutlass.range_constexpr(NCS):
                                    acc_S_mn[r_c, c_c] = cut_cap_l2_clamp(acc_S_mn[r_c, c_c])
                        for r_sx in cutlass.range_constexpr(NR):
                            row_sx = tScS[r_sx, 0][0]
                            rg_sx = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            rg_sx.store(
                                cute.make_tensor(
                                    sWS.iterator + cute.assume(row_sx * 4, divby=4),
                                    cute.make_layout(4),
                                ).load()
                            )
                            rsi_sx = sWSi[row_sx, 3]
                            for c2_sx in cutlass.range_constexpr(NCS // 2):
                                col_sx = tScS[r_sx, 2 * c2_sx][1]
                                bv_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                if const_expr(self.fine_prune):
                                    kx_sx = cute.make_tensor(
                                        sWKc.iterator + cute.assume(col_sx, divby=2),
                                        cute.make_layout(2),
                                    ).load()
                                    ky_sx = cute.make_tensor(
                                        sWKc.iterator + cute.assume(TN + col_sx, divby=2),
                                        cute.make_layout(2),
                                    ).load()
                                    kz_sx = cute.make_tensor(
                                        sWKc.iterator + cute.assume(2 * TN + col_sx, divby=2),
                                        cute.make_layout(2),
                                    ).load()
                                    ks_sx = cute.make_tensor(
                                        sWKci.iterator + cute.assume(3 * TN + col_sx, divby=2),
                                        cute.make_layout(2),
                                    ).load()
                                    bv_sx[0], bv_sx[1], fq0, fq1 = _dense_bias2x2_d2(
                                        rg_sx[0],
                                        rg_sx[1],
                                        rg_sx[2],
                                        rsi_sx,
                                        kx_sx,
                                        ky_sx,
                                        kz_sx,
                                        ks_sx,
                                        ha1,
                                        be1,
                                        m2,
                                    )
                                else:
                                    bv_sx[0] = bvv[r_sx * NCS + 2 * c2_sx]
                                    bv_sx[1] = bvv[r_sx * NCS + 2 * c2_sx + 1]
                                tw_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                if const_expr(self.fine_prune):
                                    tw_sx[0], tw_sx[1] = _cm_dense_t2r(
                                        bv_sx[0], bv_sx[1], fq0, fq1, cm_c1D, cm_rdlD
                                    )
                                else:
                                    tw_sx[0] = tvv[r_sx * NCS + 2 * c2_sx]
                                    tw_sx[1] = tvv[r_sx * NCS + 2 * c2_sx + 1]
                                lga_sx = tw_sx[0] * acc_S_mn[r_sx, 2 * c2_sx] + bv_sx[0]
                                lgb_sx = tw_sx[1] * acc_S_mn[r_sx, 2 * c2_sx + 1] + bv_sx[1]
                                acc_S_mn[r_sx, 2 * c2_sx] = lga_sx
                                acc_S_mn[r_sx, 2 * c2_sx + 1] = lgb_sx
                            psa_sx = Float32(0.0)
                            psb_sx = Float32(0.0)
                            nm_sx = -m_refD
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
                            row_sum[r_sx] = row_sum[r_sx] + (psa_sx + psb_sx)
                        _split3_rmem(acc_S, rP0, rP1, rP2)
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    _split_rows(sF, sV, 0, SKP, tidx, hsel)
                    if t + 1 < ntiles:
                        self.block_bases(cbk, kbn, Int32(1), sIdx, fill, True)
                        self.load_blk32(atom_cp, mK, kbase, Int64(k_sN), sF, cbk, Nc, tidx)
                    cute.arch.cp_async_commit_group()
                    cute.arch.barrier()
                    if act_d != 0:
                        tOrPs = (
                            cute.make_tensor(rP0.iterator, _frgA_layout(rP0.layout)),
                            cute.make_tensor(rP1.iterator, _frgA_layout(rP1.layout)),
                            cute.make_tensor(rP2.iterator, _frgA_layout(rP2.layout)),
                        )
                        accP.fill(0.0)
                        for kk_pv in cutlass.range_constexpr(cute.size(tOrPs[0].shape[2])):
                            _pv6(tiled_mma, s_thr_V, tOsVt, tOrVt, tOrVt_v, tOrPs, accP, kk_pv)
                        for r in cutlass.range_constexpr(NR):
                            for c2 in cutlass.range_constexpr(NCO // 2):
                                acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                    cute.arch.fma_packed_f32x2(
                                        (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]),
                                        (Float32(1.0), Float32(1.0)),
                                        (accP_mn[r, 2 * c2], accP_mn[r, 2 * c2 + 1]),
                                    )
                                )
                    if t + 1 < ntiles:
                        if tidx < TN:
                            for e in cutlass.range_constexpr(3):
                                sWKn[tidx, e] = gnext[e]
                            sWKni[tidx, 3] = gnext_sid
                cute.arch.cp_async_wait_group(0)
        if const_expr(self.fine_prune):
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
                mLSE,
                mHm,
                tScS,
                tOcO,
                row_sum,
                m_refD,
                acc_O_mn,
                sO,
                hmr,
                True,
                True,
                hsel,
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
                mLSE,
                mHm,
                tScS,
                tOcO,
                row_sum,
                m_refD,
                acc_O_mn,
                sO,
                row_sum,
                False,
                True,
                hsel,
            )


DK_WARPS = 4
DA_LD = 24
D_HP = HL_ // 2
D_M = 16 * ((HL_ + 15) // 16)
D_PLD = 12 if D_M == 16 else 28
D_MINB = 4 if H_ == 32 else 6
if not (HL_ % 2 == 0 and HL_ <= 32):
    raise AssertionError("varhead: the D kernel needs an even HL_ <= 32 (one lane per list head)")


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
    pdl: cutlass.Constexpr = False,
    craw_in=None,
    b_in=None,
    i_in=None,
):
    """D = sum_slots p_slot[h] f(-r_slot) for one row (one warp): the same arithmetic wherever the row is computed."""
    thr_mma = tiled_mma.get_slice(lane)
    tCsA0 = thr_mma.partition_A(sA[None, None, 0])
    tCsA1 = thr_mma.partition_A(sA[None, None, 1])
    tCsA2 = thr_mma.partition_A(sA[None, None, 2])
    tCsB0 = thr_mma.partition_B(sB[None, None, 0])
    tCsB1 = thr_mma.partition_B(sB[None, None, 1])
    tCsB2 = thr_mma.partition_B(sB[None, None, 2])
    tCrA0 = thr_mma.make_fragment_A(tCsA0)
    tCrA1 = thr_mma.make_fragment_A(tCsA1)
    tCrA2 = thr_mma.make_fragment_A(tCsA2)
    tCrB0 = thr_mma.make_fragment_B(tCsB0)
    tCrB1 = thr_mma.make_fragment_B(tCsB1)
    tCrB2 = thr_mma.make_fragment_B(tCsB2)
    tCrA = (tCrA0, tCrA1, tCrA2)
    tCrB = (tCrB0, tCrB1, tCrB2)
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((D_M, 24)), Float32)
    acc.fill(0.0)
    accP = cute.make_rmem_tensor(thr_mma.partition_shape_C((D_M, 24)), Float32)
    tCcC = thr_mma.partition_C(cute.make_identity_tensor((D_M, 24)))
    for e in cutlass.range_constexpr(((24 - NCH_) * 16 + 31) // 32):
        idx = e * 32 + lane
        if idx < (24 - NCH_) * 16:
            for pc in cutlass.range_constexpr(3):
                sB[NCH_ + idx // 16, idx % 16, pc] = cutlass.BFloat16(0.0)
    if const_expr(2 * D_HP < D_M):
        for e in cutlass.range_constexpr(((D_M - 2 * D_HP) * 16 + 31) // 32):
            idx = e * 32 + lane
            if idx < (D_M - 2 * D_HP) * 16:
                for pc in cutlass.range_constexpr(3):
                    sA[2 * D_HP + idx // 16, idx % 16, pc] = cutlass.BFloat16(0.0)
    cute.arch.sync_warp()
    if True:
        g64 = Int64(gi)
        gw = g64 - ws0
        if const_expr(b_in is None):
            b = gi // N
            i = gi - b * N
        else:
            b = b_in
            i = i_in
        kl = lane % 16
        hl = lane // 16
        wd_r = cute.make_tensor(
            mWD.iterator + cute.assume(gw * (slot * 4), divby=4),
            cute.make_layout((4, slot), stride=(1, 4)),
        )
        craw = Int32(0)
        if const_expr(craw_in is None):
            craw = mCnt[gi]
        else:
            craw = craw_in
        hraw = Float32(0.0)
        if lane < HL_:
            hraw = mHm[g64 * H_ + lane]
        rvn = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        cnt = craw & Int32(0xFFFFF)
        klast = cute.math.max(cnt - 1, Int32(0))
        s2n = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        lwn = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        kl0 = cute.math.min(kl, klast)
        if cnt > 0:
            rvn.store(wd_r[None, kl0].load())
        if const_expr(pdl):
            cute.arch.griddepcontrol_wait()
        lraw = Float32(0.0)
        if lane < HL_:
            lraw = mLSE[(Int64(b) * H_ + lane) * Int64(N) + i]
        wh_base = (gw * Int64(HL_) + Int64(hl)) * Int64(slot)
        wh_step = Int64(2) * Int64(slot)
        if cnt > 0:
            for t in cutlass.range_constexpr(D_HP):
                off = wh_base + Int64(t) * wh_step + Int64(kl0)
                s2n[t] = mWSC[off]
                lwn[t] = mWLW[off]
        hv = Float32(0.0)
        lv = Float32(0.0)
        if lane < HL_:
            hv = hraw
            if hv != Float32(0.0):
                lv = lraw / hv
        if lane < D_M:
            sL[0, lane] = lv
            sL[1, lane] = hv
        live = cute.arch.vote_any_sync(hv != Float32(0.0))
        cute.arch.sync_warp()
        nks = Int32(0)
        if live:
            nks = (cnt + 15) // 16
        rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        s2c = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        lwc = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
        for ks in cutlass.range(nks, unroll=1):
            k = ks * 16 + kl
            rv.store(rvn.load())
            s2c.store(s2n.load())
            lwc.store(lwn.load())
            if ks + 1 < nks:
                kn = cute.math.min(k + 16, klast)
                rvn.store(wd_r[None, kn].load())
                for t in cutlass.range_constexpr(D_HP):
                    offn = wh_base + Int64(t) * wh_step + Int64(kn)
                    s2n[t] = mWSC[offn]
                    lwn[t] = mWLW[offn]
            fv = _monos(-rv[0], -rv[1], -rv[2], cubic)
            fvx = tuple(fv) + (Float32(0.0),)
            kv = k < cnt
            hsel = hl != Int32(0)
            for q2 in cutlass.range_constexpr((NCH_ + 3) // 4):
                fx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                for e in cutlass.range_constexpr(2):
                    v = _sel(hsel, fvx[4 * q2 + 2 + e], fvx[4 * q2 + e])
                    fx[e] = v if kv else Float32(0.0)
                fpcs = _split3_ssa(fx.load())
                for pc in cutlass.range_constexpr(3):
                    fpb = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                    fpb.store(fpcs[pc])
                    for e in cutlass.range_constexpr(2):
                        sB[4 * q2 + 2 * hl + e, kl, pc] = fpb[e]
            for pp in cutlass.range_constexpr((D_HP + 1) // 2):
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
                px2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                px2[0] = p0
                px2[1] = p1
                ppcs = _split3_ssa(px2.load())
                for pc in cutlass.range_constexpr(3):
                    ppb = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                    ppb.store(ppcs[pc])
                    sA[h0, kl, pc] = ppb[0]
                    sA[h1, kl, pc] = ppb[1]
            cute.arch.sync_warp()
            tCrA0.store(tCsA0.load())
            tCrA1.store(tCsA1.load())
            tCrA2.store(tCsA2.load())
            tCrB0.store(tCsB0.load())
            tCrB1.store(tCsB1.load())
            tCrB2.store(tCsB2.load())
            accP.fill(0.0)
            for gi6 in cutlass.range_constexpr(3):
                for ai6 in cutlass.range_constexpr(len(PA6[gi6])):
                    cute.gemm(tiled_mma, accP, tCrA[PA6[gi6][ai6]], tCrB[PB6[gi6]], accP)
            acc.store(acc.load() + accP.load())
            cute.arch.sync_warp()
        dro = cute.make_tensor(mD.iterator + g64 * (HL_ * CD_), cute.make_layout(HL_ * CD_))
        for e in cutlass.range_constexpr(cute.size(acc)):
            m = tCcC[e][0]
            n = tCcC[e][1]
            if m < HL_:
                dro[m * CD_ + n] = acc[e] * sL[1, m]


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
    early: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if const_expr(early):
        cute.arch.griddepcontrol_launch_dependents()
    wid = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sAall = smem.allocate_tensor(
        cutlass.BFloat16, cute.make_layout(DK_WARPS * 3 * D_M * DA_LD), byte_alignment=16
    )
    sBall = smem.allocate_tensor(
        cutlass.BFloat16, cute.make_layout(DK_WARPS * 3 * 24 * DA_LD), byte_alignment=16
    )
    sLall = smem.allocate_tensor(Float32, cute.make_layout(DK_WARPS * 2 * D_M), byte_alignment=16)
    sA = cute.make_tensor(
        sAall.iterator + wid * (3 * D_M * DA_LD),
        cute.make_layout((D_M, 16, 3), stride=(DA_LD, 1, D_M * DA_LD)),
    )
    sB = cute.make_tensor(
        sBall.iterator + wid * (3 * 24 * DA_LD),
        cute.make_layout((24, 16, 3), stride=(DA_LD, 1, 24 * DA_LD)),
    )
    sL = cute.make_tensor(
        sLall.iterator + wid * (2 * D_M), cute.make_layout((2, D_M), stride=(D_M, 1))
    )
    gi = row0 + bidx * DK_WARPS + wid
    mine = Boolean(False)
    craw_k = Int32(0)
    bt = Int32(0)
    it = Int32(0)
    if gi < PN:
        bt = gi // N
        it = gi - bt * N
        craw_k = mCnt[gi]
        mine = mTI[(Int64(bt) * Int64((N + TM - 1) // TM) + it // TM) * TI_W + 7] == mode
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
            True,
            craw_k,
            bt,
            it,
        )


@cute.jit
def _dpair_row_ws(
    gi: Int32,
    wid: Int32,
    lane: Int32,
    sA: cute.Tensor,
    sB: cute.Tensor,
    sL: cute.Tensor,
    sP: cute.Tensor,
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
    act: Boolean,
    craw_in: Int32,
    b: Int32,
    i: Int32,
):
    """_dpair_row for one row on all DK_WARPS warps of the CTA: warp w computes the six-term partials of the row's 16-slot steps w, w + DK_WARPS, ..; warp 0 promotes them into the fp32 accumulator in step order (acc = 0, then acc + P_0, acc + P_1, ..): the same partials and the same adds in the same order as _dpair_row, bit for bit."""
    thr_mma = tiled_mma.get_slice(lane)
    tCsA0 = thr_mma.partition_A(sA[None, None, 0])
    tCsA1 = thr_mma.partition_A(sA[None, None, 1])
    tCsA2 = thr_mma.partition_A(sA[None, None, 2])
    tCsB0 = thr_mma.partition_B(sB[None, None, 0])
    tCsB1 = thr_mma.partition_B(sB[None, None, 1])
    tCsB2 = thr_mma.partition_B(sB[None, None, 2])
    tCrA0 = thr_mma.make_fragment_A(tCsA0)
    tCrA1 = thr_mma.make_fragment_A(tCsA1)
    tCrA2 = thr_mma.make_fragment_A(tCsA2)
    tCrB0 = thr_mma.make_fragment_B(tCsB0)
    tCrB1 = thr_mma.make_fragment_B(tCsB1)
    tCrB2 = thr_mma.make_fragment_B(tCsB2)
    tCrA = (tCrA0, tCrA1, tCrA2)
    tCrB = (tCrB0, tCrB1, tCrB2)
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((D_M, 24)), Float32)
    acc.fill(0.0)
    accP = cute.make_rmem_tensor(thr_mma.partition_shape_C((D_M, 24)), Float32)
    NPE = cute.size(accP)
    tCcC = thr_mma.partition_C(cute.make_identity_tensor((D_M, 24)))
    for e in cutlass.range_constexpr(((24 - NCH_) * 16 + 31) // 32):
        idx = e * 32 + lane
        if idx < (24 - NCH_) * 16:
            for pc in cutlass.range_constexpr(3):
                sB[NCH_ + idx // 16, idx % 16, pc] = cutlass.BFloat16(0.0)
    if const_expr(2 * D_HP < D_M):
        for e in cutlass.range_constexpr(((D_M - 2 * D_HP) * 16 + 31) // 32):
            idx = e * 32 + lane
            if idx < (D_M - 2 * D_HP) * 16:
                for pc in cutlass.range_constexpr(3):
                    sA[2 * D_HP + idx // 16, idx % 16, pc] = cutlass.BFloat16(0.0)
    cute.arch.sync_warp()
    g64 = Int64(gi)
    gw = g64 - ws0
    kl = lane % 16
    hl = lane // 16
    wd_r = cute.make_tensor(
        mWD.iterator + cute.assume(gw * (slot * 4), divby=4),
        cute.make_layout((4, slot), stride=(1, 4)),
    )
    craw = craw_in
    hraw = Float32(0.0)
    if act & (lane < HL_):
        hraw = mHm[g64 * H_ + lane]
    cnt = Int32(0)
    if act:
        cnt = craw & Int32(0xFFFFF)
    klast = cute.math.max(cnt - 1, Int32(0))
    rvn = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    s2n = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
    lwn = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
    rvn.fill(0.0)
    s2n.fill(0.0)
    lwn.fill(0.0)
    k0 = cute.math.min(wid * 16 + kl, klast)
    if cnt > 0:
        rvn.store(wd_r[None, k0].load())
    cute.arch.griddepcontrol_wait()
    lraw = Float32(0.0)
    if act & (lane < HL_):
        lraw = mLSE[(Int64(b) * H_ + lane) * Int64(N) + i]
    wh_base = (gw * Int64(HL_) + Int64(hl)) * Int64(slot)
    wh_step = Int64(2) * Int64(slot)
    if cnt > 0:
        for t in cutlass.range_constexpr(D_HP):
            off = wh_base + Int64(t) * wh_step + Int64(k0)
            s2n[t] = mWSC[off]
            lwn[t] = mWLW[off]
    hv = Float32(0.0)
    lv = Float32(0.0)
    if lane < HL_:
        hv = hraw
        if hv != Float32(0.0):
            lv = lraw / hv
    if lane < D_M:
        sL[0, lane] = lv
        sL[1, lane] = hv
    live = cute.arch.vote_any_sync(hv != Float32(0.0))
    cute.arch.sync_warp()
    nks = Int32(0)
    if live:
        nks = (cnt + 15) // 16
    rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    s2c = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
    lwc = cute.make_rmem_tensor(cute.make_layout(D_HP), Float32)
    nrd = (nks + DK_WARPS - 1) // DK_WARPS
    for rd in cutlass.range(nrd, unroll=1):
        ks = rd * DK_WARPS + wid
        k = ks * 16 + kl
        rv.store(rvn.load())
        s2c.store(s2n.load())
        lwc.store(lwn.load())
        if rd + 1 < nrd:
            kn = cute.math.min(k + 16 * DK_WARPS, klast)
            rvn.store(wd_r[None, kn].load())
            for t in cutlass.range_constexpr(D_HP):
                offn = wh_base + Int64(t) * wh_step + Int64(kn)
                s2n[t] = mWSC[offn]
                lwn[t] = mWLW[offn]
        accP.fill(0.0)
        if ks < nks:
            fv = _monos(-rv[0], -rv[1], -rv[2], cubic)
            fvx = tuple(fv) + (Float32(0.0),)
            kv = k < cnt
            hsel = hl != Int32(0)
            for q2 in cutlass.range_constexpr((NCH_ + 3) // 4):
                fx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                for e in cutlass.range_constexpr(2):
                    v = _sel(hsel, fvx[4 * q2 + 2 + e], fvx[4 * q2 + e])
                    fx[e] = v if kv else Float32(0.0)
                fpcs = _split3_ssa(fx.load())
                for pc in cutlass.range_constexpr(3):
                    fpb = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                    fpb.store(fpcs[pc])
                    for e in cutlass.range_constexpr(2):
                        sB[4 * q2 + 2 * hl + e, kl, pc] = fpb[e]
            for pp in cutlass.range_constexpr((D_HP + 1) // 2):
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
                px2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                px2[0] = p0
                px2[1] = p1
                ppcs = _split3_ssa(px2.load())
                for pc in cutlass.range_constexpr(3):
                    ppb = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                    ppb.store(ppcs[pc])
                    sA[h0, kl, pc] = ppb[0]
                    sA[h1, kl, pc] = ppb[1]
            cute.arch.sync_warp()
            tCrA0.store(tCsA0.load())
            tCrA1.store(tCsA1.load())
            tCrA2.store(tCsA2.load())
            tCrB0.store(tCsB0.load())
            tCrB1.store(tCsB1.load())
            tCrB2.store(tCsB2.load())
            for gi6 in cutlass.range_constexpr(3):
                for ai6 in cutlass.range_constexpr(len(PA6[gi6])):
                    cute.gemm(tiled_mma, accP, tCrA[PA6[gi6][ai6]], tCrB[PB6[gi6]], accP)
            cute.arch.sync_warp()
        part4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        if wid != Int32(0):
            for q4 in cutlass.range_constexpr(NPE // 4):
                for e4 in cutlass.range_constexpr(4):
                    part4[e4] = accP[4 * q4 + e4]
                dst4 = cute.make_tensor(
                    sP.iterator + cute.assume((wid * 32 + lane) * D_PLD + 4 * q4, divby=4),
                    cute.make_layout(4),
                )
                dst4.store(part4.load())
        cute.arch.barrier()
        if wid == 0:
            for w in cutlass.range_constexpr(DK_WARPS):
                if rd * DK_WARPS + w < nks:
                    if const_expr(w != 0):
                        for q4 in cutlass.range_constexpr(NPE // 4):
                            src4 = cute.make_tensor(
                                sP.iterator
                                + cute.assume((w * 32 + lane) * D_PLD + 4 * q4, divby=4),
                                cute.make_layout(4),
                            )
                            part4.store(src4.load())
                            for e4 in cutlass.range_constexpr(4):
                                accP[4 * q4 + e4] = part4[e4]
                    acc.store(acc.load() + accP.load())
        cute.arch.barrier()
    if act & (wid == 0):
        dro = cute.make_tensor(mD.iterator + g64 * (HL_ * CD_), cute.make_layout(HL_ * CD_))
        for e in cutlass.range_constexpr(cute.size(acc)):
            m = tCcC[e][0]
            n = tCcC[e][1]
            if m < HL_:
                dro[m * CD_ + n] = acc[e] * sL[1, m]


def _vh_al(off, a):
    return -(-off // a) * a


def _vh_seq(items, off=0):
    return off if not items else _vh_seq(items[1:], _vh_al(off, items[0][1]) + items[0][0])


import cutlass.utils.blackwell_helpers as _sm100  # noqa: E402
from cutlass.cute.nvgpu import OperandMajorMode as _OMM  # noqa: E402
from cutlass.cute.nvgpu import tcgen05 as _tc05  # noqa: E402

DK2_W = 16
DKS = 4
DKCAP_S2 = 8192
DKCAP2 = DKS * DKCAP_S2
DKB_MAX = 32
DHSD_FILL = 1.5
DHS_FILL = 2.0
DHS4 = True
DHS4_MAX_WAVES = 4.0 / 3.0
ROW_SPLIT_MAX_N = 768
H8_COMPACT_RS_MAX_N = 2048
H8_COMPACT_RS_MAX_WAVES = 4.0
PACK256_RS_MAX_WAVES = 4.0
DTC_MIN_N = 383 if H_ in (16, 24) else 511
if not (-(-DTC_MIN_N // TN) <= STCAP):
    raise AssertionError("the warp-dense scan list must hold every key tile of the calls it serves")
CLUS_MAX_N = 131072
DT_M = 128
DT_N = 32
DT_TMEM = 512
DT_NP = 128
DT_NT = 2 * DT_M + DT_NP + 128
DT_NT13 = 2 * DT_M + DT_NP + 32
DT_RS, DT_RP, DT_RM = 184, 96, 48
DT_RT = 2 * TM
DT_NSPL = 2
DT_ADAPT_SPLIT_BLOCKS = 128
DT_PW = 132
DT_COMB_WARPS = 8
DT_PAIRS = ((0, 2), (1, 1), (0, 1), (2, 0), (1, 0), (0, 0))
DT_KS = 3
DT_VS = 2
DT_GS = 4
MB_KERNEL, MB_KE = 0, DT_KS
MB_VF, MB_VE = 2 * DT_KS, 2 * DT_KS + DT_VS
MB_GF, MB_GE = 2 * DT_KS + 2 * DT_VS, 2 * DT_KS + 2 * DT_VS + DT_GS
MB_SF, MB_SE = 2 * DT_KS + 2 * DT_VS + 2 * DT_GS, 2 * DT_KS + 2 * DT_VS + 2 * DT_GS + 2
MB_PF, MB_OF, MB_QF = MB_SE + 2, MB_SE + 3, MB_SE + 4
MB_N = MB_QF + 1
DT_SMEM = (
    1024
    + (DT_KS + DT_VS) * 3 * DT_N * DH_ * 2
    + 4 * DT_N * DH_ * 4
    + DT_GS * 4 * DT_N * 4
    + 6 * DT_M * 4
    + 256
)
if not (MB_N * 8 <= 256):
    raise AssertionError


@cute.jit
def _dk3_bar(merged: cutlass.Constexpr[bool], DKW: cutlass.Constexpr[int]):
    """The per-key dense-key pass's CTA barrier: its DKW warps only (named barrier) inside the fused prep launch."""
    if const_expr(merged):
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * DKW)
    else:
        cute.arch.barrier()


@cute.jit
def _dkeys3_body(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mParams: cute.Tensor,
    mTI: cute.Tensor,
    mRP: cute.Tensor,
    mTC: cute.Tensor,
    mTB: cute.Tensor,
    mDCnt: cute.Tensor,
    mDIdx: cute.Tensor,
    mHm: cute.Tensor,
    N: Int32,
    NQT: Int32,
    NT2: Int32,
    Nc: Int32,
    g0: Int32,
    tcw: Int32,
    bseg: Int32,
    DK_U: cutlass.Constexpr[int],
    DKW: cutlass.Constexpr[int],
    merged: cutlass.Constexpr[bool],
    local_boxes: cutlass.Constexpr[bool],
):
    """Per-KEY dense key lists of the 128-row dense tiles (tcgen05 path)."""
    tidx, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    bidx = bseg // DKS
    sgi = bseg - bidx * DKS
    wid = tidx // 32
    lane = tidx % 32
    b = bidx // NT2
    qt2 = bidx - b * NT2
    r0 = qt2 * DT_RT
    qa = 2 * qt2
    qb = qa
    if qa + 1 < NQT:
        qb = qa + 1
    bN64 = Int64(b) * Int64(Nc)
    smem = cutlass.utils.SmemAllocator()
    sRows = smem.allocate_tensor(
        Float32, cute.make_layout((DT_RT, 4), stride=(4, 1)), byte_alignment=16
    )
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(2 * DKW), byte_alignment=16)
    sCntA = smem.allocate_tensor(Int32, cute.make_layout(2 * DKW), byte_alignment=16)
    sSub = smem.allocate_tensor(Int32, cute.make_layout(DK_SCH), byte_alignment=16)
    sBox = smem.allocate_tensor(Float32, cute.make_layout(4 * 8), byte_alignment=16)
    if const_expr(local_boxes):
        sTB = smem.allocate_tensor(Float32, cute.make_layout(DKB_MAX * 8), byte_alignment=16)
        NKTm = (Nc + TN - 1) // TN
        for blk in cutlass.range(wid, NKTm, DKW, unroll=1):
            bbc = cute.make_rmem_tensor(cute.make_layout(6), Float32)
            for e in cutlass.range_constexpr(3):
                bbc[e] = Float32(float("inf"))
                bbc[3 + e] = Float32(float("-inf"))
            jc_ = blk * TN + lane
            if jc_ < Nc:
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
            if lane == 0:
                for e in cutlass.range_constexpr(6):
                    sTB[blk * 8 + e] = bbc[e]
                sTB[blk * 8 + 6] = Float32(0.0)
                sTB[blk * 8 + 7] = Float32(0.0)
        _dk3_bar(merged, DKW)
    dense_live = Int32(0)
    if const_expr(merged):
        sLv3 = smem.allocate_tensor(Int32, cute.make_layout(DT_RT // 32), byte_alignment=16)
        dl3 = Int32(0)
        if tidx < DT_RT:
            ir3 = r0 + tidx
            if ir3 < N:
                gr3 = Int64(b) * Int64(N) + Int64(ir3)
                for hh in cutlass.range_constexpr(HL_, H_):
                    if mHm[gr3 * H_ + hh] != Float32(0.0):
                        dl3 = Int32(1)
        dl3 = _warp_or_i32(dl3)
        if (lane == 0) & (wid < DT_RT // 32):
            sLv3[wid] = dl3
        _dk3_bar(merged, DKW)
        for w_ in cutlass.range_constexpr(DT_RT // 32):
            dense_live = dense_live | sLv3[w_]
    else:
        tiA = cute.make_tensor(
            mTI.iterator + (Int64(b) * Int64(NQT) + qa) * TI_W, cute.make_layout(TI_W)
        )
        tiB = cute.make_tensor(
            mTI.iterator + (Int64(b) * Int64(NQT) + qb) * TI_W, cute.make_layout(TI_W)
        )
        for hh in cutlass.range_constexpr(HL_, H_):
            if const_expr(hh < 32):
                dense_live = dense_live | (((tiA[2] | tiB[2]) >> hh) & Int32(1))
            else:
                dense_live = dense_live | (((tiA[6] | tiB[6]) >> (hh - 32)) & Int32(1))
    if (dense_live != 0) & (tidx < DT_RT):
        gi = g0 + r0 + tidx
        ic = cute.math.min(gi, Nc - 1)
        sid_i = mSid[bN64 + ic]
        valid = (gi < Nc) & (mAmask[bN64 + ic] != 0) & (sid_i >= 0)
        for dd in cutlass.range_constexpr(3):
            pv = mPos[(bN64 + ic) * 3 + dd]
            sRows[tidx, dd] = pv if valid else Float32(1.0e18)
        sRows[tidx, 3] = Float32(1.0) if valid else Float32(-1.0)
    _dk3_bar(merged, DKW)
    fill = Int32(0)
    if dense_live != 0:
        T = (N + 127) // 128
        ta = r0 // 128
        rp = cute.make_tensor(mRP.iterator + Int64(b) * Int64(T + 1), cute.make_layout(T + 1))
        rp0 = rp[ta]
        nnz = rp[ta + 1] - rp0
        tc = cute.make_tensor(mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw))
        if tidx < DT_RT:
            rv = cute.make_tensor(
                sRows.iterator + cute.assume(4 * tidx, divby=4), cute.make_layout(4)
            ).load()
            valid_r = rv[3] > Float32(0.0)
            for dd in cutlass.range_constexpr(3):
                lo = rv[dd] if valid_r else Float32(float("inf"))
                hi = rv[dd] if valid_r else Float32(float("-inf"))
                for ro in cutlass.range_constexpr(5):
                    lo = cute.arch.fmin(lo, cute.arch.shuffle_sync_bfly(lo, offset=1 << ro))
                    hi = cute.arch.fmax(hi, cute.arch.shuffle_sync_bfly(hi, offset=1 << ro))
                if lane == 0:
                    sBox[wid * 8 + dd] = lo
                    sBox[wid * 8 + 3 + dd] = hi
        _dk3_bar(merged, DKW)
        if tidx < 6:
            hi_side = tidx >= 3
            dd = tidx - 3 if hi_side else tidx
            bv = sBox[dd + (3 if hi_side else 0)]
            for rw in cutlass.range_constexpr(1, 4):
                wv = sBox[rw * 8 + dd + (3 if hi_side else 0)]
                bv = cute.arch.fmax(bv, wv) if hi_side else cute.arch.fmin(bv, wv)
            sBox[tidx] = bv
        _dk3_bar(merged, DKW)
        rb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        for dd in cutlass.range_constexpr(3):
            rb[dd] = sBox[dd]
            rb[3 + dd] = sBox[3 + dd]
        dc1 = mParams[4]
        cut2 = dc1 * dc1 * Float32(1.0001) + Float32(1e-4)
        keycut2 = dc1 * dc1 * Float32(1.001)
        NKT = (Nc + 31) // 32
        nsub = 4 * nnz
        rseg = (nsub + DKS - 1) // DKS
        s_lo = sgi * rseg
        s_hi = cute.math.min(s_lo + rseg, nsub)
        nseg = cute.math.max(s_hi - s_lo, Int32(0))
        for ch in cutlass.range((nseg + DK_SCH - 1) // DK_SCH, unroll=1):
            if fill <= DKCAP_S2:
                nsv = Int32(0)
                for rd in cutlass.range(DK_SCH // (32 * DKW), unroll=1):
                    st = s_lo + ch * DK_SCH + rd * (32 * DKW) + tidx
                    kb = Int32(0)
                    boxkeep = Boolean(False)
                    if st < s_hi:
                        kb = tc[st >> 2] * 128 + (st & Int32(3)) * TN
                        boxkeep = kb < Nc
                        if boxkeep:
                            tb = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            if const_expr(local_boxes):
                                tb.store(
                                    cute.make_tensor(
                                        sTB.iterator + (kb // TN) * 8, cute.make_layout(8)
                                    ).load()
                                )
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
                        sCntA[(rd % 2) * DKW + wid] = cute.arch.popc(bal)
                    _dk3_bar(merged, DKW)
                    base = nsv
                    total = Int32(0)
                    for ww in cutlass.range_constexpr(DKW):
                        cw = sCntA[(rd % 2) * DKW + ww]
                        total = total + cw
                        if Int32(ww) < wid:
                            base = base + cw
                    if boxkeep:
                        sSub[base + cute.arch.popc(bal & cute.arch.lanemask_lt())] = kb
                    nsv = nsv + total
                _dk3_bar(merged, DKW)
                for it in cutlass.range((nsv + DKW * DK_U - 1) // (DKW * DK_U), unroll=1):
                    sv0 = it * (DKW * DK_U) + wid * DK_U
                    jj = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    kk = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    pk = cute.make_rmem_tensor(cute.make_layout((DK_U, 3), stride=(3, 1)), Float32)
                    md = cute.make_rmem_tensor(cute.make_layout(DK_U), Float32)
                    anyk = Int32(0)
                    for u in cutlass.range_constexpr(DK_U):
                        su = sv0 + u
                        kbu = sSub[cute.math.min(su, nsv - 1)]
                        j = kbu + lane
                        jc = cute.math.min(j, Nc - 1)
                        jj[u] = j
                        kp = (su < nsv) & (j < Nc) & (mAmask[bN64 + jc] != 0)
                        kk[u] = Int32(1) if kp else Int32(0)
                        anyk = anyk | kk[u]
                        for dd in cutlass.range_constexpr(3):
                            pk[u, dd] = mPos[(bN64 + jc) * 3 + dd]
                        md[u] = Float32(1.0e30)
                    if anyk != Int32(0):
                        m1 = Float32(-1.0)
                        for rr in cutlass.range(DT_RT // 2, unroll=2):
                            ra = cute.make_tensor(
                                sRows.iterator + cute.assume(8 * rr, divby=8), cute.make_layout(8)
                            ).load()
                            for u in cutlass.range_constexpr(DK_U):
                                dx0, dx1 = cute.arch.fma_packed_f32x2(
                                    (ra[0], ra[4]), (m1, m1), (pk[u, 0], pk[u, 0])
                                )
                                dy0, dy1 = cute.arch.fma_packed_f32x2(
                                    (ra[1], ra[5]), (m1, m1), (pk[u, 1], pk[u, 1])
                                )
                                dz0, dz1 = cute.arch.fma_packed_f32x2(
                                    (ra[2], ra[6]), (m1, m1), (pk[u, 2], pk[u, 2])
                                )
                                q0, q1 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
                                q0, q1 = cute.arch.fma_packed_f32x2(
                                    (dy0, dy1), (dy0, dy1), (q0, q1)
                                )
                                q0, q1 = cute.arch.fma_packed_f32x2(
                                    (dz0, dz1), (dz0, dz1), (q0, q1)
                                )
                                md[u] = cute.arch.fmin(md[u], cute.arch.fmin(q0, q1))
                    bq = cute.make_rmem_tensor(cute.make_layout(DK_U), Int32)
                    cw_tot = Int32(0)
                    for u in cutlass.range_constexpr(DK_U):
                        keepu = (kk[u] != Int32(0)) & (md[u] < keycut2)
                        bq[u] = cute.arch.vote_ballot_sync(keepu)
                        cw_tot = cw_tot + cute.arch.popc(bq[u])
                    if lane == 0:
                        sCnt[(it % 2) * DKW + wid] = cw_tot
                    _dk3_bar(merged, DKW)
                    base = fill
                    total = Int32(0)
                    for ww in cutlass.range_constexpr(DKW):
                        cw = sCnt[(it % 2) * DKW + ww]
                        total = total + cw
                        if Int32(ww) < wid:
                            base = base + cw
                    lmask = cute.arch.lanemask_lt()
                    for u in cutlass.range_constexpr(DK_U):
                        pos_u = base + cute.arch.popc(bq[u] & lmask)
                        if (((bq[u] >> lane) & Int32(1)) != Int32(0)) & (pos_u < DKCAP_S2):
                            mDIdx[Int64(bidx) * DKCAP2 + sgi * DKCAP_S2 + pos_u] = jj[u]
                        base = base + cute.arch.popc(bq[u])
                    fill = fill + total
                _dk3_bar(merged, DKW)
    fpad = (fill + 3) & Int32(~3)
    if (tidx < fpad - fill) & (fill + tidx < DKCAP_S2):
        mDIdx[Int64(bidx) * DKCAP2 + sgi * DKCAP_S2 + fill + tidx] = Nc
    if tidx == 0:
        mDCnt[bseg] = fpad if fpad <= DKCAP_S2 else Int32(-1)


@cute.kernel
def _dense_keys3_kernel(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mParams: cute.Tensor,
    mTI: cute.Tensor,
    mRP: cute.Tensor,
    mTC: cute.Tensor,
    mTB: cute.Tensor,
    mDCnt: cute.Tensor,
    mDIdx: cute.Tensor,
    N: Int32,
    NQT: Int32,
    NT2: Int32,
    Nc: Int32,
    g0: Int32,
    tcw: Int32,
    DK_U: cutlass.Constexpr[int],
    DKW: cutlass.Constexpr[int],
):
    bseg, _, _ = cute.arch.block_idx()
    _dkeys3_body(
        mAmask,
        mSid,
        mPos,
        mParams,
        mTI,
        mRP,
        mTC,
        mTB,
        mDCnt,
        mDIdx,
        mTI,
        N,
        NQT,
        NT2,
        Nc,
        g0,
        tcw,
        bseg,
        DK_U,
        DKW,
        False,
        False,
    )


@cute.jit
def _tile_key(mDCnt: cute.Tensor, i: Int32) -> Int32:
    k = Int32(0)
    ovf = Boolean(False)
    for sg in cutlass.range_constexpr(DKS):
        c = mDCnt[i * DKS + sg]
        k = k + c
        ovf = ovf | (c < 0)
    if ovf:
        k = Int32(0x7FFFFFFF)
    return k


RANK_T_MAX = 4096


@cute.jit
def _tile_rank_pk_body(
    mDCnt: cute.Tensor,
    mOrd: cute.Tensor,
    T: Int32,
    Nc: Int32,
    nord: Int32,
    bidx: Int32,
):
    """Rank per-key dense tiles without the four-warps-per-tile concatenation launch."""
    tidx, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.utils.SmemAllocator()
    sKey = smem.allocate_tensor(Int32, cute.make_layout(RANK_T_MAX), byte_alignment=16)
    sorted_ = (T <= Int32(RANK_T_MAX)) & (Nc > 2048)
    if (bidx * 128 < T) & sorted_:
        for e in cutlass.range((T + 127) // 128, unroll=4):
            j = e * 128 + tidx
            if j < T:
                sKey[j] = _tile_key(mDCnt, j)
    cute.arch.barrier()
    i = bidx * 128 + tidx
    if i < T:
        rank = i
        if sorted_:
            ci = sKey[i]
            rank = Int32(0)
            for j in cutlass.range(T, unroll=8):
                cj = sKey[j]
                if (cj > ci) | ((cj == ci) & (j < i)):
                    rank = rank + 1
        if rank < nord:
            mOrd[rank] = i
            tot = Int32(0)
            ovf = Boolean(False)
            for sg in cutlass.range_constexpr(DKS):
                c = mDCnt[i * DKS + sg]
                tot = tot + c
                ovf = ovf | (c < 0)
            mDCnt[T * DKS + i] = Int32(-1) if ovf else tot


@cute.kernel
def _tile_rank_pk_kernel(
    mDCnt: cute.Tensor,
    mOrd: cute.Tensor,
    T: Int32,
    Nc: Int32,
    nord: Int32,
):
    bidx, _, _ = cute.arch.block_idx()
    _tile_rank_pk_body(mDCnt, mOrd, T, Nc, nord, bidx)


class _DenseTC:
    corr2 = True
    qbar = True
    bskip = True
    eskip = False
    w16 = True
    hmajor = True

    def __init__(self, clus: bool = False, off32: bool = False):
        self.clus = clus
        self.off32 = off32

    @cute.jit
    def __call__(
        self,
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
        mDCnt: cute.Tensor,
        mDIdx: cute.Tensor,
        mOrd: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        N: Int32,
        Nc: Int32,
        g0: Int32,
        nqt_k: Int32,
        nt2: Int32,
        P: Int32,
        tcw: Int32,
        pk: Int32,
        ntl: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
        stream,
    ):
        bf16 = cutlass.BFloat16
        mma_qk = _sm100.make_trivial_tiled_mma(
            bf16,
            bf16,
            _OMM.K,
            _OMM.K,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DT_N),
            _tc05.OperandSource.TMEM,
        )
        mma_pv = _sm100.make_trivial_tiled_mma(
            bf16,
            bf16,
            _OMM.K,
            _OMM.MN,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DH_),
            _tc05.OperandSource.TMEM,
        )
        sK_layout = _sm100.make_smem_layout(_OMM.K, (DT_N, DH_), bf16, 3 * DT_KS)
        sV_layout = _sm100.make_smem_layout(_OMM.MN, (DH_, DT_N), bf16, 3 * DT_VS)
        self.kernel(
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
            mDCnt,
            mDIdx,
            mOrd,
            mO32,
            mLSE,
            scale,
            N,
            Nc,
            g0,
            nqt_k,
            nt2,
            P * nt2,
            tcw,
            pk,
            q_sP,
            q_sH,
            q_sN,
            k_sP,
            k_sH,
            k_sN,
            v_sP,
            v_sH,
            v_sN,
            mma_qk,
            mma_pv,
            sK_layout,
            sV_layout,
        ).launch(
            grid=[HDN_ * ntl * DT_NSPL, 1, 1],
            block=[DT_NT if const_expr(self.w16) else DT_NT13, 1, 1],
            smem=DT_SMEM,
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
            **({"cluster": [2, 1, 1]} if self.clus else {}),
        )

    @cute.jit
    def issue_kv(
        self,
        atom_cp: cute.CopyAtom,
        mX: cute.Tensor,
        xbase: Int64,
        x_sN: Int64,
        sF: cute.Tensor,
        foff: Int32,
        kq: cute.Tensor,
        Nc: Int32,
        tidx: Int32,
    ):
        """Key rows kq[it] (this thread's gathered keys of the block, clamped) of a strided fp32 operand -> fp32 staging block sF[foff ...] (thread-owned 16-byte chunks: rows 4 (tidx // 16) + it, columns 4 (tidx % 16) + 64 hc, as in load_blk32: 256 contiguous bytes per row and instruction)."""
        rq = tidx // 16
        c4 = (tidx % 16) * 4
        for it in cutlass.range_constexpr(DT_N * 16 // DT_NP):
            rr = 4 * rq + it
            row = cute.math.min(kq[it], Nc - 1)
            roff = Int64(row) * x_sN
            if const_expr(self.off32):
                roff = Int64(row * x_sN.to(Int32))
            for hc in cutlass.range_constexpr(2):
                src = cute.make_tensor(
                    mX.iterator + cute.assume(xbase + roff + Int64(c4 + 64 * hc), divby=4),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                dst = cute.make_tensor(
                    sF.iterator + cute.assume(foff + rr * DH_ + c4 + 64 * hc, divby=4),
                    cute.make_layout(((4, 1), 1), stride=((1, 0), 0)),
                )
                cute.copy(atom_cp, src, dst)

    @cute.jit
    def split_kv(
        self, sF: cute.Tensor, foff: Int32, sXp: cute.Pointer, buf: Int32, prq: Int32, pl16: Int32
    ):
        """This thread's own staged chunks (issue_kv) -> bf16 pieces in the canonical UMMA smem layout."""
        xs = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        sb = buf * (3 * 4096)
        c4 = pl16 * 4
        uq = pl16 >> 1
        hoff = 4 * (pl16 & Int32(1))
        for it in cutlass.range_constexpr(DT_N * 16 // DT_NP):
            rr = 4 * prq + it
            for hc in cutlass.range_constexpr(2):
                cute.make_tensor(xs.iterator + 4 * hc, cute.make_layout(4)).store(
                    cute.make_tensor(
                        sF.iterator + cute.assume(foff + rr * DH_ + c4 + 64 * hc, divby=4),
                        cute.make_layout(4),
                    ).load()
                )
            pcs = _split3_ssa(xs.load())
            o = sb + 64 * rr + 8 * (uq ^ (rr & Int32(7))) + hoff
            for pc in cutlass.range_constexpr(3):
                pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                pr.store(pcs[pc])
                for hc in cutlass.range_constexpr(2):
                    dst = cute.make_tensor(
                        sXp + cute.assume(o + 2048 * hc + 4096 * pc, divby=4), cute.make_layout(4)
                    )
                    dst.store(cute.make_tensor(pr.iterator + 4 * hc, cute.make_layout(4)).load())

    @cute.jit
    def issue_qk_part(
        self,
        tCtS: cute.Tensor,
        tCtQ: cute.Tensor,
        tCsK: cute.Tensor,
        sbuf: Int32,
        kbuf: Int32,
        cpart: cutlass.Constexpr[int],
    ):
        """One 64-k partial of S[sbuf] = Q K[kbuf]^T (24 UMMAs: six piece products per k16 step, small first)."""
        mma_qk = _sm100.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OMM.K,
            _OMM.K,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DT_N),
            _tc05.OperandSource.TMEM,
        )
        tS = tCtS[None, None, None, 2 * sbuf + cpart]
        for k4 in cutlass.range_constexpr(4):
            kk = 4 * cpart + k4
            for ip in cutlass.range_constexpr(6):
                pa, pb = DT_PAIRS[ip]
                mma_qk.set(_tc05.Field.ACCUMULATE, not (k4 == 0 and ip == 0))
                cute.gemm(
                    mma_qk, tS, tCtQ[None, None, kk, pa], tCsK[None, None, kk, pb + 3 * kbuf], tS
                )

    @cute.jit
    def correct(
        self,
        ld_o_atom: cute.CopyAtom,
        tOtO: cute.Tensor,
        rOa: cute.Tensor,
        acc: cute.Tensor,
        sh: Int32,
    ):
        """acc (this warpgroup's 64 dh columns) += the finished P V partial in TMEM, 32 at a time."""
        if const_expr(self.corr2):
            for c in cutlass.range_constexpr(2):
                cute.copy(ld_o_atom, tOtO[None, 2 * sh + c, None, None], rOa[None, c, None, None])
            cute.arch.fence_view_async_tmem_load()
        for c in cutlass.range_constexpr(2):
            if const_expr(not self.corr2):
                cute.copy(ld_o_atom, tOtO[None, 2 * sh + c, None, None], rOa[None, c, None, None])
                cute.arch.fence_view_async_tmem_load()
            of = cute.make_tensor(rOa.iterator + 32 * c, cute.make_layout(32))
            for j2 in cutlass.range_constexpr(16):
                acc[32 * c + 2 * j2], acc[32 * c + 2 * j2 + 1] = cute.arch.fma_packed_f32x2(
                    (acc[32 * c + 2 * j2], acc[32 * c + 2 * j2 + 1]),
                    (Float32(1.0), Float32(1.0)),
                    (of[2 * j2], of[2 * j2 + 1]),
                )

    @cute.jit
    def seg_addr(self, c0: Int32, c1: Int32, c2: Int32, e: Int32) -> Int32:
        """Offset of list position e (< cnt) inside the tile's DKCAP2 per-key slab: the DKS segments in order."""
        off = e
        g0 = off >= c0
        off = off - c0 if g0 else off
        g1 = g0 & (off >= c1)
        off = off - c1 if g1 else off
        g2 = g1 & (off >= c2)
        off = off - c2 if g2 else off
        base = Int32(DKCAP_S2) if g0 else Int32(0)
        base = Int32(2 * DKCAP_S2) if g1 else base
        base = Int32(3 * DKCAP_S2) if g2 else base
        return base + off

    @cute.jit
    def fetch_keys(
        self,
        cnt: Int32,
        c0: Int32,
        c1: Int32,
        c2: Int32,
        didx: cute.Tensor,
        tc_r: cute.Tensor,
        Nc: Int32,
        pk: Int32,
        t: Int32,
        ptid: Int32,
        kq: cute.Tensor,
    ):
        """This producer thread's keys of block t (t < total): kq[it] = the key of staging row 4 (ptid // 16) + it, i.e."""
        rq = ptid // 16
        if (cnt >= 0) & (pk != Int32(0)):
            e4 = t * DT_N + 4 * rq
            if e4 < cnt:
                v4 = cute.make_tensor(
                    didx.iterator + cute.assume(self.seg_addr(c0, c1, c2, e4), divby=4),
                    cute.make_layout(4),
                ).load()
                for it in cutlass.range_constexpr(4):
                    kq[it] = v4[it]
            else:
                for it in cutlass.range_constexpr(4):
                    kq[it] = Nc
        else:
            sub = Int32(0)
            if cnt >= 0:
                sub = didx[t]
            else:
                sub = tc_r[t >> 2] * 4 + (t & Int32(3))
            for it in cutlass.range_constexpr(4):
                kq[it] = sub * DT_N + 4 * rq + it

    @cute.jit
    def geo_key(
        self,
        cnt: Int32,
        c0: Int32,
        c1: Int32,
        c2: Int32,
        didx: cute.Tensor,
        tc_r: cute.Tensor,
        Nc: Int32,
        pk: Int32,
        t: Int32,
        lane: Int32,
    ) -> Int32:
        """Column key for geometry lane ``lane`` of block t, matching ``fetch_keys`` list order exactly."""
        j = Nc
        if (cnt >= 0) & (pk != Int32(0)):
            e = t * DT_N + lane
            if e < cnt:
                j = didx[self.seg_addr(c0, c1, c2, e)]
        else:
            sub = Int32(0)
            if cnt >= 0:
                sub = didx[t]
            else:
                sub = tc_r[t >> 2] * 4 + (t & Int32(3))
            j = sub * DT_N + lane
        return j

    @cute.jit
    def issue_pv(self, tCtO: cute.Tensor, tAtP: cute.Tensor, tCsV: cute.Tensor, vbuf: Int32):
        """O partial = P V[vbuf]: a fresh partial of 12 UMMAs (six piece products per k16 step, small first)."""
        mma_pv = _sm100.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OMM.K,
            _OMM.MN,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DH_),
            _tc05.OperandSource.TMEM,
        )
        for kk in cutlass.range_constexpr(DT_N // 16):
            for ip in cutlass.range_constexpr(6):
                pa, pb = DT_PAIRS[ip]
                mma_pv.set(_tc05.Field.ACCUMULATE, not (kk == 0 and ip == 0))
                cute.gemm(
                    mma_pv,
                    tCtO,
                    tAtP[None, None, kk, pa],
                    tCsV[None, None, kk, pb + 3 * vbuf],
                    tCtO,
                )

    @cute.jit
    def key_geo(
        self,
        mPos: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        gv: cute.Tensor,
        bC64: Int64,
        gsc: Float32,
        j: Int32,
        Nc: Int32,
    ):
        gj = bC64 + cute.math.min(j, Nc - 1)
        sv = Int32(-1)
        si = mSid[gj]
        if (j < Nc) & (si >= 0) & (mAmask[gj] != 0):
            sv = si
        for e in cutlass.range_constexpr(3):
            gv[e] = mPos[gj * 3 + e] * gsc
        return sv

    @cute.kernel
    def kernel(
        self,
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
        mDCnt: cute.Tensor,
        mDIdx: cute.Tensor,
        mOrd: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        N: Int32,
        Nc: Int32,
        g0: Int32,
        nqt_k: Int32,
        nt2: Int32,
        ntl_all: Int32,
        tcw: Int32,
        pk: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lin, _, _ = cute.arch.block_idx()
        t2 = lin // HDN_
        hz = lin - t2 * HDN_
        sp = Int32(0)
        if const_expr(self.hmajor):
            gdim, _, _ = cute.arch.grid_dim()
            ntl2 = gdim // (HDN_ * DT_NSPL)
            if const_expr(self.clus):
                pr = lin >> 1
                sp = pr % DT_NSPL
                pr = pr // DT_NSPL
                hp = pr // ntl2
                rank2 = pr - hp * ntl2
                if Nc <= Int32(2048):
                    t2 = rank2
                else:
                    t2 = mOrd[rank2]
                hz = 2 * hp + (lin & 1)
            else:
                sp = lin % DT_NSPL
                lin2 = lin // DT_NSPL
                hz = lin2 // ntl2
                rank2 = lin2 - hz * ntl2
                if Nc <= Int32(2048):
                    t2 = rank2
                else:
                    t2 = mOrd[rank2]
        b = t2 // nt2
        qt2 = t2 - b * nt2
        h = hz + HL_
        qa = 2 * qt2
        tia = Int64(b) * Int64(nqt_k) + qa
        if const_expr(HMASK_W == 1):
            liveA = (mTI[tia * TI_W + 2] >> h) & Int32(1)
        else:
            liveA = (mTI[tia * TI_W + 2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
        liveB = Int32(0)
        if qa + 1 < nqt_k:
            if const_expr(HMASK_W == 1):
                liveB = (mTI[(tia + 1) * TI_W + 2] >> h) & Int32(1)
            else:
                liveB = (mTI[(tia + 1) * TI_W + 2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
        tile2 = Int64(b) * Int64(nt2) + qt2
        cnt = Int32(0)
        if Nc <= Int32(2048):
            ovf = Boolean(False)
            for sg in cutlass.range_constexpr(DKS):
                c = mDCnt[tile2 * DKS + sg]
                cnt = cnt + c
                ovf = ovf | (c < 0)
            cnt = Int32(-1) if ovf else cnt
        else:
            cnt = mDCnt[ntl_all * DKS + tile2]
        total = cnt
        if pk != Int32(0):
            total = (cnt + 31) >> 5
        idle_short_slice = (
            (sp != Int32(0)) & (cnt >= Int32(0)) & (total <= Int32(DT_ADAPT_SPLIT_BLOCKS))
        )
        if ((liveA | liveB) != 0) & (not idle_short_slice):
            self.body(
                tidx,
                b,
                qt2,
                h,
                liveA,
                liveB,
                sp,
                mQ,
                mK,
                mV,
                mAmask,
                mSid,
                mHm,
                mPos,
                mParams,
                mRP,
                mTC,
                mDCnt,
                mDIdx,
                mO32,
                mLSE,
                scale,
                N,
                Nc,
                g0,
                nt2,
                ntl_all,
                tcw,
                pk,
                q_sP,
                q_sH,
                q_sN,
                k_sP,
                k_sH,
                k_sN,
                v_sP,
                v_sH,
                v_sN,
                mma_qk,
                mma_pv,
                sK_layout,
                sV_layout,
            )
        if lin == Int32(0):
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def body(
        self,
        tidx: Int32,
        b: Int32,
        qt2: Int32,
        h: Int32,
        liveA: Int32,
        liveB: Int32,
        sp: Int32,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mAmask: cute.Tensor,
        mSid: cute.Tensor,
        mHm: cute.Tensor,
        mPos: cute.Tensor,
        mParams: cute.Tensor,
        mRP: cute.Tensor,
        mTC: cute.Tensor,
        mDCnt: cute.Tensor,
        mDIdx: cute.Tensor,
        mO32: cute.Tensor,
        mLSE: cute.Tensor,
        scale: Float32,
        N: Int32,
        Nc: Int32,
        g0: Int32,
        nt2: Int32,
        ntl_all: Int32,
        tcw: Int32,
        pk: Int32,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
    ):
        bf16 = cutlass.BFloat16
        wid = cute.arch.make_warp_uniform(tidx // 32)
        smem = cutlass.utils.SmemAllocator()
        sK = smem.allocate_tensor(bf16, sK_layout.outer, 1024, sK_layout.inner)
        sV = smem.allocate_tensor(bf16, sV_layout.outer, 1024, sV_layout.inner)
        sF = smem.allocate_tensor(Float32, cute.make_layout(4 * DT_N * DH_), 128)
        sWK = smem.allocate_tensor(Float32, cute.make_layout(DT_GS * 4 * DT_N), 16)
        sWKi = cute.make_tensor(cute.recast_ptr(sWK.iterator, dtype=Int32), sWK.layout)
        sXm = smem.allocate_tensor(Float32, cute.make_layout(6 * DT_M), 16)
        mbar = smem.allocate_array(Int64, MB_N)
        tptr_s = smem.allocate_array(Int32, 1)
        if wid == 0:
            cute.arch.alloc_tmem(DT_TMEM, tptr_s)
            cute.arch.relinquish_tmem_alloc_permit()
        if tidx < MB_N:
            bid = tidx
            expected = Int32(2 * DT_M)
            if bid < MB_KE:
                expected = Int32(DT_NP)
            elif bid < MB_VF:
                expected = Int32(2)
            elif bid < MB_VE:
                expected = Int32(DT_NP)
            elif bid < MB_GF:
                expected = Int32(1)
            elif bid < MB_GE:
                expected = Int32(32)
            elif bid < MB_SF:
                expected = Int32(2 * DT_M)
            elif bid < MB_SE:
                expected = Int32(2)
            elif bid < MB_OF:
                expected = Int32(2 * DT_M)
            elif bid < MB_QF:
                expected = Int32(1)
            cute.arch.mbarrier_init(mbar + bid, expected)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tptr_s)
        tmem = cutlass.utils.TmemBufferPool(tmem_ptr, DT_TMEM)
        tCtQ = tmem.allocate_tensor(
            mma_qk.make_fragment_A(mma_qk.partition_shape_A((DT_M, DH_, 3))).layout, bf16
        )
        tCtS = tmem.allocate_tensor(
            mma_qk.make_fragment_C(mma_qk.partition_shape_C((DT_M, DT_N, 4))).layout, Float32
        )
        tAtP = tmem.allocate_tensor(
            mma_pv.make_fragment_A(mma_pv.partition_shape_A((DT_M, DT_N, 3))).layout, bf16
        )
        tCtO = tmem.allocate_tensor(
            mma_pv.make_fragment_C(mma_pv.partition_shape_C((DT_M, DH_))).layout, Float32
        )
        thr_qk = mma_qk.get_slice(0)
        thr_pv = mma_pv.get_slice(0)
        tCsK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
        tCsV = thr_pv.make_fragment_B(thr_pv.partition_B(sV))
        lt = tidx % DT_M
        ld_s_atom = cute.make_copy_atom(_tc05.Ld32x32bOp(_tc05.Repetition(DT_N // 2)), Float32)
        ld_s = _tc05.make_tmem_copy(ld_s_atom, tCtS[None, None, None, 0]).get_slice(lt)
        tStS = ld_s.partition_S(tCtS)
        st_p_atom = cute.make_copy_atom(_tc05.St32x32bOp(_tc05.Repetition(DT_N // 4)), bf16)
        st_p = _tc05.make_tmem_copy(st_p_atom, tAtP[None, None, 0, 0]).get_slice(lt)
        tPtP = st_p.partition_D(tAtP)
        st_q_atom = cute.make_copy_atom(_tc05.St32x32bOp(_tc05.Repetition(16)), bf16)
        st_q = _tc05.make_tmem_copy(st_q_atom, tCtQ[None, None, None, 0]).get_slice(lt)
        tQtQ = st_q.partition_D(tCtQ)
        rQ_shape = st_q.partition_S(tCtQ[None, None, None, 0]).shape
        ld_o_atom = cute.make_copy_atom(_tc05.Ld32x32bOp(_tc05.Repetition(32)), Float32)
        ld_o = _tc05.make_tmem_copy(ld_o_atom, tCtO).get_slice(lt)
        tOtO = ld_o.partition_S(tCtO)
        rOa = cute.make_rmem_tensor(ld_o.partition_D(tCtO).shape, Float32)
        atom_cp = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            Float32,
            num_bits_per_copy=128,
        )

        r0 = qt2 * DT_M
        bN64 = Int64(b) * Int64(N)
        bC64 = Int64(b) * Int64(Nc)
        dc1 = mParams[4]
        ic1 = Float32(1.0) / dc1
        cm_c1T = dc1
        cm_dlT = mParams[CM_DELTA_IDX]
        cm_rdlT = cute.math.rcp(cm_dlT, approx=True)
        tile2 = Int64(b) * Int64(nt2) + qt2
        cnt = Int32(0)
        if Nc <= Int32(2048):
            ovf = Boolean(False)
            for sg in cutlass.range_constexpr(DKS):
                c = mDCnt[tile2 * DKS + sg]
                cnt = cnt + c
                ovf = ovf | (c < 0)
            cnt = Int32(-1) if ovf else cnt
        else:
            cnt = mDCnt[ntl_all * DKS + tile2]
        T = (N + 127) // 128
        rp_r = cute.make_tensor(mRP.iterator + Int64(b) * Int64(T + 1), cute.make_layout(T + 1))
        rp0 = rp_r[qt2]
        nnz = rp_r[qt2 + 1] - rp0
        tc_r = cute.make_tensor(mTC.iterator + Int64(b) * Int64(tcw) + rp0, cute.make_layout(tcw))
        dcap = Int64(DKCAP2) if pk != Int32(0) else Int64(DKCAP)
        didx = cute.make_tensor(mDIdx.iterator + tile2 * dcap, cute.make_layout(DKCAP2))
        total = cnt
        if pk != Int32(0):
            total = (cnt + 31) >> 5
        if cnt < 0:
            total = 4 * nnz
        t_lo = Int32(0)
        if total <= Int32(DT_ADAPT_SPLIT_BLOCKS):
            t_lo = Int32(0) if sp == Int32(0) else total
            total = total if sp == Int32(0) else Int32(0)
        else:
            q = total // DT_NSPL
            rem = total - q * DT_NSPL
            t_lo = sp * q + cute.math.min(sp, rem)
            total = q + (Int32(1) if sp < rem else Int32(0))
        if wid < 8:
            if const_expr(self.w16):
                cute.arch.warpgroup_reg_alloc(DT_RS)
            sh = wid // 4
            i = r0 + lt
            irow = cute.math.min(i, N - 1)
            ha1 = mParams[5] * Float32(0.5)
            be1 = mParams[6]
            m2 = mParams[7] * Float32(LOG2E)
            scale2 = scale * Float32(LOG2E)
            ninf = Float32(float("-inf"))
            m_ref = Float32(_CM_KNEE + _CM_W) * Float32(LOG2E) + cute.arch.fmax(m2, Float32(0.0))
            gi = bC64 + Int64(g0) + Int64(irow)
            rsid = Int32(-1)
            if i < N:
                si0 = mSid[gi]
                if (mAmask[gi] != 0) & (si0 >= 0):
                    rsid = si0
            rpx = mPos[gi * 3] * ic1
            rpy = mPos[gi * 3 + 1] * ic1
            rpz = mPos[gi * 3 + 2] * ic1
            qrow = Int64(b) * q_sP + Int64(h) * q_sH + Int64(irow) * q_sN
            rq0 = cute.make_rmem_tensor(rQ_shape, bf16)
            rq1 = cute.make_rmem_tensor(rQ_shape, bf16)
            rq2 = cute.make_rmem_tensor(rQ_shape, bf16)
            rqs = (rq0, rq1, rq2)
            for c in cutlass.range_constexpr(2):
                xq = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                for u in cutlass.range_constexpr(8):
                    cute.make_tensor(xq.iterator + 4 * u, cute.make_layout(4)).store(
                        cute.make_tensor(
                            mQ.iterator
                            + cute.assume(qrow + Int64(64 * sh + 32 * c + 4 * u), divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
                pq = _split3_ssa(xq.load())
                for pc in cutlass.range_constexpr(3):
                    cute.make_tensor(rqs[pc].iterator + 32 * c, cute.make_layout(32)).store(pq[pc])
            for pc in cutlass.range_constexpr(3):
                for c in cutlass.range_constexpr(2):
                    cute.copy(
                        st_q_atom,
                        rqs[pc][None, None, None, c],
                        tQtQ[None, None, None, 2 * sh + c, pc],
                    )
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(mbar + MB_QF)
            acc = cute.make_rmem_tensor(cute.make_layout(DH_ // 2), Float32)
            acc.fill(0.0)
            row_max = m_ref
            row_sum = Float32(0.0)
            rS0 = cute.make_rmem_tensor(((DT_N // 2, 1), 1, 1), Float32)
            rS1 = cute.make_rmem_tensor(((DT_N // 2, 1), 1, 1), Float32)
            rP0 = cute.make_rmem_tensor(((DT_N // 2, 1), 1, 1), bf16)
            rP1 = cute.make_rmem_tensor(((DT_N // 2, 1), 1, 1), bf16)
            rP2 = cute.make_rmem_tensor(((DT_N // 2, 1), 1, 1), bf16)
            rPs = (rP0, rP1, rP2)
            lg = cute.make_rmem_tensor(cute.make_layout(DT_N // 2), Float32)
            tg = cute.make_rmem_tensor(cute.make_layout(DT_N // 2), Float32)
            thard = Float32(HARD * LOG2E)
            gst = Int32(0)
            gph = Int32(0)
            for t in cutlass.range(total, unroll=1):
                st = t % 2
                ph = (t >> 1) & 1
                cute.arch.mbarrier_wait(mbar + MB_SF + st, ph)
                cute.copy(ld_s_atom, tStS[None, sh, None, None, 2 * st], rS0)
                cute.copy(ld_s_atom, tStS[None, sh, None, None, 2 * st + 1], rS1)
                cute.arch.mbarrier_wait(mbar + MB_GF + gst, gph)
                s0f = cute.make_tensor(rS0.iterator, cute.make_layout(DT_N // 2))
                s1f = cute.make_tensor(rS1.iterator, cute.make_layout(DT_N // 2))
                sw = gst * (4 * DT_N) + sh * (DT_N // 2)
                for c4 in cutlass.range_constexpr(DT_N // 8):
                    kx = cute.make_tensor(
                        sWK.iterator + cute.assume(sw + 4 * c4, divby=4), cute.make_layout(4)
                    ).load()
                    ky = cute.make_tensor(
                        sWK.iterator + cute.assume(sw + DT_N + 4 * c4, divby=4), cute.make_layout(4)
                    ).load()
                    kz = cute.make_tensor(
                        sWK.iterator + cute.assume(sw + 2 * DT_N + 4 * c4, divby=4),
                        cute.make_layout(4),
                    ).load()
                    ks = cute.make_tensor(
                        sWKi.iterator + cute.assume(sw + 3 * DT_N + 4 * c4, divby=4),
                        cute.make_layout(4),
                    ).load()
                    kxa = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    kya = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    kza = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    kxb = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    kyb = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    kzb = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ksa = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                    ksb = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                    for e in cutlass.range_constexpr(2):
                        kxa[e] = kx[e]
                        kya[e] = ky[e]
                        kza[e] = kz[e]
                        kxb[e] = kx[2 + e]
                        kyb[e] = ky[2 + e]
                        kzb[e] = kz[2 + e]
                        ksa[e] = ks[e]
                        ksb[e] = ks[2 + e]
                    qa0, qa1 = _cm_pair_d2(rpx, rpy, rpz, kxa.load(), kya.load(), kza.load())
                    qb0, qb1 = _cm_pair_d2(rpx, rpy, rpz, kxb.load(), kyb.load(), kzb.load())
                    ba0 = thard
                    ba1 = thard
                    bb0 = thard
                    bb1 = thard
                    if cute.arch.vote_any_sync(
                        cute.arch.fmin(cute.arch.fmin(qa0, qa1), cute.arch.fmin(qb0, qb1))
                        < Float32(1.0)
                    ):
                        ba0, ba1 = _dense_bias2x2_fd2(qa0, qa1, rsid, ksa.load(), ha1, be1, m2)
                        bb0, bb1 = _dense_bias2x2_fd2(qb0, qb1, rsid, ksb.load(), ha1, be1, m2)
                    else:
                        ba0 = thard if ksa[0] == rsid else ninf
                        ba1 = thard if ksa[1] == rsid else ninf
                        bb0 = thard if ksb[0] == rsid else ninf
                        bb1 = thard if ksb[1] == rsid else ninf
                    lg[4 * c4] = ba0
                    lg[4 * c4 + 1] = ba1
                    lg[4 * c4 + 2] = bb0
                    lg[4 * c4 + 3] = bb1
                    tg[4 * c4], tg[4 * c4 + 1] = _cm_dense_t2r(ba0, ba1, qa0, qa1, cm_c1T, cm_rdlT)
                    tg[4 * c4 + 2], tg[4 * c4 + 3] = _cm_dense_t2r(
                        bb0, bb1, qb0, qb1, cm_c1T, cm_rdlT
                    )
                cute.arch.mbarrier_arrive(mbar + MB_GE + gst)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar + MB_SE + st)
                kband = Boolean(False)
                for c2 in cutlass.range_constexpr(DT_N // 4):
                    sa, sb2 = cute.arch.add_packed_f32x2(
                        (s0f[2 * c2], s0f[2 * c2 + 1]), (s1f[2 * c2], s1f[2 * c2 + 1])
                    )
                    sa, sb2 = cute.arch.mul_packed_f32x2((sa, sb2), (scale2, scale2))
                    s0f[2 * c2] = sa
                    s0f[2 * c2 + 1] = sb2
                    kband = kband | cut_cap_band(sa) | cut_cap_band(sb2)
                if cute.arch.vote_any_sync(kband):
                    for e in cutlass.range_constexpr(DT_N // 2):
                        s0f[e] = cut_cap_l2(s0f[e])[0]
                else:
                    for e in cutlass.range_constexpr(DT_N // 2):
                        s0f[e] = cut_cap_l2_clamp(s0f[e])
                for c2 in cutlass.range_constexpr(DT_N // 4):
                    la = tg[2 * c2] * s0f[2 * c2] + lg[2 * c2]
                    lb = tg[2 * c2 + 1] * s0f[2 * c2 + 1] + lg[2 * c2 + 1]
                    lg[2 * c2] = la
                    lg[2 * c2 + 1] = lb
                nm = -m_ref
                psa = Float32(0.0)
                psb = Float32(0.0)
                for c2 in cutlass.range_constexpr(DT_N // 4):
                    ta_, tb_ = cute.arch.add_packed_f32x2((lg[2 * c2], lg[2 * c2 + 1]), (nm, nm))
                    pa_ = Float32(0.0)
                    pb_ = Float32(0.0)
                    if const_expr(self.eskip):
                        if cute.arch.vote_any_sync(cute.arch.fmax(ta_, tb_) > Float32(-152.0)):
                            pa_ = cute.math.exp2(ta_, fastmath=True)
                            pb_ = cute.math.exp2(tb_, fastmath=True)
                    else:
                        pa_ = cute.math.exp2(ta_, fastmath=True)
                        pb_ = cute.math.exp2(tb_, fastmath=True)
                    lg[2 * c2] = pa_
                    lg[2 * c2 + 1] = pb_
                    psa, psb = cute.arch.add_packed_f32x2((psa, psb), (pa_, pb_))
                row_sum = row_sum + (psa + psb)
                pp = _split3_ssa(lg.load())
                if t > 0:
                    cute.arch.mbarrier_wait(mbar + MB_OF, (t - 1) & 1)
                    self.correct(ld_o_atom, tOtO, rOa, acc, sh)
                for pc in cutlass.range_constexpr(3):
                    cute.make_tensor(rPs[pc].iterator, cute.make_layout(DT_N // 2)).store(pp[pc])
                    cute.copy(st_p_atom, rPs[pc], tPtP[None, None, None, sh, pc])
                cute.arch.fence_view_async_tmem_store()
                cute.arch.mbarrier_arrive(mbar + MB_PF)
                gst = gst + 1
                if gst == DT_GS:
                    gst = Int32(0)
                    gph = gph ^ 1
            if total > 0:
                cute.arch.mbarrier_wait(mbar + MB_OF, (total - 1) & 1)
                self.correct(ld_o_atom, tOtO, rOa, acc, sh)
            sXm[4 * DT_M + sh * DT_M + lt] = row_sum
            if const_expr(self.qbar):
                cute.arch.barrier(barrier_id=1 + wid % 4, number_of_threads=64)
            else:
                cute.arch.barrier(barrier_id=1, number_of_threads=2 * DT_M)
            row_sum = sXm[4 * DT_M + lt] + sXm[5 * DT_M + lt]
            live = liveA
            if lt >= TM:
                live = liveB
            if (i < N) & (live != 0):
                pb = ((bN64 + i) * HDN_ + (h - HL_)) * DT_NSPL + sp
                for d4 in cutlass.range_constexpr(DH_ // 8):
                    cute.make_tensor(
                        mO32.iterator + cute.assume(pb * DT_PW + 64 * sh + 4 * d4, divby=4),
                        cute.make_layout(4),
                    ).store(cute.make_tensor(acc.iterator + 4 * d4, cute.make_layout(4)).load())
                if sh == 0:
                    if sp == 0:
                        mO32[pb * DT_PW + 128] = row_max
                    mO32[pb * DT_PW + 129] = row_sum

        elif wid < 12:
            if const_expr(self.w16):
                cute.arch.warpgroup_reg_dealloc(DT_RP)
            ptid = tidx - 2 * DT_M
            prq = ptid // 16
            pl16 = ptid % 16
            sKp = cute.recast_ptr(sK.iterator)
            sVp = cute.recast_ptr(sV.iterator)
            kbase = Int64(b) * k_sP + Int64(h) * k_sH
            vbase = Int64(b) * v_sP + Int64(h) * v_sH
            KV2 = 2 * DT_N * DH_
            KOF = DT_N * DH_
            kq0 = cute.make_rmem_tensor(cute.make_layout(DT_N * 16 // DT_NP), Int32)
            kq1 = cute.make_rmem_tensor(cute.make_layout(DT_N * 16 // DT_NP), Int32)
            kq2 = cute.make_rmem_tensor(cute.make_layout(DT_N * 16 // DT_NP), Int32)
            kq3 = cute.make_rmem_tensor(cute.make_layout(DT_N * 16 // DT_NP), Int32)
            kq4 = cute.make_rmem_tensor(cute.make_layout(DT_N * 16 // DT_NP), Int32)
            if total > 0:
                c0 = mDCnt[tile2 * DKS]
                c1 = mDCnt[tile2 * DKS + 1]
                c2 = mDCnt[tile2 * DKS + 2]
                self.fetch_keys(cnt, c0, c1, c2, didx, tc_r, Nc, pk, t_lo + 0, ptid, kq0)
                if total > 1:
                    self.fetch_keys(cnt, c0, c1, c2, didx, tc_r, Nc, pk, t_lo + 1, ptid, kq1)
                if total > 2:
                    self.fetch_keys(cnt, c0, c1, c2, didx, tc_r, Nc, pk, t_lo + 2, ptid, kq2)
                if total > 3:
                    self.fetch_keys(cnt, c0, c1, c2, didx, tc_r, Nc, pk, t_lo + 3, ptid, kq3)
                self.issue_kv(atom_cp, mK, kbase, k_sN, sF, Int32(0), kq0, Nc, ptid)
                cute.arch.cp_async_commit_group()
                if total > 1:
                    self.issue_kv(atom_cp, mK, kbase, k_sN, sF, Int32(KV2), kq1, Nc, ptid)
                self.issue_kv(atom_cp, mV, vbase, v_sN, sF, Int32(KOF), kq0, Nc, ptid)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                self.split_kv(sF, Int32(0), sKp, Int32(0), prq, pl16)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(mbar + MB_KERNEL)
                if total > 2:
                    self.issue_kv(atom_cp, mK, kbase, k_sN, sF, Int32(0), kq2, Nc, ptid)
                if total > 1:
                    self.issue_kv(atom_cp, mV, vbase, v_sN, sF, Int32(KV2 + KOF), kq1, Nc, ptid)
                cute.arch.cp_async_commit_group()
                kst = Int32(1)
                kph = Int32(0)
                for t in cutlass.range(total, unroll=1):
                    if t + 4 < total:
                        self.fetch_keys(
                            cnt, c0, c1, c2, didx, tc_r, Nc, pk, t_lo + t + 4, ptid, kq4
                        )
                    cute.arch.cp_async_wait_group(1)
                    if t + 1 < total:
                        if t + 1 >= DT_KS:
                            cute.arch.mbarrier_wait(mbar + MB_KE + kst, kph ^ 1)
                        self.split_kv(sF, ((t + 1) % 2) * KV2, sKp, kst, prq, pl16)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mbar + MB_KERNEL + kst)
                    vst = t % 2
                    if t >= DT_VS:
                        cute.arch.mbarrier_wait(mbar + MB_VE + vst, ((t >> 1) & 1) ^ 1)
                    self.split_kv(sF, vst * KV2 + KOF, sVp, vst, prq, pl16)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar + MB_VF + vst)
                    if t + 3 < total:
                        self.issue_kv(
                            atom_cp, mK, kbase, k_sN, sF, ((t + 1) % 2) * KV2, kq3, Nc, ptid
                        )
                    if t + 2 < total:
                        self.issue_kv(atom_cp, mV, vbase, v_sN, sF, vst * KV2 + KOF, kq2, Nc, ptid)
                    cute.arch.cp_async_commit_group()
                    for ec in cutlass.range_constexpr(DT_N * 16 // DT_NP):
                        kq2[ec] = kq3[ec]
                        kq3[ec] = kq4[ec]
                    kst = kst + 1
                    if kst == DT_KS:
                        kst = Int32(0)
                        kph = kph ^ 1
                cute.arch.cp_async_wait_group(0)
        else:
            if const_expr(self.w16):
                cute.arch.warpgroup_reg_dealloc(DT_RM)
            if wid == 12:
                lane = tidx % 32
                gv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                if total > 0:
                    c0 = mDCnt[tile2 * DKS]
                    c1 = mDCnt[tile2 * DKS + 1]
                    c2 = mDCnt[tile2 * DKS + 2]
                    gst = Int32(0)
                    gph = Int32(0)
                    for t in cutlass.range(total, unroll=1):
                        if t >= DT_GS:
                            cute.arch.mbarrier_wait(mbar + MB_GE + gst, gph ^ 1)
                        j = self.geo_key(cnt, c0, c1, c2, didx, tc_r, Nc, pk, t_lo + t, lane)
                        gsid = self.key_geo(mPos, mAmask, mSid, gv, bC64, ic1, j, Nc)
                        goff = gst * (4 * DT_N)
                        for ec in cutlass.range_constexpr(3):
                            sWK[goff + ec * DT_N + lane] = gv[ec]
                        sWKi[goff + 3 * DT_N + lane] = gsid
                        cute.arch.mbarrier_arrive(mbar + MB_GF + gst)
                        gst = gst + 1
                        if gst == DT_GS:
                            gst = Int32(0)
                            gph = gph ^ 1
            elif (wid == 13) | (wid == 14):
                kst = Int32(0)
                kph = Int32(0)
                for t in cutlass.range(total, unroll=1):
                    st = t % 2
                    ph = (t >> 1) & 1
                    if t == 0:
                        cute.arch.mbarrier_wait(mbar + MB_QF, 0)
                    cute.arch.mbarrier_wait(mbar + MB_KERNEL + kst, kph)
                    if t >= 2:
                        cute.arch.mbarrier_wait(mbar + MB_SE + st, ph ^ 1)
                    if wid == 13:
                        self.issue_qk_part(tCtS, tCtQ, tCsK, st, kst, 0)
                    else:
                        self.issue_qk_part(tCtS, tCtQ, tCsK, st, kst, 1)
                    with cute.arch.elect_one():
                        _tc05.commit(mbar + MB_SF + st)
                        _tc05.commit(mbar + MB_KE + kst)
                    kst = kst + 1
                    if kst == DT_KS:
                        kst = Int32(0)
                        kph = kph ^ 1
            elif wid == 15:
                for t in cutlass.range(total, unroll=1):
                    vst = t % 2
                    cute.arch.mbarrier_wait(mbar + MB_PF, t & 1)
                    cute.arch.mbarrier_wait(mbar + MB_VF + vst, (t >> 1) & 1)
                    self.issue_pv(tCtO, tAtP, tCsV, vst)
                    with cute.arch.elect_one():
                        _tc05.commit(mbar + MB_OF)
                        _tc05.commit(mbar + MB_VE + vst)
        cute.arch.barrier()
        if wid == 0:
            cute.arch.dealloc_tmem(tmem_ptr, DT_TMEM)


@cute.kernel
def _dense_combine_kernel(
    mPart: cute.Tensor,
    mOrd: cute.Tensor,
    mTI: cute.Tensor,
    mHm: cute.Tensor,
    mDCnt: cute.Tensor,
    mO32: cute.Tensor,
    mLSE: cute.Tensor,
    N: Int32,
    Nc: Int32,
    nqt_k: Int32,
    nt2: Int32,
    ntl_all: Int32,
    pk: Int32,
    nspl: cutlass.Constexpr[int],
):
    """Merge the nspl key-list-slice partial states of a dense (row, head) -- O, max m (log2 units), row sum l -- into o32 / lse: m = max m_s, a_s = 2^(m_s - m), O = sum a_s O_s, l = sum a_s l_s, o = O hm / l, lse = (m + log2 l) ln 2 hm (0 where l = 0 or the head is masked)."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, hz, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_wait()
    wid = tidx // 32
    lane = tidx % 32
    rank2 = bx // (DT_M // DT_COMB_WARPS)
    sub = bx - rank2 * (DT_M // DT_COMB_WARPS)
    t2 = rank2
    if Nc > Int32(2048):
        t2 = mOrd[rank2]
    b = t2 // nt2
    qt2 = t2 - b * nt2
    h = hz + HL_
    lt = sub * DT_COMB_WARPS + wid
    qa = 2 * qt2 + lt // TM
    i = qt2 * DT_M + lt
    live = Int32(0)
    if qa < nqt_k:
        tia = Int64(b) * Int64(nqt_k) + qa
        if const_expr(HMASK_W == 1):
            live = (mTI[tia * TI_W + 2] >> h) & Int32(1)
        else:
            live = (mTI[tia * TI_W + 2 + 4 * (h >> 5)] >> (h & Int32(31))) & Int32(1)
    if (i < N) & (live != 0):
        bN64 = Int64(b) * Int64(N)
        pb = ((bN64 + i) * HDN_ + hz) * nspl
        cnt = Int32(0)
        if lane == 0:
            tile2 = Int64(b) * Int64(nt2) + qt2
            if Nc <= Int32(2048):
                ovf = Boolean(False)
                for sg in cutlass.range_constexpr(DKS):
                    c = mDCnt[tile2 * DKS + sg]
                    cnt = cnt + c
                    ovf = ovf | (c < 0)
                cnt = Int32(-1) if ovf else cnt
            else:
                cnt = mDCnt[ntl_all * DKS + tile2]
        cnt = cute.arch.shuffle_sync(cnt, 0)
        total = cnt
        if pk != Int32(0):
            total = (cnt + 31) >> 5
        short_list = (cnt >= Int32(0)) & (total <= Int32(DT_ADAPT_SPLIT_BLOCKS))
        inv_l = Float32(0.0)
        oki = Int32(0)
        if lane == 0:
            hm = mHm[(bN64 + i) * H_ + h]
            m = mPart[pb * DT_PW + 128]
            ln = mPart[pb * DT_PW + 129]
            if not short_list:
                for s_ in cutlass.range_constexpr(1, nspl):
                    ln = ln + mPart[(pb + s_) * DT_PW + 129]
            ok = (ln > Float32(0.0)) & (hm != Float32(0.0))
            if ok:
                inv_l = hm / ln
                oki = Int32(1)
                lse_r = cute.make_tensor(mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N))
                lse_r[i] = (m + cute.math.log2(ln)) * Float32(LN2) * hm
            else:
                lse_r = cute.make_tensor(mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N))
                lse_r[i] = Float32(0.0)
        inv_l = cute.arch.shuffle_sync(inv_l, 0)
        oki = cute.arch.shuffle_sync(oki, 0)
        o32b = ((bN64 + i) * H_ + h) * DH_
        ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        ov.fill(0.0)
        if oki != Int32(0):
            used_splits = Int32(1) if short_list else Int32(nspl)
            for s_ in cutlass.range(used_splits, unroll=1):
                pv = cute.make_tensor(
                    mPart.iterator + cute.assume((pb + s_) * DT_PW + 4 * lane, divby=4),
                    cute.make_layout(4),
                ).load()
                for e in cutlass.range_constexpr(4):
                    ov[e] = ov[e] + pv[e]
            for e in cutlass.range_constexpr(4):
                ov[e] = ov[e] * inv_l
        cute.make_tensor(
            mO32.iterator + cute.assume(o32b + 4 * lane, divby=4), cute.make_layout(4)
        ).store(ov.load())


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
    "_Attn.kernel": _vh_al(
        _vh_seq(
            [
                (3 * SQP * 2, 1024),
                (3 * SKP * 2, 128),
                (STG * 4, 128),
                (4 * 16 * DEN_LD * 4, 16),
                (4, 16),
                (4, 16),
                (4 * 4, 16),
                (KIDX * 4, 16),
            ]
        ),
        1024,
    ),
    "_dpair_kernel": _vh_seq(
        [
            (DK_WARPS * 3 * D_M * DA_LD * 2, 16),
            (DK_WARPS * 3 * 24 * DA_LD * 2, 16),
            (DK_WARPS * 2 * D_M * 4, 16),
        ]
    ),
}
if not (TM * OLD * 4 <= 3 * SQP * 2):
    raise AssertionError("the epilogue's fp32 O staging reuses the Q pieces")
if not (DK_WARPS * (3 * (D_M + 24) * DA_LD * 2 + 2 * D_M * 4) <= 3 * SQP * 2):
    raise AssertionError("the fused D pass reuses the Q pieces")
if not (DK_WARPS * (3 * (D_M + 24) * DA_LD * 2 + 2 * D_M * 4 + 32 * D_PLD * 4) <= 3 * SQP * 2):
    raise AssertionError("the fused D row-parallel pass and padded partials fit the Q-piece arena")
for _gh, _gw, _gc, _gm in G4_CFGS:
    _VH_SMEM_BYTES[f"_gate_hn_kernel{_gh}"] = _vh_seq(
        [
            (_gh * _gc * NB_ * 4, 128),
            (TM * _gh * NB_ * 4, 128),
            (GBK * 4, 16),
            (TM * 4, 16),
            (4, 16),
        ]
    )
_VH_MIN_BLOCKS = {
    "_Attn.kernel": 2,
    "_dpair_kernel": D_MINB,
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


class _LazyMap(dict):
    """Compiled-kernel cache: a variant is compiled on its first use (once per process), then reused."""

    def __init__(self, make):
        super().__init__()
        self._make = make

    def __missing__(self, key):
        fn = self._make(key)
        self[key] = fn
        return fn


class _LazyFn:
    """One compiled kernel, compiled on its first call (once per process)."""

    def __init__(self, make):
        self._make = make
        self._fn = None

    def __call__(self, *a):
        if self._fn is None:
            self._fn = self._make()
        return self._fn(*a)


def _compile_all():
    if "k" in _cache:
        return _cache["k"]
    f32, i32, i16, bf16, f16 = Float32, Int32, Int16, cutlass.BFloat16, cutlass.Float16  # noqa: F841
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
        Cin: Int32,
        stream,
        pw: cutlass.Constexpr[int],
        dense_range: cutlass.Constexpr[bool],
        uw: cutlass.Constexpr[int],
        segok: cutlass.Constexpr[bool],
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
            Cin,
            pw,
            dense_range,
            uw,
            segok,
        ).launch(
            grid=[nqc, 1, 1],
            block=[32 * pw, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=(
                4 if (pw == 8 and (uw == UW_S or uw == 2)) else (2 if pw == 16 else 1)
            ),
        )

    @cute.jit
    def prep16_dkey_host(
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
        mRP,
        mTC,
        mDCnt,
        mDIdx,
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
        Cin: Int32,
        tcw: Int32,
        stream,
        dense_range: cutlass.Constexpr[bool],
        fine_prune: cutlass.Constexpr[bool],
        dku: cutlass.Constexpr[int],
        prep_rows: cutlass.Constexpr[int],
        hist_bins: cutlass.Constexpr[int],
        nodk: cutlass.Constexpr[bool],
    ):
        nqt = (N + TM - 1) // TM
        _prep16_dkeys_kernel(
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
            Cin,
            mRP,
            mTC,
            mDCnt,
            mDIdx,
            tcw,
            dense_range,
            fine_prune,
            dku,
            prep_rows,
            hist_bins,
        ).launch(
            grid=[nqc * (64 // prep_rows) + (0 if nodk else P * nqt), 1, 1],
            block=[256, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=4,
        )

    _cache["kpd16"] = _LazyMap(
        lambda _k: (
            lambda dr, fine_prune, dku, prep_rows, hist_bins, nodk=False: cute.compile(
                prep16_dkey_host,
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
                Int32(1),
                stream,
                dr,
                fine_prune,
                dku,
                prep_rows,
                hist_bins,
                nodk,
                options="--enable-tvm-ffi",
            )
        )(*_k)
    )

    @cute.jit
    def prep16_dkey3_host(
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
        mRP,
        mTC,
        mDCnt,
        mDIdx,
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
        Cin: Int32,
        tcw: Int32,
        stream,
        dense_range: cutlass.Constexpr[bool],
        prep_rows: cutlass.Constexpr[int],
        hist_bins: cutlass.Constexpr[int],
        dkw: cutlass.Constexpr[int],
        local_boxes: cutlass.Constexpr[bool],
    ):
        nqt = (N + TM - 1) // TM
        nt2 = (N + DT_RT - 1) // DT_RT
        _prep16_dkeys3_kernel(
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
            Cin,
            mRP,
            mTC,
            mDCnt,
            mDIdx,
            tcw,
            nt2,
            dense_range,
            prep_rows,
            hist_bins,
            dkw,
            local_boxes,
        ).launch(
            grid=[nqc * (64 // prep_rows) + P * nt2 * DKS, 1, 1],
            block=[256, 1, 1],
            stream=stream,
            use_pdl=False if local_boxes else True,
            min_blocks_per_mp=4,
        )

    _cache["kpd163"] = _LazyMap(
        lambda _k: (
            lambda dr, prep_rows, hist_bins, dkw, local_boxes: cute.compile(
                prep16_dkey3_host,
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
                Int32(1),
                stream,
                dr,
                prep_rows,
                hist_bins,
                dkw,
                local_boxes,
                options="--enable-tvm-ffi",
            )
        )(*_k)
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
        soft_knee: cutlass.Constexpr,
        segok: cutlass.Constexpr[bool],
        prest: cutlass.Constexpr[bool],
        native_identity: cutlass.Constexpr[bool],
        stream,
        pdl: cutlass.Constexpr[bool],
    ):
        nqt = (N + TM - 1) // TM
        if const_expr(native_identity):
            _gate_native_hn_kernel(
                mGq,
                mGk,
                mCnt,
                mWD,
                mWX,
                mWLW,
                mWLP,
                mWJ,
                mUC,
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
                ws0,
                slot,
                Nc,
                gh,
                gbw,
                gcap,
                soft_knee,
            ).launch(
                grid=[gx, gy, 1],
                block=[32 * gbw, 1, 1],
                stream=stream,
                min_blocks_per_mp=minb,
                use_pdl=pdl,
            )
        else:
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
                soft_knee,
                segok,
                prest,
            ).launch(
                grid=[gx, gy, 1],
                block=[32 * gbw, 1, 1],
                stream=stream,
                min_blocks_per_mp=minb,
                use_pdl=pdl,
            )

    k0 = _LazyFn(
        lambda: cute.compile(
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
    )
    k1 = _LazyMap(
        lambda _k: (
            lambda _pwuw0, _pwuw1, dr, segok: cute.compile(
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
                stream,
                _pwuw0,
                dr,
                _pwuw1,
                segok,
                options="--enable-tvm-ffi",
            )
        )(*_k)
    )
    k3 = _LazyMap(
        lambda _k: (
            lambda hf,
            fine_prune,
            wide,
            dhs,
            dhsd,
            early_kv,
            pqk,
            pfkv=False,
            dws=False,
            gate_cap=0,
            gate_ws=False,
            mask_handoff=False,
            csr_keys=False: cute.compile(
                _Attn(
                    only=(
                        1
                        if hf in (1, 7)
                        else (
                            2 if hf in (3, 4) else (3 if hf in (5, 8, 9) else (4 if hf == 6 else 0))
                        )
                    ),
                    hloop=HL_ if hf == 2 else 1,
                    fuse_d=hf == 2,
                    fine_prune=fine_prune,
                    dhs=dhs,
                    dhsd=dhsd,
                    early_kv=early_kv,
                    pair_qk=pqk,
                    nowait=hf in (4, 7),
                    dws=dws,
                    row_split=hf in (8, 9),
                    skip_dense_zero=hf == 9,
                    gate_cap=gate_cap,
                    gate_ws=gate_ws,
                    mask_handoff=mask_handoff,
                    csr_keys=csr_keys,
                ),
                _fake1d(f32),
                _fake1d(f32),
                _fake1d(f32),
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
                I64 if wide else Int32(1),
                I64,
                I64,
                I64 if wide else Int32(1),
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
                _fake1d(f32),
                _fake1d(f32),
                _fake1d(f32),
                I64,
                I64,
                I64,
                I64,
                I64,
                I64,
                Float32(1.0),
                Float32(1.0),
                stream,
                options="--enable-tvm-ffi",
            )
        )(*_k)
    )
    _cache["k2h"] = _LazyMap(
        lambda _k: (
            lambda cfg, sk, segok, prest, native_identity=False, pdl=True: cute.compile(
                gate_hn_host,
                _fake1d(f32),
                _fake1d(f32),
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
                sk,
                segok,
                prest,
                native_identity,
                stream,
                pdl,
                options="--enable-tvm-ffi",
            )
        )(*_k)
    )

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
        early: cutlass.Constexpr[bool],
    ):
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)), (1, 1, 1)
        )
        if const_expr(HL_ >= 12):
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
                early,
            ).launch(
                grid=[(row1 - row0 + DK_WARPS - 1) // DK_WARPS, 1, 1],
                block=[32 * DK_WARPS, 1, 1],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=D_MINB,
            )
        else:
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
                early,
            ).launch(
                grid=[(row1 - row0 + DK_WARPS - 1) // DK_WARPS, 1, 1],
                block=[32 * DK_WARPS, 1, 1],
                stream=stream,
                use_pdl=True,
            )

    _cache["k4"] = _LazyMap(
        lambda _early: cute.compile(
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
            _early,
            options="--enable-tvm-ffi",
        )
    )

    @cute.jit
    def dkey3_host(
        mAmask,
        mSid,
        mPos,
        mParams,
        mTI,
        mRP,
        mTC,
        mTB,
        mDCnt,
        mDIdx,
        N: Int32,
        P: Int32,
        Nc: Int32,
        g0: Int32,
        tcw: Int32,
        dkw: cutlass.Constexpr[int],
        stream,
    ):
        nqt = (N + TM - 1) // TM
        nt2 = (N + DT_RT - 1) // DT_RT
        _dense_keys3_kernel(
            mAmask,
            mSid,
            mPos,
            mParams,
            mTI,
            mRP,
            mTC,
            mTB,
            mDCnt,
            mDIdx,
            N,
            nqt,
            nt2,
            Nc,
            g0,
            tcw,
            4,
            dkw,
        ).launch(grid=[P * nt2 * DKS, 1, 1], block=[32 * dkw, 1, 1], stream=stream, use_pdl=True)

    _cache["kd3"] = _LazyMap(
        lambda _k: (
            lambda dkw: cute.compile(
                dkey3_host,
                _fake1d(i32),
                _fake1d(i32),
                _fake1d(f32),
                _fake1d(f32),
                _fake1d(i32),
                _fake1d(i32),
                _fake1d(i32),
                _fake1d(f32),
                _fake1d(i32),
                _fake1d(i32),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(0),
                Int32(1),
                dkw,
                stream,
                options="--enable-tvm-ffi",
            )
        )(_k)
    )
    _cache["kdts"] = _LazyFn(
        lambda: cute.compile(
            _DenseTC(clus=True),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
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
    )
    _cache["kdts32"] = _LazyFn(
        lambda: cute.compile(
            _DenseTC(clus=True, off32=True),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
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
    )
    _cache["kdtsn"] = _LazyFn(
        lambda: cute.compile(
            _DenseTC(),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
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
    )
    _cache["kdtsn32"] = _LazyFn(
        lambda: cute.compile(
            _DenseTC(off32=True),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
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
    )

    @cute.jit
    def comb_host(
        mPart,
        mOrd,
        mTI,
        mHm,
        mDCnt,
        mO32,
        mLSE,
        N: Int32,
        Nc: Int32,
        nqt_k: Int32,
        nt2: Int32,
        ntl: Int32,
        ntl_all: Int32,
        pk: Int32,
        stream,
    ):
        _dense_combine_kernel(
            mPart, mOrd, mTI, mHm, mDCnt, mO32, mLSE, N, Nc, nqt_k, nt2, ntl_all, pk, DT_NSPL
        ).launch(
            grid=[ntl * (DT_M // DT_COMB_WARPS), HDN_, 1],
            block=[32 * DT_COMB_WARPS, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    _cache["kcmb"] = _LazyFn(
        lambda: cute.compile(
            comb_host,
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            stream,
            options="--enable-tvm-ffi",
        )
    )

    @cute.jit
    def rank_pk_host(mDCnt, mOrd, T: Int32, Nc: Int32, nord: Int32, stream):
        _tile_rank_pk_kernel(mDCnt, mOrd, T, Nc, nord).launch(
            grid=[(T + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True
        )

    @cute.jit
    def prep_dkey3_host(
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
        mRP,
        mTC,
        mDCnt,
        mDIdx,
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
        Cin: Int32,
        tcw: Int32,
        stream,
        pw: cutlass.Constexpr[int],
        dense_range: cutlass.Constexpr[bool],
        uw: cutlass.Constexpr[int],
        segok: cutlass.Constexpr[bool],
        dkw: cutlass.Constexpr[int],
        local_boxes: cutlass.Constexpr[bool],
    ):
        nqt = (N + TM - 1) // TM
        nt2 = (N + DT_RT - 1) // DT_RT
        _prep_dkeys3_kernel(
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
            Cin,
            mRP,
            mTC,
            mDCnt,
            mDIdx,
            tcw,
            nt2,
            pw,
            dense_range,
            uw,
            segok,
            dkw,
            local_boxes,
        ).launch(
            grid=[nqc + P * nt2 * DKS, 1, 1],
            block=[32 * pw, 1, 1],
            stream=stream,
            use_pdl=False if local_boxes else True,
            min_blocks_per_mp=(
                4 if (pw == 8 and (uw == UW_S or uw == 2)) else (2 if pw == 16 else 1)
            ),
        )

    _cache["kpd3"] = _LazyMap(
        lambda _k: (
            lambda _pw, _uw, dr, segok, dkw, local_boxes: cute.compile(
                prep_dkey3_host,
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
                Int32(1),
                stream,
                _pw,
                dr,
                _uw,
                segok,
                dkw,
                local_boxes,
                options="--enable-tvm-ffi",
            )
        )(*_k)
    )
    _cache["krkp"] = _LazyFn(
        lambda: cute.compile(
            rank_pk_host,
            _fake1d(i32),
            _fake1d(i32),
            Int32(1),
            Int32(1),
            Int32(1),
            stream,
            options="--enable-tvm-ffi",
        )
    )
    _cache["k"] = (k0, k1, k3)
    return _cache["k"]


_NSM_GATE = {}


def _nsm_gate(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM_GATE:
        _NSM_GATE[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM_GATE[i]


def _strided_view(t, name):
    st = t.stride()
    q = 16 // t.element_size()
    if st[-1] != 1 or any(x % q != 0 for x in st[:-1]) or t.data_ptr() % 16 != 0 or min(st) < 0:
        raise ValueError(
            f"{name}: need unit last-dim stride, 16-byte rows and 16-byte alignment, got {st}"
        )
    span = 1 + sum((n - 1) * x for n, x in zip(t.shape, st))
    return t.as_strided((span,), (1,))


def _flat(t, name, dtype):
    if t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"{name}: expected a contiguous {dtype} tensor, got {t.dtype} stride {t.stride()}"
        )
    return t.view(-1)


WS_BYTES_PER_ATOM = 15120
ROW_BYTES = 4 + 2 * (TMAX + 1) + 4 * UCAP // TM + 4 * TI_W // TM + 64
IMG_BYTES = (36 + 8 * HL_) if HL_ >= 12 else (32 + 12 * HL_)
SLOT_SP_BASE = max(16, ((WS_BYTES_PER_ATOM - ROW_BYTES) // IMG_BYTES) // 8 * 8)
SLOT_SP = max(104 if HL_ == 12 else 16, SLOT_SP_BASE - (16 if HL_ == 12 else 0))


def _pass_tiles(PN, NTL, C):
    """64-row tiles per full-capacity pass: the pass's C-slot records stay inside the per-row budget of the call."""
    r = ((WS_BYTES_PER_ATOM - ROW_BYTES) * PN) // (C * IMG_BYTES)
    return max(1, min(NTL, r // TM))


@_varhead_entry
def _champion_run(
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
    P, H, NR, Dh = q.shape
    N = int(k.shape[2])
    g0 = int(row0)
    C = int(nbr_dist.shape[2])
    if not (H == H_ and Dh == DH_ and gq.shape[2] == HL_ and gq.shape[3] == NB_):
        raise AssertionError
    if (
        C < 32
        or C % 32
        or C > 8192
        or tuple(nbr_col.shape) != tuple(nbr_dist.shape)
        or tuple(nbr_disp.shape[:3]) != tuple(nbr_dist.shape)
    ):
        raise ValueError(
            f"image list: need (P, NR, C) / (P, NR, C, 3) with C a multiple of 32 in [32, 8192] (the Int16 slot offsets ``to_r``), got C = {C}"
        )
    soft_knee = RAD_CLAMP_SOFT_KNEE
    if g0 < 0 or g0 % 128 or g0 + NR > N:
        raise ValueError(
            f"row0 = {g0}: need a multiple of 128 with row0 + NR <= N (NR {NR}, N {N})"
        )
    for t, nm in ((q, "q"), (k, "k"), (v, "v"), (gq, "gq"), (gk, "gk")):
        if t.dtype != torch.float32:
            raise ValueError(f"{nm}: expected fp32, got {t.dtype}")
    k0, k1, k3 = _compile_all()
    dev = q.device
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
    disp = _flat(nbr_disp, "nbr_disp", f32)
    dist = _flat(nbr_dist, "nbr_dist", f32)
    col = _flat(nbr_col, "nbr_col", i32)
    posf = _flat(pos, "pos", f32)
    am = _flat(amask, "amask", i32)
    sd = _flat(sid, "sid", i32)
    prm = _flat(params, "params", f32)
    if prm.numel() != 16:
        raise ValueError(
            "params: expected the supplied 16-float [params (2, 4), delta, 0 x 7] buffer"
        )
    hm = _flat(head_mask, "head_mask", f32)
    rpf = _flat(tile_rowptr, "tile_rowptr", i32)
    tcf = _flat(tile_cols, "tile_cols", i32)
    o32f = _flat(o32, "o32", f32)
    Df = _flat(D, "D", f32)
    lsef = _flat(lse, "lse", f32)
    NTL = P * NQT
    fine_prune = N <= 1024
    ntl1 = _pass_tiles(PN, NTL, C)
    WS = max(PN * SLOT_SP, ntl1 * TM * C)
    full_small = (N <= 20480) or (C <= SLOT_SP) or (PN <= 65536)
    if full_small:
        ntl1 = NTL
        WS = PN * C
    _nqd0 = 0 if N > DTC_MIN_N else NTL
    _nsm0 = _nsm_gate(dev)
    dhs, dhsd = 1, 1
    dhs_class = (H_ == 24 and N <= 512) or (H_ == 16 and N < 512) or (H_ == 8 and N <= 1024)
    wide_class = (TCW == 4) or (H_ == 32 and N < 512) or (H_ == 16 and N <= 512)
    _nl0, _nd0 = HL_ * NTL, HDN_ * _nqd0
    compact_class = TCW == 4 and N > 256 and _nsm0 <= 2 * _nl0 <= 2 * _nsm0
    if full_small and (dhs_class or wide_class or compact_class):
        if (
            compact_class
            or _nd0 + 2 * _nl0 <= (DHS_FILL if wide_class else 1.0) * _nsm0
            or (H_ == 24 and _nqd0 == 0 and 2 * _nl0 <= 2 * _nsm0)
        ):
            dhs = 2
            rs_waves = (
                PACK256_RS_MAX_WAVES
                if (P > 1 and N == 256)
                else (2.0 if N <= 256 else DHS4_MAX_WAVES)
            )
            if DHS4 and (H_ < 32) and (2 * _nd0 + 4 * _nl0 <= rs_waves * _nsm0):
                dhs = 4
            if (H_ < 32) and (2 * _nd0 + 2 * _nl0 <= _nsm0 * DHSD_FILL):
                dhsd = 2
    row_split = full_small and dhs == 4 and (N <= 256 or (N <= ROW_SPLIT_MAX_N and TCW == 4))
    legacy_dhs, legacy_row_split = dhs, row_split
    if full_small and H_ == 8 and TCW != 4 and 512 <= N <= ROW_SPLIT_MAX_N and dhs == 4:
        row_split = True
    if (
        full_small
        and H_ == 8
        and TCW == 4
        and 256 < N <= H8_COMPACT_RS_MAX_N
        and dhs >= 2
        and 2 * _nd0 + 4 * _nl0 <= H8_COMPACT_RS_MAX_WAVES * _nsm0
    ):
        dhs, row_split = 4, True
    fused_gate = row_split and N <= 256
    if row_split and (N <= 128 or (N <= 256 and 4 * _nd0 <= 2 * _nsm0)):
        dhsd = 4
    csrk = (
        full_small
        and N <= 256
        and N <= DTC_MIN_N
        and row_split
        and dhsd == 4
        and (P == 1 or (N <= 128 and PN <= 384) or (N > 128 and PN <= 768 and C > 128))
    )

    def _kk(key):
        if not csrk:
            return key
        key = tuple(key)
        return key + (False, False, 0, False, False)[len(key) - 7 :] + (True,)

    specs = (
        ("cnt", PN, i32),
        ("to", PN * (TMAX + 1), torch.int16),
        ("uc", P * NQT * UCAP, i32),
        ("ucc", P * NQT * UCCAP, i32),
        ("tinfo", P * NQT * TI_W, i32),
        ("tbb", P * ((N + 31) // 32) * 8, f32),
        ("rbb", P * NQT * 8, f32),
        ("dcnt", P * max(NQT, TR * (DKS + 1)), i32),
        ("didx", max(P * NQT * DKCAP, P * TR * DKCAP2), i32),
        ("dord", P * NQT, i32),
        ("wj", WS, i32),
        ("wu", WS if N > 256 else 4, i32),
        ("wx", WS, f32),
        ("wd", WS * 4, f32),
        ("wlw", WS * HL_, f32),
        ("wlp", WS * HL_, f32),
        ("wsc", WS * HL_ if dhs > 1 else 4, f32),
    )
    specs = tuple(
        (
            nm_,
            n_ * 2
            if nm_ == "wx"
            else (n_ + WS * (HL_ if fused_gate else 1) if nm_ == "wlp" else n_),
            dt_,
        )
        for nm_, n_, dt_ in specs
    )

    def _carve(sp):
        offs, tot = [], 0
        for _nm, n_, dt_ in sp:
            offs.append(tot)
            tot += -(-(n_ * (2 if dt_ == torch.int16 else 4)) // 256) * 256
        wsb = torch.empty(tot, dtype=torch.uint8, device=dev)
        return {
            nm_: wsb[o_ : o_ + n_ * (2 if dt_ == torch.int16 else 4)].view(dt_)
            for o_, (nm_, n_, dt_) in zip(offs, sp)
        }

    bufs = _carve(specs)
    (cnt, to, uc, ucc, tinfo, tbb, rbb, dcnt, didx, dord, wj, wu, wx, wd, wlw, wlp, wsc) = (
        bufs[nm_] for nm_, _n, _d in specs
    )
    if N <= 256:
        wu = wj
    gqs, gks = gq.stride(), gk.stride()
    qs, ks, vs = q.stride(), k.stride(), v.stride()
    wide = max(ks[2], vs[2]) >= 2**31
    bboxless = full_small and N <= DKB_MAX * TN
    if not bboxless:
        k0(am, posf, tbb, rbb, sd, hm, tinfo, NR, P, N, g0)
    dku = 1 if N <= 256 else (2 if N <= 1024 else DK_U)
    list_fwd_six_term_dense = N > DTC_MIN_N
    local_boxes3 = bboxless and list_fwd_six_term_dense
    pk = 1 if N > DTC_MIN_N else 0
    ntl_d = P * TR
    if list_fwd_six_term_dense and pk and P * TR <= RANK_T_MAX and N > 2048:
        ntl_d = min(P * TR, P * TCW)
    fuse3 = full_small and list_fwd_six_term_dense and pk == 1
    if list_fwd_six_term_dense:
        if pk and fuse3:
            pass
        elif pk:
            _cache["kd3"][4 if TCW == 4 else DK2_W](
                am, sd, posf, prm, tinfo, rpf, tcf, tbb, dcnt, didx, NR, P, N, g0, TCW
            )
            _cache["krkp"](dcnt, dord, P * TR, N, ntl_d)
    pcfg = (
        (
            PREP_CFGS[4]
            if NTL >= 512
            else (PREP_CFGS[5] if (NTL >= 128 or N <= 32) else PREP_CFGS[6])
        )
        if N <= 512
        else (
            (PREP_CFGS[10] if N > UW_M * 256 else PREP_CFGS[3])
            if N > 1048576
            else (PREP_CFGS[2] if NTL >= 256 else (PREP_CFGS[1] if NTL >= 64 else PREP_CFGS[0]))
        )
    )
    if 512 < N <= 1024:
        pcfg = PREP_CFGS[9] if NTL >= 256 else (PREP_CFGS[8] if NTL >= 64 else PREP_CFGS[7])
    _att_ctas = HL_ * legacy_dhs * NTL + (HDN_ * dhsd * NTL if not list_fwd_six_term_dense else 0)
    pack_companion = full_small and P > 1 and PN <= 1536 and not list_fwd_six_term_dense
    d_first = (
        legacy_row_split
        or pack_companion
        or (
            full_small
            and P == 1
            and N <= D_FIRST_MAX_N
            and PN <= D_FIRST_MAX_PN
            and _att_ctas <= 2 * _nsm0
            and not (list_fwd_six_term_dense and T <= 4 and (H_ == 32 or (H_ == 8 and TCW != 4)))
            and (not list_fwd_six_term_dense or TCW == 4)
        )
    )

    def list_pass(qt0, nqc, ws0, slot, mode, defer_d=False):
        segok = TCW != 4
        identity_limit = identity_limit_for(TCW)
        assert identity_limit <= UCCAP  # noqa: S101
        if fuse3 and N <= identity_limit:
            if not ((16 if N <= 512 else 24) * TN >= N):
                raise AssertionError
            _cache["kpd163"][
                (P > 1, 8, 16 if N <= 512 else 24, 4 if TCW == 4 else 8, local_boxes3)
            ](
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
                rpf,
                tcf,
                dcnt,
                didx,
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
                TCW,
            )
        elif fuse3:
            assert N > identity_limit, (  # noqa: S101
                "kpd3 (compacted union) is invalid under the identity-staging gate at N <= identity_limit"
            )  # noqa: S101
            _cache["kpd3"][
                (
                    pcfg[0],
                    pcfg[1],
                    P > 1,
                    segok,
                    min(pcfg[0], 4 if TCW == 4 else DK2_W),
                    local_boxes3,
                )
            ](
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
                rpf,
                tcf,
                dcnt,
                didx,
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
                TCW,
            )
        elif N <= identity_limit:
            assert full_small, (  # noqa: S101
                "kpd16 prep is the full-capacity geometry: the overflow (SLOT_SP) passes use the generic union builder"
            )  # noqa: S101
            hist_bins = 8 if N <= 256 else (12 if N <= 384 else (16 if N <= 512 else 24))
            assert hist_bins * TN >= N  # noqa: S101
            _cache["kpd16"][(P > 1, fine_prune, dku, 8, hist_bins) + ((True,) if csrk else ())](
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
                rpf,
                tcf,
                dcnt,
                didx,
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
                TCW,
            )
        else:
            assert N > identity_limit, (  # noqa: S101
                "k1 (compacted union) is invalid under the identity-staging gate at N <= identity_limit"
            )  # noqa: S101
            k1[(pcfg[0], pcfg[1], P > 1, segok)](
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
            )
        if N > UW_M * 256:
            _paged_prep_poll(tinfo)
        if fuse3 and N > 2048:
            _cache["krkp"](dcnt, dord, P * TR, N, ntl_d)
        hfast = 1 if (NR > 768 and 256 <= nqc <= 65535) else 0
        hg = HL_ if mode == 0 else 1
        g4 = G4_CFGS[_G4SEL]
        if nqc * (HL_ // G4_CFGS[0][0]) < 2 * _nsm_gate(dev):
            g4 = G4_CFGS[1]
            _gn = _nsm_gate(dev)
            _w1 = -(-(nqc * HL_) // _gn)
            _w2 = -(-(nqc * (HL_ // 2)) // _gn)
            if 1.6 * _w2 < _w1 and not (128 < N <= G4_CFGS[1][2]):
                g4 = G4_CFGS[2]
        elif N > 1024:
            g4 = G4_CFGS[2]
        elif TCW == 4:
            g4 = G4_CFGS[2]
        if P > 1 and N <= 160:
            g4 = G4_CFGS[0]
            if N > 64 and nqc * (HL_ // G4_CFGS[2][0]) <= _nsm_gate(dev):
                g4 = G4_CFGS[2]
        if 256 < N <= identity_limit:
            g4 = (1, 16, -(-N // 32) * 32, 1)
        hg = HL_ // g4[0]
        gx, gy = (hg, nqc) if hfast else (nqc, hg)
        prest = (g4 == G4_CFGS[1]) and (N <= G4_CFGS[1][2]) and mode == 0
        native_identity = N <= identity_limit
        if native_identity:
            g4 = (g4[0], g4[1], -(-N // 32) * 32, g4[3])
        if not fused_gate:
            _cache["k2h"][(g4, soft_knee, segok, prest, native_identity)](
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
        if mode == 0:
            attn_ctas = (
                HDN_ * min(dhsd, 2) * (0 if list_fwd_six_term_dense else nqc) + HL_ * dhs * nqc
            )
            early_kv = (
                (attn_ctas <= _nsm0)
                or (H_ == 24 and N <= 1024 and attn_ctas <= 2 * _nsm0)
                or (H_ == 8 and N <= 2048 and attn_ctas <= 2 * _nsm0)
            )
            if row_split and N == 256 and H_ in (8, 24) and (P == 1 or P == 3 or P >= 6):
                early_kv = False
            if row_split and P == 1 and H_ == 8 and TCW != 4 and 512 <= N <= 640:
                early_kv = False
            if row_split and P == 1 and H_ == 8 and TCW == 4 and 640 <= N <= 768:
                early_kv = False
            if d_first:
                use_combo = (
                    P == 1
                    and (
                        (128 <= N <= 256 and (H_ == 24 or N > 128))
                        or (H_ == 24 and N == 64 and C >= 128)
                    )
                ) or (P > 1 and PN <= 1536)
                first_hf = (
                    (9 if use_combo and not list_fwd_six_term_dense else 8)
                    if row_split
                    else (0 if (use_combo and not list_fwd_six_term_dense) else 5)
                )
                k3[
                    (
                        first_hf,
                        fine_prune,
                        wide,
                        dhs,
                        dhsd,
                        early_kv,
                        N > PAIRQK_MIN_N or (H_ == 24 and N == PAIRQK_MIN_N),
                        False,
                        False,
                        -(-N // 32) * 32 if fused_gate else 0,
                        fused_gate
                        and (N <= 128 or (H_ <= 16 and N <= 256))
                        and HL_ * dhs * nqc <= _nsm0,
                        N == 128 and C >= 128,
                    )
                ](
                    qv,
                    kv,
                    vv,
                    am,
                    sd,
                    hm,
                    cnt,
                    wu,
                    wlp,
                    wsc,
                    wlw,
                    wd,
                    Df,
                    to,
                    posf,
                    prm,
                    tinfo,
                    uc,
                    rpf,
                    tcf,
                    tbb,
                    rbb,
                    dcnt,
                    didx,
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
                    qt0,
                    nqc,
                    ws0,
                    qt0,
                    0,
                    N,
                    g0,
                    slot,
                    mode,
                    TCW,
                    gqv,
                    gkv,
                    wx,
                    gqs[0],
                    gqs[1],
                    gqs[2],
                    gks[0],
                    gks[1],
                    gks[2],
                    sw,
                    2.0 / sw,
                )
                hf6_max_pn = 1536 if P > 1 else 256
                if (
                    (DPATH_H8 and H_ == 8 and 128 < N <= 256)
                    and use_combo
                    and not list_fwd_six_term_dense
                    and PN <= hf6_max_pn
                    and P == 1
                    and dhsd == 4
                ):
                    d_pass(qt0, nqc, ws0, slot, mode, True)
                    k3[
                        _kk(
                            (
                                7,
                                fine_prune,
                                wide,
                                dhs,
                                dhsd,
                                early_kv,
                                N > PAIRQK_MIN_N or (H_ == 24 and N == PAIRQK_MIN_N),
                            )
                        )
                    ](
                        qv,
                        kv,
                        vv,
                        am,
                        sd,
                        hm,
                        cnt,
                        wu,
                        wlp,
                        wsc,
                        wlw,
                        wd,
                        Df,
                        to,
                        posf,
                        prm,
                        tinfo,
                        uc,
                        rpf,
                        tcf,
                        tbb,
                        rbb,
                        dcnt,
                        didx,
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
                        qt0,
                        0,
                        ws0,
                        qt0,
                        nqc,
                        N,
                        g0,
                        slot,
                        mode,
                        TCW,
                        gqv,
                        gkv,
                        wx,
                        gqs[0],
                        gqs[1],
                        gqs[2],
                        gks[0],
                        gks[1],
                        gks[2],
                        sw,
                        2.0 / sw,
                    )
                    return
                if use_combo and not list_fwd_six_term_dense and PN <= hf6_max_pn:
                    k3[
                        _kk(
                            (
                                6,
                                fine_prune,
                                wide,
                                dhs,
                                dhsd,
                                early_kv,
                                N > PAIRQK_MIN_N or (H_ == 24 and N == PAIRQK_MIN_N),
                                False,
                                PN <= 256,
                            )
                        )
                    ](
                        qv,
                        kv,
                        vv,
                        am,
                        sd,
                        hm,
                        cnt,
                        wu,
                        wlp,
                        wsc,
                        wlw,
                        wd,
                        Df,
                        to,
                        posf,
                        prm,
                        tinfo,
                        uc,
                        rpf,
                        tcf,
                        tbb,
                        rbb,
                        dcnt,
                        didx,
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
                        qt0,
                        0,
                        ws0,
                        qt0,
                        nqc,
                        N,
                        g0,
                        slot,
                        mode,
                        TCW,
                        gqv,
                        gkv,
                        wx,
                        gqs[0],
                        gqs[1],
                        gqs[2],
                        gks[0],
                        gks[1],
                        gks[2],
                        sw,
                        2.0 / sw,
                    )
                    return
                d_pass(qt0, nqc, ws0, slot, mode, True)
                if not list_fwd_six_term_dense:
                    companion_hf = 7 if use_combo else 4
                    k3[
                        _kk(
                            (
                                companion_hf,
                                fine_prune,
                                wide,
                                dhs,
                                dhsd,
                                early_kv,
                                N > PAIRQK_MIN_N or (H_ == 24 and N == PAIRQK_MIN_N),
                            )
                        )
                    ](
                        qv,
                        kv,
                        vv,
                        am,
                        sd,
                        hm,
                        cnt,
                        wu,
                        wlp,
                        wsc,
                        wlw,
                        wd,
                        Df,
                        to,
                        posf,
                        prm,
                        tinfo,
                        uc,
                        rpf,
                        tcf,
                        tbb,
                        rbb,
                        dcnt,
                        didx,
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
                        qt0,
                        0,
                        ws0,
                        qt0,
                        nqc,
                        N,
                        g0,
                        slot,
                        mode,
                        TCW,
                        gqv,
                        gkv,
                        wx,
                        gqs[0],
                        gqs[1],
                        gqs[2],
                        gks[0],
                        gks[1],
                        gks[2],
                        sw,
                        2.0 / sw,
                    )
                return
            k3[
                _kk(
                    (
                        ((8 if row_split else 5) if list_fwd_six_term_dense else 3),
                        fine_prune,
                        wide,
                        dhs,
                        dhsd,
                        early_kv,
                        N > PAIRQK_MIN_N or (H_ == 24 and N == PAIRQK_MIN_N),
                    )
                )
            ](
                qv,
                kv,
                vv,
                am,
                sd,
                hm,
                cnt,
                wu,
                wlp,
                wsc,
                wlw,
                wd,
                Df,
                to,
                posf,
                prm,
                tinfo,
                uc,
                rpf,
                tcf,
                tbb,
                rbb,
                dcnt,
                didx,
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
                qt0,
                nqc,
                ws0,
                qt0,
                0 if list_fwd_six_term_dense else nqc,
                N,
                g0,
                slot,
                mode,
                TCW,
                gqv,
                gkv,
                wx,
                gqs[0],
                gqs[1],
                gqs[2],
                gks[0],
                gks[1],
                gks[2],
                sw,
                2.0 / sw,
            )
        else:
            k3[(2, fine_prune, wide, 1, 1, False, True)](
                qv,
                kv,
                vv,
                am,
                sd,
                hm,
                cnt,
                wu,
                wlp,
                wsc,
                wlw,
                wd,
                Df,
                to,
                posf,
                prm,
                tinfo,
                uc,
                rpf,
                tcf,
                tbb,
                rbb,
                dcnt,
                didx,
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
                gqv,
                gkv,
                wx,
                gqs[0],
                gqs[1],
                gqs[2],
                gks[0],
                gks[1],
                gks[2],
                sw,
                2.0 / sw,
            )
        if mode != 0 or defer_d:
            return
        d_pass(qt0, nqc, ws0, slot, mode)

    def d_pass(qt0, nqc, ws0, slot, mode, early=False):
        r_lo, r_hi = _tile_row(qt0), _tile_row(qt0 + nqc - 1, True)
        _cache["k4"][early](
            cnt,
            wd,
            wlw,
            wsc if dhs > 1 else wlp,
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
            mode,
        )

    def _tile_row(t, end=False):
        b, qt = divmod(t, NQT)
        return b * NR + (min(NR, (qt + 1) * TM) if end else qt * TM)

    if full_small:
        list_pass(0, NTL, 0, C, 0, defer_d=list_fwd_six_term_dense)
    else:
        list_pass(0, NTL, 0, SLOT_SP, 0)
        for t0 in range(0, NTL, ntl1):
            list_pass(t0, min(ntl1, NTL - t0), _tile_row(t0), C, 1)
    if list_fwd_six_term_dense:
        part = torch.empty(P * NR * HDN_ * DT_NSPL * DT_PW, dtype=f32, device=dev)
        off32 = (N - 1) * max(ks[2], vs[2]) + DH_ < 2**31
        split_name = (
            ("kdts32" if off32 else "kdts")
            if N <= CLUS_MAX_N
            else ("kdtsn32" if off32 else "kdtsn")
        )
        _cache[split_name](
            qv,
            kv,
            vv,
            am,
            sd,
            hm,
            posf,
            prm,
            tinfo,
            rpf,
            tcf,
            dcnt,
            didx,
            dord,
            part,
            lsef,
            float(scale),
            NR,
            N,
            g0,
            NQT,
            TR,
            P,
            TCW,
            pk,
            ntl_d,
            qs[0],
            qs[1],
            qs[2],
            ks[0],
            ks[1],
            ks[2],
            vs[0],
            vs[1],
            vs[2],
        )
        _cache["kcmb"](part, dord, tinfo, hm, dcnt, o32f, lsef, NR, N, NQT, TR, ntl_d, P * TR, pk)
    if full_small and list_fwd_six_term_dense and not d_first:
        d_pass(0, NTL, 0, C, 0)


_SMOOTH_ONLY_OK = {}


def smooth_only_check():
    """Raise unless this process runs the smooth attention cutoff: this bundle is smooth-only."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cm

    key = _cm.attn_cutoff_mode()
    if _SMOOTH_ONLY_OK.get(key):
        return
    if key != "smooth":
        raise RuntimeError(
            f"list_attn_fwd_six_term is smooth-only (SMOOTH_CUTOFF.md): process cutoff mode is {key!r}"
        )
    _SMOOTH_ONLY_OK[key] = True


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
    stage=None,
    state=None,
):
    if stage == "check":
        return False
    if stage is not None:
        raise ValueError(f"list_attn_fwd_six_term_reach: no hoisted preparation (stage={stage!r})")
    smooth_only_check()
    prm = params.reshape(-1)
    if prm.numel() == 8:
        params = cm_params_tail(prm)
    _champion_run(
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
    )


_PAGE_STATE = {"ev": None, "host": None, "warned": False, "total": 0}


def _paged_prep_poll(tinfo):
    """Sync-free, one call late: read the previous call's overflow tile count (pinned async copy + event); warn once."""
    st = _PAGE_STATE
    if _cm_capturing(tinfo):
        return
    st["calls"] = st.get("calls", 0) + 1
    if st["ev"] is None and st["calls"] > 4 and st["calls"] % 256:
        return
    if st["ev"] is not None and st["ev"].query():
        n = int(st["host"])
        st["ev"] = None
        if n:
            st["total"] += n
            if not st["warned"]:
                st["warned"] = True
                import warnings

                warnings.warn(
                    f"list_attn x6 reach prep: {n} row tile(s) touched more than {UW_P // PG_WORDS} occupied "
                    f"{1 << PG_SHIFT}-column pages and took the NON-union fallback (a column sweep over the tile's whole span, "
                    "~1e3-1e4x slower); see PAGED_PREP.md",
                    RuntimeWarning,
                    stacklevel=2,
                )
    if st["ev"] is None and not _cm_capturing(tinfo):
        cnt_dev = (tinfo.view(-1, TI_W)[:, 10] != 0).sum()
        if st["host"] is None:
            st["host"] = torch.empty((), dtype=cnt_dev.dtype, pin_memory=True)
        st["host"].copy_(cnt_dev, non_blocking=True)
        st["ev"] = torch.cuda.Event()
        st["ev"].record()
