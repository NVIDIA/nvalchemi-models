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
from cutlass.experimental import primitives as prims

VARHEAD_DH = 128


VARHEAD_HL_MIN = 4


VARHEAD_HL_MAX = 24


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
    """The list capacity C (slots per row) is the module's third key: multiples of 256 in [256, 1024]."""
    C = int(C)
    if C % 256 != 0 or not 256 <= C <= 1024:
        raise ValueError(
            f"varhead: list capacity C must be a multiple of 256 in [256, 1024], got C={C}"
        )
    return C


_VARHEAD_GEOMETRY = globals().get("_VARHEAD_GEOMETRY", (24, 12))


H_, HL_ = varhead_check(_VARHEAD_GEOMETRY[0], _VARHEAD_GEOMETRY[1])
VH_C = varhead_check_c(_VARHEAD_GEOMETRY[2] if len(_VARHEAD_GEOMETRY) > 2 else 1024)


_VH_LOCK = _vh_threading.Lock()


def _varhead_module(H, HL, C=1024):
    """The module instance compiled for (H, HL): a private exec of this file, registered in sys.modules under a name unique to (this file's absolute path, H, HL) so every importer of this file shares one instance."""
    path = _vh_os.path.abspath(__file__)
    stem = _vh_os.path.splitext(_vh_os.path.basename(path))[0]
    tag = _vh_hashlib.sha1(path.encode(), usedforsecurity=False).hexdigest()[:10]
    name = f"_varhead_{stem}_{tag}_h{H}_hl{HL}" + ("" if C == 1024 else f"_c{C}")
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
    """Entry decorator: derive (H, HL) from q (arg 0) / gq (arg 6), validate, and run `fn` of the instance compiled for that geometry (this instance when it matches)."""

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
        C = varhead_check_c(nd.shape[2])
        if (H, HL, C) == (H_, HL_, VH_C):
            return fn(*args, **kwargs)
        return getattr(_varhead_module(H, HL, C), fn.__name__)(*args, **kwargs)

    return wrapper


DH_ = 128


C_ = VH_C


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
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K), fastmath=True)
    y = Float32(_GC_A - _GC_W) + Float32(2.0 * _GC_W) * cute.arch.rcp_approx(Float32(1.0) + e)
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(_GC_A) else ys


@cute.jit
def gate_soft2(x0, x1):
    a0 = cute.arch.fmax(x0, -x0)
    a1 = cute.arch.fmax(x1, -x1)
    c0 = x0
    c1 = x1
    if (a0 > Float32(_GC_A)) | (a1 > Float32(_GC_A)):
        g0, g1 = cute.arch.fma_packed_f32x2(
            (a0, a1),
            (Float32(_GC_K), Float32(_GC_K)),
            (Float32(-_GC_A * _GC_K), Float32(-_GC_A * _GC_K)),
        )
        e0 = cute.math.exp2(g0, fastmath=True)
        e1 = cute.math.exp2(g1, fastmath=True)
        z0, z1 = cute.arch.add_packed_f32x2((e0, e1), (Float32(1.0), Float32(1.0)))
        r0 = cute.arch.rcp_approx(z0)
        r1 = cute.arch.rcp_approx(z1)
        y0, y1 = cute.arch.fma_packed_f32x2(
            (r0, r1),
            (Float32(2.0 * _GC_W), Float32(2.0 * _GC_W)),
            (Float32(_GC_A - _GC_W), Float32(_GC_A - _GC_W)),
        )
        c0 = cute.arch.fmin(cute.arch.fmax(x0, -y0), y0)
        c1 = cute.arch.fmin(cute.arch.fmax(x1, -y1), y1)
    return (c0, c1)


@cute.jit
def gate_soft_grad(x):
    """d soft / dx, fp32: 1 for |x| <= a, else sech^2(u) = 4 e / (1 + e)^2, e = exp(-2u)."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
    ep = Float32(1.0) + e
    g = Float32(4.0) * e / (ep * ep)
    return Float32(1.0) if ax <= Float32(_GC_A) else g


@cute.jit
def gate_soft_grad2(x):
    """d^2 soft / dx^2, fp32 (double backward): 0 for |x| <= a, else -2 sign(x) sech^2(u) tanh(u) / (c - a)."""
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
    ep = Float32(1.0) + e
    g = Float32(4.0) * e / (ep * ep)
    t = (Float32(1.0) - e) / ep
    h = Float32(-2.0 / _GC_W) * g * t
    hs = h if x >= Float32(0.0) else -h
    return Float32(0.0) if ax <= Float32(_GC_A) else hs


ATTN_CUTOFF_SMOOTH = True


CM_DELTA_IDX = 8


_CM_KNEE = 8.0


_CM_W = 2.0


_CM_K = -2.0 * 1.4426950408889634 / _CM_W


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
def cut_taper(d, c, dl):
    rdl = cute.arch.rcp_approx(dl)
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    return (t, tp)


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


@cute.jit
def cut_cap_l2(x2):
    """(cap, cap') of a LOG2-unit score x2 = x log2(e): (log2(e) cap(x2 ln 2), cap'(x2 ln 2))."""
    c, g = cut_cap(x2 * Float32(0.6931471805599453))
    return c * Float32(1.4426950408889634), g


@cute.jit
def cap_br(x):
    c = x
    ax = cute.arch.fmax(x, -x)
    if ax > Float32(_CM_KNEE):
        e = cute.math.exp2(
            Float32(_CM_KNEE * 1.4426950408889634) - ax * Float32(1.4426950408889634), fastmath=True
        )
        y = Float32(_CM_KNEE - _CM_W) + Float32(2.0 * _CM_W) * cute.arch.rcp_approx(
            Float32(1.0) + e
        )
        c = y if x >= Float32(0.0) else -y
    return c


@cute.jit
def cm_swz(rr, c):
    """Word offset of (row rr, column c) inside a pair-taper tile row block: the column XOR-swizzled by (rr & 7) * 4 (bits 2..4), so the 8 rows of an MMA fragment's 2-wide loads hit distinct banks; even columns stay even (8-byte aligned pairs) and a 4-aligned group of 4 stays contiguous."""
    return Int32(c) ^ ((Int32(rr) & Int32(7)) << Int32(2))


K1_WARPS = 8


DW = 4


DT_LD = 24


GK_LD = 64


GST_N = 384


GT_WARPS = 8


GT_THREADS = 32 * GT_WARPS


GBK = 128


G2_HP = 4


G2_WARPS = 12


G2_GN = 350


G2_TMA_ROWS = (G2_GN + 1) // 2


G2_THREADS = 32 * G2_WARPS


G2_GROUPS = HL_ // G2_HP


G2_COPY_THREADS = (G2_WARPS // G2_HP) * 32


if not (G2_HP == 4):
    raise AssertionError("varhead: _gate_dot4 returns exactly four head sums")


if not (G2_WARPS % G2_HP == 0):
    raise AssertionError("varhead: gate staging assigns an equal warp count to every head")


if not (HL_ % G2_HP == 0):
    raise AssertionError("varhead: the four-head gate needs HL % 4 == 0")


NPF = 8


NB8 = 6


JS_CAP = 6 * NB8 if HL_ <= 8 else 0


LW_IMG = HL_ <= 16


TMAX = 32


TM = 64


IDX_U = 4


TN = 32


DEN_LD = TN + 8


OLD = 136


DB = 8


KCAP = 49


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
    """((2, 2), MMA_M, MMA_N) accumulator layout -> ((2, MMA_M), (2, MMA_N)) row / column view."""
    lay = cute.make_layout(acc_layout.shape)
    shape = ((lay.shape[0][1], lay.shape[1]), (lay.shape[0][0], lay.shape[2]))
    stride = ((lay.stride[0][1], lay.stride[1]), (lay.stride[0][0], lay.stride[2]))
    return cute.composition(acc_layout, cute.make_layout(shape, stride=stride))


def _mn_view(t):
    return cute.make_tensor(t.iterator, _mn_layout(t.layout))


def _frgA_layout(acc_layout):
    """(4, MMA_M, MMA_N) accumulator of a m16n8 MMA -> ((4, 2), MMA_M, MMA_N / 2) A-operand layout."""
    lay = cute.logical_divide(acc_layout, (None, None, 2))
    return cute.make_layout(
        ((lay.shape[0], lay.shape[2][0]), lay.shape[1], lay.shape[2][1]),
        stride=((lay.stride[0], lay.stride[2][0]), lay.stride[1], lay.stride[2][1]),
    )


def _smem_atom_bf16_128():
    return cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_ordered_layout((8, 64), order=(1, 0))
    )


UW = 16


UCAP = 512


DKEY_WORDS = 2 * TMAX


DKEY_BASE = UCAP - DKEY_WORDS


if not (G2_GN <= DKEY_BASE and G2_GN <= 32 * DKEY_WORDS and 8 * 32 >= TM * 4):
    raise AssertionError()


TI_W = 8
KIDX = 768


HDN_ = H_ - HL_


DKEY_MIN = 4


HMASK_W = (H_ + 31) // 32


SRED_SLOTS = 10 + (HMASK_W - 1)


if not (H_ == 2 * HL_ and HDN_ == HL_):
    raise AssertionError("varhead: dense:list must be 1:1")


if not (HL_ < 32):
    raise AssertionError("varhead: the dense-live test shifts mask word 0 by HL_ (< 32)")


if not (1 <= HMASK_W <= 2):
    raise AssertionError("varhead: the tile live-head mask holds at most 64 heads")


if not (HMASK_W == 1 or TI_W >= 7):
    raise AssertionError("varhead: mask word 1 is stored in tile-info slot 6")


_vh_bit = lambda b: (1 << b) if b < 31 else -(1 << 31)  # noqa: E731


@cute.jit
def _warp_incl_scan(v: Int32, lane: Int32) -> Int32:
    for o in cutlass.range_constexpr(5):
        nb = cute.arch.shuffle_sync_up(v, offset=1 << o)
        if lane >= (1 << o):
            v = v + nb
    return v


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
    mGeo: cute.Tensor,
    mTB: cute.Tensor,
    mRB: cute.Tensor,
    N: Int32,
    NQT: Int32,
    far: Float32,
    pw: cutlass.Constexpr[int],
):
    """One CTA per (pack, 64-row tile), 8 warps x 8 rows."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    PW = pw
    b = bidx // NQT
    qt = bidx - b * NQT
    if const_expr(PW == 16):
        gxp, _, _ = cute.arch.grid_dim()
        npk = gxp // NQT
        qt = bidx // npk
        b = bidx - qt * npk
    r0 = qt * TM
    wid = tidx // 32
    lane = tidx % 32
    PT = 32 * pw
    RPW = TM // pw
    smem = cutlass.utils.SmemAllocator()
    sBits = smem.allocate_tensor(Int32, cute.make_layout(UW), byte_alignment=16)
    sPre = smem.allocate_tensor(Int32, cute.make_layout(UW), byte_alignment=16)
    sRowC = smem.allocate_tensor(Int32, cute.make_layout(TM), byte_alignment=16)
    sRed = smem.allocate_tensor(Int32, cute.make_layout(SRED_SLOTS * PW), byte_alignment=16)
    sHist = smem.allocate_tensor(Int32, cute.make_layout(PW * 32), byte_alignment=16)
    sJq = smem.allocate_tensor(Int16, cute.make_layout(TM * 128), byte_alignment=16)
    hist_w = cute.make_tensor(sHist.iterator + wid * 32, cute.make_layout(32))
    sDenseRow = cute.make_tensor(
        cute.recast_ptr(sHist.iterator, dtype=Float32), cute.make_layout((TM, 4), stride=(4, 1))
    )
    bN64 = Int64(b) * Int64(N)
    NW = (N + 31) // 32
    for it in cutlass.range((NW + PT - 1) // PT, unroll=1):
        w = it * PT + tidx
        if w < NW:
            sBits[w] = Int32(0)
    c0 = mParams[0]
    a0 = mParams[1]
    be0 = mParams[2]
    mm = mParams[3]
    ic1 = Float32(1.0) / mParams[4]
    am_b = cute.make_tensor(mAmask.iterator + bN64, cute.make_layout(N))
    sid_b = cute.make_tensor(mSid.iterator + bN64, cute.make_layout(N))
    dpre_n = cute.make_rmem_tensor(cute.make_layout(3), Float32)
    dpre_n.fill(far)
    i_first = r0 + wid * RPW
    if const_expr(PW == 16):
        i_first = r0 + wid
    if i_first < N:
        dist_first = cute.make_tensor(mDist.iterator + (bN64 + i_first) * C_, cute.make_layout(C_))
        for u in cutlass.range_constexpr(3):
            dpre_n[u] = dist_first[u * 32 + lane]
    k_am = Int32(0)
    k_sid = Int32(0)
    k_pos = cute.make_rmem_tensor(cute.make_layout(3), Float32)
    k_pos.fill(0.0)
    if tidx < N:
        k_am = am_b[tidx]
        k_sid = sid_b[tidx]
        if const_expr(HDN_ >= DKEY_MIN):
            for e in cutlass.range_constexpr(3):
                k_pos[e] = mPos[(bN64 + tidx) * 3 + e]
    rmask = Int32(0)
    rmask1 = Int32(0)
    sid_hash = Int32(0)
    if tidx < TM:
        i = r0 + tidx
        row_sid = Int32(0)
        row_valid = Int32(0)
        gv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        gv.fill(0.0)
        if i < N:
            ram = am_b[i]
            rsd = sid_b[i]
            if ram != 0:
                row_valid = Int32(1)
                row_sid = rsd
            hm_r = cute.make_tensor(mHm.iterator + (bN64 + i) * H_, cute.make_layout(H_))
            for q4 in cutlass.range_constexpr(H_ // 4):
                hv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                hv4.store(cute.make_tensor(hm_r.iterator + 4 * q4, cute.make_layout(4)).load())
                for e in cutlass.range_constexpr(4):
                    hh = 4 * q4 + e
                    if hv4[e] != Float32(0.0):
                        if const_expr(hh < 32):
                            rmask = rmask | Int32(_vh_bit(hh))
                        else:
                            rmask1 = rmask1 | Int32(_vh_bit(hh - 32))
            for e in cutlass.range_constexpr(3):
                gv[e] = mPos[(bN64 + i) * 3 + e] * ic1
            gv[3] = row_sid.bitcast(Float32) if row_valid != 0 else Int32(-1).bitcast(Float32)
            cute.make_tensor(
                mGeo.iterator + cute.assume((bN64 + i) * 4, divby=4), cute.make_layout(4)
            ).store(gv.load())
        dense_live = (rmask >> HL_) != Int32(0)
        if const_expr(HMASK_W > 1):
            dense_live = dense_live | (rmask1 != Int32(0))
        if (row_valid != 0) & dense_live:
            sid_hash = Int32(1) << (row_sid & Int32(31))
        if const_expr(HDN_ >= DKEY_MIN):
            for e in cutlass.range_constexpr(3):
                sDenseRow[tidx, e] = gv[e]
            sDenseRow[tidx, 3] = Float32(1.0) if (row_valid != 0) & dense_live else Float32(0.0)
            sRowC[tidx] = row_sid
    sid_hash = _warp_or_i32(sid_hash)
    rmask = _warp_or_i32(rmask)
    if const_expr(HMASK_W > 1):
        rmask1 = _warp_or_i32(rmask1)
    if lane == 0:
        sRed[PW + wid] = sid_hash
        sRed[2 * PW + wid] = rmask
        if const_expr(HMASK_W > 1):
            sRed[(SRED_SLOTS - 1) * PW + wid] = rmask1
    cute.arch.barrier()
    row_sid_hash = Int32(0)
    if lane == 0:
        row_sid_hash = sRed[PW]
        for w in cutlass.range_constexpr(1, PW):
            row_sid_hash = row_sid_hash | sRed[PW + w]
    row_sid_hash = cute.arch.shuffle_sync(row_sid_hash, 0)
    sid_chunk_mask = Int32(0)
    tile64 = Int64(b * NQT + qt)
    uc_r = cute.make_tensor(mUC.iterator + tile64 * UCAP, cute.make_layout(UCAP))
    for it in cutlass.range((N + PT - 1) // PT, unroll=1):
        j = it * PT + tidx
        key_sid = Int32(0)
        key_candidate = Boolean(False)
        dense_candidate = Boolean(False)
        if j < N:
            jam = k_am
            jsd = k_sid
            if it != 0:
                jam = am_b[j]
                jsd = sid_b[j]
            if jam != 0:
                key_sid = jsd
                key_candidate = (row_sid_hash & (Int32(1) << (key_sid & Int32(31)))) != Int32(0)
                if const_expr(HDN_ >= DKEY_MIN):
                    if key_candidate:
                        kx = k_pos[0] * ic1
                        ky = k_pos[1] * ic1
                        kz = k_pos[2] * ic1
                        if it != 0:
                            kx = mPos[(bN64 + j) * 3] * ic1
                            ky = mPos[(bN64 + j) * 3 + 1] * ic1
                            kz = mPos[(bN64 + j) * 3 + 2] * ic1
                        for rp in cutlass.range(TM // 2, unroll=1):
                            if not dense_candidate:
                                rr = 2 * rp
                                same0 = (sDenseRow[rr, 3] != Float32(0.0)) & (sRowC[rr] == key_sid)
                                same1 = (sDenseRow[rr + 1, 3] != Float32(0.0)) & (
                                    sRowC[rr + 1] == key_sid
                                )
                                dx0, dx1 = cute.arch.fma_packed_f32x2(
                                    (kx, kx),
                                    (Float32(-1.0), Float32(-1.0)),
                                    (sDenseRow[rr, 0], sDenseRow[rr + 1, 0]),
                                )
                                dy0, dy1 = cute.arch.fma_packed_f32x2(
                                    (ky, ky),
                                    (Float32(-1.0), Float32(-1.0)),
                                    (sDenseRow[rr, 1], sDenseRow[rr + 1, 1]),
                                )
                                dz0, dz1 = cute.arch.fma_packed_f32x2(
                                    (kz, kz),
                                    (Float32(-1.0), Float32(-1.0)),
                                    (sDenseRow[rr, 2], sDenseRow[rr + 1, 2]),
                                )
                                d20, d21 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
                                d20, d21 = cute.arch.fma_packed_f32x2(
                                    (dy0, dy1), (dy0, dy1), (d20, d21)
                                )
                                d20, d21 = cute.arch.fma_packed_f32x2(
                                    (dz0, dz1), (dz0, dz1), (d20, d21)
                                )
                                dense_candidate = (same0 & (d20 < Float32(1.0))) | (
                                    same1 & (d21 < Float32(1.0))
                                )
        hit = cute.arch.vote_ballot_sync(key_candidate)
        dense_hit = cute.arch.vote_ballot_sync(dense_candidate)
        if (lane == 0) & (hit != Int32(0)):
            sid_chunk_mask = sid_chunk_mask | (Int32(1) << (it * PW + wid))
        if const_expr(HDN_ >= DKEY_MIN):
            if lane == 0:
                word = it * PW + wid
                if word < DKEY_WORDS // 2:
                    uc_r[DKEY_BASE + 2 * word] = dense_hit.to(Int16)
                    uc_r[DKEY_BASE + 2 * word + 1] = (dense_hit >> Int32(16)).to(Int16)
    if lane == 0:
        sRed[wid] = sid_chunk_mask
    cute.arch.barrier()
    NSTR = C_ // 32
    for rr in cutlass.range(RPW, unroll=1):
        rl = wid * RPW + rr
        if const_expr(PW == 16):
            rl = wid + PW * rr
        i = r0 + rl
        if i < N:
            g64 = bN64 + i
            cnt = Int32(0)
            mono = Int32(1)
            prevj = Int32(-1)
            wj_r = cute.make_tensor(mWJ.iterator + g64 * C_, cute.make_layout(C_))
            wd_r = cute.make_tensor(
                mWD.iterator + cute.assume(g64 * (C_ * 4), divby=4),
                cute.make_layout((4, C_), stride=(1, 4)),
            )
            wx_r = cute.make_tensor(mWX.iterator + g64 * C_, cute.make_layout(C_))
            dist_r = cute.make_tensor(mDist.iterator + g64 * C_, cute.make_layout(C_))
            col_r = cute.make_tensor(mCol.iterator + g64 * C_, cute.make_layout(C_))
            disp_r = cute.make_tensor(mDisp.iterator + g64 * (C_ * 3), cute.make_layout(C_ * 3))
            dpre = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            dnx = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            cpre = cute.make_rmem_tensor(cute.make_layout(3), Int32)
            rpre = cute.make_rmem_tensor(cute.make_layout((4, 3), stride=(1, 4)), Float32)
            for u in cutlass.range_constexpr(3):
                dpre[u] = dpre_n[u]
            row_step = Int32(1)
            if const_expr(PW == 16):
                row_step = Int32(PW)
            if (rr + 1 < RPW) & (i + row_step < N):
                dist_nr = cute.make_tensor(
                    mDist.iterator + (g64 + row_step) * C_, cute.make_layout(C_)
                )
                for u in cutlass.range_constexpr(3):
                    dpre_n[u] = dist_nr[u * 32 + lane]
            for u in cutlass.range_constexpr(3):
                cpre[u] = Int32(0)
                for e in cutlass.range_constexpr(3):
                    rpre[e, u] = Float32(0.0)
                if dpre[u] < far:
                    cpre[u] = col_r[u * 32 + lane]
                    for e in cutlass.range_constexpr(3):
                        rpre[e, u] = disp_r[(u * 32 + lane) * 3 + e]
            for u in cutlass.range_constexpr(3):
                dnx[u] = far
                if const_expr(3 + u < NSTR):
                    dnx[u] = dist_r[(3 + u) * 32 + lane]
            if am_b[i] != 0:
                go = Int32(1)
                ch = Int32(0)
                while (go != 0) & (ch < NSTR):
                    for u in cutlass.range_constexpr(3):
                        if (go != 0) & (ch < NSTR):
                            d = dpre[u]
                            cc = cpre[u]
                            rv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            for e in cutlass.range_constexpr(3):
                                rv4[e] = rpre[e, u]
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
                            if inw:
                                wj_r[pos] = jl.to(Int16)
                                if pos < 128:
                                    sJq[rl * 128 + pos] = jl.to(Int16)
                                rv4[3] = d
                                wd_r[None, pos].store(rv4.load())
                                wx_r[pos] = mm * (Float32(1.0) - env)
                                cute.arch.atomic_or(
                                    sBits.iterator + (jl >> 5), Int32(1) << (jl & Int32(31))
                                )
                            cnt = cnt + cute.arch.popc(wb)
                            ch = ch + 1
                    if (go != 0) & (ch < NSTR):
                        for u in cutlass.range_constexpr(3):
                            dpre[u] = dnx[u]
                            cpre[u] = Int32(0)
                            for e in cutlass.range_constexpr(3):
                                rpre[e, u] = Float32(0.0)
                            if dpre[u] < far:
                                cpre[u] = col_r[(ch + u) * 32 + lane]
                                for e in cutlass.range_constexpr(3):
                                    rpre[e, u] = disp_r[((ch + u) * 32 + lane) * 3 + e]
                        for u in cutlass.range_constexpr(3):
                            dnx[u] = far
                            if ch + 3 + u < NSTR:
                                dnx[u] = dist_r[(ch + 3 + u) * 32 + lane]
            if lane == 0:
                sRowC[rl] = cnt | (mono << 24)
    tmaskv = sRed[2 * PW]
    tmaskv1 = Int32(0)
    if const_expr(HMASK_W > 1):
        tmaskv1 = sRed[(SRED_SLOTS - 1) * PW]
    for w in cutlass.range_constexpr(1, PW):
        tmaskv = tmaskv | sRed[2 * PW + w]
        if const_expr(HMASK_W > 1):
            tmaskv1 = tmaskv1 | sRed[(SRED_SLOTS - 1) * PW + w]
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
    U = Int32(0)
    wsum = Int32(0)
    for w2 in cutlass.range_constexpr(PW):
        vv = sRed[5 * PW + w2]
        if Int32(w2) < wid:
            wsum = wsum + vv
        U = U + vv
    umode = U <= Int32(DKEY_BASE)
    run_ = wsum + incl - tot
    for e in cutlass.range(per, unroll=1):
        w = w0 + e
        if w < NW:
            sPre[w] = run_
            bits = sBits[w]
            if umode:
                for bt in cutlass.range_constexpr(32):
                    if ((bits >> bt) & Int32(1)) != Int32(0):
                        uc_r[run_ + cute.arch.popc(bits & Int32((1 << bt) - 1))] = (w * 32 + bt).to(
                            Int16
                        )
            run_ = run_ + cute.arch.popc(bits)
    if tidx == 0:
        ti = cute.make_tensor(mTI.iterator + tile64 * TI_W, cute.make_layout(TI_W))
        ti[0] = Int32(0)
        ti[1] = N - Int32(1)
        ti[2] = tmaskv
        ti[3] = U if umode else Int32(-1)
        ti[4] = Int32(0)
        ti[5] = N - Int32(1)
        if const_expr(HMASK_W > 1):
            ti[6] = tmaskv1
        sid_chunks = sRed[0]
        for w in cutlass.range_constexpr(1, PW):
            sid_chunks = sid_chunks | sRed[w]
        ti[7] = sid_chunks
    cute.arch.barrier()
    jqa = cute.make_rmem_tensor(cute.make_layout(RPW), Int32)
    jqb = cute.make_rmem_tensor(cute.make_layout(RPW), Int32)
    for rr in cutlass.range_constexpr(RPW):
        rl = wid * RPW + rr
        if const_expr(PW == 16):
            rl = wid + PW * rr
        i = r0 + rl
        jqa[rr] = Int32(0)
        jqb[rr] = Int32(0)
        if i < N:
            cnt = sRowC[rl] & Int32(0xFFFFF)
            if lane < cnt:
                jqa[rr] = sJq[rl * 128 + lane].to(Int32)
            if lane + 32 < cnt:
                jqb[rr] = sJq[rl * 128 + 32 + lane].to(Int32)
    for rr in cutlass.range_constexpr(RPW):
        rl = wid * RPW + rr
        if const_expr(PW == 16):
            rl = wid + PW * rr
        i = r0 + rl
        if i < N:
            g64 = bN64 + i
            rc = sRowC[rl]
            cnt = rc & Int32(0xFFFFF)
            mono = rc >> 24
            srt = Int32(0)
            if umode & (mono != 0):
                srt = Int32(1)
            wj_r = cute.make_tensor(mWJ.iterator + g64 * C_, cute.make_layout(C_))
            wu_r = cute.make_tensor(mWU.iterator + g64 * C_, cute.make_layout(C_))
            jq0 = jqa[rr]
            jq1 = jqb[rr]
            hist_w[lane] = Int32(0)
            cute.arch.sync_warp()
            for kb in cutlass.range((cnt + 31) // 32, unroll=1):
                k = kb * 32 + lane
                if k < cnt:
                    j = jq0
                    if kb == 1:
                        j = jq1
                    if (kb > 1) & (kb < 4):
                        j = sJq[rl * 128 + k].to(Int32)
                    if kb >= 4:
                        j = wj_r[k].to(Int32)
                    up = j
                    if umode:
                        wd_ = j >> 5
                        up = sPre[wd_] + cute.arch.popc(
                            sBits[wd_] & ((Int32(1) << (j & Int32(31))) - Int32(1))
                        )
                    wu_r[k] = up.to(Int16)
                    if srt != 0:
                        cute.arch.atomic_add(hist_w.iterator + (up // TN), Int32(1))
            cute.arch.sync_warp()
            hv = hist_w[lane]
            excl = _warp_incl_scan(hv, lane) - hv
            if srt != 0:
                to_r = cute.make_tensor(mTO.iterator + g64 * (TMAX + 1), cute.make_layout(TMAX + 1))
                to_r[lane] = excl.to(Int16)
                if lane == 0:
                    to_r[TMAX] = cnt.to(Int16)
            if lane == 0:
                mCnt[g64] = cnt | ((Int32(1) - srt) << 20) | ((Int32(1) - mono) << 21)
            cute.arch.sync_warp()
    cute.arch.griddepcontrol_wait()


@cute.jit
def _sel(c: Boolean, a: Float32, b: Float32) -> Float32:
    r = b
    if c:
        r = a
    return r


@cute.jit
def _gate_dot4(
    sGk: cute.Tensor, gqw: cute.Tensor, yp: cute.Tensor, shl: cute.Tensor, sl: Int32, j: Int32
):
    """Four independent head dots interleaved at channel-chunk granularity to expose FHFMA/FMA ILP."""
    acc = cute.make_rmem_tensor(cute.make_layout(G2_HP), Float32)
    px = cute.make_rmem_tensor(cute.make_layout(G2_HP), Float32)
    py = cute.make_rmem_tensor(cute.make_layout(G2_HP), Float32)
    acc.fill(0.0)
    kf = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    k16 = cute.recast_tensor(kf, cutlass.BFloat16)
    gf = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    g16 = cute.recast_tensor(gf, cutlass.BFloat16)
    sgk32 = cute.make_tensor(
        cute.recast_ptr(sGk.iterator, dtype=Int32),
        cute.make_layout((4, 8, G2_GN, G2_HP), stride=(1, 4, G2_HP * 32, 32)),
    )
    gqw32 = cute.make_tensor(
        cute.recast_ptr(gqw.iterator, dtype=Int32),
        cute.make_layout((4, 8, G2_HP), stride=(1, 4, 32)),
    )
    for qq in cutlass.range_constexpr(4):
        px.fill(0.0)
        py.fill(0.0)
        for h2 in cutlass.range_constexpr(2):
            q = 2 * qq + h2
            for hp in cutlass.range_constexpr(G2_HP):
                kf.store(sgk32[None, sl ^ Int32(q), j, hp].load())
                gf.store(gqw32[None, sl ^ Int32(q), hp].load())
                for e in cutlass.range_constexpr(4):
                    tl = cute.math.fma(g16[2 * e].to(Float32), k16[2 * e].to(Float32), Float32(0.0))
                    th = cute.math.fma(
                        g16[2 * e + 1].to(Float32), k16[2 * e + 1].to(Float32), Float32(0.0)
                    )
                    px[hp], py[hp] = cute.arch.fma_packed_f32x2(
                        (tl, th), (yp[8 * h2 + 2 * e], yp[8 * h2 + 2 * e + 1]), (px[hp], py[hp])
                    )
        for hp in cutlass.range_constexpr(G2_HP):
            acc[hp] = acc[hp] + shl[qq] * (px[hp] + py[hp])
    return acc[0], acc[1], acc[2], acc[3]


@cute.kernel
def _gate2_smem_kernel(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    gk_atom: cute.CopyAtom,
    gk_tma: cute.Tensor,
    sGk_layout: cute.Layout,
    mCnt: cute.Tensor,
    mWJ: cute.Tensor,
    mWD: cute.Tensor,
    mWX: cute.Tensor,
    mWLW: cute.Tensor,
    mWLP: cute.Tensor,
    mHm: cute.Tensor,
    mParams: cute.Tensor,
    N: Int32,
    grs: Int32,
    gdef: Int32,
    shell_w: Float32,
    gq_sP: Int64,
    gq_sN: Int64,
    gq_sH: Int64,
    gk_sP: Int64,
    gk_sN: Int64,
    gk_sH: Int64,
    use_tma: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    hg, bx, _ = cute.arch.block_idx()
    b = bx // grs
    rs = bx - b * grs
    h0 = hg * G2_HP
    wid = tidx // 32
    lane = tidx % 32
    sr = lane // 8
    sl = lane % 8
    bf16 = cutlass.BFloat16
    smem = cutlass.utils.SmemAllocator()
    sGk = smem.allocate_tensor(bf16, sGk_layout, byte_alignment=128)
    sGq = smem.allocate_tensor(
        bf16, cute.make_layout(2 * G2_WARPS * 4 * G2_HP * NB_), byte_alignment=128
    )
    sHist = smem.allocate_tensor(Int32, cute.make_layout(GBK), byte_alignment=16)
    sOrd = smem.allocate_tensor(Int32, cute.make_layout(GST_N), byte_alignment=16)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(GST_N), byte_alignment=16)
    sAct = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)
    sDL = smem.allocate_tensor(Int32, cute.make_layout(G2_WARPS), byte_alignment=16)
    sGkBar = smem.allocate_tensor(Int64, cute.make_layout(1), byte_alignment=8)
    bN64 = Int64(b * N)
    cnt_b = cute.make_tensor(mCnt.iterator + bN64, cute.make_layout(N))
    gGk = cute.local_tile(gk_tma, (G2_TMA_ROWS, G2_HP, NB_), (None, hg, 0, b))
    tSs, tGg = cpasync.tma_partition(
        gk_atom, 0, cute.make_layout(1), cute.group_modes(sGk, 0, 3), cute.group_modes(gGk, 0, 3)
    )
    if tidx < GBK:
        sHist[tidx] = Int32(0)
    if const_expr(use_tma):
        if wid == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(sGkBar.iterator, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if wid == 0:
            tx_bytes = Int32(G2_TMA_ROWS * G2_HP * NB_ * 2)
            if N > Int32(G2_TMA_ROWS):
                tx_bytes = tx_bytes + Int32(G2_TMA_ROWS * G2_HP * NB_ * 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(sGkBar.iterator, tx_bytes)
            cute.copy(gk_atom, tGg[(None, 0)], tSs[(None, 0)], tma_bar_ptr=sGkBar.iterator)
            if N > Int32(G2_TMA_ROWS):
                cute.copy(gk_atom, tGg[(None, 1)], tSs[(None, 1)], tma_bar_ptr=sGkBar.iterator)
    atom_g = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), bf16, num_bits_per_copy=128
    )
    nrc = N * (NB_ // 8)
    if rs >= gdef:
        nrc = Int32(0)
    if const_expr(use_tma):
        nrc = Int32(0)
    hp_copy = wid % G2_HP
    wr_copy = wid // G2_HP
    for it in cutlass.range((nrc + G2_COPY_THREADS - 1) // G2_COPY_THREADS, unroll=2):
        rem = it * G2_COPY_THREADS + wr_copy * 32 + lane
        if rem < nrc:
            jr = rem // (NB_ // 8)
            q = rem - jr * (NB_ // 8)
            off = Int64(b) * gk_sP + Int64(h0 + hp_copy) * gk_sH + Int64(jr) * gk_sN + Int64(q * 8)
            src = cute.make_tensor(mGk.iterator + cute.assume(off, divby=8), cute.make_layout(8))
            dst = cute.make_tensor(
                sGk.iterator + cute.assume((jr * G2_HP + hp_copy) * NB_ + q * 8, divby=8),
                cute.make_layout(8),
            )
            cute.copy(atom_g, src, dst)
    ge = gdef
    if grs != gdef:
        dl = Int32(0)
        for it in cutlass.range((N + G2_THREADS - 1) // G2_THREADS, unroll=1):
            ir = it * G2_THREADS + tidx
            if ir < N:
                if mHm[(bN64 + ir) * H_ + HL_] != Float32(0.0):
                    dl = Int32(1)
        anyd = cute.arch.vote_any_sync(dl != Int32(0))
        if lane == 0:
            sDL[wid] = Int32(1) if anyd else Int32(0)
        cute.arch.barrier()
        dsum = Int32(0)
        for w in cutlass.range_constexpr(G2_WARPS):
            dsum = dsum | sDL[w]
        if dsum == Int32(0):
            ge = grs
    if rs < ge:
        nrc = N * (NB_ // 8)
        if rs < gdef:
            nrc = Int32(0)
        for it in cutlass.range((nrc + G2_COPY_THREADS - 1) // G2_COPY_THREADS, unroll=2):
            rem = it * G2_COPY_THREADS + wr_copy * 32 + lane
            if rem < nrc:
                jr = rem // (NB_ // 8)
                q = rem - jr * (NB_ // 8)
                off = (
                    Int64(b) * gk_sP
                    + Int64(h0 + hp_copy) * gk_sH
                    + Int64(jr) * gk_sN
                    + Int64(q * 8)
                )
                src = cute.make_tensor(
                    mGk.iterator + cute.assume(off, divby=8), cute.make_layout(8)
                )
                dst = cute.make_tensor(
                    sGk.iterator + cute.assume((jr * G2_HP + hp_copy) * NB_ + q * 8, divby=8),
                    cute.make_layout(8),
                )
                cute.copy(atom_g, src, dst)
        if const_expr(not use_tma):
            cute.arch.cp_async_commit_group()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nloc = (N - rs + ge - 1) // ge
        if rs >= ge:
            nloc = Int32(0)
        cute.arch.barrier()
        for it in cutlass.range((nloc + G2_THREADS - 1) // G2_THREADS, unroll=1):
            il = it * G2_THREADS + tidx
            if il < nloc:
                craw = cnt_b[rs + il * ge]
                packed = craw & Int32(1048575) | (craw >> 21 & Int32(1)) << 24
                sCnt[il] = packed
                ci = packed & Int32(1048575)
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
                if lane >= 1 << oo:
                    incl = incl + nb
            run_ = incl - tot
            for e in cutlass.range_constexpr(GBK // 32):
                sHist[lane * (GBK // 32) + e] = run_
                run_ = run_ + hv[e]
            if lane == 31:
                sAct[0] = incl
        cute.arch.barrier()
        for it in cutlass.range((nloc + G2_THREADS - 1) // G2_THREADS, unroll=1):
            il = it * G2_THREADS + tidx
            if il < nloc:
                ci = sCnt[il] & Int32(1048575)
                if ci > 0:
                    bk = Int32(GBK - 1) - cute.math.min(ci, Int32(GBK - 1))
                    pos = cute.arch.atomic_add(sHist.iterator + bk, Int32(1))
                    sOrd[pos] = il
        if const_expr(use_tma):
            cute.arch.mbarrier_wait(sGkBar.iterator, 0)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        cm_c0 = mParams[0]
        cm_dl = mParams[CM_DELTA_IDX]
        cm_hx = Int64(cute.size(mWX)) // Int64(2)
        cm_tw = hg == Int32(0)
        swap = sl & Int32(1) != Int32(0)
        cen = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for qq in cutlass.range_constexpr(4):
            cen[qq] = shell_w * (Float32(0.5) + (Int32(qq) ^ sl >> 1).to(Float32))
        nactive = sAct[0]
        ngl = (nactive + 3) // 4
        shl = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        ypt = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        lwv = cute.make_rmem_tensor(cute.make_layout(G2_HP), Float32)
        svv = cute.make_rmem_tensor(cute.make_layout(G2_HP), Float32)
        cwv = cute.make_rmem_tensor(cute.make_layout(G2_HP), Float32)
        ngg = (ngl + G2_WARPS - 1) // G2_WARPS
        pidx0 = wid * 4 + sr
        ic0 = N - 1
        i_c = N
        cnt_c = Int32(0)
        nmono_c = Int32(0)
        if pidx0 < nactive:
            il0 = sOrd[pidx0]
            i0 = rs + il0 * ge
            i_c = i0
            cntv0 = sCnt[il0]
            cnt_c = cntv0 & Int32(1048575)
            nmono_c = cntv0 >> 24
            if i0 < N:
                ic0 = i0
        gi_c = bN64 + ic0
        jn = Int32(0)
        xn = Float32(0.0)
        rvn = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rvn.fill(0.0)
        if sl < cnt_c:
            jn = mWJ[gi_c * C_ + sl].to(Int32)
            xn = mWX[gi_c * C_ + sl]
            rvn.store(
                cute.make_tensor(
                    mWD.iterator + cute.assume(gi_c * (C_ * 4), divby=4),
                    cute.make_layout((4, C_), stride=(1, 4)),
                )[None, sl].load()
            )
        for hp in cutlass.range_constexpr(G2_HP):
            offq0 = Int64(b) * gq_sP + Int64(h0 + hp) * gq_sH + Int64(ic0) * gq_sN + Int64(sl * 8)
            srcq0 = cute.make_tensor(
                mGq.iterator + cute.assume(offq0, divby=8), cute.make_layout(8)
            )
            dstq0 = cute.make_tensor(
                sGq.iterator + cute.assume(((wid * 4 + sr) * G2_HP + hp) * NB_ + sl * 8, divby=8),
                cute.make_layout(8),
            )
            cute.copy(atom_g, srcq0, dstq0)
        cute.arch.cp_async_commit_group()
        for gg in cutlass.range(ngg, unroll=1):
            _wsn = wid
            if gg & Int32(1) != Int32(0):
                _wsn = Int32(G2_WARPS - 1) - wid
            i = i_c
            cnt = cnt_c
            nmono = nmono_c
            _ic = i if i < N else N - 1
            gi = gi_c
            npass = _warp_max_i32((cnt + 7) // 8)
            ggn = gg + 1
            wsn_n = wid
            if ggn & Int32(1) != Int32(0):
                wsn_n = Int32(G2_WARPS - 1) - wid
            pidx_n = (wsn_n + ggn * G2_WARPS) * 4 + sr
            ic_n = N - 1
            i_n2 = N
            cnt_n = Int32(0)
            nmono_n = Int32(0)
            if pidx_n < nactive:
                il_n = sOrd[pidx_n]
                i_n = rs + il_n * ge
                i_n2 = i_n
                cntv_n = sCnt[il_n]
                cnt_n = cntv_n & Int32(1048575)
                nmono_n = cntv_n >> 24
                if i_n < N:
                    ic_n = i_n
            if ggn < ngg:
                for hp in cutlass.range_constexpr(G2_HP):
                    offq_n = (
                        Int64(b) * gq_sP
                        + Int64(h0 + hp) * gq_sH
                        + Int64(ic_n) * gq_sN
                        + Int64(sl * 8)
                    )
                    srcq_n = cute.make_tensor(
                        mGq.iterator + cute.assume(offq_n, divby=8), cute.make_layout(8)
                    )
                    dstq_n = cute.make_tensor(
                        sGq.iterator
                        + cute.assume(
                            (((ggn & Int32(1)) * (G2_WARPS * 4) + wid * 4 + sr) * G2_HP + hp) * NB_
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
            gqw = cute.make_tensor(
                sGq.iterator
                + cute.assume(
                    ((gg & Int32(1)) * (G2_WARPS * 4) + wid * 4 + sr) * G2_HP * NB_, divby=NB_
                ),
                cute.make_layout((8, 8, G2_HP), stride=(1, 8, 64)),
            )
            wj_r = cute.make_tensor(mWJ.iterator + gi * C_, cute.make_layout(C_))
            wx_r = cute.make_tensor(mWX.iterator + gi * C_, cute.make_layout(C_))
            wd_r = cute.make_tensor(
                mWD.iterator + cute.assume(gi * (C_ * 4), divby=4),
                cute.make_layout((4, C_), stride=(1, 4)),
            )
            wxT_r = cute.make_tensor(mWX.iterator + (cm_hx + gi * C_), cute.make_layout(C_))
            cj = Int32(-1)
            cmT = Float32(0.0)
            for hp in cutlass.range_constexpr(G2_HP):
                cwv[hp] = Float32(0.0)
            for p in cutlass.range(npass, unroll=1):
                k = 8 * p + sl
                j = jn
                xlog = xn
                rv = rvn.load()
                if k + 8 < cnt:
                    jn = wj_r[k + 8].to(Int32)
                    xn = wx_r[k + 8]
                    rvn.store(wd_r[None, k + 8].load())
                tk = Float32(0.0)
                if k < cnt:
                    d = rv[3]
                    tk = cut_taper(d, cm_c0, cm_dl)[0]
                    rdd = cute.arch.rcp_approx(cute.math.max(d, Float32(1e-06)))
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
                        ypt[e] = _sel(swap, sh[8 + e], sh[e])
                        ypt[8 + e] = _sel(swap, sh[e], sh[8 + e])
                    for qq in cutlass.range_constexpr(4):
                        zr = (d - cen[qq]) * (Float32(2.0) / shell_w)
                        shl[qq] = cute.math.exp2(Float32(-0.5 * LOG2E) * zr * zr, fastmath=True)
                    a0, a1, a2, a3 = _gate_dot4(sGk, gqw, ypt, shl, sl, j)
                    sg0, sg1 = gate_soft2(a0, a1)
                    sg2, sg3 = gate_soft2(a2, a3)
                    lw0, lw1 = cute.arch.fma_packed_f32x2((sg0, sg1), (tk, tk), (xlog, xlog))
                    lw2, lw3 = cute.arch.fma_packed_f32x2((sg2, sg3), (tk, tk), (xlog, xlog))
                    lwv[0], lwv[1] = cute.arch.mul_packed_f32x2(
                        (lw0, lw1), (Float32(LOG2E), Float32(LOG2E))
                    )
                    lwv[2], lwv[3] = cute.arch.mul_packed_f32x2(
                        (lw2, lw3), (Float32(LOG2E), Float32(LOG2E))
                    )
                    if const_expr(not LW_IMG):
                        for hp in cutlass.range_constexpr(G2_HP):
                            mWLW[(gi * HL_ + h0 + hp) * C_ + k] = lwv[hp]
                    if const_expr(LW_IMG):
                        lw_dst = cute.make_tensor(
                            mWLW.iterator
                            + cute.assume((gi * HL_ + h0) * C_ + k * G2_HP, divby=G2_HP),
                            cute.make_layout(G2_HP),
                        )
                        lw_dst.store(lwv.load())
                jprev = cute.arch.shuffle_sync_up(j, offset=1)
                if sl == 0:
                    jprev = cj
                hd = Int32(1) if jprev != j else Int32(0)
                jnext = cute.arch.shuffle_sync_down(j, offset=1)
                jn0 = cute.arch.shuffle_sync(jn, lane // 8 * 8)
                if sl == 7:
                    jnext = jn0
                rend = (k == cnt - 1) | (jnext != j)
                pair_single = (k < cnt) & (hd != 0) & rend
                single = cute.arch.vote_all_sync((k >= cnt) | (hd != 0) & rend)
                if single:
                    if k < cnt:
                        for hp in cutlass.range_constexpr(G2_HP):
                            mWLP[(gi * HL_ + h0 + hp) * C_ + k] = lwv[hp] * Float32(LN2)
                        if cm_tw:
                            wxT_r[k] = tk
                    for hp in cutlass.range_constexpr(G2_HP):
                        cwv[hp] = Float32(0.0)
                    cmT = Float32(0.0)
                else:
                    if cm_tw:
                        tsc = tk
                        hdt = hd
                        for oo in cutlass.range_constexpr(3):
                            hdtp = cute.arch.shuffle_sync_up(hdt, offset=1 << oo)
                            tsp = cute.arch.shuffle_sync_up(tsc, offset=1 << oo)
                            if (sl >= 1 << oo) & (hdt == 0):
                                tsc = cute.arch.fmax(tsc, tsp)
                            if sl >= 1 << oo:
                                hdt = hdt | hdtp
                        if hdt == 0:
                            tsc = cute.arch.fmax(tsc, cmT)
                        cmT = cute.arch.shuffle_sync(tsc, lane // 8 * 8 + 7)
                        if k < cnt:
                            wxT_r[k] = tsc
                    for hp in cutlass.range_constexpr(G2_HP):
                        svv[hp] = Float32(0.0)
                        if (k < cnt) & (not pair_single):
                            svv[hp] = cute.math.exp2(lwv[hp], fastmath=True)
                    hs = hd
                    for oo in cutlass.range_constexpr(3):
                        hdp = cute.arch.shuffle_sync_up(hs, offset=1 << oo)
                        for hp in cutlass.range_constexpr(G2_HP):
                            svp = cute.arch.shuffle_sync_up(svv[hp], offset=1 << oo)
                            if (sl >= 1 << oo) & (hs == 0):
                                svv[hp] = svv[hp] + svp
                        if sl >= 1 << oo:
                            hs = hs | hdp
                    for hp in cutlass.range_constexpr(G2_HP):
                        if hs == 0:
                            svv[hp] = svv[hp] + cwv[hp]
                        if k < cnt:
                            lp = Float32(float("nan"))
                            if pair_single:
                                lp = lwv[hp]
                            elif rend:
                                lp = cute.math.log2(svv[hp], fastmath=True)
                            mWLP[(gi * HL_ + h0 + hp) * C_ + k] = lp * Float32(LN2)
                        cwv[hp] = cute.arch.shuffle_sync(svv[hp], lane // 8 * 8 + 7)
                cj = cute.arch.shuffle_sync(j, lane // 8 * 8 + 7)
            cute.arch.sync_warp()
            if nmono != 0:
                for kk in cutlass.range((cnt - sl + 7) // 8, unroll=1):
                    k = sl + 8 * kk
                    jk = wj_r[k].to(Int32)
                    first = Int32(1)
                    tsm = Float32(0.0)
                    for hp in cutlass.range_constexpr(G2_HP):
                        svv[hp] = Float32(0.0)
                    for k2 in cutlass.range(cnt, unroll=1):
                        if wj_r[k2].to(Int32) == jk:
                            if k2 < k:
                                first = Int32(0)
                            if cm_tw:
                                tsm = cute.arch.fmax(tsm, cut_taper(wd_r[3, k2], cm_c0, cm_dl)[0])
                            for hp in cutlass.range_constexpr(G2_HP):
                                lwo = (gi * HL_ + h0 + hp) * C_ + k2
                                if const_expr(LW_IMG):
                                    lwo = (gi * HL_ + h0) * C_ + k2 * G2_HP + hp
                                svv[hp] = svv[hp] + cute.math.exp2(
                                    mWLW[lwo].to(Float32), fastmath=True
                                )
                    for hp in cutlass.range_constexpr(G2_HP):
                        lp = Float32(float("nan"))
                        if first != 0:
                            lp = cute.math.log2(svv[hp], fastmath=True)
                        mWLP[(gi * HL_ + h0 + hp) * C_ + k] = lp * Float32(LN2)
                    if cm_tw:
                        wxT_r[k] = tsm
            i_c = i_n2
            cnt_c = cnt_n
            nmono_c = nmono_n
            gi_c = bN64 + ic_n
            jn = Int32(0)
            xn = Float32(0.0)
            rvn.fill(0.0)
            if (ggn < ngg) & (sl < cnt_c):
                jn = mWJ[gi_c * C_ + sl].to(Int32)
                xn = mWX[gi_c * C_ + sl]
                rvn.store(
                    cute.make_tensor(
                        mWD.iterator + cute.assume(gi_c * (C_ * 4), divby=4),
                        cute.make_layout((4, C_), stride=(1, 4)),
                    )[None, sl].load()
                )
    cute.arch.griddepcontrol_wait()


@cute.jit
def _dense_bias_smem2x2(
    pix: Float32,
    piy: Float32,
    piz: Float32,
    si: Float32,
    sWK: cute.Tensor,
    col: Int32,
    ha1: Float32,
    be1: Float32,
    m2: Float32,
    c1: Float32,
    dl: Float32,
):
    """_dense_bias2 of two key columns at once: the distance / envelope arithmetic in packed f32x2 (two columns per FMA-pipe instruction; the dense heads are issue-bound), branch-free selects, the same fast log2 / exp2 calls."""
    m1 = Float32(-1.0)
    kx = cute.make_tensor(sWK.iterator + cute.assume(col, divby=2), cute.make_layout(2)).load()
    dx0, dx1 = cute.arch.fma_packed_f32x2((kx[0], kx[1]), (m1, m1), (pix, pix))
    d20, d21 = cute.arch.mul_packed_f32x2((dx0, dx1), (dx0, dx1))
    ky = cute.make_tensor(sWK.iterator + cute.assume(TN + col, divby=2), cute.make_layout(2)).load()
    dy0, dy1 = cute.arch.fma_packed_f32x2((ky[0], ky[1]), (m1, m1), (piy, piy))
    d20, d21 = cute.arch.fma_packed_f32x2((dy0, dy1), (dy0, dy1), (d20, d21))
    kz = cute.make_tensor(
        sWK.iterator + cute.assume(2 * TN + col, divby=2), cute.make_layout(2)
    ).load()
    dz0, dz1 = cute.arch.fma_packed_f32x2((kz[0], kz[1]), (m1, m1), (piz, piz))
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
    hard = Float32(HARD)
    ninf = Float32(float("-inf"))
    b0 = w0 if en0 > Float32(0.0) else hard
    b1 = w1 if en1 > Float32(0.0) else hard
    ks = cute.make_tensor(
        sWK.iterator + cute.assume(3 * TN + col, divby=2), cute.make_layout(2)
    ).load()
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
    t0 = Float32(1.0)
    t1 = Float32(1.0)
    inner0 = (d20 <= Float32(0.25)) & (dl <= c1 * Float32(0.25))
    inner1 = (d21 <= Float32(0.25)) & (dl <= c1 * Float32(0.25))
    if not inner0:
        r0 = d20 * cute.math.rsqrt(d20, fastmath=True) if d20 > Float32(0.0) else Float32(0.0)
        t0 = cut_taper(r0 * c1, c1, dl)[0]
    if not inner1:
        r1 = d21 * cute.math.rsqrt(d21, fastmath=True) if d21 > Float32(0.0) else Float32(0.0)
        t1 = cut_taper(r1 * c1, c1, dl)[0]
    return b0, b1, t0, t1


def _monos(vx, vy, vz, cb):
    """19 monomials of the i -> j displacement v = -r (raw A), degree-3 block scaled by cb (reference order)."""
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


class _Attn:
    def __init__(self, dense_fixed: bool = False):
        self.dtype = cutlass.BFloat16
        self.dense_fixed = dense_fixed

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
        mGeo: cute.Tensor,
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
        P: Int32,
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
            sIdx: cute.struct.Align[cute.struct.MemRange[Int16, KIDX], 16]
            sTap: cute.struct.Align[cute.struct.MemRange[Float32, 4 * 16 * DEN_LD], 16]
            sJS: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, max(4 * JS_CAP * 32, 16)], 16]

        nqt = (N + TM - 1) // TM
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
            mGeo,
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
            nqt,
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
            sQ_layout,
            sKV_layout,
            tiled_mma,
            atom_cp,
            tcopy,
            tcopy32,
            Smem,
        ).launch(
            grid=[P, nqt, H_],
            block=[128, 1, 1],
            smem=Smem.size_in_bytes(),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=3,
        )

    @cute.jit
    def stage_idx(self, src: cute.Tensor, n: Int32, sIdx: cute.Tensor, tidx: Int32):
        for it in cutlass.range((n + 128 * IDX_U - 1) // (128 * IDX_U), unroll=1):
            v = cute.make_rmem_tensor(cute.make_layout(IDX_U), Int16)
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
        c8 = Int64(tidx % 16 * 8)
        rr = tidx // 16
        for m in cutlass.range_constexpr(cute.size(tXs.shape[1])):
            row = cute.math.min(row0 + rr + 8 * m, N - 1)
            if gat != 0:
                row = sIdx[cute.math.min(row0 + rr + 8 * m, ucnt - 1)].to(Int32)
            off = base + Int64(row) * rstride + c8
            src = cute.make_tensor(
                mX.iterator + cute.assume(off, divby=8),
                cute.make_layout(((8, 1), 1), stride=((1, 0), 0)),
            )
            cute.copy(atom_cp, src, tXs[None, m, None])

    @cute.jit
    def load_kv(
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
        tKs = thr_cp.partition_D(sK[None, None, stage])
        tVs = thr_cp.partition_D(sV[None, None, stage])
        c8 = Int64(tidx % 16 * 8)
        kb0 = kbase + c8
        vb0 = vbase + c8
        ks32 = k_sN
        vs32 = v_sN
        rr = tidx // 16
        for m in cutlass.range_constexpr(cute.size(tKs.shape[1])):
            row = cute.math.min(kb + rr + 8 * m, N - 1)
            if gat != 0:
                row = sIdx[cute.math.min(kb + rr + 8 * m, ucnt - 1)].to(Int32)
            offk = kb0 + Int64(row) * Int64(ks32)
            offv = vb0 + Int64(row) * Int64(vs32)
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
                pf_j[u] = wj_r[k].to(Int32)
                pf_w[u] = wlw_r[k]

    @cute.jit
    def early_taper(
        self,
        atom_t: cute.CopyAtom,
        lay_t: cute.Layout,
        pf_j: cute.Tensor,
        pf_w: cute.Tensor,
        wT_r: cute.Tensor,
        sTap: cute.Tensor,
        tap_row: Int32,
        kb: Int32,
        lo: Int32,
        hi: Int32,
        whalf: Int32,
    ):
        nlane = (hi - lo - whalf + 1) // 2
        for u in cutlass.range_constexpr(NPF):
            jj = pf_j[u] - kb
            if (Int32(u) < nlane) & (jj >= 0) & (jj < TN) & (pf_w[u] == pf_w[u]):
                cute.copy(
                    atom_t,
                    cute.make_tensor(wT_r.iterator + (lo + whalf + 2 * u), lay_t),
                    cute.make_tensor(sTap.iterator + (tap_row + jj), lay_t),
                )

    @cute.jit
    def load_geo(
        self,
        mGeo: cute.Tensor,
        sWS: cute.Tensor,
        bN64: Int64,
        i0: Int32,
        row0: Int32,
        nrow: Int32,
        N: Int32,
        tidx: Int32,
        gat: Int32,
        sIdx: cute.Tensor,
        ucnt: Int32,
    ):
        if tidx < nrow:
            li = i0 + tidx
            i = li
            if gat != 0:
                i = sIdx[cute.math.min(li, ucnt - 1)].to(Int32)
            ic = cute.math.min(i, N - 1)
            gi = bN64 + ic
            gv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gv.store(
                cute.make_tensor(
                    mGeo.iterator + cute.assume(gi * 4, divby=4), cute.make_layout(4)
                ).load()
            )
            valid = li < N
            if gat != 0:
                valid = li < ucnt
            if not valid:
                gv[3] = Int32(-1).bitcast(Float32)
            for e in cutlass.range_constexpr(4):
                sWS[row0 + tidx, e] = gv[e]

    @cute.jit
    def fetch_geo(
        self,
        mGeo: cute.Tensor,
        gv: cute.Tensor,
        bN64: Int64,
        i0: Int32,
        nrow: Int32,
        N: Int32,
        tidx: Int32,
    ):
        if tidx < nrow:
            i = i0 + tidx
            ic = cute.math.min(i, N - 1)
            gi = bN64 + ic
            gv.store(
                cute.make_tensor(
                    mGeo.iterator + cute.assume(gi * 4, divby=4), cute.make_layout(4)
                ).load()
            )
            if i >= N:
                gv[3] = Int32(-1).bitcast(Float32)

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
        mGeo: cute.Tensor,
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
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        atom_cp: cute.CopyAtom,
        tcopy: cute.TiledCopy,
        tcopy32: cute.TiledCopy,
        Smem: cutlass.Constexpr,
    ):
        _, _, hz = cute.arch.block_idx()
        hb = hz + HL_
        if hz >= H_ - HL_:
            hb = hz - (H_ - HL_)
        if const_expr(HL_ <= 8):
            cute.arch.griddepcontrol_launch_dependents()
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
        sTap = st.sTap.get_tensor(
            cute.make_layout((4, 16, DEN_LD), stride=(16 * DEN_LD, DEN_LD, 1))
        )
        sJS = st.sJS.get_tensor(cute.make_layout(max(4 * JS_CAP * 32, 16)))
        if hb < HL_:
            self.body(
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
                mGeo,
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
                sJS,
                True,
            )
        else:
            self.body(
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
                mGeo,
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
                sJS,
                False,
            )

    @cute.jit
    def body(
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
        mGeo: cute.Tensor,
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
        sJS: cute.Tensor,
        is_list: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        b, qt, hz = cute.arch.block_idx()
        h = hz + HL_
        if hz >= H_ - HL_:
            h = hz - (H_ - HL_)
        wid = tidx // 32
        lane = tidx % 32
        sWK = cute.make_tensor(sWS.iterator + TM * 4, cute.make_layout((TN, 4), stride=(1, TN)))
        r0 = qt * TM
        bN = b * N
        bN64 = Int64(bN)
        _BIG = Int32(1073741823)
        ti = cute.make_tensor(mTI.iterator + Int64(b * nqt_k + qt) * TI_W, cute.make_layout(TI_W))
        jlo = ti[0]
        jhi = ti[1]
        if const_expr(not is_list):
            jlo = ti[4]
            jhi = ti[5]
        if const_expr(HMASK_W == 1):
            anylive = ti[2] >> h & Int32(1)
        else:
            anylive = ti[2 + 4 * (h >> 5)] >> (h & Int32(31)) & Int32(1)
        jlo = jlo - jlo % TN
        ntiles = Int32(0)
        umode = Int32(0)
        ucnt = Int32(1)
        nidx = Int32(0)
        if const_expr(is_list):
            U = ti[3]
            if U >= 0:
                umode = Int32(1)
                jlo = Int32(0)
                ntiles = (U + TN - 1) // TN
                ucnt = cute.math.max(U, Int32(1))
                nidx = U
            elif jhi >= jlo:
                ntiles = (jhi - jlo + TN) // TN
        dc1 = mParams[4]
        ha1 = mParams[5] * Float32(0.5)
        be1 = mParams[6]
        m2 = mParams[7]
        cm_dl = mParams[CM_DELTA_IDX]
        cm_m = mParams[3]
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK[None, None, 0]))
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
        soft_anchor = Float32(10.0) + cute.arch.fmax(m2, Float32(0.0))
        for r in cutlass.range_constexpr(NR):
            row_max[r] = Float32(float("-inf"))
            row_sum[r] = Float32(0.0)
        wrow = lane % 16
        whalf = lane // 16
        wi = r0 + wid * 16 + wrow
        wcnt = Int32(0)
        wsorted = Int32(1)
        if const_expr(is_list):
            if wi < N:
                cnt_b = cute.make_tensor(mCnt.iterator + bN64, cute.make_layout(N))
                wraw = cnt_b[wi]
                wcnt = wraw & Int32(1048575)
                if wraw & Int32(1 << 20) != Int32(0):
                    wsorted = Int32(0)
        wgi = bN64 + wi
        to_r = cute.make_tensor(mTO.iterator + wgi * (TMAX + 1), cute.make_layout(TMAX + 1))
        wj_r = cute.make_tensor(mWJ.iterator + wgi * C_, cute.make_layout(C_))
        wlp_r = cute.make_tensor(
            mWLP.iterator + wgi * (C_ * HL_) + Int64(h) * C_, cute.make_layout(C_)
        )
        wsc_r = cute.make_tensor(
            mWLP.iterator + wgi * (C_ * HL_) + Int64(h) * C_, cute.make_layout(C_)
        )
        wT_r = cute.make_tensor(mWSC.iterator + wgi * C_, cute.make_layout(C_))
        atom_t = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
            Float32,
            num_bits_per_copy=32,
        )
        lay_t = cute.make_layout(((1, 1), 1), stride=((1, 0), 0))
        tap_row = wid * (16 * DEN_LD) + wrow * DEN_LD
        scale2 = scale
        hard2 = Float32(HARD)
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
                if (wsorted != 0) & (wcnt > 0) & (ntiles > 0):
                    ta0 = jlo // TN
                    cur_lo = to_r[ta0].to(Int32)
                    cur_hi = to_r[ta0 + 1].to(Int32)
                    if ntiles > 1:
                        nx_hi = to_r[ta0 + 2].to(Int32)
            if const_expr(is_list):
                uc_r = cute.make_tensor(
                    mUC.iterator + Int64(b * nqt_k + qt) * UCAP, cute.make_layout(UCAP)
                )
                self.stage_idx(uc_r, nidx, sIdx, tidx)
            else:
                if const_expr(HDN_ >= DKEY_MIN):
                    uc_r = cute.make_tensor(
                        mUC.iterator + Int64(b * nqt_k + qt) * UCAP, cute.make_layout(UCAP)
                    )
                    if wid == 0:
                        word = lane
                        bits = Int32(0)
                        if word < (N + 31) // 32:
                            bits = (uc_r[DKEY_BASE + 2 * word].to(Int32) & Int32(0xFFFF)) | (
                                uc_r[DKEY_BASE + 2 * word + 1].to(Int32) << Int32(16)
                            )
                        nbit = cute.arch.popc(bits)
                        incl = _warp_incl_scan(nbit, lane)
                        base = incl - nbit
                        for bt in cutlass.range_constexpr(32):
                            if ((bits >> bt) & Int32(1)) != Int32(0):
                                off = base + cute.arch.popc(bits & Int32((1 << bt) - 1))
                                sIdx[off] = (word * 32 + bt).to(Int16)
                        if lane == 31:
                            sCol[0] = incl.to(Float32)
            cute.arch.barrier()
            if const_expr(not is_list):
                if const_expr(HDN_ >= DKEY_MIN):
                    nkeys = sCol[0].to(Int32)
                    umode = Int32(1)
                    jlo = Int32(0)
                    ucnt = cute.math.max(nkeys, Int32(1))
                    ntiles = (nkeys + TN - 1) // TN
            self.load_rows(
                atom_cp, mQ, qbase, q_sN, r0, N, thr_cp.partition_D(sQ), tidx, Int32(0), sIdx, ucnt
            )
            cute.arch.cp_async_commit_group()
            if ntiles > 0:
                kb0 = jlo
                self.load_kv(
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
                    N,
                    tidx,
                    umode,
                    sIdx,
                    ucnt,
                )
                if const_expr(not is_list):
                    self.load_geo(
                        mGeo, sWS, bN64, r0, Int32(0), Int32(TM), N, tidx, Int32(0), sIdx, ucnt
                    )
                    self.load_geo(
                        mGeo, sWK, bN64, kb0, Int32(0), Int32(TN), N, tidx, umode, sIdx, ucnt
                    )
            cute.arch.cp_async_commit_group()
            if const_expr(is_list):
                cute.arch.griddepcontrol_wait()
                if wcnt > Int32(2 * NPF):
                    nl32 = (wcnt + 31) // 32
                    for ln in cutlass.range((nl32 - whalf + 1) // 2, unroll=1):
                        e32 = Int64(whalf + 2 * ln) * Int64(32)
                        prims.prefetch_l2(
                            mWLP.iterator.raw_ptr() + (wgi * (C_ * HL_) + Int64(h) * C_ + e32)
                        )
                        prims.prefetch_l2(mWSC.iterator.raw_ptr() + (wgi * C_ + e32))
                    nl64 = (wcnt + 63) // 64
                    for ln in cutlass.range((nl64 - whalf + 1) // 2, unroll=1):
                        prims.prefetch_l2(
                            mWJ.iterator.raw_ptr() + (wgi * C_ + Int64(whalf + 2 * ln) * Int64(64))
                        )
            pf_j = cute.make_rmem_tensor(cute.make_layout(NPF), Int32)
            pf_w = cute.make_rmem_tensor(cute.make_layout(NPF), Float32)
            pf_j2 = cute.make_rmem_tensor(cute.make_layout(NPF), Int32)
            if const_expr(is_list):
                self.prefetch(pf_j, pf_w, wj_r, wlp_r, cur_lo + whalf, cur_hi)
                if ntiles > 0:
                    self.early_taper(
                        atom_t, lay_t, pf_j, pf_w, wT_r, sTap, tap_row, jlo, cur_lo, cur_hi, whalf
                    )
            for t in cutlass.range(ntiles, unroll=1):
                stage = t % 2
                kb = jlo + t * TN
                kbn = kb + TN
                sWKc = cute.make_tensor(
                    sWK.iterator + stage * (4 * TN), cute.make_layout((TN, 4), stride=(1, TN))
                )
                sWKn = cute.make_tensor(
                    sWK.iterator + (1 - stage) * (4 * TN), cute.make_layout((TN, 4), stride=(1, TN))
                )
                nrem = Int32(0)
                if const_expr(is_list):
                    nrem = cute.math.max((cur_hi - cur_lo - whalf + 1) // 2 - NPF, Int32(0))
                    hv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    hv4.fill(hard2)
                    for q in cutlass.range_constexpr(16 * TN // 128):
                        e = (lane + 32 * q) * 4
                        hrow = cute.make_tensor(
                            sDen.iterator
                            + cute.assume(wid * 16 * DEN_LD + e // TN * DEN_LD + e % TN, divby=4),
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
                    if t + 1 < ntiles:
                        nlo = cur_hi
                        if wsorted == 0:
                            nlo = Int32(0)
                        self.prefetch(pf_j2, pf_w, wj_r, wlp_r, nlo + whalf, nx_hi)
                    for mb in cutlass.range((nrem + NB8 - 1) // NB8, unroll=1):
                        bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                        bw = cute.make_rmem_tensor(cute.make_layout(NB8), Float32)
                        for u in cutlass.range_constexpr(NB8):
                            k = cute.math.min(cur_lo + whalf + 2 * (NPF + NB8 * mb + u), cur_hi - 1)
                            bj[u] = wj_r[k].to(Int32)
                            bw[u] = wlp_r[k]
                        for u in cutlass.range_constexpr(NB8):
                            k = cur_lo + whalf + 2 * (NPF + NB8 * mb + u)
                            jj = bj[u] - kb
                            lp = bw[u]
                            inr = (jj >= 0) & (jj < TN)
                            ok = (k < cur_hi) & inr & (lp == lp)
                            jjs = jj if ok else Int32(TN + whalf)
                            sDen[wid, wrow, jjs] = lp
                            if ok:
                                cute.copy(
                                    atom_t,
                                    cute.make_tensor(wT_r.iterator + k, lay_t),
                                    cute.make_tensor(sTap.iterator + (tap_row + jj), lay_t),
                                )
                            oi = NB8 * mb + u
                            if oi < JS_CAP:
                                jjw = jj if inr else Int32(TN + whalf)
                                sJS[(wid * JS_CAP + oi) * 32 + lane] = jjw.to(cutlass.Int8)
                    cute.arch.cp_async_commit_group()
                    cute.arch.sync_warp()
                if const_expr(is_list):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                if t + 1 < ntiles:
                    self.load_kv(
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
                        N,
                        tidx,
                        umode,
                        sIdx,
                        ucnt,
                    )
                    if const_expr(not is_list):
                        self.load_geo(
                            mGeo, sWKn, bN64, kbn, Int32(0), Int32(TN), N, tidx, umode, sIdx, ucnt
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
                    for kk_qk in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                        cute.copy(s_thr_Q, tSsQ[None, None, kk_qk], tSrQ_v[None, None, kk_qk])
                        cute.copy(s_thr_K, tSsK_s[None, None, kk_qk], tSrK_v[None, None, kk_qk])
                        cute.gemm(
                            tiled_mma,
                            acc_S,
                            tSrQ[None, None, kk_qk],
                            tSrK[None, None, kk_qk],
                            acc_S,
                        )
                acc_S_mn = _mn_view(acc_S)
                if const_expr(is_list):
                    if act != 0:
                        for r_cp in cutlass.range_constexpr(NR):
                            for c_cp in cutlass.range_constexpr(NCS // 2):
                                a0_cp, a1_cp = cute.arch.mul_packed_f32x2(
                                    (acc_S_mn[r_cp, 2 * c_cp], acc_S_mn[r_cp, 2 * c_cp + 1]),
                                    (scale2, scale2),
                                )
                                acc_S_mn[r_cp, 2 * c_cp] = cap_br(a0_cp)
                                acc_S_mn[r_cp, 2 * c_cp + 1] = cap_br(a1_cp)
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_warp()
                need = Int32(0)
                if act != 0:
                    for r_sx in cutlass.range_constexpr(NR):
                        row_sx = tScS[r_sx, 0][0]
                        lrow_sx = row_sx - wid * 16
                        mx_sx = ninf
                        rg_sx = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        if const_expr(not is_list):
                            rg_sx.store(
                                cute.make_tensor(
                                    sWS.iterator + cute.assume(row_sx * 4, divby=4),
                                    cute.make_layout(4),
                                ).load()
                            )
                        for c2_sx in cutlass.range_constexpr(NCS // 2):
                            col_sx = tScS[r_sx, 2 * c2_sx][1]
                            s2p_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            if const_expr(is_list):
                                s2p_sx[0] = acc_S_mn[r_sx, 2 * c2_sx]
                                s2p_sx[1] = acc_S_mn[r_sx, 2 * c2_sx + 1]
                            else:
                                s2p_sx[0], s2p_sx[1] = cute.arch.mul_packed_f32x2(
                                    (acc_S_mn[r_sx, 2 * c2_sx], acc_S_mn[r_sx, 2 * c2_sx + 1]),
                                    (scale2, scale2),
                                )
                            bv_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            tv_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            if const_expr(is_list):
                                bt_sx = cute.make_tensor(
                                    sDen.iterator
                                    + cute.assume(
                                        wid * 16 * DEN_LD + lrow_sx * DEN_LD + col_sx, divby=2
                                    ),
                                    cute.make_layout(2),
                                )
                                bv_sx.store(bt_sx.load())
                                tv_sx.store(
                                    cute.make_tensor(
                                        sTap.iterator
                                        + cute.assume(
                                            wid * 16 * DEN_LD + lrow_sx * DEN_LD + col_sx, divby=2
                                        ),
                                        cute.make_layout(2),
                                    ).load()
                                )
                            else:
                                bv_sx[0], bv_sx[1], tv_sx[0], tv_sx[1] = _dense_bias_smem2x2(
                                    rg_sx[0],
                                    rg_sx[1],
                                    rg_sx[2],
                                    rg_sx[3],
                                    sWKc,
                                    col_sx,
                                    ha1,
                                    be1,
                                    m2,
                                    dc1,
                                    cm_dl,
                                )
                            lg_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            sc_sx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            if const_expr(is_list):
                                zc0, zc1 = cute.arch.mul_packed_f32x2(
                                    (tv_sx[0], tv_sx[1]), (s2p_sx[0], s2p_sx[1])
                                )
                                bvf0 = cute.arch.fmax(bv_sx[0], cm_m)
                                bvf1 = cute.arch.fmax(bv_sx[1], cm_m)
                                dd0, dd1 = cute.arch.fma_packed_f32x2(
                                    (bv_sx[0], bv_sx[1]),
                                    (Float32(-1.0), Float32(-1.0)),
                                    (bvf0, bvf1),
                                )
                                sc_sx[0], sc_sx[1] = cute.arch.add_packed_f32x2(
                                    (zc0, zc1), (dd0, dd1)
                                )
                                lgl0, lgl1 = cute.arch.add_packed_f32x2((zc0, zc1), (bvf0, bvf1))
                                lgn0, lgn1 = cute.arch.add_packed_f32x2(
                                    (s2p_sx[0], s2p_sx[1]), (bv_sx[0], bv_sx[1])
                                )
                                lg_sx[0] = lgl0 if bv_sx[0] > hard2 else lgn0
                                lg_sx[1] = lgl1 if bv_sx[1] > hard2 else lgn1
                                bt_sx.store(sc_sx.load())
                            else:
                                for e2 in cutlass.range_constexpr(2):
                                    zc = tv_sx[e2] * cap_br(s2p_sx[e2])
                                    lg_sx[e2] = zc + bv_sx[e2]
                            lga_sx = lg_sx[0]
                            lgb_sx = lg_sx[1]
                            acc_S_mn[r_sx, 2 * c2_sx] = lga_sx
                            acc_S_mn[r_sx, 2 * c2_sx + 1] = lgb_sx
                            if const_expr(is_list or not self.dense_fixed):
                                mx_sx = cute.arch.fmax(mx_sx, cute.arch.fmax(lga_sx, lgb_sx))
                        m_use_sx = soft_anchor
                        alpha_sx = Float32(1.0)
                        if const_expr(is_list or not self.dense_fixed):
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
                                if row_sum[r_sx] > Float32(0.0):
                                    need = Int32(1)
                            row_max[r_sx] = m_new_sx
                            m_use_sx = m_new_sx
                            if m_new_sx == ninf:
                                m_use_sx = Float32(0.0)
                            alpha_sx = cute.math.exp(m_old_sx - m_use_sx, fastmath=True)
                            row_alpha[r_sx] = alpha_sx
                        psa_sx = Float32(0.0)
                        psb_sx = Float32(0.0)
                        nm_sx = -m_use_sx
                        for c2_sx in cutlass.range_constexpr(NCS // 2):
                            ta_sx, tb_sx = cute.arch.add_packed_f32x2(
                                (acc_S_mn[r_sx, 2 * c2_sx], acc_S_mn[r_sx, 2 * c2_sx + 1]),
                                (nm_sx, nm_sx),
                            )
                            pa_sx, pb_sx = cute.arch.exp_packed_f32x2((ta_sx, tb_sx))
                            psa_sx, psb_sx = cute.arch.add_packed_f32x2(
                                (psa_sx, psb_sx), (pa_sx, pb_sx)
                            )
                            acc_S_mn[r_sx, 2 * c2_sx] = pa_sx
                            acc_S_mn[r_sx, 2 * c2_sx + 1] = pb_sx
                        row_sum[r_sx] = row_sum[r_sx] * alpha_sx + (psa_sx + psb_sx)
                if const_expr(is_list or not self.dense_fixed):
                    if cute.arch.vote_any_sync(need != 0):
                        for r in cutlass.range_constexpr(NR):
                            for c2 in cutlass.range_constexpr(NCO // 2):
                                acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1] = (
                                    cute.arch.mul_packed_f32x2(
                                        (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]),
                                        (row_alpha[r], row_alpha[r]),
                                    )
                                )
                if act != 0:
                    rP_hi = cute.make_rmem_tensor_like(acc_S, self.dtype)
                    rP_lo = cute.make_rmem_tensor_like(acc_S, self.dtype)
                    rP_hi.store(acc_S.load().to(self.dtype))
                    for e_pv in cutlass.range_constexpr(cute.size(rP_hi)):
                        rP_lo[e_pv] = (acc_S[e_pv] - rP_hi[e_pv].to(Float32)).to(self.dtype)
                    tOrP_hi = cute.make_tensor(rP_hi.iterator, _frgA_layout(rP_hi.layout))
                    tOrP_lo = cute.make_tensor(rP_lo.iterator, _frgA_layout(rP_lo.layout))
                    tOsVt_s = tOsVt[None, None, None, stage]
                    for kk_pv in cutlass.range_constexpr(cute.size(tOrP_hi.shape[2])):
                        cute.copy(s_thr_V, tOsVt_s[None, None, kk_pv], tOrVt_v[None, None, kk_pv])
                        cute.gemm(
                            tiled_mma,
                            acc_O,
                            tOrP_hi[None, None, kk_pv],
                            tOrVt[None, None, kk_pv],
                            acc_O,
                        )
                        cute.gemm(
                            tiled_mma,
                            acc_O,
                            tOrP_lo[None, None, kk_pv],
                            tOrVt[None, None, kk_pv],
                            acc_O,
                        )
                if const_expr(is_list):
                    cute.arch.sync_warp()
                    nlane = (cur_hi - cur_lo - whalf + 1) // 2
                    for u in cutlass.range_constexpr(NPF):
                        jj = pf_j[u] - kb
                        if (Int32(u) < nlane) & (jj >= 0) & (jj < TN):
                            wsc_r[cur_lo + whalf + 2 * u] = sDen[wid, wrow, jj]
                    nb_all = (nrem + NB8 - 1) // NB8
                    nb_js = cute.math.min(nb_all, Int32(JS_CAP // NB8))
                    for mb in cutlass.range(nb_js, unroll=1):
                        for u in cutlass.range_constexpr(NB8):
                            k = cur_lo + whalf + 2 * (NPF + NB8 * mb + u)
                            jjw = sJS[(wid * JS_CAP + NB8 * mb + u) * 32 + lane].to(Int32)
                            ok = (k < cur_hi) & (jjw < TN)
                            s2v = sDen[wid, wrow, jjw]
                            if ok:
                                wsc_r[k] = s2v
                    for mb2 in cutlass.range(nb_all - nb_js, unroll=1):
                        mb = mb2 + nb_js
                        bj = cute.make_rmem_tensor(cute.make_layout(NB8), Int32)
                        for u in cutlass.range_constexpr(NB8):
                            k = cute.math.min(cur_lo + whalf + 2 * (NPF + NB8 * mb + u), cur_hi - 1)
                            bj[u] = wj_r[k].to(Int32)
                        for u in cutlass.range_constexpr(NB8):
                            k = cur_lo + whalf + 2 * (NPF + NB8 * mb + u)
                            jj = bj[u] - kb
                            ok = (k < cur_hi) & (jj >= 0) & (jj < TN)
                            jjs = jj if ok else Int32(TN + whalf)
                            s2v = sDen[wid, wrow, jjs]
                            if ok:
                                wsc_r[k] = s2v
                    cute.arch.sync_warp()
                    if t + 1 < ntiles:
                        if (wsorted != 0) & (wcnt > 0):
                            cur_lo = cur_hi
                            cur_hi = nx_hi
                            if t + 2 < ntiles:
                                nx_hi = to_r[kb // TN + 3].to(Int32)
                        for u in cutlass.range_constexpr(NPF):
                            pf_j[u] = pf_j2[u]
                        self.early_taper(
                            atom_t,
                            lay_t,
                            pf_j,
                            pf_w,
                            wT_r,
                            sTap,
                            tap_row,
                            kb + TN,
                            cur_lo,
                            cur_hi,
                            whalf,
                        )
            cute.arch.cp_async_wait_group(0)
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
            if const_expr(is_list):
                if b == Int32(0) and qt == Int32(0) and hz == Int32(H_ - HL_):
                    cute.arch.griddepcontrol_wait()
            zf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            zf.fill(0.0)
            zb = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
            zb.store(zf.load().to(cutlass.BFloat16))
            zi0 = r0 + wid * 16
            zoff32 = ((bN64 + zi0) * H_ + h) * DH_ + lane * 4
            zoff16 = Int64(b) * o_sP + Int64(zi0) * o_sN + Int64(h) * o_sH + lane * 4
            for rr in cutlass.range_constexpr(16):
                if zi0 + rr < N:
                    cute.copy(
                        st32,
                        zf,
                        cute.make_tensor(
                            mO32.iterator + cute.assume(zoff32, divby=4), cute.make_layout(4)
                        ),
                    )
                    cute.copy(
                        st16,
                        zb,
                        cute.make_tensor(
                            mO.iterator + cute.assume(zoff16, divby=4), cute.make_layout(4)
                        ),
                    )
                zoff32 = zoff32 + Int64(H_ * DH_)
                zoff16 = zoff16 + o_sN
            if tidx < TM:
                i = r0 + tidx
                if i < N:
                    lse_r = cute.make_tensor(
                        mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N)
                    )
                    lse_r[i] = Float32(0.0)
        else:
            hmv = cute.make_rmem_tensor(cute.make_layout(NR), Float32)
            for r in cutlass.range_constexpr(NR):
                i = r0 + tScS[r, 0][0]
                hmv[r] = Float32(0.0)
                if i < N:
                    hmv[r] = mHm[(bN64 + i) * H_ + h]
            cute.arch.barrier()
            for r in cutlass.range_constexpr(NR):
                row = tScS[r, 0][0]
                i = r0 + row
                lsum = row_sum[r]
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=1)
                lsum = lsum + cute.arch.shuffle_sync_bfly(lsum, offset=2)
                hm = hmv[r]
                lsq = lsum
                ok = (lsum > Float32(0.0)) & (hm != Float32(0.0))
                inv_l = Float32(0.0)
                lse = Float32(0.0)
                if ok:
                    inv_l = hm * cute.arch.rcp_approx(lsq)
                    lbase = (
                        row_max[r] if const_expr(is_list or not self.dense_fixed) else soft_anchor
                    )
                    lse = (lbase + cute.math.log(lsum, fastmath=True)) * hm
                for c2 in cutlass.range_constexpr(NCO // 2):
                    col = tOcO[r, 2 * c2][1]
                    ov = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ov[0], ov[1] = cute.arch.mul_packed_f32x2(
                        (acc_O_mn[r, 2 * c2], acc_O_mn[r, 2 * c2 + 1]), (inv_l, inv_l)
                    )
                    dst = cute.make_tensor(
                        sO.iterator + cute.assume(row * OLD + col, divby=2), cute.make_layout(2)
                    )
                    dst.store(ov.load())
                if i < N:
                    if lane % 4 == 0:
                        lse_r = cute.make_tensor(
                            mLSE.iterator + Int64(b * H_ + h) * N, cute.make_layout(N)
                        )
                        lse_r[i] = lse
            cute.arch.sync_warp()
            ei0 = r0 + wid * 16
            eoff32 = ((bN64 + ei0) * H_ + h) * DH_ + lane * 4
            eoff16 = Int64(b) * o_sP + Int64(ei0) * o_sN + Int64(h) * o_sH + lane * 4
            for rr in cutlass.range_constexpr(16):
                row = wid * 16 + rr
                if ei0 + rr < N:
                    srco = cute.make_tensor(
                        sO.iterator + cute.assume(row * OLD + lane * 4, divby=4),
                        cute.make_layout(4),
                    )
                    ov4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    ov4.store(srco.load())
                    ob4 = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
                    ob4.store(ov4.load().to(cutlass.BFloat16))
                    cute.copy(
                        st32,
                        ov4,
                        cute.make_tensor(
                            mO32.iterator + cute.assume(eoff32, divby=4), cute.make_layout(4)
                        ),
                    )
                    cute.copy(
                        st16,
                        ob4,
                        cute.make_tensor(
                            mO.iterator + cute.assume(eoff16, divby=4), cute.make_layout(4)
                        ),
                    )
                eoff32 = eoff32 + Int64(H_ * DH_)
                eoff16 = eoff16 + o_sN


DK_WARPS = 4


DA_LD = 40
DAT_LD = 24
DK_IMG = 32


D_HP = HL_ // 2


D_M = 16 * ((HL_ + 15) // 16)


D_PLANES = 2 if D_M <= 16 else 1


DA_PL = max(D_M * DA_LD, DK_IMG * DAT_LD)


if not (HL_ % 2 == 0 and HL_ <= 32):
    raise AssertionError("varhead: the D kernel needs an even HL_ <= 32 (one lane per list head)")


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
    tiled_mma: cute.TiledMma,
):
    """One warp per row (grid: row quads x packs)."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, b, _ = cute.arch.block_idx()
    wid = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sAall = smem.allocate_tensor(
        cutlass.Float16, cute.make_layout(DK_WARPS * D_PLANES * DA_PL), byte_alignment=16
    )
    sBall = smem.allocate_tensor(
        cutlass.Float16, cute.make_layout(DK_WARPS * D_PLANES * DK_IMG * 24), byte_alignment=16
    )
    sLall = smem.allocate_tensor(Float32, cute.make_layout(DK_WARPS * 2 * D_M), byte_alignment=16)
    sA = cute.make_tensor(
        sAall.iterator + cute.assume(wid * (D_PLANES * DA_PL), divby=8),
        cute.make_layout((D_M, DK_IMG), stride=(1, DAT_LD)),
    )
    sB = cute.make_tensor(
        sBall.iterator + cute.assume(wid * (D_PLANES * DK_IMG * 24), divby=8),
        cute.make_layout((24, DK_IMG), stride=(1, 24)),
    )
    sAl = cute.make_tensor(
        sA.iterator + (D_PLANES - 1) * DA_PL, cute.make_layout((D_M, DK_IMG), stride=(1, DAT_LD))
    )
    sBl = cute.make_tensor(
        sB.iterator + (D_PLANES - 1) * DK_IMG * 24, cute.make_layout((24, DK_IMG), stride=(1, 24))
    )
    sL = cute.make_tensor(sLall.iterator + wid * (2 * D_M), cute.make_layout(D_M))
    thr_mma = tiled_mma.get_slice(lane)
    tCsA = thr_mma.partition_A(sA)
    tCsB = thr_mma.partition_B(sB)
    _tCsAl = thr_mma.partition_A(sAl)
    _tCsBl = thr_mma.partition_B(sBl)
    tCrA = thr_mma.make_fragment_A(tCsA)
    tCrB = thr_mma.make_fragment_B(tCsB)
    ldsm_a = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.Float16
    )
    ldsm_b = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), cutlass.Float16
    )
    s_thr_A = cute.make_tiled_copy_A(ldsm_a, tiled_mma).get_slice(lane)
    s_thr_B = cute.make_tiled_copy_B(ldsm_b, tiled_mma).get_slice(lane)
    tLsA = s_thr_A.partition_S(sA)
    tLsAl = s_thr_A.partition_S(sAl)
    tLsB = s_thr_B.partition_S(sB)
    tLsBl = s_thr_B.partition_S(sBl)
    tCrA_v = s_thr_A.retile(tCrA)
    tCrB_v = s_thr_B.retile(tCrB)
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((D_M, 24)), Float32)
    acc.fill(0.0)
    tCcC = thr_mma.partition_C(cute.make_identity_tensor((D_M, 24)))
    for e in cutlass.range_constexpr(((D_M - HL_) * DK_IMG + 31) // 32):
        idx = e * 32 + lane
        if idx < (D_M - HL_) * DK_IMG:
            sA[HL_ + idx // DK_IMG, idx % DK_IMG] = cutlass.Float16(0.0)
            if const_expr(D_PLANES == 2):
                sAl[HL_ + idx // DK_IMG, idx % DK_IMG] = cutlass.Float16(0.0)
    cute.arch.griddepcontrol_wait()
    i = bx * DK_WARPS + wid
    if i < N:
        gi = b * N + i
        g64 = Int64(gi)
        wd_r = cute.make_tensor(
            mWD.iterator + cute.assume(g64 * (C_ * 4), divby=4),
            cute.make_layout((4, C_), stride=(1, 4)),
        )
        craw = mCnt[gi]
        hraw = Float32(0.0)
        lraw = Float32(0.0)
        if lane < HL_:
            hraw = mHm[g64 * H_ + lane]
            lraw = mLSE[(Int64(b) * H_ + lane) * Int64(N) + i]
        cnt = craw & Int32(1048575)
        ninf = Float32(float("-inf"))
        rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rv.fill(0.0)
        z2c = cute.make_rmem_tensor(cute.make_layout(HL_), Float32)
        z2c.fill(ninf)
        if lane < cnt:
            rv.store(wd_r[None, lane].load())
            for h in cutlass.range_constexpr(HL_):
                z2c[h] = mWSC[(g64 * HL_ + h) * C_ + lane]
            if const_expr(LW_IMG):
                for q4 in cutlass.range_constexpr(HL_ // 4):
                    lw4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    lw4.store(
                        cute.make_tensor(
                            mWLW.iterator
                            + cute.assume((g64 * HL_ + 4 * q4) * C_ + lane * 4, divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
                    for ep in cutlass.range_constexpr(2):
                        h0 = 4 * q4 + 2 * ep
                        h1 = h0 + 1
                        z2c[h0], z2c[h1] = cute.arch.fma_packed_f32x2(
                            (lw4[2 * ep].to(Float32), lw4[2 * ep + 1].to(Float32)),
                            (Float32(LN2), Float32(LN2)),
                            (z2c[h0], z2c[h1]),
                        )
            else:
                for pp in cutlass.range_constexpr(HL_ // 2):
                    h0 = 2 * pp
                    h1 = h0 + 1
                    z2c[h0], z2c[h1] = cute.arch.fma_packed_f32x2(
                        (
                            mWLW[(g64 * HL_ + h0) * C_ + lane].to(Float32),
                            mWLW[(g64 * HL_ + h1) * C_ + lane].to(Float32),
                        ),
                        (Float32(LN2), Float32(LN2)),
                        (z2c[h0], z2c[h1]),
                    )
        lv = ninf
        if hraw != Float32(0.0):
            lv = -lraw
        if lane < D_M:
            sL[lane] = lv
        live = cute.arch.vote_any_sync(hraw != Float32(0.0))
        cute.arch.sync_warp()
        lvr = cute.make_rmem_tensor(cute.make_layout(HL_), Float32)
        for q4 in cutlass.range_constexpr(HL_ // 4):
            cute.make_tensor(lvr.iterator + 4 * q4, cute.make_layout(4)).store(
                cute.make_tensor(sL.iterator + 4 * q4, cute.make_layout(4)).load()
            )
        nks = Int32(0)
        if live:
            nks = (cnt + DK_IMG - 1) // DK_IMG
        for ks in cutlass.range(nks, unroll=1):
            k = ks * DK_IMG + lane
            if ks > 0:
                if k < cnt:
                    rv.store(wd_r[None, k].load())
                    for h in cutlass.range_constexpr(HL_):
                        z2c[h] = mWSC[(g64 * HL_ + h) * C_ + k]
                    if const_expr(LW_IMG):
                        for q4 in cutlass.range_constexpr(HL_ // 4):
                            lw4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            lw4.store(
                                cute.make_tensor(
                                    mWLW.iterator
                                    + cute.assume((g64 * HL_ + 4 * q4) * C_ + k * 4, divby=4),
                                    cute.make_layout(4),
                                ).load()
                            )
                            for ep in cutlass.range_constexpr(2):
                                h0 = 4 * q4 + 2 * ep
                                h1 = h0 + 1
                                z2c[h0], z2c[h1] = cute.arch.fma_packed_f32x2(
                                    (lw4[2 * ep].to(Float32), lw4[2 * ep + 1].to(Float32)),
                                    (Float32(LN2), Float32(LN2)),
                                    (z2c[h0], z2c[h1]),
                                )
                    else:
                        for pp in cutlass.range_constexpr(HL_ // 2):
                            h0 = 2 * pp
                            h1 = h0 + 1
                            z2c[h0], z2c[h1] = cute.arch.fma_packed_f32x2(
                                (
                                    mWLW[(g64 * HL_ + h0) * C_ + k].to(Float32),
                                    mWLW[(g64 * HL_ + h1) * C_ + k].to(Float32),
                                ),
                                (Float32(LN2), Float32(LN2)),
                                (z2c[h0], z2c[h1]),
                            )
                else:
                    rv.fill(0.0)
                    z2c.fill(ninf)
            fv = _monos(-rv[0], -rv[1], -rv[2], cubic)
            pv = cute.make_rmem_tensor(cute.make_layout(HL_), Float32)
            for pp in cutlass.range_constexpr(HL_ // 2):
                h0 = 2 * pp
                h1 = 2 * pp + 1
                e0, e1 = cute.arch.add_packed_f32x2((z2c[h0], z2c[h1]), (lvr[h0], lvr[h1]))
                p0, p1 = cute.arch.exp_packed_f32x2((e0, e1))
                pv[h0] = p0
                pv[h1] = p1
            if const_expr(D_PLANES == 2):
                mh = cute.make_rmem_tensor(cute.make_layout(24), cutlass.Float16)
                mh.fill(0.0)
                for c in cutlass.range_constexpr(NCH_):
                    mh[c] = fv[c].to(cutlass.Float16)
                cute.make_tensor(
                    sB.iterator + cute.assume(lane * 24, divby=8), cute.make_layout(24)
                ).store(mh.load())
                for c in cutlass.range_constexpr(NCH_):
                    mh[c] = (fv[c] - mh[c].to(Float32)).to(cutlass.Float16)
                cute.make_tensor(
                    sBl.iterator + cute.assume(lane * 24, divby=8), cute.make_layout(24)
                ).store(mh.load())
                ah = cute.make_rmem_tensor(cute.make_layout(HL_), cutlass.Float16)
                al = cute.make_rmem_tensor(cute.make_layout(HL_), cutlass.Float16)
                for h in cutlass.range_constexpr(HL_):
                    a16 = pv[h].to(cutlass.Float16)
                    ah[h] = a16
                    al[h] = (pv[h] - a16.to(Float32)).to(cutlass.Float16)
                cute.make_tensor(
                    sA.iterator + cute.assume(lane * DAT_LD, divby=8), cute.make_layout(HL_)
                ).store(ah.load())
                cute.make_tensor(
                    sAl.iterator + cute.assume(lane * DAT_LD, divby=8), cute.make_layout(HL_)
                ).store(al.load())
                cute.arch.sync_warp()
                cute.copy(s_thr_A, tLsA, tCrA_v)
                cute.copy(s_thr_B, tLsB, tCrB_v)
                cute.gemm(tiled_mma, acc, tCrA, tCrB, acc)
                cute.copy(s_thr_B, tLsBl, tCrB_v)
                cute.gemm(tiled_mma, acc, tCrA, tCrB, acc)
                cute.copy(s_thr_A, tLsAl, tCrA_v)
                cute.copy(s_thr_B, tLsB, tCrB_v)
                cute.gemm(tiled_mma, acc, tCrA, tCrB, acc)
                cute.arch.sync_warp()
            else:
                for ph in cutlass.range_constexpr(3):
                    mh = cute.make_rmem_tensor(cute.make_layout(24), cutlass.Float16)
                    mh.fill(0.0)
                    for c in cutlass.range_constexpr(NCH_):
                        mc = fv[c].to(cutlass.Float16)
                        if const_expr(ph == 1):
                            mc = (fv[c] - mc.to(Float32)).to(cutlass.Float16)
                        mh[c] = mc
                    mdst = cute.make_tensor(
                        sB.iterator + cute.assume(lane * 24, divby=8), cute.make_layout(24)
                    )
                    mdst.store(mh.load())
                    for h in cutlass.range_constexpr(HL_):
                        a16 = pv[h].to(cutlass.Float16)
                        if const_expr(ph == 2):
                            a16 = (pv[h] - a16.to(Float32)).to(cutlass.Float16)
                        sA[h, lane] = a16
                    cute.arch.sync_warp()
                    tCrA.store(tCsA.load())
                    tCrB.store(tCsB.load())
                    cute.gemm(tiled_mma, acc, tCrA, tCrB, acc)
                    cute.arch.sync_warp()
        d_r = cute.make_tensor(
            mD.iterator + cute.assume(g64 * (HL_ * CD_), divby=8),
            cute.make_layout((HL_, CD_), stride=(CD_, 1)),
        )
        for e2 in cutlass.range_constexpr(cute.size(acc) // 2):
            mm = tCcC[2 * e2][0]
            nn = tCcC[2 * e2][1]
            if mm < HL_:
                dv = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                dv[0] = acc[2 * e2]
                dv[1] = acc[2 * e2 + 1]
                cute.make_tensor(
                    d_r.iterator + cute.assume(mm * CD_ + nn, divby=2), cute.make_layout(2)
                ).store(dv.load())
    cute.arch.griddepcontrol_wait()


_vh_al = lambda off, a: -(-off // a) * a  # noqa: E731


_vh_seq = (  # noqa: E731
    lambda items, off=0: off
    if not items
    else _vh_seq(items[1:], _vh_al(off, items[0][1]) + items[0][0])
)  # noqa: E731


_VH_SMEM_LIMIT = 232448


_VH_SM_SMEM = 233472


_VH_PREP_PW_MAX = 32


_VH_SMEM_BYTES = {
    "_prep_kernel": _vh_seq(
        [
            (UW * 4, 16),
            (UW * 4, 16),
            (TM * 4, 16),
            (SRED_SLOTS * _VH_PREP_PW_MAX * 4, 16),
            (_VH_PREP_PW_MAX * 32 * 4, 16),
            (TM * 128 * 2, 16),
        ]
    ),
    "_gate2_smem_kernel": _vh_seq(
        [
            (G2_HP * G2_GN * NB_ * 2, 128),
            (2 * G2_WARPS * 4 * G2_HP * NB_ * 2, 128),
            (GBK * 4, 16),
            (GST_N * 4, 16),
            (GST_N * 4, 16),
            (4, 16),
            (G2_WARPS * 4, 16),
            (8, 8),
        ]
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
                (KIDX * 2, 16),
                (4 * 16 * DEN_LD * 4, 16),
            ]
        ),
        1024,
    ),
    "_dpair_kernel": _vh_seq(
        [
            (DK_WARPS * D_PLANES * DA_PL * 2, 16),
            (DK_WARPS * D_PLANES * DK_IMG * 24 * 2, 16),
            (DK_WARPS * 2 * D_M * 4, 16),
        ]
    ),
}


_VH_MIN_BLOCKS = {"_gate2_smem_kernel": 1, "_Attn.kernel": 3, "_dpair_kernel": 6}


if not ((not LW_IMG) or HL_ % G2_HP == 0):
    raise AssertionError("quad-major logweight records use complete four-head pieces")


if not (all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values())):
    raise AssertionError(f"varhead: smem over budget {_VH_SMEM_BYTES}")


if not (all(n * (_VH_SMEM_BYTES[k] + 1024) <= _VH_SM_SMEM for k, n in _VH_MIN_BLOCKS.items())):
    raise AssertionError("varhead: a kernel's CTAs-per-SM residency no longer fits")


_cache = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(dtype, (cute.sym_int(),), stride=(1,), assumed_align=align)


def _compile_all():
    if "k" in _cache:
        return _cache["k"]
    f32, i16, i32, bf16 = (Float32, Int16, Int32, cutlass.BFloat16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    I64 = Int64(1)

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
        mGeo,
        mTB,
        mRB,
        N: Int32,
        P: Int32,
        far: Float32,
        stream,
        pw: cutlass.Constexpr[int],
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
            mGeo,
            mTB,
            mRB,
            N,
            nqt,
            far,
            pw,
        ).launch(grid=[P * nqt, 1, 1], block=[32 * pw, 1, 1], stream=stream)

    @cute.jit
    def gate2_host(
        mGq,
        mGk,
        mCnt,
        mWJ,
        mWD,
        mWX,
        mWLW,
        mWLP,
        mHm,
        mParams,
        N: Int32,
        P: Int32,
        grs: Int32,
        gdef: Int32,
        shell_w: Float32,
        gq_sP: Int64,
        gq_sN: Int64,
        gq_sH: Int64,
        gk_sP: Int64,
        gk_sN: Int64,
        gk_sH: Int64,
        use_tma: cutlass.Constexpr[bool],
        stream,
    ):
        gk_nhdp = cute.make_tensor(
            mGk.iterator, cute.make_layout((N, HL_, NB_, P), stride=(gk_sN, gk_sH, 1, gk_sP))
        )
        sGk_layout = cute.make_layout(
            (G2_TMA_ROWS, G2_HP, NB_, 2), stride=(G2_HP * NB_, NB_, 1, G2_TMA_ROWS * G2_HP * NB_)
        )
        gk_atom, gk_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gk_nhdp, sGk_layout, (G2_TMA_ROWS, G2_HP, NB_)
        )
        _gate2_smem_kernel(
            mGq,
            mGk,
            gk_atom,
            gk_tma,
            sGk_layout,
            mCnt,
            mWJ,
            mWD,
            mWX,
            mWLW,
            mWLP,
            mHm,
            mParams,
            N,
            grs,
            gdef,
            shell_w,
            gq_sP,
            gq_sN,
            gq_sH,
            gk_sP,
            gk_sN,
            gk_sH,
            use_tma,
        ).launch(
            grid=[G2_GROUPS, P * grs, 1],
            block=[G2_THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
            use_pdl=True,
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
        P: Int32,
        cubic: Float32,
        stream,
        minb: cutlass.Constexpr[int],
    ):
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, Float32, (16, 8, 16)), (1, 1, 1)
        )
        pn = P * N
        _dpair_kernel(mCnt, mWD, mWLW, mWSC, mLSE, mHm, mD, N, pn, cubic, tiled_mma).launch(
            grid=[(N + DK_WARPS - 1) // DK_WARPS, P, 1],
            block=[32 * DK_WARPS, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=minb,
        )

    k1 = {
        pw: cute.compile(
            prep_host,
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i16),
            _fake1d(i16),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i16),
            _fake1d(i16),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Float32(1.0),
            stream,
            pw,
            options="--enable-tvm-ffi",
        )
        for pw in (8, 16, 32)
    }
    k3 = {
        large: cute.compile(
            _Attn(dense_fixed=large or H_ > 8),
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i16),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i16),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i32),
            _fake1d(i16),
            _fake1d(i32),
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(bf16),
            _fake1d(f32),
            _fake1d(f32),
            Float32(1.0),
            Float32(1.0),
            Int32(1),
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
            stream,
            options="--enable-tvm-ffi",
        )
        for large in (False, True)
    }
    _cache["k2h"] = {
        use_tma: cute.compile(
            gate2_host,
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(i32),
            _fake1d(i16),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(1.0),
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            use_tma,
            stream,
            options="--enable-tvm-ffi",
        )
        for use_tma in (False, True)
    }
    _cache["k4"] = {
        mb: cute.compile(
            dpair_host,
            _fake1d(i32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            Int32(1),
            Int32(1),
            Float32(1.0),
            stream,
            mb,
            options="--enable-tvm-ffi",
        )
        for mb in ((5,) if HL_ >= 12 else (7,))
    }
    _cache["k"] = (k1, k3)
    return _cache["k"]


def _nsm(dev):
    key = ("nsm", dev.index)
    if key not in _cache:
        _cache[key] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _cache[key]


def _gate2_splits(P, dev):
    """Paired-head CTAs need half the head grid; round up row splits to keep both CTA slots per SM occupied."""
    nsm = _nsm(dev)
    blocks_per_split = P * G2_GROUPS
    if ((G2_GROUPS < 3) and (10 * blocks_per_split >= 7 * nsm)) or (
        (G2_GROUPS >= 3) and (5 * blocks_per_split >= 4 * nsm)
    ):
        return 1
    if (G2_GROUPS > 1) and (3 * blocks_per_split >= nsm) and (5 * blocks_per_split < 2 * nsm):
        return 3
    if 3 * blocks_per_split >= nsm:
        return 2
    if 5 * blocks_per_split == nsm:
        return 3
    if 50 * blocks_per_split >= 9 * nsm:
        return 5
    if 6 * blocks_per_split >= nsm:
        return 4
    if 20 * blocks_per_split >= 3 * nsm:
        return 6
    return max(1, min(8, (nsm + blocks_per_split - 1) // blocks_per_split))


def _strided_view(t, name):
    """1-D VIEW (no copy) spanning every logical element of a strided tensor; the kernels index it with the tensor's own strides."""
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
    o,
    o32,
    D,
    lse,
):
    smooth_only_check()
    P, H, N, Dh = q.shape
    if not (
        H == H_
        and Dh == DH_
        and (nbr_dist.shape[2] == C_)
        and (gq.shape[2] == HL_)
        and (gq.shape[3] == NB_)
    ):
        raise AssertionError()
    if N > G2_GN:
        raise ValueError(
            f"N = {N}: this training-shape class serves N <= {G2_GN} (larger N runs opt_tile / lt_large)"
        )
    for t, nm in ((q, "q"), (k, "k"), (v, "v"), (gq, "gq"), (gk, "gk"), (o, "o")):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{nm}: expected bf16, got {t.dtype}")
    k1, k3 = _compile_all()
    dev = q.device
    f32, i16, i32 = (torch.float32, torch.int16, torch.int32)
    PN = P * N
    NQT = (N + TM - 1) // TM
    T = (N + 127) // 128
    TCW = int(tile_cols.shape[1]) if tile_cols.dim() == 2 else 0
    if (
        tuple(tile_rowptr.shape) != (P, T + 1)
        or tile_cols.dim() != 2
        or int(tile_cols.shape[0]) != P
        or TCW < T * T
    ):
        raise ValueError(
            "tile CSR: expected (P, T + 1) and at least T * T columns with T = ceil(N / 128)"
        )
    lc = float(list_cutoff)
    sw = lc / 4.0
    qv, kv, vv = (_strided_view(q, "q"), _strided_view(k, "k"), _strided_view(v, "v"))
    gqv, gkv = (_strided_view(gq, "gq"), _strided_view(gk, "gk"))
    ov = _strided_view(o, "o")
    disp = _flat(nbr_disp, "nbr_disp", f32)
    dist = _flat(nbr_dist, "nbr_dist", f32)
    col = _flat(nbr_col, "nbr_col", i32)
    posf = _flat(pos, "pos", f32)
    am = _flat(amask, "amask", i32)
    sd = _flat(sid, "sid", i32)
    prm = (
        _flat(params, "params", f32)
        if params.numel() == 16
        else cm_params_tail(_flat(params, "params", f32))
    )
    hm = _flat(head_mask, "head_mask", f32)
    rpf = _flat(tile_rowptr, "tile_rowptr", i32)
    tcf = _flat(tile_cols, "tile_cols", i32)
    o32f = _flat(o32, "o32", f32)
    Df = _flat(D, "D", f32)
    lsef = _flat(lse, "lse", f32)
    cnt = torch.empty(PN, dtype=i32, device=dev)
    wj = torch.empty(PN * C_, dtype=i16, device=dev)
    wu = torch.empty(PN * C_, dtype=i16, device=dev)
    wx = torch.empty(2 * PN * C_, dtype=f32, device=dev)
    wd = torch.empty(PN * C_ * 4, dtype=f32, device=dev)
    to = torch.empty(PN * (TMAX + 1), dtype=i16, device=dev)
    uc = torch.empty(P * NQT * UCAP, dtype=i16, device=dev)
    tinfo = torch.empty(P * NQT * TI_W, dtype=i32, device=dev)
    geo = torch.empty(PN * 4, dtype=f32, device=dev)
    wlw = torch.empty(PN * C_ * HL_, dtype=torch.float32, device=dev)
    wlp = torch.empty(PN * C_ * HL_, dtype=f32, device=dev)
    wsc = wx[PN * C_ :]
    tbb = torch.empty(P * ((N + 31) // 32) * 8, dtype=f32, device=dev)
    rbb = torch.empty(P * NQT * 8, dtype=f32, device=dev)
    prep_tiles = P * NQT
    nsm = _nsm(dev)
    prep_warps = 8 if prep_tiles >= 4 * nsm else 32 if prep_tiles < nsm else 16
    k1[prep_warps](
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
        geo,
        tbb,
        rbb,
        N,
        P,
        2.0 * lc,
    )
    gqs, gks = (gq.stride(), gk.stride())
    gdef0 = _gate2_splits(P, dev)
    gate_blocks = P * G2_GROUPS
    gmax = 2 if gdef0 == 1 and gate_blocks < nsm and 4 * gate_blocks < 5 * nsm else gdef0
    if G2_GROUPS == 1 and gdef0 == 2:
        gmax = 4
    reduced = HL_ >= 12 and gdef0 >= 5
    gdef = max(1, gdef0 // 2) if (HL_ >= 12 and gdef0 < 5) else gdef0
    if reduced:
        one_wave = (
            (nsm + gate_blocks - 1) // gate_blocks if 4 * gate_blocks >= nsm else nsm // gate_blocks
        )
        gdef = gmax = max(1, min(8, one_wave))
    if G2_GROUPS == 1 and gate_blocks < nsm and 3 * gate_blocks >= nsm:
        gdef = gmax = 3
    elif HL_ < 12:
        gdef = gmax
    if G2_GROUPS == 2 and gdef == gmax == 1 and gate_blocks <= nsm:
        gdef = gmax = 2
    use_tma = gmax == gdef
    _cache["k2h"][use_tma](
        gqv,
        gkv,
        cnt,
        wj,
        wd,
        wx,
        wlw,
        wlp,
        hm,
        prm,
        N,
        P,
        gmax,
        gdef,
        sw,
        gqs[0],
        gqs[1],
        gqs[2],
        gks[0],
        gks[1],
        gks[2],
    )
    qs, ks, vs, os_ = (q.stride(), k.stride(), v.stride(), o.stride())
    if max(ks[2], vs[2]) >= 2**31:
        raise ValueError(
            "k / v: atom-row strides must be < 2^31 elements (32-bit row-offset products)"
        )
    large_attn = P * NQT * H > 3 * nsm
    k3[large_attn](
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
        geo,
        prm,
        tinfo,
        uc,
        rpf,
        tcf,
        tbb,
        rbb,
        ov,
        o32f,
        lsef,
        float(scale),
        float(dv_cubic_scale),
        N,
        P,
        TCW,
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
    )
    dmb = 5 if HL_ >= 12 else 7
    _cache["k4"][dmb](cnt, wd, wlw, wlp, lsef, hm, Df, N, P, float(dv_cubic_scale))
