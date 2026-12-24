# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
_MINBLK = True
import functools as _vh_functools  # noqa: E402
import hashlib as _vh_hashlib  # noqa: E402
import importlib.util as _vh_ilu  # noqa: E402
import os as _vh_os  # noqa: E402
import sys as _vh_sys  # noqa: E402
import threading as _vh_threading  # noqa: E402

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import cutlass.utils.blackwell_helpers as sm100_utils  # noqa: E402
import torch  # noqa: E402
from cutlass import BFloat16, Float32, Int32, Int64  # noqa: E402
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05, warp  # noqa: E402
from cutlass.experimental import primitives as prims  # noqa: E402
from win_dense_overlap import dense_cast_body  # noqa: E402

VARHEAD_DH = 128
VARHEAD_HL_MIN = 4
VARHEAD_HL_MAX = 16


def varhead_check(H, HL, DH=VARHEAD_DH):
    H, HL, DH = (int(H), int(HL), int(DH))
    if DH != VARHEAD_DH:
        raise ValueError(f"varhead: head dim must be {VARHEAD_DH}, got DH={DH}")
    if H != 2 * HL:
        raise ValueError(f"varhead: dense:list must be 1:1 (H == 2*HL), got H={H}, HL={HL}")
    if HL % 4 != 0 or not VARHEAD_HL_MIN <= HL <= VARHEAD_HL_MAX:
        raise ValueError(
            f"varhead: HL must be a multiple of 4 in [{VARHEAD_HL_MIN}, {VARHEAD_HL_MAX}] for {_vh_os.path.basename(__file__)}, got HL={HL}"
        )
    return (H, HL)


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
CS_ = int(globals().get("_SLOT_CAP", 1024))
CB_ = 1024


def _km(nw):
    return min(nw * 32, CS_)


CD_ = 24
NB_ = 64
NCHAN = 19
HARD = -10000.0
CLAMP = 10.0
RAD_CLAMP_SOFT_KNEE = 9.0  # the soft-clamp knee (checked against gate_clamp.KNEE at load)
_GC_A = 9.0
_GC_W = 1.0
_GC_K = -2.0 * 1.4426950408889634 / _GC_W


@cute.jit
def gate_soft(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
    y = Float32(_GC_A) + Float32(_GC_W) * (
        (Float32(1.0) - e) * cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
    )
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(_GC_A) else ys


@cute.jit
def gate_soft_w(x):
    y = x
    if cute.arch.vote_any_sync(cute.arch.fmax(x, -x) > Float32(_GC_A)):
        y = gate_soft(x)
    return y


ATTN_CUTOFF_SMOOTH = True
CM_DELTA_IDX = 8
# the compile-time taper width: set on this module copy by the bundle entry (``kernel._bundle``, one copy per value); 0.5 for a plain import
CM_DELTA = float(globals().get("_CM_DELTA", 0.5))
if not (CM_DELTA > 0.0):
    raise AssertionError("attn_cutoff_delta must be > 0")
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = -2.0 * 1.4426950408889634 / _CM_W
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
TILE = 64
NTHR = 256
DQ_ROWS = 128
GATE_PF = 0 if HL_ == 4 else 1
GATE_W = 1
GZ_F = 256
GQ_RS = 36
GZ_G = 256
PRE_MINB = 3
GATE_IPS = max(1, 32 // (2 * HL_))
GATE_MINB = 16
GATE_GROUPS = True
GATE_SPLIT = False
GATE_SPLIT_CAP = 8
if not (H_ <= 32):
    raise AssertionError(
        "compact_dual: per-row head bits are one Int32 / one warp ballot (prep lane < H_)"
    )
if not (2 * HL_ <= 32):
    raise AssertionError("compact_dual: k_gate maps lane = 2 * list head + channel half")
if not (HL_ % 2 == 0):
    raise AssertionError("compact_dual: list_bwd_body lane parity hsel owns heads 2 k + hsel")
if not (HL_ * NB_ % 128 == 0):
    raise AssertionError("compact_dual: k_gate zeroes a dgk row in 128-float warp chunks")
if not (CS_ > 0 and HL_ * NB_ % GZ_G == 0 and (GZ_G <= GZ_F)):
    raise AssertionError()
if not (H_ % 8 == 0 and (HL_ + 7) // 8 * 8 <= H_):
    raise AssertionError("compact_dual: stream_body warp-per-head loads (8 warps)")
if not (H_ - HL_ == HL_):
    raise AssertionError(
        "compact_dual: dposw planes are indexed by dense head h - HL_ but sized HL_ (1:1)"
    )
_ATTN_SPLIT = True
_LB_OCC4 = True
_LB_RING_NOGEOM = True
_RSPLIT_OVERRIDE = None
_LF2_SPLIT = True
_LF2_ROWS = 3072
LF_PARTS = 3
_GSPLIT_OVERRIDE = None
_ASPL_HI = 1
_ASPL_D6_P = 1
_LB_SRING_ALL = False
_LB_TAIL_FIRST = True
_LB_OCC4_ROWS = 3072


@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


@cute.jit
def envelope(d: Float32, c: Float32, a: Float32, b: Float32):
    x = d / c
    inside = x < Float32(1.0)
    xs = x if inside else Float32(0.5)
    xpos = xs > Float32(0.0)
    l2x = cute.math.log2(xs if xpos else Float32(1.0), approx=True)
    t = cute.math.exp2(a * l2x, approx=True) if xpos else Float32(0.0)
    inner = Float32(1.0) - t
    ipos = inner > Float32(0.0)
    l2i = cute.math.log2(inner if ipos else Float32(1.0), approx=True)
    env = cute.math.exp2(b * l2i, approx=True) if ipos else Float32(0.0)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True) if ipos else Float32(0.0)
    dc = b * ipm1 * a * t / c
    da = -b * ipm1 * t * (l2x * Float32(LN2))
    db = env * (l2i * Float32(LN2))
    z = Float32(0.0)
    return (env if inside else z, dc if inside else z, da if inside else z, db if inside else z)


@cute.jit
def envelope_terms(d2: Float32, rc: Float32, l2rc: Float32, a: Float32, b: Float32):
    d2z = d2 > Float32(1e-12)
    inside = d2 * (rc * rc) < Float32(1.0)
    l2x = Float32(0.5) * cute.math.log2(d2 if d2z else Float32(1.0), approx=True) + l2rc
    t = cute.math.exp2(a * l2x, approx=True) if d2z else Float32(0.0)
    inner = Float32(1.0) - t
    ipos = inner > Float32(0.0)
    l2i = cute.math.log2(inner if ipos else Float32(1.0), approx=True)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True) if ipos else Float32(0.0)
    env = ipm1 * inner
    tim = t * ipm1
    z = Float32(0.0)
    ok = inside and d2z
    return (env if inside else z, tim if ok else z, l2x if ok else z, l2i if inside else z)


@cute.jit
def real_sh(ux: Float32, uy: Float32, uz: Float32):
    x2 = ux * ux
    y2 = uy * uy
    z2 = uz * uz
    return (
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


@cute.jit
def mono_dot(dd, x: Float32, y: Float32, z: Float32, cubic: Float32):
    acc = dd[0] * x + dd[1] * y + dd[2] * z
    acc = acc + dd[3] * (x * x) + dd[4] * (y * y) + dd[5] * (z * z)
    acc = acc + dd[6] * (x * y) + dd[7] * (x * z) + dd[8] * (y * z)
    c3 = dd[9] * (x * x * x) + dd[10] * (y * y * y) + dd[11] * (z * z * z)
    c3 = (
        c3
        + dd[12] * (x * x * y)
        + dd[13] * (x * x * z)
        + dd[14] * (y * y * x)
        + dd[15] * (y * y * z)
    )
    c3 = c3 + dd[16] * (z * z * x) + dd[17] * (z * z * y) + dd[18] * (x * y * z)
    return acc + c3 * cubic


@cute.jit
def mono_grad_dot(dd, x: Float32, y: Float32, z: Float32, cubic: Float32):
    gx = dd[0] + Float32(2.0) * dd[3] * x + dd[6] * y + dd[7] * z
    gy = dd[1] + Float32(2.0) * dd[4] * y + dd[6] * x + dd[8] * z
    gz = dd[2] + Float32(2.0) * dd[5] * z + dd[7] * x + dd[8] * y
    gx = gx + cubic * (
        Float32(3.0) * dd[9] * x * x
        + Float32(2.0) * dd[12] * x * y
        + Float32(2.0) * dd[13] * x * z
        + dd[14] * y * y
        + dd[16] * z * z
        + dd[18] * y * z
    )
    gy = gy + cubic * (
        Float32(3.0) * dd[10] * y * y
        + dd[12] * x * x
        + Float32(2.0) * dd[14] * x * y
        + Float32(2.0) * dd[15] * y * z
        + dd[17] * z * z
        + dd[18] * x * z
    )
    gz = gz + cubic * (
        Float32(3.0) * dd[11] * z * z
        + dd[13] * x * x
        + dd[15] * y * y
        + Float32(2.0) * dd[16] * x * z
        + Float32(2.0) * dd[17] * y * z
        + dd[18] * x * y
    )
    return (-gx, -gy, -gz)


@cute.jit
def prep_body(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNin: cute.Tensor,
    mNpair: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPst: cute.Tensor,
    mPcol: cute.Tensor,
    mPoff: cute.Tensor,
    mBm: cute.Tensor,
    mPre: cute.Tensor,
    mRowBits: cute.Tensor,
    mIwE: cute.Tensor,
    N,
    list_cutoff: Float32,
    NW: cutlass.Constexpr[int],
    rb: Int32,
    p: Int32,
    NR,
    row0,
    RECT: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    KMc = _km(NW)
    NWc = min(NW, (CB_ + 31) // 32)
    smem = cutlass.utils.SmemAllocator()
    s_bm = smem.allocate_tensor(
        Int32, cute.make_layout((NWc, 8), stride=(1, NWc)), byte_alignment=16
    )
    s_pre = smem.allocate_tensor(
        Int32, cute.make_layout((NWc, 8), stride=(1, NWc)), byte_alignment=16
    )
    KMs = KMc if cutlass.const_expr(NW <= (CB_ + 31) // 32) else 4
    s_cnt = smem.allocate_tensor(
        Int32, cute.make_layout((KMs, 8), stride=(1, KMs)), byte_alignment=16
    )
    s_pc = smem.allocate_tensor(
        Int32, cute.make_layout((KMs, 8), stride=(1, KMs)), byte_alignment=16
    )
    p64 = Int64(p)
    N64 = Int64(N)
    NRk = NR if cutlass.const_expr(RECT) else N
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    KM = Int64(KMc)
    ntile = cute.ceil_div(N, TILE)
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    i = rb * 8 + wi
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        base = row * Int64(CS_)
        nl = Int32(0)
        done = Int32(0)
        L0 = Int32(0)
        viol = Int32(0)
        prevc = Int32(-1)
        if cutlass.const_expr(CS_ % 32 == 0):
            far4 = Float32(2.0) * list_cutoff
            while L0 < CS_ and done == 0:
                dv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cv4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                for k4 in cutlass.range_constexpr(4):
                    dv4[k4] = far4
                    if cutlass.const_expr(CS_ % 128 == 0):
                        dv4[k4] = ld(mDist, base + Int64(L0 + 32 * k4 + lane))
                    else:
                        if L0 + 32 * k4 < CS_:
                            dv4[k4] = ld(mDist, base + Int64(L0 + 32 * k4 + lane))
                for k4 in cutlass.range_constexpr(4):
                    cv4[k4] = Int32(0)
                    if dv4[k4] < far4:
                        cv4[k4] = ld(mCol, base + Int64(L0 + 32 * k4 + lane))
                for k4 in cutlass.range_constexpr(4):
                    if done == 0:
                        cv = cv4[k4]
                        bal = cute.arch.vote_ballot_sync(dv4[k4] < far4)
                        inv_b = ~bal
                        low = inv_b & -inv_b
                        cnt = cute.arch.popc(low - 1)
                        cp = cute.arch.shuffle_sync_up(cv, 1)
                        if lane == 0:
                            cp = prevc
                        viol = viol | cute.arch.vote_ballot_sync(lane < cnt and cv < cp)
                        prevc = cute.arch.shuffle_sync(cv, 31)
                        nl = nl + cnt
                        if cnt < 32:
                            done = Int32(1)
                L0 = L0 + 128
        else:
            far = Float32(2.0) * list_cutoff
            while L0 < CS_ and done == 0:
                slot = L0 + lane
                dv = far
                cv = Int32(0)
                if slot < CS_:
                    off = base + Int64(slot)
                    dv = ld(mDist, off)
                    if dv < far:
                        cv = ld(mCol, off)
                bal = cute.arch.vote_ballot_sync(dv < far)
                inv_b = ~bal
                low = inv_b & -inv_b
                cnt = cute.arch.popc(low - 1)
                cp = cute.arch.shuffle_sync_up(cv, 1)
                if lane == 0:
                    cp = prevc
                viol = viol | cute.arch.vote_ballot_sync(lane < cnt and cv < cp)
                prevc = cute.arch.shuffle_sync(cv, 31)
                nl = nl + cnt
                if cnt < 32:
                    done = Int32(1)
                L0 = L0 + 32
        hmv = Float32(0.0)
        if lane < H_:
            hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
        if lane == 0:
            st(mRowBits, row, hbits)
        am = ld(mAmask, rowc)
        sd = ld(mSid, rowc)
        vrow = am != 0 and sd >= 0
        for w in cutlass.range(lane, NWc, 32):
            s_bm[w, wi] = Int32(0)
        cute.arch.sync_warp()
        npair = Int32(0)
        nin = Int32(0)
        lmask = ~(Int32(-1) << lane)
        lmask_le = ~(Int32(-2) << lane)
        if viol == 0:
            ck = Int32(0)
            cpos = Int32(0)
            lastc = Int32(-1)
            nd_ = Float32(0.0)
            nj_ = Int32(0)
            nx_ = Float32(0.0)
            ny_ = Float32(0.0)
            nz_ = Float32(0.0)
            if lane < nl:
                offn = base + Int64(lane)
                nd_ = ld(mDist, offn)
                nj_ = ld(mCol, offn)
                nx_ = ld(mDisp, offn * Int64(3))
                ny_ = ld(mDisp, offn * Int64(3) + Int64(1))
                nz_ = ld(mDisp, offn * Int64(3) + Int64(2))
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                inw = False
                j = Int32(0)
                rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rg.fill(0.0)
                re = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                re.fill(0.0)
                amj = Int32(0)
                sdj = Int32(-1)
                if L < nl:
                    j = nj_
                    jrow0 = p64 * N64 + Int64(j)
                    amj = ld(mAmask, jrow0)
                    sdj = ld(mSid, jrow0)
                    rg[0] = nd_
                    rg[1] = nx_
                    rg[2] = ny_
                    rg[3] = nz_
                if L + 32 < nl:
                    offn = base + Int64(L + 32)
                    nd_ = ld(mDist, offn)
                    nj_ = ld(mCol, offn)
                    nx_ = ld(mDisp, offn * Int64(3))
                    ny_ = ld(mDisp, offn * Int64(3) + Int64(1))
                    nz_ = ld(mDisp, offn * Int64(3) + Int64(2))
                if L < nl:
                    env, edc, eda, edb = envelope(rg[0], c0, a0, b0)
                    re[0] = env
                    re[1] = edc
                    re[2] = eda
                    re[3] = edb
                    inw = env > Float32(0.0)
                mask = cute.arch.vote_ballot_sync(inw)
                v = lane if inw else Int32(-1)
                for o in cutlass.range_constexpr(5):
                    tv = cute.arch.shuffle_sync_up(v, 1 << o)
                    if lane >= 1 << o:
                        v = v if v >= tv else tv
                pred = cute.arch.shuffle_sync_up(v, 1)
                if lane == 0:
                    pred = Int32(-1)
                jp = cute.arch.shuffle_sync(j, pred if pred >= 0 else Int32(0))
                if pred < 0:
                    jp = lastc
                start = inw and j != jp
                smask = cute.arch.vote_ballot_sync(start)
                k = ck + cute.arch.popc(smask & lmask_le) - 1
                pos = cpos + cute.arch.popc(mask & lmask)
                if inw:
                    vp = vrow and amj != 0 and (sdj == sd)
                    ri = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    ri[0] = L
                    ri[1] = k | (Int32(1 << 30) if vp else Int32(0))
                    ri[2] = j
                    ri[3] = Int32(-1)
                    rec = (base + Int64(pos)) * Int64(4)
                    cute.autovec_copy(
                        ri, cute.make_tensor(gptr(mIwI, rec, Int32, 16), cute.make_layout(4))
                    )
                    cute.autovec_copy(
                        rg, cute.make_tensor(gptr(mIwG, rec, Float32, 16), cute.make_layout(4))
                    )
                    cute.autovec_copy(
                        re, cute.make_tensor(gptr(mIwE, rec, Float32, 16), cute.make_layout(4))
                    )
                    if start:
                        st(mPst, row * (KM + Int64(1)) + Int64(k), pos)
                        st(mPcol, row * KM + Int64(k), j)
                        if cutlass.const_expr(NW <= (CB_ + 31) // 32):
                            cute.arch.atomic_or(
                                s_bm.iterator + (wi * NWc + (j >> 5)), Int32(1) << (j & 31)
                            )
                ck = ck + cute.arch.popc(smask)
                cpos = cpos + cute.arch.popc(mask)
                hi_ = cute.arch.shuffle_sync(v, 31)
                jl = cute.arch.shuffle_sync(j, hi_ if hi_ >= 0 else Int32(0))
                if hi_ >= 0:
                    lastc = jl
            npair = ck
            nin = cpos
            cute.arch.sync_warp()
            if cutlass.const_expr(NW <= (CB_ + 31) // 32):
                _tot = build_prefix(s_bm, s_pre, wi, lane, NWc)
        elif cutlass.const_expr(NW <= (CB_ + 31) // 32):
            for t in cutlass.range(lane, KMc, 32):
                s_cnt[t, wi] = Int32(0)
            cute.arch.sync_warp()
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                if L < nl:
                    off = base + Int64(L)
                    d = ld(mDist, off)
                    jw = ld(mCol, off)
                    env, _dc, _da, _db = envelope(d, c0, a0, b0)
                    if env > Float32(0.0):
                        cute.arch.atomic_or(
                            s_bm.iterator + (wi * NWc + (jw >> 5)), Int32(1) << (jw & 31)
                        )
            cute.arch.sync_warp()
            npair = build_prefix(s_bm, s_pre, wi, lane, NWc)
            cute.arch.sync_warp()
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                if L < nl:
                    off = base + Int64(L)
                    env, _dc, _da, _db = envelope(ld(mDist, off), c0, a0, b0)
                    if env > Float32(0.0):
                        j = ld(mCol, off)
                        k = bit_rank(s_bm, s_pre, wi, j)
                        first = cute.arch.atomic_add(s_cnt.iterator + (wi * KMc + k), Int32(1))
                        if first == 0:
                            s_pc[k, wi] = j
            cute.arch.sync_warp()
            carry = Int32(0)
            for k0 in cutlass.range(0, npair, 32):
                k = k0 + lane
                cc = s_cnt[k, wi] if k < npair else Int32(0)
                incl = warp_incl_scan(cc, lane)
                if k < npair:
                    ex = carry + incl - cc
                    s_cnt[k, wi] = ex
                    st(mPst, row * (KM + Int64(1)) + Int64(k), ex)
                    st(mPcol, row * KM + Int64(k), s_pc[k, wi])
                carry = carry + cute.arch.shuffle_sync(incl, 31)
            nin = carry
            cute.arch.sync_warp()
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                if L < nl:
                    off = base + Int64(L)
                    envk, _dck, _dak, _dbk = envelope(ld(mDist, off), c0, a0, b0)
                    if envk > Float32(0.0):
                        j = ld(mCol, off)
                        k = bit_rank(s_bm, s_pre, wi, j)
                        pos = cute.arch.atomic_add(s_cnt.iterator + (wi * KMc + k), Int32(1))
                        jrow = p64 * N64 + Int64(j)
                        vp = vrow and ld(mAmask, jrow) != 0 and (ld(mSid, jrow) == sd)
                        ri = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                        rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        ri[0], ri[1], ri[2], ri[3] = (
                            L,
                            k | (Int32(1 << 30) if vp else Int32(0)),
                            j,
                            Int32(-1),
                        )
                        rg[0], rg[1], rg[2], rg[3] = (
                            ld(mDist, off),
                            ld(mDisp, off * Int64(3)),
                            ld(mDisp, off * Int64(3) + Int64(1)),
                            ld(mDisp, off * Int64(3) + Int64(2)),
                        )
                        re = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        env2, edc2, eda2, edb2 = envelope(rg[0], c0, a0, b0)
                        re[0], re[1], re[2], re[3] = (env2, edc2, eda2, edb2)
                        rec = (base + Int64(pos)) * Int64(4)
                        cute.autovec_copy(
                            ri, cute.make_tensor(gptr(mIwI, rec, Int32, 16), cute.make_layout(4))
                        )
                        cute.autovec_copy(
                            rg, cute.make_tensor(gptr(mIwG, rec, Float32, 16), cute.make_layout(4))
                        )
                        cute.autovec_copy(
                            re, cute.make_tensor(gptr(mIwE, rec, Float32, 16), cute.make_layout(4))
                        )
        else:
            last = Int32(-1)
            active = Int32(1)
            for kk in cutlass.range(CS_):
                best = Int32(N)
                if active != 0:
                    for L0b in cutlass.range(0, nl, 32):
                        L = L0b + lane
                        cand = Int32(N)
                        if L < nl:
                            off = base + Int64(L)
                            ev, _x0, _x1, _x2 = envelope(ld(mDist, off), c0, a0, b0)
                            jc = ld(mCol, off)
                            if ev > Float32(0.0) and jc > last:
                                cand = Int32(jc)
                        for oo in cutlass.range_constexpr(5):
                            other = cute.arch.shuffle_sync_bfly(cand, 1 << oo)
                            cand = cand if cand <= other else other
                        best = cand
                target = cute.arch.shuffle_sync(best, 0)
                if target >= N:
                    active = Int32(0)
                if active != 0:
                    if lane == 0:
                        st(mPst, row * (KM + Int64(1)) + Int64(kk), nin)
                        st(mPcol, row * KM + Int64(kk), target)
                    for L0b in cutlass.range(0, nl, 32):
                        L = L0b + lane
                        match = False
                        rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        re = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        if L < nl:
                            off = base + Int64(L)
                            rg[0], rg[1], rg[2], rg[3] = (
                                ld(mDist, off),
                                ld(mDisp, off * Int64(3)),
                                ld(mDisp, off * Int64(3) + Int64(1)),
                                ld(mDisp, off * Int64(3) + Int64(2)),
                            )
                            ev, ec, ea, eb = envelope(rg[0], c0, a0, b0)
                            re[0], re[1], re[2], re[3] = (ev, ec, ea, eb)
                            match = ev > Float32(0.0) and ld(mCol, off) == target
                        mm = cute.arch.vote_ballot_sync(match)
                        pos = nin + cute.arch.popc(mm & lmask)
                        if match:
                            jrow = p64 * N64 + Int64(target)
                            vp = vrow and ld(mAmask, jrow) != 0 and (ld(mSid, jrow) == sd)
                            ri = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                            ri[0], ri[1], ri[2], ri[3] = (
                                L,
                                Int32(kk) | (Int32(1 << 30) if vp else Int32(0)),
                                target,
                                Int32(-1),
                            )
                            rec = (base + Int64(pos)) * Int64(4)
                            cute.autovec_copy(
                                ri,
                                cute.make_tensor(gptr(mIwI, rec, Int32, 16), cute.make_layout(4)),
                            )
                            cute.autovec_copy(
                                rg,
                                cute.make_tensor(gptr(mIwG, rec, Float32, 16), cute.make_layout(4)),
                            )
                            cute.autovec_copy(
                                re,
                                cute.make_tensor(gptr(mIwE, rec, Float32, 16), cute.make_layout(4)),
                            )
                        nin = nin + cute.arch.popc(mm)
                    last = target
                    npair = npair + 1
        cute.arch.sync_warp()
        if lane == 0:
            st(mPst, row * (KM + Int64(1)) + Int64(npair), nin)
            st(mNin, row, nin)
            st(mNpair, row, npair)
        if cutlass.const_expr(NW <= (CB_ + 31) // 32):
            for t in cutlass.range(lane, ntile + 1, 32):
                po = npair
                if t < ntile:
                    po = s_pre[2 * t, wi]
                st(mPoff, row * Int64(ntile + 1) + Int64(t), po)
            for w in cutlass.range(lane, NWc, 32):
                st(mBm, row * Int64(NWc) + Int64(w), s_bm[w, wi])
                st(mPre, row * Int64(NWc) + Int64(w), s_pre[w, wi])


@cute.jit
def stream_body(
    mGo: cute.Tensor,
    mO: cute.Tensor,
    mHm: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDposw: cute.Tensor,
    sgo_p,
    sgo_n,
    sgo_h,
    N,
    rb: Int32,
    p: Int32,
    ZERO_DQ: cutlass.Constexpr[bool] = True,
    ZERO_POSW: cutlass.Constexpr[bool] = False,
    HMAX: cutlass.Constexpr[int] = H_,
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    p64 = Int64(p)
    N64 = Int64(N)
    if cutlass.const_expr(ZERO_POSW):
        tz_, _, _ = cute.arch.thread_idx()
        if tz_ < 12:
            iz = rb * 4 + tz_ // 3
            dc = tz_ - tz_ // 3 * 3
            if iz < N:
                st(mDposw, (p64 * N64 + Int64(iz)) * Int64(3) + Int64(dc), Float32(0.0))
    hmt = []
    for hh in cutlass.range_constexpr((HMAX + 7) // 8):
        for ii in cutlass.range_constexpr(4):
            i = rb * 4 + ii
            i64 = Int64(i)
            ic = i64 if i64 < Int64(N) else Int64(N) - Int64(1)
            hmt.append(ld(mHm, (p64 * N64 + Int64(ic)) * Int64(H_) + Int64(hh * 8 + wi)))
    for hh in cutlass.range_constexpr((HMAX + 7) // 8):
        h = hh * 8 + wi
        if h < HMAX:
            fd = cute.make_rmem_tensor(cute.make_layout((4, 4)), BFloat16)
            fo = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            fd.fill(0.0)
            fo.fill(0.0)
            hms = []
            for ii in cutlass.range_constexpr(4):
                i = rb * 4 + ii
                i64 = Int64(i)
                ic = i64 if i64 < Int64(N) else Int64(N) - Int64(1)
                row = p64 * N64 + Int64(ic)
                ib = (row * Int64(H_) + Int64(h)) * Int64(DH_) + Int64(4 * lane)
                gb = p64 * sgo_p + Int64(ic) * sgo_n + Int64(h) * sgo_h + Int64(4 * lane)
                hmv_ = hmt[hh * 4 + ii]
                if hmv_ != Float32(0.0):
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mGo, gb, BFloat16, 8), cute.make_layout(4)),
                        fd[None, ii],
                    )
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mO, ib, Float32, 16), cute.make_layout(4)),
                        fo[None, ii],
                    )
                hms.append(hmv_)
            a4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for ii in cutlass.range_constexpr(4):
                i = rb * 4 + ii
                a4[ii] = (
                    Float32(fd[0, ii]) * fo[0, ii]
                    + Float32(fd[1, ii]) * fo[1, ii]
                    + (Float32(fd[2, ii]) * fo[2, ii] + Float32(fd[3, ii]) * fo[3, ii])
                )
                if cutlass.const_expr(ZERO_DQ):
                    if i < N and hms[ii] != Float32(0.0):
                        ob = ((p64 * Int64(H_) + Int64(h)) * N64 + Int64(i)) * Int64(DH_) + Int64(
                            4 * lane
                        )
                        zq = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        zq.fill(0.0)
                        cute.autovec_copy(
                            zq, cute.make_tensor(gptr(mDqw, ob, Float32, 16), cute.make_layout(4))
                        )
            up = lane & 16 != 0
            x0 = a4[2] if up else a4[0]
            x1 = a4[3] if up else a4[1]
            y0 = a4[0] if up else a4[2]
            y1 = a4[1] if up else a4[3]
            x0 = x0 + cute.arch.shuffle_sync_bfly(y0, 16)
            x1 = x1 + cute.arch.shuffle_sync_bfly(y1, 16)
            q8 = lane & 8 != 0
            z = x1 if q8 else x0
            w8 = x0 if q8 else x1
            z = z + cute.arch.shuffle_sync_bfly(w8, 8)
            z = z + cute.arch.shuffle_sync_bfly(z, 4)
            z = z + cute.arch.shuffle_sync_bfly(z, 2)
            z = z + cute.arch.shuffle_sync_bfly(z, 1)
            rr4 = lane >> 3
            hsel4 = hms[0]
            for ii in cutlass.range_constexpr(1, 4):
                hsel4 = hms[ii] if rr4 == ii else hsel4
            if lane & 7 == 0:
                i = rb * 4 + rr4
                if i < N:
                    st(mDelta, (p64 * Int64(H_) + Int64(h)) * N64 + Int64(i), z * hsel4)
    if rb == 0 and wi == 0 and (lane < 6):
        st(mDpar, p64 * Int64(6) + Int64(lane), Float32(0.0))


@cute.jit
def dense_body(
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mDg: cute.Tensor,
    N,
    DM: Int32,
    rt: Int32,
    ct: Int32,
    p: Int32,
    SPLIT: cutlass.Constexpr[bool] = True,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    p64 = Int64(p)
    N64 = Int64(N)
    smem = cutlass.utils.SmemAllocator()
    s_flag = smem.allocate_tensor(Int32, cute.make_layout(2), byte_alignment=16)
    s_rp = smem.allocate_tensor(
        Float32, cute.make_layout((3, TILE), stride=(1, 4)), byte_alignment=16
    )
    s_cp = smem.allocate_tensor(
        Float32, cute.make_layout((3, TILE), stride=(1, 4)), byte_alignment=16
    )
    if tidx < TILE:
        live = Int32(0)
        ir = rt * TILE + tidx
        jc = ct * TILE + tidx
        if ir < N:
            rowr = p64 * N64 + Int64(ir)
            for hh in cutlass.range_constexpr(HL_, H_):
                if ld(mHm, rowr * Int64(H_) + Int64(hh)) != Float32(0.0):
                    live = Int32(1)
            for q in cutlass.range_constexpr(3):
                s_rp[q, tidx] = ld(mPos, rowr * Int64(3) + Int64(q))
        if jc < N:
            rowc = p64 * N64 + Int64(jc)
            for q in cutlass.range_constexpr(3):
                s_cp[q, tidx] = ld(mPos, rowc * Int64(3) + Int64(q))
        bal = cute.arch.vote_ballot_sync(live != 0)
        if lane == 0:
            s_flag[wi] = bal
    cute.arch.barrier()
    if s_flag[0] | s_flag[1] != 0:
        c1 = ld(mPar, Int64(4))
        a1 = ld(mPar, Int64(5))
        b1 = ld(mPar, Int64(6))
        m = ld(mPar, Int64(7))
        rc1 = Float32(1.0) / c1
        l2rc1 = cute.math.log2(rc1, approx=False)
        cm_dl = Float32(CM_DELTA)
        cm_dgh = hm_rows(mHm) * Int64(2 * DM)
        c = tidx % TILE
        j = ct * TILE + c
        if j < N:
            pjx = s_cp[0, c]
            pjy = s_cp[1, c]
            pjz = s_cp[2, c]
            for rr in cutlass.range(TILE // 4):
                r = tidx // TILE + 4 * rr
                i = rt * TILE + r
                if i < N:
                    dx = s_rp[0, r] - pjx
                    dy = s_rp[1, r] - pjy
                    dz = s_rp[2, r] - pjz
                    d2 = dx * dx + dy * dy + dz * dz
                    env, itm, l2x, l2i = envelope_terms(d2, rc1, l2rc1, a1, b1)
                    gb_ = (p64 * N64 + Int64(i)) * Int64(2 * DM) + Int64(j)
                    st(
                        mDg,
                        gb_,
                        (m * (Float32(1.0) - env) if env > Float32(0.0) else Float32(HARD))
                        * Float32(LOG2E),
                    )
                    st(mDg, gb_ + Int64(DM), Float32(0.0))
                    cm_t, _cm_tp = cut_taper(
                        d2 * cute.math.rsqrt(d2 + Float32(1e-30), approx=True, ftz=True), c1, cm_dl
                    )
                    st(mDg, cm_dgh + gb_, cm_t)
                    st(mDg, cm_dgh + gb_ + Int64(DM), Float32(0.0))


@cute.jit
def dense_grad_body(
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mDg: cute.Tensor,
    mDposw: cute.Tensor,
    mDpar: cute.Tensor,
    N,
    DM: Int32,
    rt: Int32,
    ct: Int32,
    p: Int32,
    NT: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    p64 = Int64(p)
    N64 = Int64(N)
    smem = cutlass.utils.SmemAllocator()
    s_flag = smem.allocate_tensor(Int32, cute.make_layout(2), byte_alignment=16)
    s_rp = smem.allocate_tensor(
        Float32, cute.make_layout((3, TILE), stride=(1, 4)), byte_alignment=16
    )
    s_cp = smem.allocate_tensor(
        Float32, cute.make_layout((3, TILE), stride=(1, 4)), byte_alignment=16
    )
    if tidx < TILE:
        live = Int32(0)
        ir = rt * TILE + tidx
        jc = ct * TILE + tidx
        if ir < N:
            rowr = p64 * N64 + Int64(ir)
            for hh in cutlass.range_constexpr(HL_, H_):
                if ld(mHm, rowr * Int64(H_) + Int64(hh)) != Float32(0.0):
                    live = Int32(1)
            for q in cutlass.range_constexpr(3):
                s_rp[q, tidx] = ld(mPos, rowr * Int64(3) + Int64(q))
        if jc < N:
            rowc = p64 * N64 + Int64(jc)
            for q in cutlass.range_constexpr(3):
                s_cp[q, tidx] = ld(mPos, rowc * Int64(3) + Int64(q))
        bal = cute.arch.vote_ballot_sync(live != 0)
        if lane == 0:
            s_flag[wi] = bal
    cute.arch.barrier()
    if s_flag[0] | s_flag[1] != 0:
        c1 = ld(mPar, Int64(4))
        a1 = ld(mPar, Int64(5))
        b1 = ld(mPar, Int64(6))
        m1 = ld(mPar, Int64(7))
        rc1 = Float32(1.0) / c1
        l2rc1 = cute.math.log2(rc1, approx=False)
        kpos = m1 * b1 * a1
        cm_dl = Float32(CM_DELTA)
        cm_dgh = hm_rows(mHm) * Int64(2 * DM)
        pt = Float32(0.0)
        c = tidx % TILE
        j = ct * TILE + c
        cx = Float32(0.0)
        cy = Float32(0.0)
        cz = Float32(0.0)
        pa = Float32(0.0)
        pb = Float32(0.0)
        pc = Float32(0.0)
        pjx = s_cp[0, c]
        pjy = s_cp[1, c]
        pjz = s_cp[2, c]
        RS = NT // TILE
        for rr in cutlass.range(TILE // RS):
            r = tidx // TILE + RS * rr
            i = rt * TILE + r
            fx = Float32(0.0)
            fy = Float32(0.0)
            fz = Float32(0.0)
            if i < N and j < N:
                gofs = (p64 * N64 + Int64(i)) * Int64(2 * DM) + Int64(DM) + Int64(j)
                g = ld(mDg, gofs)
                g2 = ld(mDg, cm_dgh + gofs)
                if g != Float32(0.0) or g2 != Float32(0.0):
                    dx = s_rp[0, r] - pjx
                    dy = s_rp[1, r] - pjy
                    dz = s_rp[2, r] - pjz
                    d2 = dx * dx + dy * dy + dz * dz
                    env, itm, l2x, l2i = envelope_terms(d2, rc1, l2rc1, a1, b1)
                    cm_rd = cute.math.rsqrt(d2 + Float32(1e-30), approx=True, ftz=True)
                    _cm_t, cm_tp = cut_taper(d2 * cm_rd, c1, cm_dl)
                    if cutlass.const_expr(WANT_PARAMS):
                        pa = pa + g * itm
                        pb = pb + g * (itm * l2x)
                        pc = pc + g * (env * l2i)
                        pt = pt + g2 * cm_tp
                    if cutlass.const_expr(WANT_GEOM):
                        gok = itm != Float32(0.0) and d2 > Float32(1e-12)
                        fac = (
                            g
                            * kpos
                            * itm
                            * cute.math.rcp(
                                d2 if d2 > Float32(1e-12) else Float32(1.0), approx=True, ftz=True
                            )
                        )
                        fac = fac if gok else Float32(0.0)
                        fac = fac + (g2 * cm_tp * cm_rd if d2 > Float32(1e-12) else Float32(0.0))
                        fx = fac * dx
                        fy = fac * dy
                        fz = fac * dz
                        cx = cx - fx
                        cy = cy - fy
                        cz = cz - fz
            if cutlass.const_expr(WANT_GEOM):
                anyf = Int32(0)
                if fx != Float32(0.0) or fy != Float32(0.0) or fz != Float32(0.0):
                    anyf = Int32(1)
                if cute.arch.vote_any_sync(anyf != 0):
                    fx = cute.arch.warp_reduction_sum(fx)
                    fy = cute.arch.warp_reduction_sum(fy)
                    fz = cute.arch.warp_reduction_sum(fz)
                    if lane == 0:
                        db = (p64 * N64 + Int64(i)) * Int64(3)
                        cute.arch.atomic_add(mDposw.iterator + db, fx)
                        cute.arch.atomic_add(mDposw.iterator + db + Int64(1), fy)
                        cute.arch.atomic_add(mDposw.iterator + db + Int64(2), fz)
        if cutlass.const_expr(WANT_GEOM):
            if cx != Float32(0.0) or cy != Float32(0.0) or cz != Float32(0.0):
                db = (p64 * N64 + Int64(j)) * Int64(3)
                cute.arch.atomic_add(mDposw.iterator + db, cx)
                cute.arch.atomic_add(mDposw.iterator + db + Int64(1), cy)
                cute.arch.atomic_add(mDposw.iterator + db + Int64(2), cz)
        if cutlass.const_expr(WANT_PARAMS):
            pa = cute.arch.warp_reduction_sum(pa) * (
                -m1 * b1 * a1 * rc1
            ) - cute.arch.warp_reduction_sum(pt)
            pb = cute.arch.warp_reduction_sum(pb) * (m1 * b1 * Float32(LN2))
            pc = cute.arch.warp_reduction_sum(pc) * (-m1 * Float32(LN2))
            if lane == 0:
                cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(3)), pa)
                cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(4)), pb)
                cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(5)), pc)


@cute.jit
def dense_grad_direct_body(
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mRowBits: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mDg: cute.Tensor,
    mDpar: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    N,
    DM: Int32,
    ob: Int32,
    p: Int32,
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    GL: cutlass.Constexpr[int] = 8,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    glane = lane & (GL - 1)
    i = ob * (cute.arch.block_dim()[0] // GL) + tidx // GL
    rowok = i < N
    ic = i if rowok else Int32(N) - Int32(1)
    if True:
        p64 = Int64(p)
        N64 = Int64(N)
        row = p64 * N64 + Int64(ic)
        fx = Float32(0.0)
        fy = Float32(0.0)
        fz = Float32(0.0)
        pa = Float32(0.0)
        pb = Float32(0.0)
        pc = Float32(0.0)
        pt = Float32(0.0)
        if cutlass.const_expr(WANT_GEOM or WANT_PARAMS):
            c1 = ld(mPar, Int64(4))
            a1 = ld(mPar, Int64(5))
            b1 = ld(mPar, Int64(6))
            m1 = ld(mPar, Int64(7))
            rc1 = Float32(1.0) / c1
            l2rc1 = cute.math.log2(rc1, approx=False)
            kpos = m1 * b1 * a1
            cm_dl = Float32(CM_DELTA)
            cm_dgh = hm_rows(mHm) * Int64(2 * DM)
            pix = ld(mPos, row * Int64(3))
            piy = ld(mPos, row * Int64(3) + Int64(1))
            piz = ld(mPos, row * Int64(3) + Int64(2))
            am_i = ld(mAmask, row)
            sid_i = ld(mSid, row)
            live_i = ld(mRowBits, row) >> HL_ != 0
            ttb = p64 * Int64(DM + 1) * Int64(TT_W)
            ntp = ld(mTTn, p64)
            myok = rowok and am_i != 0 and sid_i >= 0
            gsh = lane - glane
            gmask = Int32((1 << GL) - 1)
            for t0 in cutlass.range(0, ntp, GL):
                t = t0 + glane
                e4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                e4.fill(-7)
                if t < ntp:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mTT, ttb + Int64(t) * Int64(TT_W), Int32, 16), cute.make_layout(4)
                        ),
                        e4,
                    )
                bal = cute.arch.vote_ballot_sync(myok and t < ntp and e4[2] == sid_i)
                uni = Int32(0)
                for g in cutlass.range_constexpr(32 // GL):
                    uni = uni | ((bal >> (g * GL)) & gmask)
                mine = (bal >> gsh) & gmask
                while uni != 0:
                    bq = cute.arch.popc((uni & -uni) - 1)
                    uni = uni & (uni - 1)
                    c0 = cute.arch.shuffle_sync(e4[0], bq)
                    clen = cute.arch.shuffle_sync(e4[1], bq)
                    tfr = cute.arch.shuffle_sync(e4[3], bq)
                    go_t = Int32(0)
                    if (mine >> bq) & 1 != 0:
                        go_t = Int32(1) if live_i else Int32(0)
                        if go_t == 0:
                            rbr = ld(mTT, ttb + Int64(tfr) * Int64(TT_W) + Int64(4))
                            go_t = Int32(1) if rbr >> HL_ != 0 else Int32(0)
                    if go_t != 0:
                        rbn = Int32(0)
                        if cutlass.const_expr(WANT_GEOM):
                            if glane < clen:
                                rbn = ld(mRowBits, p64 * N64 + Int64(c0 + glane))
                        for jj in cutlass.range(glane, clen, GL):
                            j = c0 + jj
                            g = Float32(0.0)
                            g2 = Float32(0.0)
                            gs = Float32(0.0)
                            g2s = Float32(0.0)
                            jrow = p64 * N64 + Int64(j)
                            rbj = rbn
                            if cutlass.const_expr(WANT_GEOM):
                                if jj + GL < clen:
                                    rbn = ld(mRowBits, jrow + Int64(GL))
                            pjx = ld(mPos, jrow * Int64(3))
                            pjy = ld(mPos, jrow * Int64(3) + Int64(1))
                            pjz = ld(mPos, jrow * Int64(3) + Int64(2))
                            if live_i:
                                gofs = row * Int64(2 * DM) + Int64(DM + j)
                                g = ld(mDg, gofs)
                                g2 = ld(mDg, cm_dgh + gofs)
                                gs = g
                                g2s = g2
                            if cutlass.const_expr(WANT_GEOM):
                                if rbj >> HL_ != 0:
                                    gofst = jrow * Int64(2 * DM) + Int64(DM + i)
                                    gs = gs + ld(mDg, gofst)
                                    g2s = g2s + ld(mDg, cm_dgh + gofst)
                            active = gs != Float32(0.0) or g2s != Float32(0.0)
                            if cutlass.const_expr(WANT_PARAMS):
                                active = active or g != Float32(0.0) or g2 != Float32(0.0)
                            if active:
                                dx = pix - pjx
                                dy = piy - pjy
                                dz = piz - pjz
                                d2 = dx * dx + dy * dy + dz * dz
                                env, itm, l2x, l2i = envelope_terms(d2, rc1, l2rc1, a1, b1)
                                cm_rd = cute.math.rsqrt(d2 + Float32(1e-30), approx=True, ftz=True)
                                _cm_t, cm_tp = cut_taper(d2 * cm_rd, c1, cm_dl)
                                if cutlass.const_expr(WANT_GEOM):
                                    gok = itm != Float32(0.0) and d2 > Float32(1e-12)
                                    fac = (
                                        gs
                                        * kpos
                                        * itm
                                        * cute.math.rcp(
                                            d2 if d2 > Float32(1e-12) else Float32(1.0),
                                            approx=True,
                                            ftz=True,
                                        )
                                    )
                                    fac = fac if gok else Float32(0.0)
                                    fac = fac + (
                                        g2s * cm_tp * cm_rd if d2 > Float32(1e-12) else Float32(0.0)
                                    )
                                    fx = fx + fac * dx
                                    fy = fy + fac * dy
                                    fz = fz + fac * dz
                                if cutlass.const_expr(WANT_PARAMS):
                                    pa = pa + g * itm
                                    pb = pb + g * (itm * l2x)
                                    pc = pc + g * (env * l2i)
                                    pt = pt + g2 * cm_tp
            if cutlass.const_expr(WANT_PARAMS):
                pa = cute.arch.warp_reduction_sum(pa, threads_in_group=GL)
                pb = cute.arch.warp_reduction_sum(pb, threads_in_group=GL)
                pc = cute.arch.warp_reduction_sum(pc, threads_in_group=GL)
                pt = cute.arch.warp_reduction_sum(pt, threads_in_group=GL)
                if glane == 0 and rowok:
                    cute.arch.atomic_add(
                        mDpar.iterator + (p64 * Int64(6) + Int64(3)),
                        pa * (-m1 * b1 * a1 * rc1) - pt,
                    )
                    cute.arch.atomic_add(
                        mDpar.iterator + (p64 * Int64(6) + Int64(4)), pb * (m1 * b1 * Float32(LN2))
                    )
                    cute.arch.atomic_add(
                        mDpar.iterator + (p64 * Int64(6) + Int64(5)), pc * (-m1 * Float32(LN2))
                    )
        if cutlass.const_expr(WANT_GEOM):
            fx = cute.arch.warp_reduction_sum(fx, threads_in_group=GL)
            fy = cute.arch.warp_reduction_sum(fy, threads_in_group=GL)
            fz = cute.arch.warp_reduction_sum(fz, threads_in_group=GL)
        if glane == 0 and rowok:
            po = row * Int64(3)
            st(mDposOut, po, ld(mDposAcc, po) + fx)
            st(mDposOut, po + Int64(1), ld(mDposAcc, po + Int64(1)) + fy)
            st(mDposOut, po + Int64(2), ld(mDposAcc, po + Int64(2)) + fz)


@cute.jit
def monomials(x: Float32, y: Float32, z: Float32, cubic: Float32):
    c = cubic
    return (
        x,
        y,
        z,
        x * x,
        y * y,
        z * z,
        x * y,
        x * z,
        y * z,
        x * x * x * c,
        y * y * y * c,
        z * z * z * c,
        x * x * y * c,
        x * x * z * c,
        y * y * x * c,
        y * y * z * c,
        z * z * x * c,
        z * z * y * c,
        x * y * z * c,
    )


@cute.jit
def warp_incl_scan(v: Int32, lane: Int32):
    for o in cutlass.range_constexpr(5):
        t = cute.arch.shuffle_sync_up(v, offset=1 << o)
        v = v + (t if lane >= 1 << o else Int32(0))
    return v


@cute.jit
def build_prefix(
    s_bm: cute.Tensor, s_pre: cute.Tensor, wi: Int32, lane: Int32, NW: cutlass.Constexpr[int]
):
    WPL = (NW + 31) // 32
    loc = Int32(0)
    for q in cutlass.range_constexpr(WPL):
        w = lane * WPL + q
        if w < NW:
            loc = loc + cute.arch.popc(s_bm[w, wi])
    incl = warp_incl_scan(loc, lane)
    run = incl - loc
    for q in cutlass.range_constexpr(WPL):
        w = lane * WPL + q
        if w < NW:
            s_pre[w, wi] = run
            run = run + cute.arch.popc(s_bm[w, wi])
    return cute.arch.shuffle_sync(incl, 31)


@cute.jit
def bit_rank(s_bm: cute.Tensor, s_pre: cute.Tensor, wi: Int32, j: Int32):
    w = j >> 5
    msk = ~(Int32(-1) << (j & 31))
    return s_pre[w, wi] + cute.arch.popc(s_bm[w, wi] & msk)


@cute.jit
def load_rec(mIwI: cute.Tensor, mIwG: cute.Tensor, idx):
    ri = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.autovec_copy(
        cute.make_tensor(gptr(mIwI, idx * Int64(4), Int32, 16), cute.make_layout(4)), ri
    )
    cute.autovec_copy(
        cute.make_tensor(gptr(mIwG, idx * Int64(4), Float32, 16), cute.make_layout(4)), rg
    )
    return (ri[0], ri[1], ri[2], rg[0], rg[1], rg[2], rg[3])


@cute.jit
def load_geo4(mIwG: cute.Tensor, idx):
    rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.autovec_copy(
        cute.make_tensor(gptr(mIwG, idx * Int64(4), Float32, 16), cute.make_layout(4)), rg
    )
    return rg


@cute.jit
def cut_taper(d, c, dl):
    rdl = Float32(1.0) / dl
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    return (t, tp)


@cute.jit
def cut_cap(x):
    c = x
    g = Float32(1.0)
    ax = cute.arch.fmax(x, -x)
    if ax > Float32(_CM_KNEE):
        e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K), approx=True, ftz=True)
        r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
        y = Float32(_CM_KNEE) + Float32(_CM_W) * ((Float32(1.0) - e) * r)
        c = y if x >= Float32(0.0) else -y
        g = Float32(4.0) * e * (r * r)
    return (c, g)


@cute.jit
def cut_cap_nb(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K), approx=True, ftz=True)
    r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
    y = Float32(_CM_KNEE) + Float32(_CM_W) * ((Float32(1.0) - e) * r)
    big = ax > Float32(_CM_KNEE)
    c = (y if x >= Float32(0.0) else -y) if big else x
    g = Float32(4.0) * e * (r * r) if big else Float32(1.0)
    return (c, g)


@cute.jit
def cut_cap_l2(x2):
    c, g = cut_cap(x2 * Float32(0.6931471805599453))
    return (c * Float32(1.4426950408889634), g)


@cute.jit
def cm_satp(ws, y):
    ay = cute.arch.fmax(y, -y)
    tt = cute.arch.fmin(
        cute.arch.fmax((ay - Float32(_GC_A)) * Float32(1.0 / _GC_W), Float32(0.0)), Float32(1.0)
    )
    f = Float32(1.0) if ws > Float32(0.0) else Float32(1.0) - tt * tt
    return f


def _exact_div_consts(d):
    sh = (d & -d).bit_length() - 1
    inv = pow(d >> sh, -1, 1 << 64)
    return sh, inv - (1 << 64) if inv >= 1 << 63 else inv


_HM_SH, _HM_INV = _exact_div_consts(H_)


@cute.jit
def hm_rows(mHm: cute.Tensor):
    return (Int64(cute.size(mHm)) >> _HM_SH) * Int64(_HM_INV)


@cute.jit
def cm_prec_half(mHm: cute.Tensor, KM):
    return hm_rows(mHm) * Int64(HL_ * 4) * KM


@cute.jit
def dense_g_atomics(
    mDg: cute.Tensor,
    gbase,
    vals: cute.Tensor,
    tScS: cute.Tensor,
    c0: Int32,
    lane: Int32,
    DM,
    nel: cutlass.Constexpr[int],
):
    if c0 & 3 == 0:
        godd = lane & 1 != 0
        for m4 in cutlass.range_constexpr(nel // 4):
            x0 = vals[4 * m4]
            x1 = vals[4 * m4 + 1]
            x2 = vals[4 * m4 + 2]
            x3 = vals[4 * m4 + 3]
            s0 = x0 if godd else x2
            s1 = x1 if godd else x3
            g0 = cute.arch.shuffle_sync_bfly(s0, 1)
            g1 = cute.arch.shuffle_sync_bfly(s1, 1)
            gv4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gv4[0] = g0 if godd else x0
            gv4[1] = g1 if godd else x1
            gv4[2] = x2 if godd else g0
            gv4[3] = x3 if godd else g1
            gr = Int32(tScS[4 * m4 + 2][0]) if godd else Int32(tScS[4 * m4][0])
            gc = Int32(tScS[4 * m4 + 2][1]) - 2 if godd else Int32(tScS[4 * m4][1])
            if (
                gv4[0] != Float32(0.0)
                or gv4[1] != Float32(0.0)
                or gv4[2] != Float32(0.0)
                or (gv4[3] != Float32(0.0))
            ):
                cute.arch.atomic_add(
                    gptr(mDg, gbase + Int64(gr) * (Int64(2) * DM) + Int64(gc), Float32, 16),
                    gv4.load(),
                )
    else:
        for e in cutlass.range_constexpr(nel):
            if vals[e] != Float32(0.0):
                cute.arch.atomic_add(
                    mDg.iterator
                    + (gbase + Int64(tScS[e][0]) * (Int64(2) * DM) + Int64(tScS[e][1])),
                    vals[e],
                )


@cute.jit
def gate_stage_gk(
    gk_atom: cute.CopyAtom,
    mGk: cute.Tensor,
    s_gk: cute.Tensor,
    s_j: cute.Tensor,
    gkl,
    sgk_n,
    sgk_h,
    wi: Int32,
    l8: Int32,
    gsel: Int32,
    q: Int32,
    g: Int32,
    nb: Int32,
    buf: Int32,
):
    srow0 = 8 * q + gsel
    if srow0 >= nb:
        srow0 = 8 * q
    srow1 = 8 * q + 4 + gsel
    if srow1 >= nb:
        srow1 = 8 * q
    jr0 = s_j[srow0, wi]
    jr1 = s_j[srow1, wi]
    for k in cutlass.range_constexpr(8):
        rr_ = 4 * k + gsel
        jr = jr1 if cutlass.const_expr(k % 2 == 1) else jr0
        gsrc = (
            gkl + Int64(jr) * Int64(sgk_n) + Int64(4 * g + (k >> 1)) * Int64(sgk_h) + Int64(8 * l8)
        ) >> 1
        cute.copy(
            gk_atom,
            cute.make_tensor(gptr(mGk, gsrc, Int32, 16), cute.make_layout(4)),
            cute.make_tensor(
                gptr(
                    s_gk, Int64(wi * 2048 + buf * 1024 + rr_ * 32 + 4 * (l8 ^ (rr_ & 7))), Int32, 16
                ),
                cute.make_layout(4),
            ),
        )


@cute.kernel
def k_gate(
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mHm: cute.Tensor,
    mPar: cute.Tensor,
    mNin: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mIwE: cute.Tensor,
    mWst: cute.Tensor,
    mDD: cute.Tensor,
    mPrec: cute.Tensor,
    mDnbr: cute.Tensor,
    mDnbrAcc: cute.Tensor,
    mDgk: cute.Tensor,
    mTcnt: cute.Tensor,
    N,
    NR,
    row0,
    list_cutoff: Float32,
    cubic: Float32,
    sgq_p,
    sgq_n,
    sgq_h,
    sgk_p,
    sgk_n,
    sgk_h,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mRowBits: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    DBG: cutlass.Constexpr[int] = 0,
    GPF: cutlass.Constexpr[int] = GATE_PF,
    BT: cutlass.Constexpr[bool] = False,
    COUNT_COLS: cutlass.Constexpr[bool] = False,
    mPst: cute.Tensor = None,
    mNpair: cute.Tensor = None,
    GS: cutlass.Constexpr[int] = 1,
    RECT: cutlass.Constexpr[bool] = False,
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    rbx, p, _ = cute.arch.block_idx()
    rb = rbx // GS if cutlass.const_expr(GS > 1) else rbx
    part = rbx - rb * GS if cutlass.const_expr(GS > 1) else Int32(0)
    iz = rb * GATE_W + wi
    NRk = NR if cutlass.const_expr(RECT) else N
    smem = cutlass.utils.SmemAllocator()
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    z4.fill(0.0)
    if iz < NRk:
        zb = (Int64(p) * Int64(NRk) + Int64(iz)) * Int64(CS_ * 3)
        if cutlass.const_expr(CS_ % 32 == 0):
            for zo in cutlass.range(0, CS_ * 3 // 8, 128):
                a32 = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(1, 8)), Float32)
                for zi in cutlass.range_constexpr(4):
                    z8i = zo + zi * 32 + lane
                    if z8i < CS_ * 3 // 8:
                        if cutlass.const_expr(GS == 1) or (8 * z8i // GZ_F) % GS == part:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mDnbrAcc, zb + Int64(8 * z8i), Float32, 16),
                                    cute.make_layout(8),
                                ),
                                a32[None, zi],
                            )
                for zi in cutlass.range_constexpr(4):
                    z8i = zo + zi * 32 + lane
                    if z8i < CS_ * 3 // 8:
                        if cutlass.const_expr(GS == 1) or (8 * z8i // GZ_F) % GS == part:
                            cute.autovec_copy(
                                a32[None, zi],
                                cute.make_tensor(
                                    gptr(mDnbr, zb + Int64(8 * z8i), Float32, 16),
                                    cute.make_layout(8),
                                ),
                            )
        else:
            for z in cutlass.range(part * 32 + lane, CS_ * 3, GS * 32):
                st(mDnbr, zb + Int64(z), ld(mDnbrAcc, zb + Int64(z)))
    if cutlass.const_expr(not RECT):
        if iz < NRk:
            gkz = (Int64(p) * Int64(N) + Int64(iz)) * Int64(HL_ * NB_)
            for qz in cutlass.range_constexpr(HL_ * NB_ // GZ_G):
                if cutlass.const_expr(GS == 1) or qz % GS == part:
                    for zk in cutlass.range_constexpr(GZ_G // 128):
                        cute.autovec_copy(
                            z4,
                            cute.make_tensor(
                                gptr(
                                    mDgk,
                                    gkz + Int64(qz * GZ_G + zk * 128) + Int64(4 * lane),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    i = rb * GATE_W + wi
    hmv = Float32(0.0)
    ddv = cute.make_rmem_tensor(cute.make_layout(HL_), Float32)
    ddv.fill(0.0)
    gqw = cute.make_rmem_tensor(cute.make_layout((4, (HL_ * 32 + 127) // 128)), Int32)
    gqw.fill(0)
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        hmv = ld(mHm, row * Int64(H_) + Int64(lane if lane < HL_ else Int32(0)))
        gqrow = p64 * Int64(sgq_p) + Int64(i) * Int64(sgq_n)
        for t0 in cutlass.range_constexpr((HL_ * 32 + 127) // 128):
            wq = t0 * 128 + 4 * lane
            if cutlass.const_expr((t0 + 1) * 128 > HL_ * 32):
                if wq >= HL_ * 32:
                    wq = Int32(0)
            hq_ = wq >> 5
            cq_ = (wq & 31) * 2
            cute.autovec_copy(
                cute.make_tensor(
                    gptr(mGq, (gqrow + Int64(hq_) * Int64(sgq_h) + Int64(cq_)) >> 1, Int32, 16),
                    cute.make_layout(4),
                ),
                gqw[None, t0],
            )
        lanec = lane if lane < NCHAN else Int32(NCHAN - 1)
        ddrow = row * Int64(HL_ * CD_) + Int64(lanec)
        for hh in cutlass.range_constexpr(HL_):
            ddv[hh] = ld(mDD, ddrow + Int64(hh * CD_))
    if lane >= HL_:
        hmv = Float32(0.0)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    if cutlass.const_expr(BT):
        if iz == N:
            build_tiles(mAmask, mSid, mRowBits, mTT, mTTn, p, N, NW * 32)
    s_j = smem.allocate_tensor(
        Int32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_x = smem.allocate_tensor(
        Float32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_t = smem.allocate_tensor(
        Float32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_kv = smem.allocate_tensor(
        Int32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_rxyz = smem.allocate_tensor(
        Float32, cute.make_layout((4, 32, GATE_W), stride=(1, 4, 128)), byte_alignment=16
    )
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((20 * HL_, GATE_W), stride=(1, 20 * HL_)), byte_alignment=16
    )
    s_gq = smem.allocate_tensor(
        Int32, cute.make_layout((GQ_RS * HL_, GATE_W), stride=(1, GQ_RS * HL_)), byte_alignment=16
    )
    s_gk = smem.allocate_tensor(
        Int32, cute.make_layout((2048, GATE_W), stride=(1, 2048)), byte_alignment=128
    )
    gk_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32, num_bits_per_copy=128
    )
    s_cy = smem.allocate_tensor(
        Float32, cute.make_layout((24 * HL_, GATE_W), stride=(1, 24 * HL_)), byte_alignment=16
    )
    m = ld(mPar, Int64(3))
    cm_m2 = m * Float32(LOG2E)
    cm_c0 = ld(mPar, Int64(0))
    cm_dl = Float32(CM_DELTA)
    KM = Int64(_km(NW))
    cm_hp = cm_prec_half(mHm, KM)
    GRP = HL_ // 4
    KMASK = Int32((1 << 30) - 1)
    l8 = lane & 7
    gsel = lane >> 3
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
        nin = ld(mNin, row)
        ilo = Int32(0)
        if cutlass.const_expr(GS > 1):
            npr = ld(mNpair, row)
            psb = row * (Int64(_km(NW)) + Int64(1))
            ilo = ld(mPst, psb + Int64(npr * part // GS))
            nin = ld(mPst, psb + Int64(npr * (part + 1) // GS))
        if hbits == 0:
            nin = Int32(0)
            ilo = Int32(0)
        for hh in cutlass.range_constexpr(HL_):
            hm_ = cute.arch.shuffle_sync(hmv, hh)
            v_ = ddv[hh] * hm_ if lane < NCHAN else Float32(0.0)
            if lane < 20:
                s_dd[hh * 20 + lane, wi] = v_
        for t0 in cutlass.range_constexpr((HL_ * 32 + 127) // 128):
            wq = t0 * 128 + 4 * lane
            if wq < HL_ * 32:
                gqo = Int64(wi * (GQ_RS * HL_) + (wq >> 5) * GQ_RS + (wq & 31))
                cute.autovec_copy(
                    gqw[None, t0], cute.make_tensor(gptr(s_gq, gqo, Int32, 16), cute.make_layout(4))
                )
        base = row * Int64(CS_)
        gkl = p64 * Int64(sgk_p)
        pbr0 = (p64 * Int64(HL_) * NR64 + Int64(i)) * KM
        wsr0 = (p64 * Int64(HL_) * NR64 + Int64(i)) * Int64(CS_)
        hstep = NR64 * KM
        wstep = NR64 * Int64(CS_)
        last_key = Int32(-1)
        carry_k = Int32(-1)
        cute.arch.sync_warp()
        for m0 in cutlass.range(ilo, nin, 32):
            nb = nin - m0
            if nb > 32:
                nb = Int32(32)
            mi = m0 + lane
            if lane < nb:
                slot_, kv_, j, d, rx, ry, rz = load_rec(mIwI, mIwG, base + Int64(mi))
                env = ld(mIwE, (base + Int64(mi)) * Int64(4))
                s_x[lane, wi] = m * (Float32(1.0) - env)
                s_t[lane, wi] = cut_taper(d, cm_c0, cm_dl)[0]
                s_j[lane, wi] = j
                s_kv[lane, wi] = kv_
                r4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                r4[0] = rx
                r4[1] = ry
                r4[2] = rz
                r4[3] = d
                cute.autovec_copy(
                    r4,
                    cute.make_tensor(
                        gptr(s_rxyz, Int64(wi * 128 + lane * 4), Float32, 16), cute.make_layout(4)
                    ),
                )
            nk = Int32(-1)
            if m0 + nb < nin:
                nk = ld(mIwI, (base + Int64(m0 + nb)) * Int64(4) + Int64(1)) & KMASK
            cute.arch.sync_warp()
            gate_stage_gk(
                gk_atom,
                mGk,
                s_gk,
                s_j,
                gkl,
                sgk_n,
                sgk_h,
                wi,
                l8,
                gsel,
                Int32(0),
                Int32(0),
                nb,
                Int32(0),
            )
            cute.arch.cp_async_commit_group()
            itc = Int32(0)
            if cutlass.const_expr(COUNT_COLS):
                ktc = s_kv[lane, wi] & KMASK if lane < nb else carry_k
                prev = cute.arch.shuffle_sync_up(ktc, offset=1)
                if lane == 0:
                    prev = carry_k
                if lane < nb and ktc != prev:
                    cb = p64 * (N64 + Int64(1))
                    cute.arch.atomic_add(mTcnt.iterator + cb + Int64(s_j[lane, wi]), Int32(1))
                carry_k = cute.arch.shuffle_sync(ktc, nb - 1)
            for q in cutlass.range(4):
                if nb > 8 * q:
                    nbq = nb - 8 * q
                    if nbq > 8:
                        nbq = Int32(8)
                    sl = 8 * q + l8
                    vl = l8 < nbq
                    sls = sl if vl else Int32(0)
                    kvt = s_kv[sls, wi]
                    key = kvt & KMASK if vl else Int32(-1)
                    vp = kvt >> 30 & Int32(1)
                    kprev = last_key
                    if sls > 0:
                        kprev = s_kv[sls - 1, wi] & KMASK
                    knext = nk
                    if sl + 1 < nb:
                        knext = s_kv[sls + 1, wi] & KMASK
                    is_head = vl and key != kprev
                    is_last = vl and key != knext
                    lastv = l8 == nbq - 1
                    k0 = s_kv[8 * q, wi] & KMASK
                    k0p = last_key
                    if q > 0:
                        k0p = s_kv[8 * q - 1, wi] & KMASK
                    g0cont = k0 == k0p
                    anyc = cute.arch.vote_ballot_sync(vl and (not is_head)) != 0
                    jsl = s_j[sls, wi]
                    xs = s_x[sls, wi]
                    ts = s_t[sls, wi]
                    rr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_rxyz, Int64(wi * 128 + sls * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                        rr4,
                    )
                    dsl = rr4[3]
                    invd = cute.math.rcp(
                        dsl if dsl > Float32(1e-06) else Float32(1e-06), approx=True, ftz=True
                    )
                    Yt = real_sh(-rr4[0] * invd, -rr4[1] * invd, -rr4[2] * invd)
                    Y16 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                    for a_ in cutlass.range_constexpr(16):
                        Y16[a_] = Yt[a_]
                    z0 = (dsl - list_cutoff * Float32(0.125)) * (Float32(8.0) / list_cutoff)
                    sh4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    shv = cute.math.exp2(Float32(-0.5 * LOG2E) * z0 * z0, approx=True, ftz=True)
                    ratio = cute.math.exp2(
                        (Float32(2.0) * z0 - Float32(2.0)) * Float32(LOG2E), approx=True, ftz=True
                    )
                    sh4[0] = shv
                    shv = shv * ratio
                    sh4[1] = shv
                    ratio = ratio * Float32(0.01831563888873418)
                    shv = shv * ratio
                    sh4[2] = shv
                    ratio = ratio * Float32(0.01831563888873418)
                    sh4[3] = shv * ratio
                    gkj = gkl + Int64(jsl) * Int64(sgk_n)
                    for g in cutlass.range(GRP):
                        h = 4 * g + gsel
                        hlive = hbits >> h & 1 != 0
                        _gkh = (gkj + Int64(h) * Int64(sgk_h)) >> 1
                        sqh = Int64(wi * (GQ_RS * HL_) + h * GQ_RS)
                        buf = itc & 1
                        gn = g + 1
                        qn = q
                        if gn >= GRP:
                            gn = Int32(0)
                            qn = q + 1
                        if nb > 8 * qn:
                            gate_stage_gk(
                                gk_atom,
                                mGk,
                                s_gk,
                                s_j,
                                gkl,
                                sgk_n,
                                sgk_h,
                                wi,
                                l8,
                                gsel,
                                qn,
                                gn,
                                nb,
                                1 - buf,
                            )
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_warp()
                        itc = itc + 1
                        acc = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        acc.fill(0.0)
                        for r in cutlass.range_constexpr(4):
                            a2v = (acc[2 * r], acc[2 * r + 1])
                            for pc in cutlass.range_constexpr(2):
                                qw = cute.make_tensor(
                                    gptr(s_gq, sqh + Int64(8 * r + 4 * pc), Int32, 16),
                                    cute.make_layout(4),
                                ).load()
                                qlo = (qw << 16).bitcast(Float32)
                                qhi = (qw & Int32(-65536)).bitcast(Float32)
                                qf8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                for a in cutlass.range_constexpr(4):
                                    qf8[2 * a] = qlo[a]
                                    qf8[2 * a + 1] = qhi[a]
                                kw = cute.make_tensor(
                                    gptr(
                                        s_gk,
                                        Int64(
                                            wi * 2048
                                            + buf * 1024
                                            + lane * 32
                                            + 4 * ((2 * r + pc) ^ l8)
                                        ),
                                        Int32,
                                        16,
                                    ),
                                    cute.make_layout(4),
                                ).load()
                                klo = (kw << 16).bitcast(Float32)
                                khi = (kw & Int32(-65536)).bitcast(Float32)
                                for a in cutlass.range_constexpr(4):
                                    ya = 8 * pc + 2 * a
                                    qy = cute.arch.mul_packed_f32x2(
                                        (qf8[2 * a], qf8[2 * a + 1]), (Y16[ya], Y16[ya + 1])
                                    )
                                    a2v = cute.arch.fma_packed_f32x2(qy, (klo[a], khi[a]), a2v)
                            acc[2 * r] = a2v[0]
                            acc[2 * r + 1] = a2v[1]
                        sv = (acc[0] + acc[1]) * sh4[0] + (acc[2] + acc[3]) * sh4[1]
                        sv = sv + ((acc[4] + acc[5]) * sh4[2] + (acc[6] + acc[7]) * sh4[3])
                        sc = gate_soft_w(sv)
                        w = cute.math.exp2((xs + ts * sc) * Float32(LOG2E), approx=True, ftz=True)
                        if vl and hlive:
                            wy2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            wy2[0] = w if sv <= Float32(_GC_A) and sv >= Float32(-_GC_A) else -w
                            wy2[1] = sc
                            wo = (wsr0 + Int64(h) * wstep + Int64(m0 + sl)) * Int64(2)
                            cute.autovec_copy(
                                wy2,
                                cute.make_tensor(gptr(mWst, wo, Float32, 8), cute.make_layout(2)),
                            )
                        wl = w if vl else Float32(0.0)
                        den = wl
                        f19 = monomials(-rr4[0], -rr4[1], -rr4[2], cubic)
                        num = cute.make_rmem_tensor(cute.make_layout(20), Float32)
                        for c in cutlass.range_constexpr(NCHAN):
                            num[c] = wl * f19[c]
                        num[NCHAN] = Float32(0.0)
                        tmax = ts
                        tcnt = Float32(1.0)
                        if anyc:
                            fseg = Int32(1) if is_head else Int32(0)
                            for o in cutlass.range_constexpr(3):
                                dq = 1 << o
                                inr = l8 >= dq
                                ok = inr and fseg == 0
                                tfs = cute.arch.shuffle_sync_up(fseg, offset=dq)
                                tden = cute.arch.shuffle_sync_up(den, offset=dq)
                                den = den + (tden if ok else Float32(0.0))
                                for c in cutlass.range_constexpr(NCHAN):
                                    tn = cute.arch.shuffle_sync_up(num[c], offset=dq)
                                    num[c] = num[c] + (tn if ok else Float32(0.0))
                                tmx = cute.arch.shuffle_sync_up(tmax, offset=dq)
                                tct = cute.arch.shuffle_sync_up(tcnt, offset=dq)
                                ncnt = tct + tcnt if tmx == tmax else (tct if tmx > tmax else tcnt)
                                tcnt = ncnt if ok else tcnt
                                tmax = cute.arch.fmax(tmax, tmx) if ok else tmax
                                fseg = fseg | (tfs if inr else Int32(0))
                            if g0cont:
                                if fseg == 0:
                                    cyb = Int64(wi * (24 * HL_) + h * 24)
                                    for c4_ in cutlass.range_constexpr(5):
                                        cy4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(s_cy, cyb + Int64(4 * c4_), Float32, 16),
                                                cute.make_layout(4),
                                            ),
                                            cy4,
                                        )
                                        for c in cutlass.range_constexpr(4):
                                            if cutlass.const_expr(4 * c4_ + c < NCHAN):
                                                num[4 * c4_ + c] = num[4 * c4_ + c] + cy4[c]
                                    cyt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(s_cy, cyb + Int64(20), Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                        cyt,
                                    )
                                    den = den + cyt[0]
                                    tcnt = (
                                        cyt[2] + tcnt
                                        if cyt[1] == tmax
                                        else (cyt[2] if cyt[1] > tmax else tcnt)
                                    )
                                    tmax = cute.arch.fmax(tmax, cyt[1])
                        if is_last and hlive:
                            dsafe = den if den > Float32(0.0) else Float32(1.0)
                            bias = cute.arch.fmax(cute.math.log2(den, approx=True, ftz=True), cm_m2)
                            rden = cute.math.rcp(dsafe, approx=True, ftz=True)
                            ddh = Int64(wi * (20 * HL_) + h * 20)
                            ea = Float32(0.0)
                            for c4_ in cutlass.range_constexpr(5):
                                dd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_dd, ddh + Int64(4 * c4_), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    dd4,
                                )
                                g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for c in cutlass.range_constexpr(4):
                                    g4[c] = num[4 * c4_ + c] * rden
                                for c in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(4 * c4_ + c < NCHAN):
                                        ea = ea + dd4[c] * g4[c]
                            rec4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            rec4[0] = bias
                            rec4[1] = ea if vp != 0 else Float32(0.0)
                            rec4[2] = ea
                            rec4[3] = rden if vp != 0 else -rden
                            r4o = (pbr0 + Int64(h) * hstep + Int64(key)) * Int64(4)
                            cute.autovec_copy(
                                rec4,
                                cute.make_tensor(
                                    gptr(mPrec, r4o, Float32, 16), cute.make_layout(4)
                                ),
                            )
                            tc2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            tc2[0] = tmax
                            tc2[1] = tcnt
                            cute.autovec_copy(
                                tc2,
                                cute.make_tensor(
                                    gptr(mPrec, cm_hp + r4o, Float32, 8), cute.make_layout(2)
                                ),
                            )
                        if cute.arch.vote_ballot_sync(lastv and (not is_last)) != 0:
                            if lastv:
                                cyb = Int64(wi * (24 * HL_) + h * 24)
                                for c4_ in cutlass.range_constexpr(5):
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            num.iterator + 4 * c4_, cute.make_layout(4)
                                        ),
                                        cute.make_tensor(
                                            gptr(s_cy, cyb + Int64(4 * c4_), Float32, 16),
                                            cute.make_layout(4),
                                        ),
                                    )
                                cyt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                cyt[0] = den
                                cyt[1] = tmax
                                cyt[2] = tcnt
                                cyt[3] = Float32(0.0)
                                cute.autovec_copy(
                                    cyt,
                                    cute.make_tensor(
                                        gptr(s_cy, cyb + Int64(20), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                )
                        cute.arch.sync_warp()
                    cute.arch.sync_warp()
            last_key = s_kv[nb - 1, wi] & KMASK
            cute.arch.sync_warp()
    if lane == 0:
        if cutlass.const_expr(CS_ % 32 == 0 or not RECT):
            cute.arch.cp_async_bulk_wait_group(0, read=True)


@cute.jit
def store_geo(
    s_geo: cute.Tensor,
    wi: Int32,
    lane: Int32,
    d: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    list_cutoff: Float32,
):
    invd = cute.math.rcp(d if d > Float32(1e-06) else Float32(1e-06), approx=True, ftz=True)
    Y = real_sh(-rx * invd, -ry * invd, -rz * invd)
    g20 = cute.make_rmem_tensor(cute.make_layout(20), Float32)
    for a in cutlass.range_constexpr(16):
        g20[a] = Y[a]
    z0 = (d - list_cutoff * Float32(0.125)) * (Float32(8.0) / list_cutoff)
    sh = cute.math.exp2(Float32(-0.5 * LOG2E) * z0 * z0, approx=True, ftz=True)
    ratio = cute.math.exp2(
        (Float32(2.0) * z0 - Float32(2.0)) * Float32(LOG2E), approx=True, ftz=True
    )
    g20[16] = sh
    sh = sh * ratio
    g20[17] = sh
    ratio = ratio * Float32(0.01831563888873418)
    sh = sh * ratio
    g20[18] = sh
    ratio = ratio * Float32(0.01831563888873418)
    g20[19] = sh * ratio
    cute.autovec_copy(
        g20,
        cute.make_tensor(
            gptr(s_geo, Int64(wi * 640 + lane * 20), Float32, 16), cute.make_layout(20)
        ),
    )
    return invd


@cute.jit
def load_y4(s_geo: cute.Tensor, wi: Int32, t: Int32, a4: Int32):
    y4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    cute.autovec_copy(
        cute.make_tensor(
            gptr(s_geo, Int64(wi * 640 + t * 20 + a4), Float32, 16), cute.make_layout(4)
        ),
        y4,
    )
    return y4


@cute.jit
def load_bf8_into(t: cute.Tensor, off, frag: cute.Tensor):
    b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    cute.autovec_copy(
        cute.make_tensor(gptr(t, off, BFloat16, 8), cute.make_layout(4)),
        cute.make_tensor(b8.iterator, cute.make_layout(4)),
    )
    cute.autovec_copy(
        cute.make_tensor(gptr(t, off + Int64(32), BFloat16, 8), cute.make_layout(4)),
        cute.make_tensor(b8.iterator + 4, cute.make_layout(4)),
    )
    for c in cutlass.range_constexpr(8):
        frag[c] = Float32(b8[c])


@cute.jit
def load_bf8_raw(t: cute.Tensor, off, dst: cute.Tensor):
    cute.autovec_copy(
        cute.make_tensor(gptr(t, off, BFloat16, 8), cute.make_layout(4)),
        cute.make_tensor(dst.iterator, cute.make_layout(4)),
    )
    cute.autovec_copy(
        cute.make_tensor(gptr(t, off + Int64(32), BFloat16, 8), cute.make_layout(4)),
        cute.make_tensor(dst.iterator + 4, cute.make_layout(4)),
    )


@cute.jit
def load_img1(
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mIwE: cute.Tensor,
    mWst: cute.Tensor,
    base,
    wsb,
    idx: Int32,
    nin: Int32,
):
    slot = Int32(0)
    kv = Int32(0)
    j = Int32(0)
    d = Float32(0.0)
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    edc = Float32(0.0)
    eda = Float32(0.0)
    edb = Float32(0.0)
    ws = Float32(0.0)
    ys = Float32(0.0)
    if idx < nin:
        slot, kv, j, d, rx, ry, rz = load_rec(mIwI, mIwG, base + Int64(idx))
        re = load_geo4(mIwE, base + Int64(idx))
        edc = re[1]
        eda = re[2]
        edb = re[3]
        wy2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(mWst, (wsb + Int64(idx)) * Int64(2), Float32, 8), cute.make_layout(2)
            ),
            wy2,
        )
        ws = wy2[0]
        ys = wy2[1]
    return (slot, kv, j, d, rx, ry, rz, edc, eda, edb, ws, ys)


@cute.kernel
def k_list_bwd(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mRowBits: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    mPar: cute.Tensor,
    mDD: cute.Tensor,
    mNin: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPrec: cute.Tensor,
    mWst: cute.Tensor,
    mIwE: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mDnbr: cute.Tensor,
    mDg: cute.Tensor,
    mPos: cute.Tensor,
    mDposw: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    N,
    NR,
    row0,
    sgq_p,
    sgq_n,
    sgq_h,
    sgk_p,
    sgk_n,
    sgk_h,
    sdq_p,
    sdq_h,
    sdq_n,
    NLB: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    DBG: cutlass.Constexpr[int] = 0,
    LIST_ONLY: cutlass.Constexpr[bool] = False,
    DQ_DIRECT: cutlass.Constexpr[bool] = False,
    LBS: cutlass.Constexpr[int] = 1,
    RECT: cutlass.Constexpr[bool] = False,
    NOWAIT: cutlass.Constexpr[bool] = False,
    FINAL_DPOS: cutlass.Constexpr[bool] = False,
    XPF: cutlass.Constexpr[bool] = False,
    mDel: cute.Tensor = None,
    DSELF: cutlass.Constexpr[bool] = False,
    SKIPW: cutlass.Constexpr[bool] = False,
    SQC: cutlass.Constexpr[int] = 0,
    SQ_G: Int32 = 1,
    mEpiDqw: cute.Tensor = None,
    mEpiDkw: cute.Tensor = None,
    mEpiDvw: cute.Tensor = None,
    mEpiBm: cute.Tensor = None,
    mEpiDk: cute.Tensor = None,
    mEpiDv: cute.Tensor = None,
    EPI_P: Int32 = 1,
    EPI_NSPLIT: Int32 = 1,
    EPI_TLM: Int32 = 0,
    epi_sdk_p=0,
    epi_sdk_h=0,
    epi_sdk_n=0,
    epi_sdv_p=0,
    epi_sdv_h=0,
    epi_sdv_n=0,
    EPI_SCALE: Float32 = 1.0,
    FUSE_DENSE: cutlass.Constexpr[bool] = False,
    EPI_TAIL: cutlass.Constexpr[bool] = False,
):
    bx, p, _ = cute.arch.block_idx()
    if cutlass.const_expr(FUSE_DENSE):
        if bx >= NLB:
            cute.arch.griddepcontrol_wait()
    elif cutlass.const_expr(NOWAIT):
        gxl, _, _ = cute.arch.grid_dim()
        if bx == gxl - 1:
            cute.arch.griddepcontrol_wait()
    elif cutlass.const_expr(not SKIPW):
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    if cutlass.const_expr(_LB_TAIL_FIRST and FINAL_DPOS and SQC and not NOWAIT):
        gxr, _, _ = cute.arch.grid_dim()
        nfx = gxr - NLB
        bx = bx + NLB if bx < nfx else bx - nfx
    if bx < NLB:
        if cutlass.const_expr(
            (WANT_GEOM or _LB_RING_NOGEOM) and (NW <= (CB_ + 31) // 32 or HL_ >= LB_RING_LARGE_HL)
        ):
            list_bwd_body(
                mDisp,
                mDist,
                mCol,
                mGq,
                mGk,
                mHm,
                mAmask,
                mSid,
                mPar,
                mDD,
                mNin,
                mIwI,
                mIwG,
                mPrec,
                mWst,
                mIwE,
                mDgq,
                mDgk,
                mDpar,
                mDnbr,
                N,
                sgq_p,
                sgq_n,
                sgq_h,
                sgk_p,
                sgk_n,
                sgk_h,
                p,
                bx,
                list_cutoff,
                cubic,
                NW,
                WANT_GEOM,
                WANT_PARAMS,
                LBS,
                NR,
                row0,
                RECT,
                (LB_SRING or _LB_SRING_ALL) if cutlass.const_expr(NW <= (CB_ + 31) // 32) else True,
                LIST_ONLY,
                XPF,
                mDel,
                DSELF,
            )
        elif cutlass.const_expr(WANT_GEOM):
            list_bwd_body_r3(
                mDisp,
                mDist,
                mCol,
                mGq,
                mGk,
                mHm,
                mAmask,
                mSid,
                mPar,
                mDD,
                mNin,
                mIwI,
                mIwG,
                mPrec,
                mWst,
                mIwE,
                mDgq,
                mDgk,
                mDpar,
                mDnbr,
                N,
                sgq_p,
                sgq_n,
                sgq_h,
                sgk_p,
                sgk_n,
                sgk_h,
                p,
                bx,
                list_cutoff,
                cubic,
                NW,
                WANT_GEOM,
                WANT_PARAMS,
                NR,
                row0,
                RECT,
            )
        else:
            list_bwd_body_ph(
                mDisp,
                mDist,
                mCol,
                mGq,
                mGk,
                mHm,
                mAmask,
                mSid,
                mPar,
                mDD,
                mNin,
                mIwI,
                mIwG,
                mPrec,
                mWst,
                mIwE,
                mDgq,
                mDgk,
                mDpar,
                mDnbr,
                N,
                sgq_p,
                sgq_n,
                sgq_h,
                sgk_p,
                sgk_n,
                sgk_h,
                bx % HL_,
                p,
                bx // HL_,
                list_cutoff,
                cubic,
                NW,
                WANT_GEOM,
                WANT_PARAMS,
                DBG,
                NR,
                row0,
                RECT,
            )
    elif cutlass.const_expr(FUSE_DENSE):
        et, _, _ = cute.arch.thread_idx()
        ent = cute.arch.block_dim()[0]
        eT = cute.ceil_div(N, 64)
        eNW = cute.ceil_div(eT, 32)
        dense_cast_body(
            mEpiDqw,
            mHm,
            mDq,
            mDposw,
            mDposAcc,
            mDposOut,
            mEpiBm,
            eT,
            eNW,
            EPI_TLM,
            EPI_SCALE,
            EPI_P,
            N,
            row0,
            sdq_p,
            sdq_h,
            sdq_n,
            mEpiDkw,
            mEpiDvw,
            mEpiDk,
            mEpiDv,
            epi_sdk_p,
            epi_sdk_h,
            epi_sdk_n,
            epi_sdv_p,
            epi_sdv_h,
            epi_sdv_n,
            EPI_NSPLIT,
            NR,
            RECT,
            WANT_GEOM,
            EPI_TAIL,
            bx - NLB,
            p,
            et,
            ent,
            H_,
            HL_,
            0 if H_ <= 32 else HL_,
        )
    elif cutlass.const_expr(not NOWAIT):
        NHC = HL_ if cutlass.const_expr(LIST_ONLY) else H_
        ndq = (
            cute.ceil_div(NHC * N, DQ_ROWS)
            if cutlass.const_expr(NW > RUN_NW and (not DQ_DIRECT))
            else Int32(0)
        )
        bq = bx - NLB
        if bq < ndq:
            if cutlass.const_expr(WANT_GEOM):
                dq_cast_body_128(mDqw, mDq, mHm, N, sdq_p, sdq_h, sdq_n, bq, p, NHC)
            else:
                dq_cast_body(mDqw, mDq, mHm, N, sdq_p, sdq_h, sdq_n, bq, p, NHC)
        elif cutlass.const_expr(FINAL_DPOS):
            if cutlass.const_expr(SQC):
                fin_rows = cute.arch.block_dim()[0] // (16 if cutlass.const_expr(WANT_GEOM) else 8)
                nfin = (N + fin_rows - 1) // fin_rows
                if bq - ndq < nfin:
                    dense_grad_direct_body(
                        mPos,
                        mAmask,
                        mSid,
                        mRowBits,
                        mTT,
                        mTTn,
                        mPar,
                        mHm,
                        mDg,
                        mDpar,
                        mDposAcc,
                        mDposOut,
                        N,
                        NW * 32,
                        bq - ndq,
                        p,
                        WANT_GEOM,
                        WANT_PARAMS,
                        16 if cutlass.const_expr(WANT_GEOM) else 8,
                    )
                else:
                    split_dq_cast(
                        mTT,
                        mTTn,
                        mDqw,
                        mDq,
                        mHm,
                        N,
                        sdq_p,
                        sdq_h,
                        sdq_n,
                        bq - ndq - nfin,
                        p,
                        SQ_G,
                        NW,
                        SQC,
                    )
            else:
                dense_grad_direct_body(
                    mPos,
                    mAmask,
                    mSid,
                    mRowBits,
                    mTT,
                    mTTn,
                    mPar,
                    mHm,
                    mDg,
                    mDpar,
                    mDposAcc,
                    mDposOut,
                    N,
                    NW * 32,
                    bq - ndq,
                    p,
                    WANT_GEOM,
                    WANT_PARAMS,
                )
        elif cutlass.const_expr(
            NW <= (CB_ + 31) // 32 and (WANT_GEOM or WANT_PARAMS) and (not LIST_ONLY)
        ):
            ntl = cute.ceil_div(N, TILE)
            bd = bq - ndq
            dense_grad_body(
                mPos,
                mAmask,
                mSid,
                mPar,
                mHm,
                mDg,
                mDposw,
                mDpar,
                N,
                NW * 32,
                bd // ntl,
                bd - bd // ntl * ntl,
                p,
                128 if cutlass.const_expr(WANT_GEOM) else NTHR,
                WANT_GEOM,
                WANT_PARAMS,
            )


@cute.jit
def list_bwd_body(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mDD: cute.Tensor,
    mNin: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPrec: cute.Tensor,
    mWst: cute.Tensor,
    mIwE: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDnbr: cute.Tensor,
    N,
    sgq_p,
    sgq_n,
    sgq_h,
    sgk_p,
    sgk_n,
    sgk_h,
    p: Int32,
    rb: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    LBS: cutlass.Constexpr[int] = 1,
    NR=0,
    row0=0,
    RECT: cutlass.Constexpr[bool] = False,
    SRING: cutlass.Constexpr[bool] = False,
    PF0: cutlass.Constexpr[bool] = False,
    XPF: cutlass.Constexpr[bool] = False,
    mDel: cute.Tensor = None,
    DSELF: cutlass.Constexpr[bool] = False,
):
    LBPF = 0 if cutlass.const_expr(SRING or PF0) else LB_PF
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    LBW = 4
    smem = cutlass.utils.SmemAllocator()
    s_geo = smem.allocate_tensor(
        Float32, cute.make_layout((20, 32, LBW), stride=(1, 20, 640)), byte_alignment=16
    )
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((20, HL_, LBW), stride=(1, 20, 20 * HL_)), byte_alignment=16
    )
    s_dp = smem.allocate_tensor(
        Float32, cute.make_layout((3, LBW), stride=(1, 3)), byte_alignment=16
    )
    s_invd = s_dp
    if cutlass.const_expr(WANT_GEOM):
        s_invd = smem.allocate_tensor(
            Float32, cute.make_layout((32, LBW), stride=(1, 32)), byte_alignment=16
        )
    s_c = s_dp
    if cutlass.const_expr(WANT_GEOM or _LB_RING_NOGEOM):
        s_c = smem.allocate_tensor(
            Float32,
            cute.make_layout((NB_, 32, LBW), stride=(1, SC_RS2, SC_RS2 * 32)),
            byte_alignment=16,
        )
    m = ld(mPar, Int64(3))
    c0 = ld(mPar, Int64(0))
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    NRk = NR if cutlass.const_expr(RECT) else N
    KM = Int64(_km(NW))
    hsel = lane >> 4
    c4 = lane & 15
    rr = c4 >> 2
    ya = (c4 & 3) * 4
    s_t = smem.allocate_tensor(
        Float32, cute.make_layout((ST_RS * 32, LBW), stride=(1, ST_RS * 32)), byte_alignment=16
    )
    s_gs = s_t
    if cutlass.const_expr(SRING and LBPF == 0):
        s_gs = smem.allocate_tensor(
            BFloat16, cute.make_layout((2 * LB_HPL * 32 * 4 * LBW,)), byte_alignment=128
        )
    gs_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), BFloat16, num_bits_per_copy=64
    )
    gq24 = cute.make_rmem_tensor(cute.make_layout(LB_GQ), Float32)
    gq24.fill(0.0)
    dgq24 = cute.make_rmem_tensor(cute.make_layout(LB_GQ), Float32)
    dgq24.fill(0.0)
    dp0 = Float32(0.0)
    dp1 = Float32(0.0)
    dp2 = Float32(0.0)
    fpar = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    fpar.fill(0.0)
    cm_tt = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cm_ext = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    cm_dl = Float32(CM_DELTA)
    cm_hp = cm_prec_half(mHm, Int64(_km(NW)))
    cm_T = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    i = rb * (LBW // LBS) + wi // LBS
    part = wi % LBS
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        am = ld(mAmask, rowc)
        sd = ld(mSid, rowc)
        nin = ld(mNin, row)
        hmv = Float32(0.0)
        if lane < HL_:
            hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        hbits = cute.arch.vote_ballot_sync(lane < HL_ and hmv != Float32(0.0))
        if am == 0 or sd < 0 or nin <= 0:
            hbits = Int32(0)
        for t0 in cutlass.range_constexpr(0, HL_ * 20, 32):
            t = t0 + lane
            hh = t // 20
            c_ = t - hh * 20
            hm_ = cute.arch.shuffle_sync(hmv, hh if hh < HL_ else Int32(0))
            if t < HL_ * 20:
                v_ = Float32(0.0)
                if c_ < NCHAN:
                    v_ = ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(c_)) * hm_
                if cutlass.const_expr(DSELF):
                    if c_ == NCHAN:
                        v_ = ld(mDel, (p64 * Int64(H_) + Int64(hh)) * NR64 + Int64(i))
                s_dd[c_, hh, wi] = v_
        if lane == 0:
            s_t[HL_, wi] = cute.math.exp2(m * Float32(LOG2E))
        cute.arch.sync_warp()
        nend = nin if hbits != 0 else Int32(0)
        ilo = Int32(0)
        if cutlass.const_expr(LBS > 1):
            ilo = nend * part // LBS
            nend = nend * (part + 1) // LBS
        base = row * Int64(CS_)
        prw = (p64 * Int64(HL_) * NR64 + Int64(i)) * KM
        wsw = (p64 * Int64(HL_) * NR64 + Int64(i)) * Int64(CS_)
        gkp = p64 * Int64(sgk_p) + Int64(hsel) * Int64(sgk_h) + Int64(4 * c4)
        dkp = p64 * N64 * Int64(HL_ * NB_) + Int64(hsel * NB_ + 4 * c4)
        gqr = (
            p64 * Int64(sgq_p)
            + Int64(i) * Int64(sgq_n)
            + Int64(hsel) * Int64(sgq_h)
            + Int64(4 * c4)
        )
        if cutlass.const_expr(LBS == 1):
            for k in cutlass.range_constexpr(LB_HPL):
                b4h = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mGq, gqr + Int64(2 * k) * Int64(sgq_h), BFloat16, 8),
                        cute.make_layout(4),
                    ),
                    b4h,
                )
                for c in cutlass.range_constexpr(4):
                    gq24[4 * k + c] = Float32(b4h[c])
        for m0 in cutlass.range(ilo, nend, 32):
            nb = nend - m0
            if nb > 32:
                nb = Int32(32)
            inb = lane < nb
            slot = Int32(0)
            kv = Int32(0)
            j = Int32(0)
            d = Float32(0.0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            edc = Float32(0.0)
            eda = Float32(0.0)
            edb = Float32(0.0)
            if inb:
                slot, kv, j, d, rx, ry, rz = load_rec(mIwI, mIwG, base + Int64(m0 + lane))
                if cutlass.const_expr(WANT_PARAMS):
                    re = load_geo4(mIwE, base + Int64(m0 + lane))
                    edc = re[1]
                    eda = re[2]
                    edb = re[3]
                else:
                    edc = ld(mIwE, (base + Int64(m0 + lane)) * Int64(4) + Int64(1))
                invd_geo = store_geo(s_geo, wi, lane, d, rx, ry, rz, list_cutoff)
                if cutlass.const_expr(WANT_GEOM):
                    s_invd[lane, wi] = invd_geo
            cm_tt[0], cm_tt[1] = cut_taper(d, c0, cm_dl)
            cm_em = s_t[HL_, wi]
            cm_ext[0] = Float32(0.0)
            valid = inb and kv >> 30 != 0
            kq = Int64(kv & Int32((1 << 30) - 1))
            cm_T[0] = Float32(-1.0)
            cm_T[1] = Float32(0.0)
            if valid and cm_tt[1] != Float32(0.0):
                cm_q0 = cm_hp + (
                    prw + Int64(cute.arch.popc((hbits & -hbits) - 1)) * NR64 * KM + kq
                ) * Int64(4)
                cm_T[0] = ld(mPrec, cm_q0)
                cm_T[1] = cute.math.rcp(ld(mPrec, cm_q0 + Int64(1)), approx=True, ftz=True)
            cm_pb = cm_hp + (prw + kq) * Int64(4) + Int64(2)
            cm_hs = NR64 * KM * Int64(4)
            f19 = monomials(-rx, -ry, -rz, cubic)
            sds = Float32(0.0)
            ddg = cute.make_rmem_tensor(cute.make_layout(NCHAN), Float32)
            ddg.fill(0.0)
            for hg in cutlass.range_constexpr(HL_ // LB_HG):
                prg = cute.make_rmem_tensor(cute.make_layout((4, LB_HG)), Float32)
                prg.fill(0.0)
                wsg = cute.make_rmem_tensor(cute.make_layout(LB_HG), Float32)
                wsg.fill(0.0)
                cm_yq = cute.make_rmem_tensor(cute.make_layout(LB_HG), Float32)
                cm_yq.fill(0.0)
                cm_xq = cute.make_rmem_tensor(cute.make_layout(LB_HG), Float32)
                cm_xq.fill(0.0)
                for hq in cutlass.range_constexpr(LB_HG):
                    h = LB_HG * hg + hq
                    if hbits >> h & 1 != 0:
                        if valid:
                            prg[None, hq].store(
                                load_geo4(mPrec, prw + Int64(h) * NR64 * KM + kq).load()
                            )
                            if cutlass.const_expr(XPF):
                                if cm_tt[1] != Float32(0.0):
                                    cm_xq[hq] = ld(mPrec, cm_pb + Int64(h) * cm_hs)
                        if inb:
                            wy2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            wo = (wsw + Int64(h) * NR64 * Int64(CS_) + Int64(m0 + lane)) * Int64(2)
                            cute.autovec_copy(
                                cute.make_tensor(gptr(mWst, wo, Float32, 8), cute.make_layout(2)),
                                wy2,
                            )
                            wsg[hq] = wy2[0]
                            cm_yq[hq] = wy2[1]
                for hq in cutlass.range_constexpr(LB_HG):
                    h = LB_HG * hg + hq
                    tv = Float32(0.0)
                    if hbits >> h & 1 != 0:
                        if valid:
                            if cutlass.const_expr(DSELF):
                                dlh = s_dd[NCHAN, h, wi]
                                if dlh > Float32(0.5 * UQ_DEAD):
                                    prg[1, hq] = prg[1, hq] - prg[0, hq] * dlh
                            wsA = wsg[hq]
                            w = wsA if wsA > Float32(0.0) else -wsA
                            wr = w * prg[3, hq]
                            gf = wr * prg[0, hq]
                            F = Float32(0.0)
                            for cq in cutlass.range_constexpr(5):
                                dd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(
                                            s_dd,
                                            Int64(wi * (20 * HL_) + h * 20 + 4 * cq),
                                            Float32,
                                            16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    dd4,
                                )
                                for c4_ in cutlass.range_constexpr(4):
                                    c = 4 * cq + c4_
                                    if cutlass.const_expr(c < NCHAN):
                                        F = F + dd4[c4_] * f19[c]
                                        ddg[c] = ddg[c] + gf * dd4[c4_]
                            ds = wr * (
                                prg[1, hq]
                                * (
                                    Float32(0.0)
                                    if prg[3, hq] * cm_em > Float32(1.0)
                                    else Float32(1.0)
                                )
                                + prg[0, hq] * (F - prg[2, hq])
                            )
                            tv = ds * cm_tt[0] * cm_satp(wsA, cm_yq[hq])
                            cm_ext[0] = cm_ext[0] + ds * cm_yq[hq]
                            if cm_tt[0] == cm_T[0]:
                                if cutlass.const_expr(XPF):
                                    cm_ext[0] = cm_ext[0] + prg[1, hq] * cm_xq[hq] * cm_T[1]
                                else:
                                    cm_ext[0] = (
                                        cm_ext[0]
                                        + prg[1, hq] * ld(mPrec, cm_pb + Int64(h) * cm_hs) * cm_T[1]
                                    )
                            if cutlass.const_expr(WANT_PARAMS):
                                dp0 = dp0 + ds * edc
                                dp1 = dp1 + ds * eda
                                dp2 = dp2 + ds * edb
                            sds = sds + ds
                    s_t[lane * ST_RS + h, wi] = tv
            gvalid = valid and d > Float32(0.0)
            gbx = Float32(0.0)
            gby = Float32(0.0)
            gbz = Float32(0.0)
            if gvalid:
                invde = cute.math.rcp(d, approx=True, ftz=True)
                ef = sds * m * c0 * edc * (invde * invde)
                ef = ef + cm_tt[1] * cm_ext[0] * invde
                if cutlass.const_expr(WANT_PARAMS):
                    fpar[0] = fpar[0] - cm_tt[1] * cm_ext[0]
                mgx, mgy, mgz = mono_grad_dot(ddg, -rx, -ry, -rz, cubic)
                gbx = ef * rx + mgx
                gby = ef * ry + mgy
                gbz = ef * rz + mgz
            cute.arch.sync_warp()
            if cutlass.const_expr(LBS != 1):
                for k in cutlass.range_constexpr(LB_HPL):
                    b4i = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mGq, gqr + Int64(2 * k) * Int64(sgq_h), BFloat16, 8),
                            cute.make_layout(4),
                        ),
                        b4i,
                    )
                    for c in cutlass.range_constexpr(4):
                        gq24[4 * k + c] = Float32(b4i[c])
            NBUF = LBPF + 1
            g6 = cute.make_rmem_tensor(cute.make_layout((4, LB_HPL, NBUF)), BFloat16)
            if cutlass.const_expr(SRING and LBPF == 0):
                jq = cute.arch.shuffle_sync(j, 0)
                for k in cutlass.range_constexpr(LB_HPL):
                    cute.copy(
                        gs_atom,
                        cute.make_tensor(
                            gptr(
                                mGk,
                                gkp + Int64(jq) * Int64(sgk_n) + Int64(2 * k) * Int64(sgk_h),
                                BFloat16,
                                8,
                            ),
                            cute.make_layout(4),
                        ),
                        cute.make_tensor(
                            gptr(s_gs, Int64((wi * 2 * LB_HPL + k) * 128 + lane * 4), BFloat16, 8),
                            cute.make_layout(4),
                        ),
                    )
                cute.arch.cp_async_commit_group()
            for pf in cutlass.range_constexpr(LBPF):
                jp = cute.arch.shuffle_sync(j, pf)
                if pf < nb:
                    for k in cutlass.range_constexpr(LB_HPL):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(
                                    mGk,
                                    gkp + Int64(jp) * Int64(sgk_n) + Int64(2 * k) * Int64(sgk_h),
                                    BFloat16,
                                    8,
                                ),
                                cute.make_layout(4),
                            ),
                            g6[None, k, pf],
                        )
            for t0 in cutlass.range(0, nb, NBUF):
                for u in cutlass.range_constexpr(NBUF):
                    t = t0 + u
                    tn = t + LBPF
                    jn = cute.arch.shuffle_sync(j, tn & 31)
                    if tn < nb and cutlass.const_expr(not (SRING and LBPF == 0)):
                        for k in cutlass.range_constexpr(LB_HPL):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(
                                        mGk,
                                        gkp
                                        + Int64(jn) * Int64(sgk_n)
                                        + Int64(2 * k) * Int64(sgk_h),
                                        BFloat16,
                                        8,
                                    ),
                                    cute.make_layout(4),
                                ),
                                g6[None, k, (u + LBPF) % NBUF],
                            )
                    if cutlass.const_expr(SRING and LBPF == 0):
                        t1 = t + 1
                        j1 = cute.arch.shuffle_sync(j, t1 & 31)
                        if t1 < nb:
                            for k in cutlass.range_constexpr(LB_HPL):
                                cute.copy(
                                    gs_atom,
                                    cute.make_tensor(
                                        gptr(
                                            mGk,
                                            gkp
                                            + Int64(j1) * Int64(sgk_n)
                                            + Int64(2 * k) * Int64(sgk_h),
                                            BFloat16,
                                            8,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(
                                        gptr(
                                            s_gs,
                                            Int64(
                                                ((wi * 2 + (t1 & 1)) * LB_HPL + k) * 128 + lane * 4
                                            ),
                                            BFloat16,
                                            8,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                        if t < nb:
                            for k in cutlass.range_constexpr(LB_HPL):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(
                                            s_gs,
                                            Int64(
                                                ((wi * 2 + (t & 1)) * LB_HPL + k) * 128 + lane * 4
                                            ),
                                            BFloat16,
                                            8,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    g6[None, k, u],
                                )
                    jt = cute.arch.shuffle_sync(j, t & 31)
                    if t < nb:
                        y4 = load_y4(s_geo, wi, t, ya)
                        shr = s_geo[16 + rr, t, wi]
                        ph01 = cute.arch.mul_packed_f32x2((shr, shr), (y4[0], y4[1]))
                        ph23 = cute.arch.mul_packed_f32x2((shr, shr), (y4[2], y4[3]))
                        cv01 = (Float32(0.0), Float32(0.0))
                        cv23 = (Float32(0.0), Float32(0.0))
                        gkb = dkp + Int64(jt) * Int64(HL_ * NB_)
                        for k in cutlass.range_constexpr(LB_HPL):
                            tv = s_t[t * ST_RS + 2 * k + hsel, wi]
                            g6w = g6[None, k, u].load().bitcast(Int32)
                            g6lo = (g6w << 16).bitcast(Float32)
                            g6hi = (g6w & Int32(-65536)).bitcast(Float32)
                            g0 = g6lo[0]
                            g1 = g6hi[0]
                            g2 = g6lo[1]
                            g3 = g6hi[1]
                            tp01 = cute.arch.mul_packed_f32x2((tv, tv), ph01)
                            tp23 = cute.arch.mul_packed_f32x2((tv, tv), ph23)
                            q01 = cute.arch.fma_packed_f32x2(
                                tp01, (g0, g1), (dgq24[4 * k], dgq24[4 * k + 1])
                            )
                            q23 = cute.arch.fma_packed_f32x2(
                                tp23, (g2, g3), (dgq24[4 * k + 2], dgq24[4 * k + 3])
                            )
                            dgq24[4 * k] = q01[0]
                            dgq24[4 * k + 1] = q01[1]
                            dgq24[4 * k + 2] = q23[0]
                            dgq24[4 * k + 3] = q23[1]
                            v01 = cute.arch.mul_packed_f32x2(tp01, (gq24[4 * k], gq24[4 * k + 1]))
                            v23 = cute.arch.mul_packed_f32x2(
                                tp23, (gq24[4 * k + 2], gq24[4 * k + 3])
                            )
                            va = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            va[0] = v01[0]
                            va[1] = v01[1]
                            va[2] = v23[0]
                            va[3] = v23[1]
                            cute.arch.atomic_add(
                                gptr(mDgk, gkb + Int64(2 * k * NB_), Float32, 16), va.load()
                            )
                            tg01 = cute.arch.mul_packed_f32x2((tv, tv), (g0, g1))
                            tg23 = cute.arch.mul_packed_f32x2((tv, tv), (g2, g3))
                            cv01 = cute.arch.fma_packed_f32x2(
                                tg01, (gq24[4 * k], gq24[4 * k + 1]), cv01
                            )
                            cv23 = cute.arch.fma_packed_f32x2(
                                tg23, (gq24[4 * k + 2], gq24[4 * k + 3]), cv23
                            )
                        cvv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cvv[0] = cv01[0] + cute.arch.shuffle_sync_bfly(cv01[0], 16)
                        cvv[1] = cv01[1] + cute.arch.shuffle_sync_bfly(cv01[1], 16)
                        cvv[2] = cv23[0] + cute.arch.shuffle_sync_bfly(cv23[0], 16)
                        cvv[3] = cv23[1] + cute.arch.shuffle_sync_bfly(cv23[1], 16)
                        if hsel == 0:
                            cute.autovec_copy(
                                cvv,
                                cute.make_tensor(
                                    gptr(
                                        s_c,
                                        Int64(wi * (SC_RS2 * 32) + t * SC_RS2 + 4 * (c4 ^ t & 7)),
                                        Float32,
                                        16,
                                    ),
                                    cute.make_layout(4),
                                ),
                            )
            if cutlass.const_expr(WANT_GEOM):
                cute.arch.sync_warp()
                if inb:
                    px = Float32(0.0)
                    py = Float32(0.0)
                    pz = Float32(0.0)
                    if gvalid:
                        invd = s_invd[lane, wi]
                        Y = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_geo, Int64(wi * 640 + lane * 20), Float32, 16),
                                cute.make_layout(16),
                            ),
                            Y,
                        )
                        sh4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_geo, Int64(wi * 640 + lane * 20 + 16), Float32, 16),
                                cute.make_layout(4),
                            ),
                            sh4,
                        )
                        kzd = -(Float32(64.0) / (list_cutoff * list_cutoff)) * d
                        A = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        A.fill(0.0)
                        e = Float32(0.0)
                        for r in cutlass.range_constexpr(4):
                            shr = sh4[r]
                            krr = kzd * (d - list_cutoff * Float32((r + 0.5) / 4.0)) * shr
                            Cr = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                            for cq in cutlass.range_constexpr(4):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(
                                            s_c,
                                            Int64(
                                                wi * (SC_RS2 * 32)
                                                + lane * SC_RS2
                                                + 4 * (4 * r + cq ^ lane & 7)
                                            ),
                                            Float32,
                                            16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(Cr.iterator + 4 * cq, cute.make_layout(4)),
                                )
                            for a in cutlass.range_constexpr(16):
                                la = 0 if a == 0 else 1 if a < 4 else 2 if a < 9 else 3
                                A[a] = A[a] + Cr[a] * shr
                                if cutlass.const_expr(la == 0):
                                    e = e + Cr[a] * Y[a] * krr
                                else:
                                    e = e + Cr[a] * Y[a] * (krr - Float32(la) * shr)
                        x = Y[1]
                        y = Y[2]
                        z = Y[3]
                        x2, y2, z2 = (x * x, y * y, z * z)
                        xy, xz, yz = (Y[4], Y[7], Y[5])
                        wx = A[1] + A[4] * y + Float32(2.0) * (A[8] - A[6]) * x + A[7] * z
                        wx = (
                            wx
                            + (Float32(6.0) * A[9] - Float32(2.0) * A[11]) * xy
                            + A[10] * yz
                            + (Float32(2.0) * A[14] - Float32(6.0) * A[12]) * xz
                        )
                        wx = (
                            wx
                            + A[13] * (Float32(4.0) * z2 - Float32(3.0) * x2 - y2)
                            + A[15] * (Float32(3.0) * Y[8])
                        )
                        wy = A[2] + A[4] * x + A[5] * z - Float32(2.0) * (A[6] + A[8]) * y
                        wy = (
                            wy
                            + A[9] * (Float32(3.0) * Y[8])
                            + A[10] * xz
                            + A[11] * (Float32(4.0) * z2 - x2 - Float32(3.0) * y2)
                        )
                        wy = (
                            wy
                            - (Float32(6.0) * A[12] + Float32(2.0) * A[14]) * yz
                            - (Float32(2.0) * A[13] + Float32(6.0) * A[15]) * xy
                        )
                        wz = (
                            A[3]
                            + A[5] * y
                            + Float32(4.0) * A[6] * z
                            + A[7] * x
                            + A[10] * xy
                            + Float32(8.0) * A[11] * yz
                        )
                        wz = (
                            wz
                            + A[12] * (Float32(6.0) * z2 - Float32(3.0) * (x2 + y2))
                            + Float32(8.0) * A[13] * xz
                            + A[14] * Y[8]
                        )
                        f = -invd
                        px = gbx + f * (wx + e * x)
                        py = gby + f * (wy + e * y)
                        pz = gbz + f * (wz + e * z)
                    db = (base + Int64(slot)) * Int64(3)
                    if gvalid:
                        st(mDnbr, db, ld(mDnbr, db) + px)
                        st(mDnbr, db + Int64(1), ld(mDnbr, db + Int64(1)) + py)
                        st(mDnbr, db + Int64(2), ld(mDnbr, db + Int64(2)) + pz)
            cute.arch.sync_warp()
        if cutlass.const_expr(LBS == 1):
            for k in cutlass.range_constexpr(LB_HPL):
                ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for c in cutlass.range_constexpr(4):
                    ov[c] = dgq24[4 * k + c]
                cute.autovec_copy(
                    ov,
                    cute.make_tensor(
                        gptr(
                            mDgq,
                            (row * Int64(HL_) + Int64(2 * k + hsel)) * Int64(NB_) + Int64(4 * c4),
                            Float32,
                            16,
                        ),
                        cute.make_layout(4),
                    ),
                )
    if cutlass.const_expr(LBS > 1):
        for k in cutlass.range_constexpr(LB_GQ):
            s_c[lane, k, wi] = dgq24[k]
    if cutlass.const_expr(WANT_PARAMS):
        dp0 = cute.arch.warp_reduction_sum(dp0 * -m)
        dp0 = dp0 + cute.arch.warp_reduction_sum(fpar[0])
        dp1 = cute.arch.warp_reduction_sum(dp1 * -m)
        dp2 = cute.arch.warp_reduction_sum(dp2 * -m)
        if lane == 0:
            s_dp[0, wi] = dp0
            s_dp[1, wi] = dp1
            s_dp[2, wi] = dp2
    if cutlass.const_expr(WANT_PARAMS or LBS > 1):
        cute.arch.barrier()
    if cutlass.const_expr(WANT_PARAMS):
        if wi == 0 and lane < 3:
            dpa = Float32(0.0)
            for w in cutlass.range_constexpr(LBW):
                dpa = dpa + s_dp[lane, w]
            cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(lane)), dpa)
    if cutlass.const_expr(LBS > 1):
        if part == 0 and i < NRk:
            rowq = p64 * NR64 + Int64(i)
            for q in cutlass.range_constexpr(1, LBS):
                for k in cutlass.range_constexpr(LB_GQ):
                    dgq24[k] = dgq24[k] + s_c[lane, k, wi + q]
            for k in cutlass.range_constexpr(LB_HPL):
                ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for c in cutlass.range_constexpr(4):
                    ov[c] = dgq24[4 * k + c]
                cute.autovec_copy(
                    ov,
                    cute.make_tensor(
                        gptr(
                            mDgq,
                            (rowq * Int64(HL_) + Int64(2 * k + hsel)) * Int64(NB_) + Int64(4 * c4),
                            Float32,
                            16,
                        ),
                        cute.make_layout(4),
                    ),
                )


@cute.jit
def list_bwd_body_r3(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mDD: cute.Tensor,
    mNin: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPrec: cute.Tensor,
    mWst: cute.Tensor,
    mIwE: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDnbr: cute.Tensor,
    N,
    sgq_p,
    sgq_n,
    sgq_h,
    sgk_p,
    sgk_n,
    sgk_h,
    p: Int32,
    rb: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    NR,
    row0,
    RECT: cutlass.Constexpr[bool] = False,
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    LBW = 4
    smem = cutlass.utils.SmemAllocator()
    s_geo = smem.allocate_tensor(
        Float32, cute.make_layout((20, 32, LBW), stride=(1, 20, 640)), byte_alignment=16
    )
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((20, HL_, LBW), stride=(1, 20, 20 * HL_)), byte_alignment=16
    )
    s_dp = smem.allocate_tensor(
        Float32, cute.make_layout((3, LBW), stride=(1, 3)), byte_alignment=16
    )
    s_invd = s_dp
    if cutlass.const_expr(WANT_GEOM):
        s_invd = smem.allocate_tensor(
            Float32, cute.make_layout((32, LBW), stride=(1, 32)), byte_alignment=16
        )
    s_c = s_dp
    if cutlass.const_expr(WANT_GEOM):
        s_c = smem.allocate_tensor(
            Float32,
            cute.make_layout((NB_, 32, LBW), stride=(1, SC_RS, SC_RS * 32)),
            byte_alignment=16,
        )
    m = ld(mPar, Int64(3))
    c0 = ld(mPar, Int64(0))
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    KM = Int64(_km(NW))
    q8 = lane & 7
    ig = lane >> 3
    rs0 = q8 >> 2
    a4 = (q8 & 3) * 4
    dp0 = Float32(0.0)
    dp1 = Float32(0.0)
    dp2 = Float32(0.0)
    fpar = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    fpar.fill(0.0)
    cm_tt = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cm_ext = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    cm_T = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cm_dl = Float32(CM_DELTA)
    cm_hp = cm_prec_half(mHm, Int64(_km(NW)))
    i = rb * LBW + wi
    if i < (NR if cutlass.const_expr(RECT) else N):
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        am = ld(mAmask, rowc)
        sd = ld(mSid, rowc)
        nin = ld(mNin, row)
        hmv = Float32(0.0)
        if lane < HL_:
            hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        hbits = cute.arch.vote_ballot_sync(lane < HL_ and hmv != Float32(0.0))
        if am == 0 or sd < 0 or nin <= 0:
            hbits = Int32(0)
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        for hz in cutlass.range_constexpr(HL_):
            if hbits >> hz & 1 == 0 and lane < 16:
                cute.autovec_copy(
                    z4,
                    cute.make_tensor(
                        gptr(
                            mDgq,
                            (row * Int64(HL_) + Int64(hz)) * Int64(NB_) + Int64(4 * lane),
                            Float32,
                            16,
                        ),
                        cute.make_layout(4),
                    ),
                )
        for t0 in cutlass.range_constexpr(0, HL_ * 20, 32):
            t = t0 + lane
            hh = t // 20
            c_ = t - hh * 20
            hm_ = cute.arch.shuffle_sync(hmv, hh if hh < HL_ else Int32(0))
            if t < HL_ * 20:
                v_ = Float32(0.0)
                if c_ < NCHAN:
                    v_ = ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(c_)) * hm_
                s_dd[c_, hh, wi] = v_
        cute.arch.sync_warp()
        nlive = cute.arch.popc(hbits)
        nend = nin if hbits != 0 else Int32(0)
        base = row * Int64(CS_)
        gqr = p64 * Int64(sgq_p) + Int64(i) * Int64(sgq_n) + Int64(4 * q8)
        gkp = p64 * Int64(sgk_p) + Int64(4 * q8)
        dkp = p64 * N64 * Int64(HL_ * NB_) + Int64(4 * q8)
        prw = (p64 * Int64(HL_) * NR64 + Int64(i)) * KM
        wsw = (p64 * Int64(HL_) * NR64 + Int64(i)) * Int64(CS_)
        for m0 in cutlass.range(0, nend, 32):
            nb = nend - m0
            if nb > 32:
                nb = Int32(32)
            inb = lane < nb
            slot = Int32(0)
            kv = Int32(0)
            j = Int32(0)
            d = Float32(0.0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            edc = Float32(0.0)
            eda = Float32(0.0)
            edb = Float32(0.0)
            if inb:
                slot, kv, j, d, rx, ry, rz = load_rec(mIwI, mIwG, base + Int64(m0 + lane))
                re = load_geo4(mIwE, base + Int64(m0 + lane))
                edc = re[1]
                eda = re[2]
                edb = re[3]
                invd_geo = store_geo(s_geo, wi, lane, d, rx, ry, rz, list_cutoff)
                if cutlass.const_expr(WANT_GEOM):
                    s_invd[lane, wi] = invd_geo
            cm_tt[0], cm_tt[1] = cut_taper(d, c0, cm_dl)
            cm_em = cute.math.exp2(m * Float32(LOG2E))
            cm_ext[0] = Float32(0.0)
            valid = inb and kv >> 30 != 0
            kq = Int64(kv & Int32((1 << 30) - 1))
            cm_T[0] = Float32(-1.0)
            cm_T[1] = Float32(0.0)
            if valid and cm_tt[1] != Float32(0.0):
                cm_q0 = cm_hp + (
                    prw + Int64(cute.arch.popc((hbits & -hbits) - 1)) * NR64 * KM + kq
                ) * Int64(4)
                cm_T[0] = ld(mPrec, cm_q0)
                cm_T[1] = cute.math.rcp(ld(mPrec, cm_q0 + Int64(1)), approx=True, ftz=True)
            f19 = monomials(-rx, -ry, -rz, cubic)
            sds = Float32(0.0)
            ddg = cute.make_rmem_tensor(cute.make_layout(NCHAN), Float32)
            ddg.fill(0.0)
            if cutlass.const_expr(WANT_GEOM):
                for zz in cutlass.range_constexpr(16):
                    cute.autovec_copy(
                        z4,
                        cute.make_tensor(
                            gptr(
                                s_c, Int64(wi * (SC_RS * 32) + lane * SC_RS + zz * 4), Float32, 16
                            ),
                            cute.make_layout(4),
                        ),
                    )
            cute.arch.sync_warp()
            hrem = hbits
            h0 = cute.arch.popc((hrem & -hrem) - 1)
            prA = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            prA.fill(0.0)
            wsA = Float32(0.0)
            ysA = Float32(0.0)
            if valid:
                prA.store(load_geo4(mPrec, prw + Int64(h0) * NR64 * KM + kq).load())
            if inb:
                wyA = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                woA = (wsw + Int64(h0) * NR64 * Int64(CS_) + Int64(m0 + lane)) * Int64(2)
                cute.autovec_copy(
                    cute.make_tensor(gptr(mWst, woA, Float32, 8), cute.make_layout(2)), wyA
                )
                wsA = wyA[0]
                ysA = wyA[1]
            for hi in cutlass.range(nlive):
                h = cute.arch.popc((hrem & -hrem) - 1)
                hrem = hrem & hrem - 1
                hn = cute.arch.popc((hrem & -hrem) - 1) if hrem != 0 else h
                prB = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                prB.fill(0.0)
                wsB = Float32(0.0)
                ysB = Float32(0.0)
                if hrem != 0:
                    if valid:
                        prB.store(load_geo4(mPrec, prw + Int64(hn) * NR64 * KM + kq).load())
                    if inb:
                        wyB = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        woB = (wsw + Int64(hn) * NR64 * Int64(CS_) + Int64(m0 + lane)) * Int64(2)
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mWst, woB, Float32, 8), cute.make_layout(2)), wyB
                        )
                        wsB = wyB[0]
                        ysB = wyB[1]
                gkh = gkp + Int64(h) * Int64(sgk_h)
                dkh = dkp + Int64(h * NB_)
                gkr = cute.make_rmem_tensor(cute.make_layout((8, 4, 2)), BFloat16)
                jtr = cute.make_rmem_tensor(cute.make_layout((4, 2)), Int32)
                for u in cutlass.range_constexpr(4):
                    t = 4 * u + ig
                    tt = t if t < nb else Int32(0)
                    jt = cute.arch.shuffle_sync(j, tt)
                    jtr[u, 0] = jt
                    load_bf8_raw(mGk, gkh + Int64(jt) * Int64(sgk_n), gkr[None, u, 0])
                gq8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                load_bf8_into(mGq, gqr + Int64(h) * Int64(sgq_h), gq8)
                gs = Float32(0.0)
                if valid:
                    w = wsA if wsA > Float32(0.0) else -wsA
                    dd20 = cute.make_rmem_tensor(cute.make_layout(20), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_dd, Int64(wi * (20 * HL_) + h * 20), Float32, 16),
                            cute.make_layout(20),
                        ),
                        dd20,
                    )
                    F = Float32(0.0)
                    for c in cutlass.range_constexpr(NCHAN):
                        F = F + dd20[c] * f19[c]
                    wr = w * prA[3]
                    ds = wr * (
                        prA[1] * (Float32(0.0) if prA[3] * cm_em > Float32(1.0) else Float32(1.0))
                        + prA[0] * (F - prA[2])
                    )
                    gs = ds * cm_tt[0] * cm_satp(wsA, ysA)
                    cm_ext[0] = cm_ext[0] + ds * ysA
                    if cm_tt[0] == cm_T[0]:
                        cm_ext[0] = (
                            cm_ext[0]
                            + prA[1]
                            * ld(
                                mPrec,
                                cm_hp + (prw + Int64(h) * NR64 * KM + kq) * Int64(4) + Int64(2),
                            )
                            * cm_T[1]
                        )
                    if cutlass.const_expr(WANT_PARAMS):
                        dp0 = dp0 + ds * edc
                        dp1 = dp1 + ds * eda
                        dp2 = dp2 + ds * edb
                    if cutlass.const_expr(WANT_GEOM):
                        sds = sds + ds
                        gf = wr * prA[0]
                        for c in cutlass.range_constexpr(NCHAN):
                            ddg[c] = ddg[c] + gf * dd20[c]
                dgq8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                dgq8.fill(0.0)
                if nb > 16:
                    for u in cutlass.range_constexpr(4):
                        t = 16 + 4 * u + ig
                        tt = t if t < nb else Int32(0)
                        jt = cute.arch.shuffle_sync(j, tt)
                        jtr[u, 1] = jt
                        load_bf8_raw(mGk, gkh + Int64(jt) * Int64(sgk_n), gkr[None, u, 1])
                for hb in cutlass.range_constexpr(2):
                    if nb > 16 * hb:
                        for u in cutlass.range_constexpr(4):
                            t = 16 * hb + 4 * u + ig
                            tt = t if t < nb else Int32(0)
                            gt = cute.arch.shuffle_sync(gs, tt)
                            gt = gt if t < nb else Float32(0.0)
                            if gt != Float32(0.0):
                                gk8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                for c in cutlass.range_constexpr(8):
                                    gk8[c] = Float32(gkr[c, u, hb])
                                y4 = load_y4(s_geo, wi, tt, a4)
                                sh0 = s_geo[16 + rs0, tt, wi] * gt
                                sh1 = s_geo[18 + rs0, tt, wi] * gt
                                gkb = dkh + (
                                    Int64(jtr[u, hb]) * Int64(HL_ * NB_)
                                    if cutlass.const_expr(RECT)
                                    else Int64(jtr[u, hb] * (HL_ * NB_))
                                )
                                va = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                vb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for c2 in cutlass.range_constexpr(2):
                                    c = 2 * c2
                                    y2 = (y4[c], y4[c + 1])
                                    ph0 = cute.arch.mul_packed_f32x2((sh0, sh0), y2)
                                    da0 = cute.arch.fma_packed_f32x2(
                                        ph0, (gk8[c], gk8[c + 1]), (dgq8[c], dgq8[c + 1])
                                    )
                                    qa0 = cute.arch.mul_packed_f32x2(ph0, (gq8[c], gq8[c + 1]))
                                    dgq8[c] = da0[0]
                                    dgq8[c + 1] = da0[1]
                                    va[c] = qa0[0]
                                    va[c + 1] = qa0[1]
                                    ph1 = cute.arch.mul_packed_f32x2((sh1, sh1), y2)
                                    da1 = cute.arch.fma_packed_f32x2(
                                        ph1, (gk8[4 + c], gk8[5 + c]), (dgq8[4 + c], dgq8[5 + c])
                                    )
                                    qa1 = cute.arch.mul_packed_f32x2(ph1, (gq8[4 + c], gq8[5 + c]))
                                    dgq8[4 + c] = da1[0]
                                    dgq8[5 + c] = da1[1]
                                    vb[c] = qa1[0]
                                    vb[c + 1] = qa1[1]
                                cute.arch.atomic_add(gptr(mDgk, gkb, Float32, 16), va.load())
                                cute.arch.atomic_add(
                                    gptr(mDgk, gkb + Int64(32), Float32, 16), vb.load()
                                )
                                if cutlass.const_expr(WANT_GEOM):
                                    for half in cutlass.range_constexpr(2):
                                        cofs = Int64(
                                            wi * (SC_RS * 32) + tt * SC_RS + 32 * half + 4 * q8
                                        )
                                        cv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(s_c, cofs, Float32, 16), cute.make_layout(4)
                                            ),
                                            cv,
                                        )
                                        for c2 in cutlass.range_constexpr(2):
                                            c = 4 * half + 2 * c2
                                            qg = cute.arch.mul_packed_f32x2(
                                                (gq8[c], gq8[c + 1]), (gt, gt)
                                            )
                                            nc = cute.arch.fma_packed_f32x2(
                                                qg,
                                                (gk8[c], gk8[c + 1]),
                                                (cv[2 * c2], cv[2 * c2 + 1]),
                                            )
                                            cv[2 * c2] = nc[0]
                                            cv[2 * c2 + 1] = nc[1]
                                        cute.autovec_copy(
                                            cv,
                                            cute.make_tensor(
                                                gptr(s_c, cofs, Float32, 16), cute.make_layout(4)
                                            ),
                                        )
                for c in cutlass.range_constexpr(8):
                    dgq8[c] = dgq8[c] + cute.arch.shuffle_sync_bfly(dgq8[c], 8)
                    dgq8[c] = dgq8[c] + cute.arch.shuffle_sync_bfly(dgq8[c], 16)
                if ig == 0:
                    gqb = (row * Int64(HL_) + Int64(h)) * Int64(NB_) + Int64(4 * q8)
                    for half in cutlass.range_constexpr(2):
                        ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for c in cutlass.range_constexpr(4):
                            ov[c] = dgq8[4 * half + c]
                        if m0 > 0:
                            cute.arch.atomic_add(
                                gptr(mDgq, gqb + Int64(32 * half), Float32, 16), ov.load()
                            )
                        else:
                            cute.autovec_copy(
                                ov,
                                cute.make_tensor(
                                    gptr(mDgq, gqb + Int64(32 * half), Float32, 16),
                                    cute.make_layout(4),
                                ),
                            )
                prA.store(prB.load())
                wsA = wsB
                ysA = ysB
            if cutlass.const_expr(WANT_GEOM):
                cute.arch.sync_warp()
                gvalid = valid and d > Float32(0.0)
                gbx = Float32(0.0)
                gby = Float32(0.0)
                gbz = Float32(0.0)
                if gvalid:
                    invde = cute.math.rcp(d, approx=True, ftz=True)
                    ef = sds * m * c0 * edc * (invde * invde)
                    ef = ef + cm_tt[1] * cm_ext[0] * invde
                    if cutlass.const_expr(WANT_PARAMS):
                        fpar[0] = fpar[0] - cm_tt[1] * cm_ext[0]
                    mgx, mgy, mgz = mono_grad_dot(ddg, -rx, -ry, -rz, cubic)
                    gbx = ef * rx + mgx
                    gby = ef * ry + mgy
                    gbz = ef * rz + mgz
                if inb:
                    px = Float32(0.0)
                    py = Float32(0.0)
                    pz = Float32(0.0)
                    if gvalid:
                        invd = s_invd[lane, wi]
                        Y = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_geo, Int64(wi * 640 + lane * 20), Float32, 16),
                                cute.make_layout(16),
                            ),
                            Y,
                        )
                        sh4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_geo, Int64(wi * 640 + lane * 20 + 16), Float32, 16),
                                cute.make_layout(4),
                            ),
                            sh4,
                        )
                        kzd = -(Float32(64.0) / (list_cutoff * list_cutoff)) * d
                        A = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        A.fill(0.0)
                        e = Float32(0.0)
                        for r in cutlass.range_constexpr(4):
                            shr = sh4[r]
                            krr = kzd * (d - list_cutoff * Float32((r + 0.5) / 4.0)) * shr
                            Cr = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(
                                        s_c,
                                        Int64(wi * (SC_RS * 32) + lane * SC_RS + 16 * r),
                                        Float32,
                                        16,
                                    ),
                                    cute.make_layout(16),
                                ),
                                Cr,
                            )
                            for a in cutlass.range_constexpr(16):
                                la = 0 if a == 0 else 1 if a < 4 else 2 if a < 9 else 3
                                A[a] = A[a] + Cr[a] * shr
                                if cutlass.const_expr(la == 0):
                                    e = e + Cr[a] * Y[a] * krr
                                else:
                                    e = e + Cr[a] * Y[a] * (krr - Float32(la) * shr)
                        x = Y[1]
                        y = Y[2]
                        z = Y[3]
                        x2, y2, z2 = (x * x, y * y, z * z)
                        xy, xz, yz = (Y[4], Y[7], Y[5])
                        wx = A[1] + A[4] * y + Float32(2.0) * (A[8] - A[6]) * x + A[7] * z
                        wx = (
                            wx
                            + (Float32(6.0) * A[9] - Float32(2.0) * A[11]) * xy
                            + A[10] * yz
                            + (Float32(2.0) * A[14] - Float32(6.0) * A[12]) * xz
                        )
                        wx = (
                            wx
                            + A[13] * (Float32(4.0) * z2 - Float32(3.0) * x2 - y2)
                            + A[15] * (Float32(3.0) * Y[8])
                        )
                        wy = A[2] + A[4] * x + A[5] * z - Float32(2.0) * (A[6] + A[8]) * y
                        wy = (
                            wy
                            + A[9] * (Float32(3.0) * Y[8])
                            + A[10] * xz
                            + A[11] * (Float32(4.0) * z2 - x2 - Float32(3.0) * y2)
                        )
                        wy = (
                            wy
                            - (Float32(6.0) * A[12] + Float32(2.0) * A[14]) * yz
                            - (Float32(2.0) * A[13] + Float32(6.0) * A[15]) * xy
                        )
                        wz = (
                            A[3]
                            + A[5] * y
                            + Float32(4.0) * A[6] * z
                            + A[7] * x
                            + A[10] * xy
                            + Float32(8.0) * A[11] * yz
                        )
                        wz = (
                            wz
                            + A[12] * (Float32(6.0) * z2 - Float32(3.0) * (x2 + y2))
                            + Float32(8.0) * A[13] * xz
                            + A[14] * Y[8]
                        )
                        f = -invd
                        px = gbx + f * (wx + e * x)
                        py = gby + f * (wy + e * y)
                        pz = gbz + f * (wz + e * z)
                    db = (base + Int64(slot)) * Int64(3)
                    st(mDnbr, db, ld(mDnbr, db) + px)
                    st(mDnbr, db + Int64(1), ld(mDnbr, db + Int64(1)) + py)
                    st(mDnbr, db + Int64(2), ld(mDnbr, db + Int64(2)) + pz)
            cute.arch.sync_warp()
    if cutlass.const_expr(WANT_PARAMS):
        dp0 = cute.arch.warp_reduction_sum(dp0 * -m)
        dp0 = dp0 + cute.arch.warp_reduction_sum(fpar[0])
        dp1 = cute.arch.warp_reduction_sum(dp1 * -m)
        dp2 = cute.arch.warp_reduction_sum(dp2 * -m)
        if lane == 0:
            s_dp[0, wi] = dp0
            s_dp[1, wi] = dp1
            s_dp[2, wi] = dp2
        cute.arch.barrier()
        if wi == 0 and lane < 3:
            dpa = Float32(0.0)
            for w in cutlass.range_constexpr(LBW):
                dpa = dpa + s_dp[lane, w]
            cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(lane)), dpa)


@cute.jit
def list_bwd_body_ph(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mDD: cute.Tensor,
    mNin: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPrec: cute.Tensor,
    mWst: cute.Tensor,
    mIwE: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDnbrw: cute.Tensor,
    N,
    sgq_p,
    sgq_n,
    sgq_h,
    sgk_p,
    sgk_n,
    sgk_h,
    h: Int32,
    p: Int32,
    rb: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    DBG: cutlass.Constexpr[int],
    NR,
    row0,
    RECT: cutlass.Constexpr[bool] = False,
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    LBW = 8
    LBR = 8 * LBW
    smem = cutlass.utils.SmemAllocator()
    s_geo = smem.allocate_tensor(
        Float32, cute.make_layout((20, 32, LBW), stride=(1, 20, 640)), byte_alignment=16
    )
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((NCHAN, 8, LBW), stride=(1, NCHAN, NCHAN * 8)), byte_alignment=16
    )
    s_dp = smem.allocate_tensor(
        Float32, cute.make_layout((3, LBW), stride=(1, 3)), byte_alignment=16
    )
    m = ld(mPar, Int64(3))
    c0 = ld(mPar, Int64(0))
    p64 = Int64(p)
    N64 = Int64(N)
    NRk = NR if cutlass.const_expr(RECT) else N
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    h64 = Int64(h)
    KM = Int64(_km(NW))
    q8 = lane & 7
    ig = lane >> 3
    rs0 = q8 >> 2
    a4 = (q8 & 3) * 4
    dp0 = Float32(0.0)
    dp1 = Float32(0.0)
    dp2 = Float32(0.0)
    fpar = Float32(0.0)
    cm_dl = Float32(CM_DELTA)
    cm_em = cute.math.exp2(m * Float32(LOG2E))
    cm_hp = cm_prec_half(mHm, Int64(_km(NW)))
    hv = Int32(0)
    ninv = Int32(0)
    hmv = Float32(0.0)
    if lane < 8:
        i_ = rb * LBR + lane * LBW + wi
        if i_ < NRk:
            row_ = p64 * NR64 + Int64(i_)
            rowc_ = row_ if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i_)
            hmv = ld(mHm, row_ * Int64(H_) + h64)
            am_ = ld(mAmask, rowc_)
            sd_ = ld(mSid, rowc_)
            ninv = ld(mNin, row_)
            if am_ != 0 and sd_ >= 0 and (hmv != Float32(0.0)):
                hv = Int32(1)
    for t0 in cutlass.range_constexpr(0, 8 * NCHAN, 32):
        t = t0 + lane
        rr_ = t // NCHAN
        c_ = t - rr_ * NCHAN
        hm_ = cute.arch.shuffle_sync(hmv, rr_ if rr_ < 8 else Int32(7))
        i_ = rb * LBR + rr_ * LBW + wi
        if t < 8 * NCHAN:
            v_ = Float32(0.0)
            if i_ < NRk:
                row_ = p64 * NR64 + Int64(i_)
                v_ = ld(mDD, (row_ * Int64(HL_) + h64) * Int64(CD_) + Int64(c_)) * hm_
            s_dd[c_, rr_, wi] = v_
    cute.arch.sync_warp()
    for rr in cutlass.range(8):
        i = rb * LBR + rr * LBW + wi
        rlive = cute.arch.shuffle_sync(hv, rr) != 0
        nin = cute.arch.shuffle_sync(ninv, rr)
        if i < NRk:
            row = p64 * NR64 + Int64(i)
            gqb = (row * Int64(HL_) + h64) * Int64(NB_)
            dgq8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            dgq8.fill(0.0)
            if rlive:
                gq8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                load_bf8_into(
                    mGq,
                    p64 * Int64(sgq_p)
                    + Int64(i) * Int64(sgq_n)
                    + h64 * Int64(sgq_h)
                    + Int64(4 * q8),
                    gq8,
                )
                pbase = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * KM
                base = row * Int64(CS_)
                wsb = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * Int64(CS_)
                gkh = p64 * Int64(sgk_p) + h64 * Int64(sgk_h)
                dkh = (p64 * N64 * Int64(HL_) + h64) * Int64(NB_)
                slotA, kvA, jA, dA, rxA, ryA, rzA, edcA, edaA, edbA, wsA, ysA = load_img1(
                    mIwI, mIwG, mIwE, mWst, base, wsb, lane, nin
                )
                for m0 in cutlass.range(0, nin, 32):
                    nb = nin - m0
                    if nb > 32:
                        nb = Int32(32)
                    valid = lane < nb and kvA >> 30 != 0
                    k = kvA & Int32((1 << 30) - 1)
                    pr0 = Float32(0.0)
                    pr1 = Float32(0.0)
                    pr2 = Float32(0.0)
                    pr3 = Float32(0.0)
                    if valid:
                        pr = load_geo4(mPrec, pbase + Int64(k))
                        pr0 = pr[0]
                        pr1 = pr[1]
                        pr2 = pr[2]
                        pr3 = pr[3]
                    slotB, kvB, jB, dB, rxB, ryB, rzB, edcB, edaB, edbB, wsB, ysB = load_img1(
                        mIwI, mIwG, mIwE, mWst, base, wsb, m0 + 32 + lane, nin
                    )
                    if lane < nb and cutlass.const_expr(DBG & 4 == 0):
                        store_geo(s_geo, wi, lane, dA, rxA, ryA, rzA, list_cutoff)
                    gs = Float32(0.0)
                    j = jA
                    if valid:
                        w = wsA if wsA > Float32(0.0) else -wsA
                        dd = [s_dd[c, rr, wi] for c in range(NCHAN)]
                        F = mono_dot(dd, -rxA, -ryA, -rzA, cubic)
                        ds = (
                            w
                            * pr3
                            * (
                                pr1 * (Float32(0.0) if pr3 * cm_em > Float32(1.0) else Float32(1.0))
                                + pr0 * (F - pr2)
                            )
                        )
                        cm_y = ysA
                        cm_t, cm_tp = cut_taper(dA, c0, cm_dl)
                        gs = ds * cm_t * cm_satp(wsA, cm_y)
                        if cutlass.const_expr(WANT_PARAMS):
                            cm_x = ds * cm_y
                            if cm_tp != Float32(0.0):
                                cm_q = cm_hp + (pbase + Int64(k)) * Int64(4)
                                if cm_t == ld(mPrec, cm_q):
                                    cm_x = cm_x + pr1 * ld(mPrec, cm_q + Int64(2)) * cute.math.rcp(
                                        ld(mPrec, cm_q + Int64(1)), approx=True, ftz=True
                                    )
                            fpar = fpar - cm_tp * cm_x
                            dp0 = dp0 + ds * edcA
                            dp1 = dp1 + ds * edaA
                            dp2 = dp2 + ds * edbA
                    cute.arch.sync_warp()
                    _slotA = slotB
                    kvA = kvB
                    jA = jB
                    dA = dB
                    rxA = rxB
                    ryA = ryB
                    rzA = rzB
                    edcA = edcB
                    edaA = edaB
                    edbA = edbB
                    wsA = wsB
                    ysA = ysB
                    for t8 in cutlass.range(0, nb if cutlass.const_expr(DBG & 2 == 0) else 0, 8):
                        gk8s = cute.make_rmem_tensor(cute.make_layout((8, 2)), Float32)
                        gts = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        for u in cutlass.range_constexpr(2):
                            t = t8 + 4 * u + ig
                            tt = t if t < nb else Int32(0)
                            gt = cute.arch.shuffle_sync(gs, tt)
                            jt = cute.arch.shuffle_sync(j, tt)
                            gts[u] = gt if t < nb else Float32(0.0)
                            gkb = gkh + Int64(jt) * Int64(sgk_n) + Int64(4 * q8)
                            load_bf8_into(mGk, gkb, gk8s[None, u])
                        for u in cutlass.range_constexpr(2):
                            t = t8 + 4 * u + ig
                            tt = t if t < nb else Int32(0)
                            jt = cute.arch.shuffle_sync(j, tt)
                            gt = gts[u]
                            if gt != Float32(0.0):
                                y4 = load_y4(s_geo, wi, tt, a4)
                                sh0 = s_geo[16 + rs0, tt, wi] * gt
                                sh1 = s_geo[18 + rs0, tt, wi] * gt
                                gkb = dkh + (
                                    Int64(jt) * Int64(HL_ * NB_) + Int64(4 * q8)
                                    if cutlass.const_expr(RECT)
                                    else Int64(jt * (HL_ * NB_) + 4 * q8)
                                )
                                va = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                vb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for c2 in cutlass.range_constexpr(2):
                                    c = 2 * c2
                                    y2 = (y4[c], y4[c + 1])
                                    ph0 = cute.arch.mul_packed_f32x2((sh0, sh0), y2)
                                    da0 = cute.arch.fma_packed_f32x2(
                                        ph0, (gk8s[c, u], gk8s[c + 1, u]), (dgq8[c], dgq8[c + 1])
                                    )
                                    qa0 = cute.arch.mul_packed_f32x2(ph0, (gq8[c], gq8[c + 1]))
                                    dgq8[c] = da0[0]
                                    dgq8[c + 1] = da0[1]
                                    va[c] = qa0[0]
                                    va[c + 1] = qa0[1]
                                    ph1 = cute.arch.mul_packed_f32x2((sh1, sh1), y2)
                                    da1 = cute.arch.fma_packed_f32x2(
                                        ph1,
                                        (gk8s[4 + c, u], gk8s[5 + c, u]),
                                        (dgq8[4 + c], dgq8[5 + c]),
                                    )
                                    qa1 = cute.arch.mul_packed_f32x2(ph1, (gq8[4 + c], gq8[5 + c]))
                                    dgq8[4 + c] = da1[0]
                                    dgq8[5 + c] = da1[1]
                                    vb[c] = qa1[0]
                                    vb[c + 1] = qa1[1]
                                if cutlass.const_expr(DBG & 1 == 0):
                                    cute.arch.atomic_add(gptr(mDgk, gkb, Float32, 16), va.load())
                                    cute.arch.atomic_add(
                                        gptr(mDgk, gkb + Int64(32), Float32, 16), vb.load()
                                    )
                    cute.arch.sync_warp()
            for c in cutlass.range_constexpr(8):
                dgq8[c] = dgq8[c] + cute.arch.shuffle_sync_bfly(dgq8[c], 8)
                dgq8[c] = dgq8[c] + cute.arch.shuffle_sync_bfly(dgq8[c], 16)
            if ig == 0:
                cute.autovec_copy(
                    cute.make_tensor(dgq8.iterator, cute.make_layout(4)),
                    cute.make_tensor(
                        gptr(mDgq, gqb + Int64(4 * q8), Float32, 16), cute.make_layout(4)
                    ),
                )
                cute.autovec_copy(
                    cute.make_tensor(dgq8.iterator + 4, cute.make_layout(4)),
                    cute.make_tensor(
                        gptr(mDgq, gqb + Int64(4 * q8 + 32), Float32, 16), cute.make_layout(4)
                    ),
                )
    if cutlass.const_expr(WANT_PARAMS):
        dp0 = cute.arch.warp_reduction_sum(dp0 * -m)
        dp0 = dp0 + cute.arch.warp_reduction_sum(fpar)
        dp1 = cute.arch.warp_reduction_sum(dp1 * -m)
        dp2 = cute.arch.warp_reduction_sum(dp2 * -m)
        if lane == 0:
            s_dp[0, wi] = dp0
            s_dp[1, wi] = dp1
            s_dp[2, wi] = dp2
        cute.arch.barrier()
        if wi == 0 and lane < 3:
            dpa = Float32(0.0)
            for w in cutlass.range_constexpr(LBW):
                dpa = dpa + s_dp[lane, w]
            cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(lane)), dpa)


ST_RS = HL_ + 1
LB_PF = 0
LB_HG = 8 if HL_ == VARHEAD_HL_MAX else 6 if HL_ % 6 == 0 else 5 if HL_ % 5 == 0 else 4
if not (HL_ % LB_HG == 0 and LB_HG <= 8):
    raise AssertionError("compact_dual: LB_HG must divide HL_")
LB_HPL = HL_ // 2
LB_GQ = 4 * LB_HPL
SC_RS2 = 64
LB_SRING = HL_ == VARHEAD_HL_MAX
LB_RING_LARGE_HL = 12
SC_RS = 68
TMEM_COLS = 512
RUN_NW = 12
PT_RS = (TILE + 1) * 4
DRS = TILE + 8
TT_W = 8


@cute.jit
def build_tiles(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mRowBits: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    p: Int32,
    N,
    TTMAX: cutlass.Constexpr[int],
):
    lane = cute.arch.lane_idx()
    p64 = Int64(p)
    N64 = Int64(N)
    ttb = p64 * Int64(TTMAX + 1) * Int64(TT_W)
    for t in cutlass.range(lane, TTMAX + 1, 32):
        for f in cutlass.range_constexpr(TT_W):
            st(mTT, ttb + Int64(t) * Int64(TT_W) + Int64(f), Int32(0))
    cute.arch.sync_warp()
    _lmask = ~(Int32(-1) << lane)
    lmask_le = ~(Int32(-2) << lane)
    nt = Int32(0)
    prev_key = Int32(-2)
    seg_start = Int32(0)
    carry_rft = Int32(0)
    carry_bits = Int32(0)
    for i0 in cutlass.range(0, N, 32):
        i = i0 + lane
        key = Int32(-1)
        rbit = Int32(0)
        if i < N:
            am = ld(mAmask, p64 * N64 + Int64(i))
            sd = ld(mSid, p64 * N64 + Int64(i))
            if am != 0 and sd >= 0:
                key = sd
            rbit = ld(mRowBits, p64 * N64 + Int64(i))
        kprev = cute.arch.shuffle_sync_up(key, 1)
        if lane == 0:
            kprev = prev_key
        bnd = i < N and key != kprev
        bmask = cute.arch.vote_ballot_sync(bnd)
        bi = bmask & lmask_le
        sstart = seg_start
        if bi != 0:
            sstart = i0 + 31 - Int32(cute.arch.clz(bi))
        tstart = i < N and (bnd or i - sstart & TILE - 1 == 0)
        tmask = cute.arch.vote_ballot_sync(tstart)
        tid = nt + cute.arch.popc(tmask & lmask_le) - 1
        lb = Int32(0)
        if bi != 0:
            lb = 31 - Int32(cute.arch.clz(bi))
        tid_lb = cute.arch.shuffle_sync(tid, lb)
        rft = carry_rft
        if bi != 0:
            rft = tid_lb
        if tstart:
            eb = ttb + Int64(tid) * Int64(TT_W)
            st(mTT, eb, i)
            st(mTT, eb + Int64(3), rft)
        v = rbit
        f = Int32(1) if bnd else Int32(0)
        if lane == 0 and (not bnd):
            v = v | carry_bits
        for o in cutlass.range_constexpr(5):
            tv = cute.arch.shuffle_sync_up(v, 1 << o)
            tf = cute.arch.shuffle_sync_up(f, 1 << o)
            if lane >= 1 << o:
                if f == 0:
                    v = v | tv
                f = f | tf
        bnd_next = cute.arch.shuffle_sync_down(Int32(1) if bnd else Int32(0), 1)
        run_end = i < N and (lane == 31 or i == N - 1 or bnd_next != 0)
        if run_end:
            rb_ = ttb + Int64(rft) * Int64(TT_W)
            st(mTT, rb_ + Int64(4), v)
            st(mTT, rb_ + Int64(5), tid - rft + 1)
        nt = nt + cute.arch.popc(tmask)
        seg_start = cute.arch.shuffle_sync(sstart, 31)
        prev_key = cute.arch.shuffle_sync(key, 31)
        carry_rft = cute.arch.shuffle_sync(rft, 31)
        carry_bits = cute.arch.shuffle_sync(v, 31)
        cute.arch.sync_warp()
    if lane == 0:
        st(mTTn, p64, nt)
    for t in cutlass.range(nt + lane, TTMAX + 1, 32):
        eb = ttb + Int64(t) * Int64(TT_W)
        st(mTT, eb, N)
        st(mTT, eb + Int64(1), Int32(0))
        st(mTT, eb + Int64(2), Int32(-2))
        st(mTT, eb + Int64(3), t)
        st(mTT, eb + Int64(4), Int32(0))
        st(mTT, eb + Int64(5), Int32(1))
    cute.arch.sync_warp()
    for t0 in cutlass.range(0, nt, 32):
        t = t0 + lane
        if t < nt:
            eb = ttb + Int64(t) * Int64(TT_W)
            s_ = ld(mTT, eb)
            e_ = ld(mTT, eb + Int64(TT_W))
            key = Int32(-1)
            am = ld(mAmask, p64 * N64 + Int64(s_))
            sd = ld(mSid, p64 * N64 + Int64(s_))
            if am != 0 and sd >= 0:
                key = sd
            st(mTT, eb + Int64(1), e_ - s_)
            st(mTT, eb + Int64(2), key)


@cute.jit
def visit_prep_a(
    mBm: cute.Tensor,
    mPre: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mHm: cute.Tensor,
    p64,
    N64,
    hb,
    h64,
    c0: Int32,
    r0: Int32,
    rlen: Int32,
    wi: Int32,
    lane: Int32,
    is_list,
    NW: cutlass.Constexpr[int],
    DSL1: cutlass.Constexpr[bool] = False,
):
    rl = lane & 7
    rr = wi * 8 + rl
    i = r0 + rr
    lv = Float32(0.0)
    dv_ = Float32(0.0)
    hmv = Float32(0.0)
    b0 = Int32(0)
    b1 = Int32(0)
    b2 = Int32(0)
    pr0 = Int32(0)
    if rr < rlen:
        rowi = p64 * N64 + Int64(i)
        if not is_list:
            lv = ld(mLse, hb + Int64(i))
        dv_ = ld(mDelta, hb + Int64(i))
        hmv = ld(mHm, rowi * Int64(H_) + h64)
        if is_list:
            if cutlass.const_expr(DSL1):
                for q in cutlass.range_constexpr(1, LF_PARTS):
                    dv_ = dv_ + ld(mDelta, Int64(q) * Int64(cute.size(mHm)) + hb + Int64(i))
            rowb = rowi * Int64(NW)
            w0 = c0 >> 5
            pr0 = ld(mPre, rowb + Int64(w0))
            b0 = ld(mBm, rowb + Int64(w0))
            if w0 + 1 < NW:
                b1 = ld(mBm, rowb + Int64(w0 + 1))
            if w0 + 2 < NW:
                b2 = ld(mBm, rowb + Int64(w0 + 2))
    return (lv, dv_, hmv, b0, b1, b2, pr0)


@cute.jit
def visit_prep_b(
    mPrec: cute.Tensor,
    cm_hp,
    s_lse: cute.Tensor,
    s_del: cute.Tensor,
    s_rv: cute.Tensor,
    s_rs: cute.Tensor,
    s_bmw: cute.Tensor,
    s_k0: cute.Tensor,
    s_pt: cute.Tensor,
    rec_atom: cute.CopyAtom,
    pbh,
    KMi: Int32,
    c0: Int32,
    clen: Int32,
    csid: Int32,
    r0: Int32,
    rlen: Int32,
    sset: Int32,
    wi: Int32,
    lane: Int32,
    is_list,
    lv: Float32,
    dv_: Float32,
    hmv: Float32,
    b0: Int32,
    b1: Int32,
    b2: Int32,
    pr0: Int32,
    REC_W: cutlass.Constexpr[int],
    PT_RS_: cutlass.Constexpr[int],
    PT_PLANE_: cutlass.Constexpr[int],
    s_lnz: cute.Tensor,
):
    rl = lane & 7
    rr = wi * 8 + rl
    rv = Int32(0)
    rs = Int32(-3)
    if rr < rlen and hmv != Float32(0.0):
        rv = Int32(1)
        rs = csid
    lo = Int32(0)
    hi = Int32(0)
    k0r = Int32(0)
    kbase = Int32(0)
    if is_list:
        sh = c0 & 31
        lo = b0
        hi = b1
        if sh != 0:
            keep = (Int32(1) << 32 - sh) - 1
            lo = b0 >> sh & keep | b1 << 32 - sh
            hi = b1 >> sh & keep | b2 << 32 - sh
        k0r = pr0 + cute.arch.popc(b0 & (Int32(1) << sh) - 1)
        if clen < 32:
            lo = lo & (Int32(1) << clen) - 1
        if clen <= 32:
            hi = Int32(0)
        elif clen < 64:
            hi = hi & (Int32(1) << clen - 32) - 1
        kbase = (r0 + rr) * KMi + k0r
        if rv == 0:
            lo = Int32(0)
            hi = Int32(0)
    lnz = False
    rcnt0 = Int32(0)
    if is_list:
        rcnt0 = cute.arch.popc(lo) + cute.arch.popc(hi)
        lnz = cute.arch.vote_any_sync(lo != Int32(0) or hi != Int32(0))
        if lane == 0:
            s_lnz[sset, wi] = Int32(1) if lnz else Int32(0)
    if lane < 8:
        if not is_list:
            s_lse[sset, rr] = lv * Float32(LOG2E)
        s_del[sset, rr] = dv_
        s_rv[sset, rr] = rv
        s_rs[sset, rr] = rcnt0 if is_list else rs
        if is_list:
            s_bmw[sset, rr, 0] = lo
            s_bmw[sset, rr, 1] = hi
            s_k0[sset, rr] = kbase
    if is_list and lnz:
        for rq in cutlass.range_constexpr(8):
            rkbase = cute.arch.shuffle_sync(kbase, rq)
            rcnt = cute.arch.shuffle_sync(rcnt0, rq)
            rowq = wi * 8 + rq
            pb = pbh + Int64(rkbase)
            for half in cutlass.range_constexpr(2):
                t = lane + 32 * half
                if t < rcnt:
                    src = cute.make_tensor(
                        gptr(mPrec, (pb + Int64(t)) * Int64(4), Float32, 8), cute.make_layout(2)
                    )
                    dst = cute.make_tensor(
                        gptr(s_pt, Int64(rowq * PT_RS_ + t * REC_W), Float32, 8),
                        cute.make_layout(2),
                    )
                    cute.copy(rec_atom, src, dst)
                    src2 = cute.make_tensor(
                        gptr(mPrec, cm_hp + (pb + Int64(t)) * Int64(4) + Int64(2), Float32, 8),
                        cute.make_layout(2),
                    )
                    dst2 = cute.make_tensor(
                        gptr(s_pt, Int64(PT_PLANE_ + rowq * PT_RS_ + t * REC_W), Float32, 8),
                        cute.make_layout(2),
                    )
                    cute.copy(rec_atom, src2, dst2)


@cute.jit
def pair_writeback(
    mPrec: cute.Tensor,
    s_pt: cute.Tensor,
    s_rs: cute.Tensor,
    s_k0: cute.Tensor,
    pbh,
    sset: Int32,
    wi: Int32,
    lane: Int32,
    REC_W: cutlass.Constexpr[int],
    PT_RS_: cutlass.Constexpr[int],
):
    for rq in cutlass.range_constexpr(8):
        rowq = wi * 8 + rq
        rcnt = s_rs[sset, rowq]
        pb = pbh + Int64(s_k0[sset, rowq])
        for half in cutlass.range_constexpr(2):
            t = lane + 32 * half
            if t < rcnt:
                st(
                    mPrec,
                    (pb + Int64(t)) * Int64(4) + Int64(1),
                    ld(s_pt, Int64((TILE - 1) * PT_RS_ + TILE * REC_W + rowq * PT_RS_ + t * REC_W)),
                )


ORD_B = 1024
ORD_SMEM = 8192

ATTN_SPLIT_MIN = 3
ATTN_SPLIT_NL = 3
ATTN_SPLIT_ND = 6
ATTN_SPLIT_N = max(ATTN_SPLIT_NL, ATTN_SPLIT_ND)
SQ_HPB = 4


@cute.jit
def seg_div(x: Int32, parts: Int32):
    r = x // parts
    r = x >> 1 if parts == 2 else ((x * 43) >> 7 if parts == 3 else x // parts)
    return r


@cute.jit
def attn_seg(rcc: Int32, crel: Int32, ASPL: cutlass.Constexpr[int], dense=False):
    is_start = Int32(1) if crel == 0 else Int32(0)
    seglen = rcc
    slot = Int32(0)
    if cutlass.const_expr(ASPL):
        if rcc >= ATTN_SPLIT_MIN:
            cap = (
                Int32(ATTN_SPLIT_ND if ASPL == 2 else ATTN_SPLIT_NL)
                if dense
                else Int32(ATTN_SPLIT_NL)
            )
            parts = rcc if rcc < cap else cap
            is_start = Int32(0)
            for q in cutlass.range_constexpr(ATTN_SPLIT_N):
                if q < parts:
                    bq = seg_div(q * rcc, parts)
                    if crel == bq:
                        is_start = Int32(1)
                        seglen = seg_div((q + 1) * rcc, parts) - bq
                        slot = Int32(q)
    return is_start, seglen, slot


@cute.jit
def order_add(
    s_load: cute.Tensor,
    e8: cute.Tensor,
    c: Int32,
    ntl: Int32,
    pk: Int32,
    GX: Int32,
    ASPL: cutlass.Constexpr[int] = 0,
):
    if cutlass.const_expr(ASPL):
        if c < ntl and e8[3] == c:
            zbits = ~e8[4] if e8[2] >= 0 else Int32(-1)
            zub = pk * (H_ * GX) + c % GX
            for hh in cutlass.range_constexpr(H_):
                if zbits >> hh & 1 != 0:
                    cute.arch.atomic_add(s_load.iterator + (zub + hh * GX), Int32(1))
    if c < ntl and e8[3] == c and (e8[2] >= 0):
        bits = e8[4]
        rcc = e8[5]
        if cutlass.const_expr(not ASPL):
            wl = rcc * rcc
            ub = pk * (H_ * GX) + c % GX
            for hh in cutlass.range_constexpr(H_):
                if bits >> hh & 1 != 0:
                    cute.arch.atomic_add(
                        s_load.iterator + (ub + hh * GX),
                        wl * 2 if cutlass.const_expr(hh >= HL_) else wl,
                    )
        else:
            for crel in cutlass.range(rcc):
                sgl, sll, _sql = attn_seg(rcc, crel, ASPL, False)
                sgd, sld, _sqd = attn_seg(rcc, crel, ASPL, True)
                ub = pk * (H_ * GX) + (c + crel) % GX
                for hh in cutlass.range_constexpr(H_):
                    if bits >> hh & 1 != 0:
                        if cutlass.const_expr(hh >= HL_):
                            if sgd != 0:
                                cute.arch.atomic_add(
                                    s_load.iterator + (ub + hh * GX), rcc * sld * 2
                                )
                        else:
                            if sgl != 0:
                                cute.arch.atomic_add(s_load.iterator + (ub + hh * GX), rcc * sll)


ORD_SMEM2 = 4096


@cute.jit
def order_body(
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    mLoad: cute.Tensor,
    mOrder: cute.Tensor,
    mCnt: cute.Tensor,
    U: Int32,
    GX: Int32,
    head_base: Int32,
    head_count: Int32,
    s_hist: cute.Tensor,
    s_wt: cute.Tensor,
    s_load: cute.Tensor,
    tidx: Int32,
    lane: Int32,
    wi: Int32,
    NW: cutlass.Constexpr[int],
    ASPL: cutlass.Constexpr[int] = 0,
):
    TTMAX = NW * 32
    for bq in cutlass.range_constexpr(ORD_B // NTHR):
        s_hist[bq * NTHR + tidx] = Int32(0)
    fast = U <= ORD_SMEM2
    if cutlass.const_expr(NW <= RUN_NW):
        if fast:
            for u in cutlass.range(tidx, U, NTHR):
                s_load[u] = Int32(0)
    cute.arch.barrier()
    if cutlass.const_expr(NW <= RUN_NW):
        if fast:
            npk = U // (H_ * GX)
            for pk in cutlass.range(wi, npk, NTHR // 32):
                ttb = Int64(pk) * Int64(TTMAX + 1) * Int64(TT_W)
                ntl = ld(mTTn, Int64(pk))
                e8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mTT, ttb + Int64(lane) * Int64(TT_W), Int32, 16), cute.make_layout(8)
                    ),
                    e8,
                )
                order_add(s_load, e8, lane, ntl, pk, GX, ASPL)
                for c0 in cutlass.range(32, ntl, 32):
                    c = c0 + lane
                    if c < ntl:
                        e8b = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mTT, ttb + Int64(c) * Int64(TT_W), Int32, 16),
                                cute.make_layout(8),
                            ),
                            e8b,
                        )
                        order_add(s_load, e8b, c, ntl, pk, GX, ASPL)
            cute.arch.barrier()
            for u in cutlass.range(tidx, U, NTHR):
                lw = s_load[u]
                lw = lw if lw < ORD_B - 1 else Int32(ORD_B - 1)
                s_load[u] = lw
                cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
        else:
            for u in cutlass.range(tidx, U, NTHR):
                hp = u // GX
                cts = u - hp * GX
                h = head_base + hp % head_count
                p = hp // head_count
                ttb = Int64(p) * Int64(TTMAX + 1) * Int64(TT_W)
                ntl = ld(mTTn, Int64(p))
                lw = Int32(0)
                for c in cutlass.range(cts, ntl, GX):
                    eb = ttb + Int64(c) * Int64(TT_W)
                    e8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mTT, eb, Int32, 16), cute.make_layout(8)), e8
                    )
                    tfo = e8[3]
                    fbo = ttb + Int64(tfo) * Int64(TT_W)
                    rco = ld(mTT, fbo + Int64(5))
                    sgo, slo, _sqo = attn_seg(rco, c - tfo, ASPL, h >= HL_)
                    if e8[2] >= 0 and (ld(mTT, fbo + Int64(4)) >> h & 1 != 0):
                        if sgo != 0:
                            lw = lw + rco * slo * (Int32(2) if h >= HL_ else Int32(1))
                    elif cutlass.const_expr(ASPL) and e8[3] == c:
                        lw = lw + Int32(1)
                lw = lw if lw < ORD_B - 1 else Int32(ORD_B - 1)
                st(mLoad, Int64(u), lw)
                cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
    else:
        for u in cutlass.range(tidx, U, NTHR):
            hp = u // GX
            cts = u - hp * GX
            h = head_base + hp % head_count
            p = hp // head_count
            ttb = Int64(p) * Int64(TTMAX + 1) * Int64(TT_W)
            ntl = ld(mTTn, Int64(p))
            lw = Int32(0)
            for c in cutlass.range(cts, ntl, GX):
                eb = ttb + Int64(c) * Int64(TT_W)
                tfc = ld(mTT, eb + Int64(3))
                fb = ttb + Int64(tfc) * Int64(TT_W)
                rcc = ld(mTT, fb + Int64(5))
                if ld(mTT, eb + Int64(2)) >= 0 and ld(mTT, fb + Int64(4)) >> h & 1 != 0:
                    lw = lw + rcc * (Int32(2) if h >= HL_ else Int32(1))
                else:
                    lw = lw + Int32(2)
            lw = lw if lw < ORD_B - 1 else Int32(ORD_B - 1)
            st(mLoad, Int64(u), lw)
            cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
    cute.arch.barrier()
    n_empty = s_hist[ORD_B - 1] if cutlass.const_expr(ASPL) else Int32(0)
    QB = ORD_B // NTHR
    vq = cute.make_rmem_tensor(cute.make_layout(QB), Int32)
    tsum = Int32(0)
    for q in cutlass.range_constexpr(QB):
        vq[q] = s_hist[QB * tidx + q]
        tsum = tsum + vq[q]
    incl = warp_incl_scan(tsum, lane)
    if lane == 31:
        s_wt[wi] = incl
    cute.arch.barrier()
    if wi == 0:
        wt = Int32(0)
        if lane < NTHR // 32:
            wt = s_wt[lane]
        wincl = warp_incl_scan(wt, lane)
        if lane < NTHR // 32:
            s_wt[lane] = wincl - wt
    cute.arch.barrier()
    run_ = s_wt[wi] + incl - tsum
    for q in cutlass.range_constexpr(QB):
        s_hist[QB * tidx + q] = run_
        run_ = run_ + vq[q]
    cute.arch.barrier()
    for u in cutlass.range(tidx, U, NTHR):
        lw = Int32(0)
        if cutlass.const_expr(NW <= RUN_NW):
            if fast:
                lw = s_load[u]
            else:
                lw = ld(mLoad, Int64(u))
        else:
            lw = ld(mLoad, Int64(u))
        pos = cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
        st(mOrder, Int64(pos), u)
    if tidx == 0:
        st(mCnt, Int64(0), Int32(0))
        st(mCnt, Int64(1), U - n_empty)


@cute.kernel
def k_order(
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    mLoad: cute.Tensor,
    mOrder: cute.Tensor,
    mCnt: cute.Tensor,
    U: Int32,
    GX: Int32,
    head_base: Int32,
    head_count: Int32,
    NW: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    TTMAX = NW * 32
    cute.arch.griddepcontrol_wait()
    smem = cutlass.utils.SmemAllocator()
    s_hist = smem.allocate_tensor(Int32, cute.make_layout(ORD_B), byte_alignment=16)
    s_wt = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    s_load = smem.allocate_tensor(Int32, cute.make_layout(ORD_SMEM), byte_alignment=16)
    s_hist[tidx] = Int32(0)
    fast = U <= ORD_SMEM
    if cutlass.const_expr(NW <= RUN_NW):
        if fast:
            for u in cutlass.range(tidx, U, ORD_B):
                s_load[u] = Int32(0)
    cute.arch.barrier()
    if cutlass.const_expr(NW <= RUN_NW):
        if fast:
            npk = U // (H_ * GX)
            for pk in cutlass.range(wi, npk, ORD_B // 32):
                ttb = Int64(pk) * Int64(TTMAX + 1) * Int64(TT_W)
                ntl = ld(mTTn, Int64(pk))
                e8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mTT, ttb + Int64(lane) * Int64(TT_W), Int32, 16), cute.make_layout(8)
                    ),
                    e8,
                )
                order_add(s_load, e8, lane, ntl, pk, GX)
                for c0 in cutlass.range(32, ntl, 32):
                    c = c0 + lane
                    if c < ntl:
                        e8b = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mTT, ttb + Int64(c) * Int64(TT_W), Int32, 16),
                                cute.make_layout(8),
                            ),
                            e8b,
                        )
                        order_add(s_load, e8b, c, ntl, pk, GX)
            cute.arch.barrier()
            for u in cutlass.range(tidx, U, ORD_B):
                lw = s_load[u]
                lw = lw if lw < ORD_B - 1 else Int32(ORD_B - 1)
                s_load[u] = lw
                cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
        else:
            for u in cutlass.range(tidx, U, ORD_B):
                hp = u // GX
                cts = u - hp * GX
                h = head_base + hp % head_count
                p = hp // head_count
                ttb = Int64(p) * Int64(TTMAX + 1) * Int64(TT_W)
                ntl = ld(mTTn, Int64(p))
                lw = Int32(0)
                for c in cutlass.range(cts, ntl, GX):
                    eb = ttb + Int64(c) * Int64(TT_W)
                    if cutlass.const_expr(NW <= RUN_NW):
                        e8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mTT, eb, Int32, 16), cute.make_layout(8)), e8
                        )
                        if e8[3] == c and e8[2] >= 0 and (e8[4] >> h & 1 != 0):
                            lw = lw + e8[5] * e8[5] * (Int32(2) if h >= HL_ else Int32(1))
                    else:
                        tfc = ld(mTT, eb + Int64(3))
                        fb = ttb + Int64(tfc) * Int64(TT_W)
                        rcc = ld(mTT, fb + Int64(5))
                        if ld(mTT, eb + Int64(2)) >= 0 and ld(mTT, fb + Int64(4)) >> h & 1 != 0:
                            lw = lw + rcc * (Int32(2) if h >= HL_ else Int32(1))
                        else:
                            lw = lw + Int32(2)
                lw = lw if lw < ORD_B - 1 else Int32(ORD_B - 1)
                st(mLoad, Int64(u), lw)
                cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
    else:
        for u in cutlass.range(tidx, U, ORD_B):
            hp = u // GX
            cts = u - hp * GX
            h = head_base + hp % head_count
            p = hp // head_count
            ttb = Int64(p) * Int64(TTMAX + 1) * Int64(TT_W)
            ntl = ld(mTTn, Int64(p))
            lw = Int32(0)
            for c in cutlass.range(cts, ntl, GX):
                eb = ttb + Int64(c) * Int64(TT_W)
                if cutlass.const_expr(NW <= RUN_NW):
                    e8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mTT, eb, Int32, 16), cute.make_layout(8)), e8
                    )
                    if e8[3] == c and e8[2] >= 0 and (e8[4] >> h & 1 != 0):
                        lw = lw + e8[5] * e8[5] * (Int32(2) if h >= HL_ else Int32(1))
                else:
                    tfc = ld(mTT, eb + Int64(3))
                    fb = ttb + Int64(tfc) * Int64(TT_W)
                    rcc = ld(mTT, fb + Int64(5))
                    if ld(mTT, eb + Int64(2)) >= 0 and ld(mTT, fb + Int64(4)) >> h & 1 != 0:
                        lw = lw + rcc * (Int32(2) if h >= HL_ else Int32(1))
                    else:
                        lw = lw + Int32(2)
            lw = lw if lw < ORD_B - 1 else Int32(ORD_B - 1)
            st(mLoad, Int64(u), lw)
            cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
    cute.arch.barrier()
    v = s_hist[tidx]
    incl = warp_incl_scan(v, lane)
    if lane == 31:
        s_wt[wi] = incl
    cute.arch.barrier()
    if wi == 0:
        wt = s_wt[lane]
        wincl = warp_incl_scan(wt, lane)
        s_wt[lane] = wincl - wt
    cute.arch.barrier()
    s_hist[tidx] = s_wt[wi] + incl - v
    cute.arch.barrier()
    for u in cutlass.range(tidx, U, ORD_B):
        lw = Int32(0)
        if cutlass.const_expr(NW <= RUN_NW):
            if fast:
                lw = s_load[u]
            else:
                lw = ld(mLoad, Int64(u))
        else:
            lw = ld(mLoad, Int64(u))
        pos = cute.arch.atomic_add(s_hist.iterator + (ORD_B - 1 - lw), Int32(1))
        st(mOrder, Int64(pos), u)
    if tidx == 0:
        st(mCnt, Int64(0), Int32(0))
        st(mCnt, Int64(1), U)


@cute.jit
def gemm_ss(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCsA: cute.Tensor,
    tCsB: cute.Tensor,
    cpyA: cute.TiledCopy,
    cpyB: cute.TiledCopy,
):
    tCrA_v = cpyA.retile(tCrA)
    tCrB_v = cpyB.retile(tCrB)
    cute.copy(cpyA, tCsA[None, None, 0], tCrA_v[None, None, 0])
    cute.copy(cpyB, tCsB[None, None, 0], tCrB_v[None, None, 0])
    nk = cute.size(tCsA.shape[2])
    for k in cutlass.range_constexpr(nk):
        if cutlass.const_expr(k < nk - 1):
            cute.copy(cpyA, tCsA[None, None, k + 1], tCrA_v[None, None, k + 1])
            cute.copy(cpyB, tCsB[None, None, k + 1], tCrB_v[None, None, k + 1])
        cute.gemm(tiled_mma, acc, tCrA[None, None, k], tCrB[None, None, k], acc)


@cute.jit
def gemm_ss_n(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCsA: cute.Tensor,
    tCsB: cute.Tensor,
    cpyA: cute.TiledCopy,
    cpyB: cute.TiledCopy,
    nkc: cutlass.Constexpr[int],
):
    tCrA_v = cpyA.retile(tCrA)
    tCrB_v = cpyB.retile(tCrB)
    cute.copy(cpyA, tCsA[None, None, 0], tCrA_v[None, None, 0])
    cute.copy(cpyB, tCsB[None, None, 0], tCrB_v[None, None, 0])
    for k in cutlass.range_constexpr(nkc):
        if cutlass.const_expr(k < nkc - 1):
            cute.copy(cpyA, tCsA[None, None, k + 1], tCrA_v[None, None, k + 1])
            cute.copy(cpyB, tCsB[None, None, k + 1], tCrB_v[None, None, k + 1])
        cute.gemm(tiled_mma, acc, tCrA[None, None, k], tCrB[None, None, k], acc)


@cute.jit
def gemm_ss_k(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCsA: cute.Tensor,
    tCsB: cute.Tensor,
    cpyA: cute.TiledCopy,
    cpyB: cute.TiledCopy,
    kmax: Int32,
):
    assert cute.size(tCsA.shape[2]) == 4  # noqa: S101
    if kmax >= 4:
        gemm_ss_n(tiled_mma, acc, tCrA, tCrB, tCsA, tCsB, cpyA, cpyB, 4)
    elif kmax == 3:
        gemm_ss_n(tiled_mma, acc, tCrA, tCrB, tCsA, tCsB, cpyA, cpyB, 3)
    elif kmax == 2:
        gemm_ss_n(tiled_mma, acc, tCrA, tCrB, tCsA, tCsB, cpyA, cpyB, 2)
    else:
        gemm_ss_n(tiled_mma, acc, tCrA, tCrB, tCsA, tCsB, cpyA, cpyB, 1)


def smem_atom(k_dim):
    sw_k = 64
    return cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_ordered_layout((8, sw_k), order=(1, 0))
    )


def tview(t):
    shape = (t.shape[1], t.shape[0], *t.shape[2:])
    order = (1, 0, *range(2, cute.rank(t)))
    return cute.composition(t, cute.make_ordered_layout(shape, order=order))


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + off_elems * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def load_tile_async(
    gmem_copy: cute.TiledCopy,
    gthr,
    mX: cute.Tensor,
    xb,
    rs: Int32,
    nrows: Int32,
    tXsX: cute.Tensor,
    tXcX: cute.Tensor,
):
    gX = cute.make_tensor(
        gptr(mX, xb, BFloat16, 16),
        cute.make_layout((TILE, DH_), stride=(cute.assume(rs, divby=8), 1)),
    )
    tXgX = gthr.partition_S(gX)
    for mm in cutlass.range_constexpr(cute.size(tXsX.shape[1])):
        if tXcX[0, mm, 0][0] < nrows:
            cute.copy(gmem_copy, tXgX[None, mm, None], tXsX[None, mm, None])
        else:
            tXsX[None, mm, None].fill(0.0)


@cute.kernel
def k_attn(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    mPrec: cute.Tensor,
    mBm: cute.Tensor,
    mPre: cute.Tensor,
    mDg: cute.Tensor,
    mPos: cute.Tensor,
    mPar: cute.Tensor,
    mDqw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDposw: cute.Tensor,
    N,
    scale: Float32,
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
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    mDq: cute.Tensor,
    sdq_p,
    sdq_h,
    sdq_n,
    mOrder: cute.Tensor,
    mCnt: cute.Tensor,
    U: Int32,
    GX: Int32,
    head_base: Int32,
    head_count: Int32,
    tiled_mma_sdp: cute.TiledMma,
    tiled_mma_dkv: cute.TiledMma,
    tiled_mma_dq: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    tiled_mma_kv: cute.TiledMma,
    tiled_mma_q: cute.TiledMma,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    DBG: cutlass.Constexpr[int] = 0,
    ASPL: cutlass.Constexpr[int] = 0,
    LF2S: cutlass.Constexpr[bool] = False,
    FULL_HEADS: cutlass.Constexpr[bool] = False,
    GX1: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    N64 = Int64(N)
    TTMAX = NW * 32
    wi = cute.arch.warp_idx()
    lane = cute.arch.lane_idx()
    sQK2_layout = cute.tile_to_shape(smem_atom(DH_), (TILE, DH_, 2), (0, 1, 2))
    sPS_layout = cute.tile_to_shape(smem_atom(TILE), (TILE, TILE), (0, 1))
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(BFloat16, sQK2_layout, byte_alignment=1024)
    sV = smem.allocate_tensor(BFloat16, sQK2_layout, byte_alignment=1024)
    sQ = smem.allocate_tensor(BFloat16, sQK2_layout, byte_alignment=1024)
    sdO = smem.allocate_tensor(BFloat16, sQK2_layout, byte_alignment=1024)
    sP = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    sdS = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    s_lse = smem.allocate_tensor(
        Float32, cute.make_layout((2, TILE), stride=(TILE, 1)), byte_alignment=16
    )
    s_del = smem.allocate_tensor(
        Float32, cute.make_layout((2, TILE), stride=(TILE, 1)), byte_alignment=16
    )
    s_rv = smem.allocate_tensor(
        Int32, cute.make_layout((2, TILE), stride=(TILE, 1)), byte_alignment=16
    )
    s_rs = smem.allocate_tensor(
        Int32, cute.make_layout((2, TILE), stride=(TILE, 1)), byte_alignment=16
    )
    s_red = smem.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
    s_unit = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_bmw = smem.allocate_tensor(
        Int32, cute.make_layout((2, TILE, 2), stride=(2 * TILE, 2, 1)), byte_alignment=16
    )
    s_k0 = smem.allocate_tensor(
        Int32, cute.make_layout((2, TILE), stride=(TILE, 1)), byte_alignment=16
    )
    s_lnz = smem.allocate_tensor(
        Int32, cute.make_layout((2, NTHR // 32), stride=(NTHR // 32, 1)), byte_alignment=16
    )
    KM = Int64(_km(NW))
    KMi = Int32(_km(NW))
    DM = Int64(NW * 32)
    assert NW <= (CB_ + 31) // 32, (  # noqa: S101
        "k_attn: the train path runs N <= 1024 only (smooth cutoff: split dense records)"
    )  # noqa: S101
    _DGS = True
    REC_W = 2
    PT_RS_I = (TILE + 1) * REC_W
    PT_PLANE_I = (TILE - 1) * PT_RS_I + (TILE - 1) * REC_W + REC_W
    s_pt = smem.allocate_tensor(
        Float32,
        cute.make_layout((2, TILE, TILE, REC_W), stride=(PT_PLANE_I, PT_RS_I, REC_W, 1)),
        byte_alignment=16,
    )
    cm_hp = cm_prec_half(mHm, KM)
    cm_dgh = hm_rows(mHm) * Int64(2) * DM
    rec_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), Float32, num_bits_per_copy=64
    )
    dg1_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), Float32, num_bits_per_copy=32
    )
    dg2_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), Float32, num_bits_per_copy=64
    )
    dg4_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float32, num_bits_per_copy=128
    )
    sKt = tview(sK)
    thr_sdp = tiled_mma_sdp.get_slice(tidx)
    thr_dq = tiled_mma_dq.get_slice(tidx)
    la = sm100_utils.make_smem_layout_a(tiled_mma_kv, (DH_, TILE, TILE), BFloat16, 2)
    lb = sm100_utils.make_smem_layout_b(tiled_mma_kv, (DH_, TILE, TILE), BFloat16, 1)
    uQt = cute.make_tensor(cute.recast_ptr(sQ.iterator, la.inner, dtype=BFloat16), la.outer)
    udOt = cute.make_tensor(cute.recast_ptr(sdO.iterator, la.inner, dtype=BFloat16), la.outer)
    uP = cute.make_tensor(cute.recast_ptr(sP.iterator, lb.inner, dtype=BFloat16), lb.outer)
    udS = cute.make_tensor(cute.recast_ptr(sdS.iterator, lb.inner, dtype=BFloat16), lb.outer)
    uA_dO = tiled_mma_kv.make_fragment_A(udOt)
    uA_Q = tiled_mma_kv.make_fragment_A(uQt)
    uB_P = tiled_mma_kv.make_fragment_B(uP)
    uB_dS = tiled_mma_kv.make_fragment_B(udS)
    acc_fake = tiled_mma_kv.make_fragment_C(tiled_mma_kv.partition_shape_C((DH_, TILE)))
    s_tm = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_mb = smem.allocate_tensor(Int64, cute.make_layout(2), byte_alignment=16)
    if wi == 0:
        cute.arch.alloc_tmem(TMEM_COLS if cutlass.const_expr(NW <= RUN_NW) else 128, s_tm.iterator)
    if tidx == 0:
        cute.arch.mbarrier_init(s_mb.iterator, 1)
        if cutlass.const_expr(NW <= 8):
            cute.arch.mbarrier_init(s_mb.iterator + 1, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    tdVt = cute.make_tensor(tmem_ptr, acc_fake.layout)
    tdKt = cute.make_tensor(tmem_ptr + TILE, acc_fake.layout)
    ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), Float32)
    epi_tiler = ((cute.size(tdVt, mode=[0, 0]), cute.size(tdVt, mode=[0, 1])),)
    tV_epi = cute.zipped_divide(tdVt, epi_tiler)
    tK_epi = cute.zipped_divide(tdKt, epi_tiler)
    cC_epi = cute.zipped_divide(
        tiled_mma_kv.get_slice(0).partition_C(cute.make_identity_tensor((DH_, TILE))), epi_tiler
    )
    tld = tcgen05.make_tmem_copy(ld_atom, tV_epi[None, 0])
    thr_ld = tld.get_slice(tidx % 128)
    _tLd_v = thr_ld.partition_S(tV_epi)[None, None, 0]
    _tLd_k = thr_ld.partition_S(tK_epi)[None, None, 0]
    _tLd_c = thr_ld.partition_D(cC_epi)[None, None, 0]
    ld16_atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x8), Float32)
    tld16 = tcgen05.make_tmem_copy(ld16_atom, tV_epi[None, 0])
    thr_ld16 = tld16.get_slice(tidx % 128)
    tL16_v = thr_ld16.partition_S(tV_epi)[None, None, 0]
    tL16_k = thr_ld16.partition_S(tK_epi)[None, None, 0]
    tL16_c = thr_ld16.partition_D(cC_epi)[None, None, 0]
    r2s_atom = cute.make_copy_atom(warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
    tr2s = cute.make_tiled_copy_D(r2s_atom, tld16)
    thr_r2s = tr2s.get_slice(tidx % 128)
    stg_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 3, 4), 0, cute.make_layout((DH_, TILE), stride=(1, DH_))
    )
    mma_kv_slice0 = tiled_mma_kv.get_slice(0)
    mma_phase = Int32(0)
    if cutlass.const_expr(NW <= RUN_NW):
        uKt = cute.make_tensor(cute.recast_ptr(sK.iterator, la.inner, dtype=BFloat16), la.outer)
        lbq = sm100_utils.make_smem_layout_b(tiled_mma_q, (DH_, TILE, TILE), BFloat16, 1)
        udSq = cute.make_tensor(cute.recast_ptr(sdS.iterator, lbq.inner, dtype=BFloat16), lbq.outer)
        uA_K = tiled_mma_q.make_fragment_A(uKt)
        uB_dSq = tiled_mma_q.make_fragment_B(udSq)
        accq_fake = tiled_mma_q.make_fragment_C(tiled_mma_q.partition_shape_C((DH_, TILE)))
        ldq_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tdQt0 = cute.make_tensor(tmem_ptr + 2 * TILE, accq_fake.layout)
        epi_q = ((cute.size(tdQt0, mode=[0, 0]), cute.size(tdQt0, mode=[0, 1]) // 2),)
        cQ_epi = cute.zipped_divide(
            tiled_mma_q.get_slice(0).partition_C(cute.make_identity_tensor((DH_, TILE))), epi_q
        )
        tldq = tcgen05.make_tmem_copy(ldq_atom, cute.zipped_divide(tdQt0, epi_q)[None, 0])
        thr_ldq = tldq.get_slice(tidx % 128)
        tLdq_c = thr_ldq.partition_D(cQ_epi)[None, None, wi // 4]
        ldq16_atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x4), Float32)
        tldq16 = tcgen05.make_tmem_copy(ldq16_atom, cute.zipped_divide(tdQt0, epi_q)[None, 0])
        thr_ldq16 = tldq16.get_slice(tidx % 128)
        tLq16_c = thr_ldq16.partition_D(cQ_epi)[None, None, wi // 4]
        tr2sq = cute.make_tiled_copy_D(r2s_atom, tldq16)
        thr_r2sq = tr2sq.get_slice(tidx % 128)
        mma_q_slice0 = tiled_mma_q.get_slice(0)
    if cutlass.const_expr(NW <= 8):
        tiled_mma_us = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (TILE, TILE),
        )
        lus_a = sm100_utils.make_smem_layout_a(tiled_mma_us, (TILE, TILE, DH_), BFloat16, 2)
        lus_b = sm100_utils.make_smem_layout_b(tiled_mma_us, (TILE, TILE, DH_), BFloat16, 2)
        usQ = cute.make_tensor(
            cute.recast_ptr(sQ.iterator, lus_a.inner, dtype=BFloat16), lus_a.outer
        )
        usdO = cute.make_tensor(
            cute.recast_ptr(sdO.iterator, lus_a.inner, dtype=BFloat16), lus_a.outer
        )
        usK = cute.make_tensor(
            cute.recast_ptr(sK.iterator, lus_b.inner, dtype=BFloat16), lus_b.outer
        )
        usV = cute.make_tensor(
            cute.recast_ptr(sV.iterator, lus_b.inner, dtype=BFloat16), lus_b.outer
        )
        usA_Q = tiled_mma_us.make_fragment_A(usQ)
        usA_dO = tiled_mma_us.make_fragment_A(usdO)
        usB_K = tiled_mma_us.make_fragment_B(usK)
        usB_V = tiled_mma_us.make_fragment_B(usV)
        us_fake = tiled_mma_us.make_fragment_C(tiled_mma_us.partition_shape_C((TILE, TILE)))
        tuS = cute.make_tensor(tmem_ptr + 6 * TILE, us_fake.layout)
        tudP = cute.make_tensor(tmem_ptr + 7 * TILE, us_fake.layout)
        epi_us = ((cute.size(tuS, mode=[0, 0]), cute.size(tuS, mode=[0, 1]) // 2),)
        tuS_epi = cute.zipped_divide(tuS, epi_us)
        tudP_epi = cute.zipped_divide(tudP, epi_us)
        us_slice0 = tiled_mma_us.get_slice(0)
        cUS_epi = cute.zipped_divide(
            us_slice0.partition_C(cute.make_identity_tensor((TILE, TILE))), epi_us
        )
        ldus_atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x4), Float32)
        tld_us = tcgen05.make_tmem_copy(ldus_atom, tuS_epi[None, 0])
        thr_ld_us = tld_us.get_slice(tidx % 128)
        tLd_us_S = thr_ld_us.partition_S(tuS_epi)[None, None, wi // 4]
        tLd_us_dP = thr_ld_us.partition_S(tudP_epi)[None, None, wi // 4]
        tLd_us_c = thr_ld_us.partition_D(cUS_epi)[None, None, wi // 4]
        us_r2s = cute.make_tiled_copy_D(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32),
            tld_us,
        )
        us_thr_r2s = us_r2s.get_slice(tidx % 128)
        us_phase = Int32(0)
    tSrQ = thr_sdp.make_fragment_A(thr_sdp.partition_A(sQ[None, None, 0]))
    tSrK = thr_sdp.make_fragment_B(thr_sdp.partition_B(sK[None, None, 0]))
    tdPrdO = thr_sdp.make_fragment_A(thr_sdp.partition_A(sdO[None, None, 0]))
    tdPrV = thr_sdp.make_fragment_B(thr_sdp.partition_B(sV[None, None, 0]))
    tdQrdS = thr_dq.make_fragment_A(thr_dq.partition_A(sdS))
    tdQrK = thr_dq.make_fragment_B(thr_dq.partition_B(sKt[None, None, 0]))
    ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
    ldmT = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
    cp_QdO = cute.make_tiled_copy_A(ldm, tiled_mma_sdp).get_slice(tidx)
    cp_KV = cute.make_tiled_copy_B(ldm, tiled_mma_sdp).get_slice(tidx)
    cp_dS = cute.make_tiled_copy_A(ldm, tiled_mma_dq).get_slice(tidx)
    cp_Kt = cute.make_tiled_copy_B(ldmT, tiled_mma_dq).get_slice(tidx)
    r2s = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32),
        tiled_mma_sdp,
    ).get_slice(tidx)
    tSsQ = cp_QdO.partition_S(sQ)
    tdPsdO = cp_QdO.partition_S(sdO)
    tSsK = cp_KV.partition_S(sK)
    tdPsV = cp_KV.partition_S(sV)
    tdQsdS = cp_dS.partition_S(sdS)
    tdQsKt = cp_Kt.partition_S(sKt)
    if cutlass.const_expr(NW <= 8):
        r2s = us_thr_r2s
        tPsP = r2s.partition_D(cute.zipped_divide(us_slice0.partition_C(sP), epi_us))[
            None, None, wi // 4
        ]
        tdSsdS = r2s.partition_D(cute.zipped_divide(us_slice0.partition_C(sdS), epi_us))[
            None, None, wi // 4
        ]
        tScS = tLd_us_c
    else:
        tPsP = r2s.partition_D(sP)
        tdSsdS = r2s.partition_D(sdS)
        cS = cute.make_identity_tensor((TILE, TILE))
        tScS = thr_sdp.partition_C(cS)
    cKV = cute.make_identity_tensor((TILE, DH_))
    tdQcdQ = thr_dq.partition_C(cKV)
    wrow0 = Int32(tScS[0][0]) // 16 * 16
    gthr = gmem_copy.get_slice(tidx)
    tQcQ = gthr.partition_S(cKV)
    tQsQ = gthr.partition_D(sQ)
    tKsK = gthr.partition_D(sK)
    tVsV = gthr.partition_D(sV)
    tdOsdO = gthr.partition_D(sdO)
    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(ASPL):
        U = ld(mCnt, Int64(1))
    if tidx == 0:
        u0_ = cute.arch.atomic_add(mCnt.iterator, Int32(1))
        s_unit[0] = u0_
        s_unit[1] = ld(mOrder, Int64(u0_)) if u0_ < U else Int32(0)
    cute.arch.barrier()
    u = s_unit[0]
    uu = s_unit[1]
    while u < U:
        nu_r = Int32(0)
        nuu_r = Int32(0)
        if cutlass.const_expr(GX1):
            hp = uu
            cts = Int32(0)
        else:
            hp = uu // GX
            cts = uu - hp * GX
        if cutlass.const_expr(FULL_HEADS):
            h = hp % H_
            p = hp // H_
        else:
            h = head_base + hp % head_count
            p = hp // head_count
        p64 = Int64(p)
        h64 = Int64(h)
        _dpos_hb = (p64 * Int64(HL_) + Int64(h - HL_)) * N64
        is_list = h < HL_
        if tidx < 4:
            s_red[tidx] = Float32(0.0)
        _dpa = Float32(0.0)
        _dpb = Float32(0.0)
        _dpc = Float32(0.0)
        hb = (p64 * Int64(H_) + h64) * N64
        hbl = (p64 * Int64(HL_) + h64) * N64
        pbh = hbl * KM
        qb = p64 * Int64(sq_p) + h64 * Int64(sq_h)
        kb = p64 * Int64(sk_p) + h64 * Int64(sk_h)
        vb = p64 * Int64(sv_p) + h64 * Int64(sv_h)
        gob = p64 * Int64(sgo_p) + h64 * Int64(sgo_h)
        dkb = p64 * Int64(sdk_p) + h64 * Int64(sdk_h)
        dvb = p64 * Int64(sdv_p) + h64 * Int64(sdv_h)
        ttb = p64 * Int64(TTMAX + 1) * Int64(TT_W)
        ntiles = ld(mTTn, p64)
        tb0 = ttb + Int64(lane) * Int64(TT_W)
        e8 = cute.make_rmem_tensor(cute.make_layout(8), Int32)
        cute.autovec_copy(cute.make_tensor(gptr(mTT, tb0, Int32, 16), cute.make_layout(8)), e8)
        e_st = e8[0]
        e_ln = e8[1]
        e_ky = e8[2]
        e_tf = e8[3]
        e_rb = e8[4]
        e_rc = e8[5]
        nitems = Int32(0)
        ct = ntiles
        for c in cutlass.range(cts, ntiles, GX):
            tfc = tt_get(e_tf, mTT, ttb, c, 3)
            rcc = tt_get(e_rc, mTT, ttb, tfc, 5)
            live_c = (
                tt_get(e_ky, mTT, ttb, c, 2) >= 0 and tt_get(e_rb, mTT, ttb, tfc, 4) >> h & 1 != 0
            )
            if cutlass.const_expr(NW <= RUN_NW):
                sgc, slc, _sqc = attn_seg(rcc, c - tfc, ASPL, h >= HL_)
                if tfc == c:
                    if live_c:
                        nitems = nitems + rcc * slc
                        if ct >= ntiles:
                            ct = c
                    else:
                        zc0 = tt_get(e_st, mTT, ttb, c, 0)
                        zce = tt_get(e_st, mTT, ttb, c + rcc, 0)
                        zero_rows(
                            mDk,
                            mDv,
                            mDq,
                            dkb,
                            dvb,
                            p64 * Int64(sdq_p) + h64 * Int64(sdq_h),
                            sdk_n,
                            sdv_n,
                            sdq_n,
                            zc0,
                            zce - zc0,
                            tidx,
                            True,
                        )
                elif cutlass.const_expr(ASPL):
                    if live_c and sgc != 0:
                        nitems = nitems + rcc * slc
                        if ct >= ntiles:
                            ct = c
            elif live_c:
                nitems = nitems + rcc
                if ct >= ntiles:
                    ct = c
            else:
                zc0 = tt_get(e_st, mTT, ttb, c, 0)
                zcl = tt_get(e_ln, mTT, ttb, c, 1)
                zero_rows(
                    mDk,
                    mDv,
                    mDq,
                    dkb,
                    dvb,
                    p64 * Int64(sdq_p) + h64 * Int64(sdq_h),
                    sdk_n,
                    sdv_n,
                    sdq_n,
                    zc0,
                    zcl,
                    tidx,
                    False,
                )
        rt = Int32(0)
        rt_end = Int32(-1)
        rstart = Int32(0)
        c0 = Int32(0)
        clen = Int32(0)
        csid = Int32(-2)
        kvs = Int32(0)
        kt_first = Int32(1)
        r0 = Int32(0)
        rlen = Int32(0)
        cstart = Int32(0)
        cend = Int32(-1)
        if nitems > 0:
            tf0 = tt_get(e_tf, mTT, ttb, ct, 3)
            rt = tf0
            rstart = tf0
            rc0 = tt_get(e_rc, mTT, ttb, tf0, 5)
            rt_end = tf0 + rc0 - 1
            cstart = ct
            cend = rt_end
            if cutlass.const_expr(ASPL and NW <= RUN_NW):
                _sg0, sl0, _sq0 = attn_seg(rc0, ct - tf0, ASPL, h >= HL_)
                cend = ct + sl0 - 1
            c0 = tt_get(e_st, mTT, ttb, ct, 0)
            clen = tt_get(e_ln, mTT, ttb, ct, 1)
            csid = tt_get(e_ky, mTT, ttb, ct, 2)
            r0 = tt_get(e_st, mTT, ttb, rt, 0)
            rlen = tt_get(e_ln, mTT, ttb, rt, 1)
            load_tile_async(
                gmem_copy,
                gthr,
                mK,
                kb + Int64(c0) * Int64(sk_n),
                sk_n,
                clen,
                tKsK[None, None, None, 0],
                tQcQ,
            )
            load_tile_async(
                gmem_copy,
                gthr,
                mV,
                vb + Int64(c0) * Int64(sv_n),
                sv_n,
                clen,
                tVsV[None, None, None, 0],
                tQcQ,
            )
            load_tile_async(
                gmem_copy,
                gthr,
                mQ,
                qb + Int64(r0) * Int64(sq_n),
                sq_n,
                rlen,
                tQsQ[None, None, None, 0],
                tQcQ,
            )
            load_tile_async(
                gmem_copy,
                gthr,
                mGo,
                gob + Int64(r0) * Int64(sgo_n),
                sgo_n,
                rlen,
                tdOsdO[None, None, None, 0],
                tQcQ,
            )
            if not is_list:
                load_dense_bias(
                    dg1_atom,
                    dg2_atom,
                    dg4_atom,
                    mDg,
                    s_pt,
                    p64,
                    N64,
                    DM,
                    r0,
                    rlen,
                    c0,
                    clen,
                    tidx,
                    cm_dgh,
                )
            cute.arch.cp_async_commit_group()
            f_lv, f_dv, f_hm, f_b0, f_b1, f_b2, f_pr = visit_prep_a(
                mBm,
                mPre,
                mLse,
                mDelta,
                mHm,
                p64,
                N64,
                hb,
                h64,
                c0,
                r0,
                rlen,
                wi,
                lane,
                is_list,
                NW,
                LF2S,
            )
            visit_prep_b(
                mPrec,
                cm_hp,
                s_lse,
                s_del,
                s_rv,
                s_rs,
                s_bmw,
                s_k0,
                s_pt,
                rec_atom,
                pbh,
                KMi,
                c0,
                clen,
                csid,
                r0,
                rlen,
                Int32(0),
                wi,
                lane,
                is_list,
                f_lv,
                f_dv,
                f_hm,
                f_b0,
                f_b1,
                f_b2,
                f_pr,
                REC_W,
                PT_RS_I,
                PT_PLANE_I,
                s_lnz,
            )
            cute.arch.cp_async_commit_group()
        for it in cutlass.range(nitems):
            buf = it % 2
            last_kt = rt == rt_end
            ctn = ct
            rtn = rt + 1
            rt_endn = rt_end
            rstartn = rstart
            cstartn = cstart
            cendn = cend
            run_last = last_kt and ct == cend
            if last_kt:
                if cutlass.const_expr(NW <= RUN_NW):
                    if ct < cend:
                        ctn = ct + 1
                        rtn = rstart
                    else:
                        found = Int32(0)
                        for c in cutlass.range(cstart + GX, ntiles, GX):
                            if found == 0:
                                tfc = tt_get(e_tf, mTT, ttb, c, 3)
                                if cutlass.const_expr(ASPL):
                                    rcx = tt_get(e_rc, mTT, ttb, tfc, 5)
                                    sgx, slx, _sqx = attn_seg(rcx, c - tfc, ASPL, h >= HL_)
                                    if (
                                        sgx != 0
                                        and tt_get(e_ky, mTT, ttb, c, 2) >= 0
                                        and (tt_get(e_rb, mTT, ttb, tfc, 4) >> h & 1 != 0)
                                    ):
                                        found = Int32(1)
                                        ctn = c
                                        rtn = tfc
                                        rstartn = tfc
                                        rt_endn = tfc + rcx - 1
                                        cstartn = c
                                        cendn = c + slx - 1
                                else:
                                    if (
                                        tfc == c
                                        and tt_get(e_ky, mTT, ttb, c, 2) >= 0
                                        and (tt_get(e_rb, mTT, ttb, tfc, 4) >> h & 1 != 0)
                                    ):
                                        found = Int32(1)
                                        ctn = c
                                        rtn = c
                                        rstartn = c
                                        rt_endn = c + tt_get(e_rc, mTT, ttb, c, 5) - 1
                                        cstartn = c
                                        cendn = rt_endn
                else:
                    found = Int32(0)
                    for c in cutlass.range(ct + GX, ntiles, GX):
                        if found == 0:
                            tfc = tt_get(e_tf, mTT, ttb, c, 3)
                            if (
                                tt_get(e_ky, mTT, ttb, c, 2) >= 0
                                and tt_get(e_rb, mTT, ttb, tfc, 4) >> h & 1 != 0
                            ):
                                found = Int32(1)
                                ctn = c
                                rtn = tfc
                                rstartn = tfc
                                rt_endn = tfc + tt_get(e_rc, mTT, ttb, tfc, 5) - 1
            has_next = it + 1 < nitems
            newkt = ctn != ct
            c0n = c0
            clenn = clen
            csidn = csid
            r0n = Int32(0)
            rln = Int32(0)
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            if cutlass.const_expr(DBG & 16 == 0 and NW <= 8):
                if wi == 0:
                    if not is_list:
                        for ku in cutlass.range_constexpr(DH_ // 16):
                            tiled_mma_us.set(tcgen05.Field.ACCUMULATE, ku != 0)
                            cute.gemm(
                                tiled_mma_us,
                                tuS,
                                usA_Q[None, None, ku, buf],
                                usB_K[None, None, ku, kvs],
                                tuS,
                            )
                    for ku in cutlass.range_constexpr(DH_ // 16):
                        tiled_mma_us.set(tcgen05.Field.ACCUMULATE, ku != 0)
                        cute.gemm(
                            tiled_mma_us,
                            tudP,
                            usA_dO[None, None, ku, buf],
                            usB_V[None, None, ku, kvs],
                            tudP,
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(s_mb.iterator + 1)
            if tidx == 0 and (not has_next):
                nu_r = cute.arch.atomic_add(mCnt.iterator, Int32(1))
            if has_next:
                r0n = tt_get(e_st, mTT, ttb, rtn, 0)
                rln = tt_get(e_ln, mTT, ttb, rtn, 1)
                load_tile_async(
                    gmem_copy,
                    gthr,
                    mQ,
                    qb + Int64(r0n) * Int64(sq_n),
                    sq_n,
                    rln,
                    tQsQ[None, None, None, 1 - buf],
                    tQcQ,
                )
                load_tile_async(
                    gmem_copy,
                    gthr,
                    mGo,
                    gob + Int64(r0n) * Int64(sgo_n),
                    sgo_n,
                    rln,
                    tdOsdO[None, None, None, 1 - buf],
                    tQcQ,
                )
                if newkt:
                    c0n = tt_get(e_st, mTT, ttb, ctn, 0)
                    clenn = tt_get(e_ln, mTT, ttb, ctn, 1)
                    csidn = tt_get(e_ky, mTT, ttb, ctn, 2)
                    load_tile_async(
                        gmem_copy,
                        gthr,
                        mK,
                        kb + Int64(c0n) * Int64(sk_n),
                        sk_n,
                        clenn,
                        tKsK[None, None, None, 1 - kvs],
                        tQcQ,
                    )
                    load_tile_async(
                        gmem_copy,
                        gthr,
                        mV,
                        vb + Int64(c0n) * Int64(sv_n),
                        sv_n,
                        clenn,
                        tVsV[None, None, None, 1 - kvs],
                        tQcQ,
                    )
            cute.arch.cp_async_commit_group()
            n_lv, n_dv, n_hm, n_b0, n_b1, n_b2, n_pr = visit_prep_a(
                mBm,
                mPre,
                mLse,
                mDelta,
                mHm,
                p64,
                N64,
                hb,
                h64,
                c0n,
                r0n,
                rln,
                wi,
                lane,
                is_list,
                NW,
                LF2S,
            )
            acc_S = cute.make_rmem_tensor(tScS.shape, Float32)
            acc_S.fill(0.0)
            acc_dP = cute.make_rmem_tensor(tScS.shape, Float32)
            acc_dP.fill(0.0)
            lnz_w = Int32(1)
            if is_list:
                lnz_w = s_lnz[buf, 2 * (wrow0 // 16)] | s_lnz[buf, 2 * (wrow0 // 16) + 1]
            if cutlass.const_expr(DBG & 16 == 0):
                if cutlass.const_expr(NW <= 8):
                    cute.arch.mbarrier_wait(s_mb.iterator + 1, us_phase)
                    us_phase = us_phase ^ 1
                    if wrow0 < rlen and lnz_w != 0:
                        if not is_list:
                            cute.copy(tld_us, tLd_us_S, acc_S)
                        cute.copy(tld_us, tLd_us_dP, acc_dP)
                        cute.arch.fence_view_async_tmem_load()
                else:
                    if wrow0 < rlen and lnz_w != 0:
                        if not is_list:
                            gemm_ss(
                                tiled_mma_sdp,
                                acc_S,
                                tSrQ,
                                tSrK,
                                tSsQ[None, None, None, buf],
                                tSsK[None, None, None, kvs],
                                cp_QdO,
                                cp_KV,
                            )
                        gemm_ss(
                            tiled_mma_sdp,
                            acc_dP,
                            tdPrdO,
                            tdPrV,
                            tdPsdO[None, None, None, buf],
                            tdPsV[None, None, None, kvs],
                            cp_QdO,
                            cp_KV,
                        )
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()
            if tidx == 0 and (not has_next):
                if nu_r < U:
                    nuu_r = ld(mOrder, Int64(nu_r))
            nel = cute.size(acc_S)
            if cutlass.const_expr(DBG & 512 == 0):
                if wrow0 < rlen:
                    if is_list:
                        if lnz_w != 0:
                            for hf in cutlass.range_constexpr(2):
                                rec = cute.make_rmem_tensor(
                                    cute.make_layout((2, nel // 2)), Float32
                                )
                                hasp = cute.make_rmem_tensor(cute.make_layout(nel // 2), Int32)
                                slot = cute.make_rmem_tensor(cute.make_layout(nel // 2), Int32)
                                delv = cute.make_rmem_tensor(cute.make_layout(nel // 2), Float32)
                                fqv = cute.make_rmem_tensor(cute.make_layout(nel // 2), Float32)
                                for e2 in cutlass.range_constexpr(nel // 2):
                                    e = hf * (nel // 2) + e2
                                    r = tScS[e][0]
                                    c = tScS[e][1]
                                    wlo = s_bmw[buf, r, 0]
                                    whi = s_bmw[buf, r, 1]
                                    chi = c >= 32
                                    w = whi if chi else wlo
                                    sh = c & 31
                                    hasp[e2] = w >> sh & Int32(1)
                                    slot[e2] = cute.arch.popc(w & (Int32(1) << sh) - 1) + (
                                        cute.arch.popc(wlo) if chi else Int32(0)
                                    )
                                    delv[e2] = s_del[buf, r]
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(
                                                s_pt,
                                                Int64(r * PT_RS_I + slot[e2] * REC_W),
                                                Float32,
                                                8,
                                            ),
                                            cute.make_layout(2),
                                        ),
                                        rec[None, e2],
                                    )
                                    fqv[e2] = s_pt[1, r, slot[e2], 1]
                                for e2 in cutlass.range_constexpr(nel // 2):
                                    e = hf * (nel // 2) + e2
                                    r = tScS[e][0]
                                    c = tScS[e][1]
                                    ok = hasp[e2] != 0
                                    pv = rec[0, e2] if ok else Float32(0.0)
                                    dsv = pv * (acc_dP[e] + rec[1, e2] - delv[e2])
                                    dsv = dsv if ok else Float32(0.0)
                                    acc_S[e] = pv
                                    acc_dP[e] = dsv
                                    if cutlass.const_expr(DBG & 128 == 0):
                                        if hasp[e2] != 0:
                                            st(
                                                s_pt,
                                                Int64(PT_PLANE_I + r * PT_RS_I + slot[e2] * REC_W),
                                                acc_dP[e],
                                            )
                                    acc_dP[e] = acc_dP[e] * fqv[e2] if ok else Float32(0.0)
                    else:
                        gbase = (p64 * N64 + Int64(r0)) * (Int64(2) * DM) + DM + Int64(c0)
                        cxa = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                        fqa = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                        for e2 in cutlass.range_constexpr(nel // 2):
                            e = 2 * e2
                            r = tScS[e][0]
                            c = tScS[e][1]
                            bia = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(s_pt, Int64(r * DRS + c), Float32, 8), cute.make_layout(2)
                                ),
                                bia,
                            )
                            tvv = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(s_pt, Int64(TILE * DRS + r * DRS + c), Float32, 8),
                                    cute.make_layout(2),
                                ),
                                tvv,
                            )
                            lser = s_lse[buf, r]
                            delr = s_del[buf, r]
                            rsr = s_rs[buf, r]
                            for u2 in cutlass.range_constexpr(2):
                                ok = c + u2 < clen and rsr == csid
                                cx, cxd = cut_cap_nb(acc_S[e + u2] * scale)
                                pv = cute.math.exp2(
                                    tvv[u2] * cx * Float32(LOG2E) + (bia[u2] - lser),
                                    approx=True,
                                    ftz=True,
                                )
                                pv = pv if ok else Float32(0.0)
                                dsv = pv * (acc_dP[e + u2] - delr)
                                acc_S[e + u2] = pv
                                acc_dP[e + u2] = dsv
                                cxa[e + u2] = cx if ok else Float32(0.0)
                                fqa[e + u2] = tvv[u2] * cxd if ok else Float32(0.0)
                        if cutlass.const_expr(WANT_GEOM or WANT_PARAMS):
                            dense_g_atomics(mDg, gbase, acc_dP, tScS, c0, lane, DM, nel)
                            for e in cutlass.range_constexpr(nel):
                                cxa[e] = acc_dP[e] * cxa[e]
                            dense_g_atomics(mDg, cm_dgh + gbase, cxa, tScS, c0, lane, DM, nel)
                        for e in cutlass.range_constexpr(nel):
                            acc_dP[e] = acc_dP[e] * fqa[e]
            rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
            rP.store(acc_S.load().to(BFloat16))
            rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
            rdS.store(acc_dP.load().to(BFloat16))
            cute.copy(r2s, r2s.retile(rP), tPsP)
            cute.copy(r2s, r2s.retile(rdS), tdSsdS)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier()
            if cutlass.const_expr(DBG & 1024 == 0):
                if wi == 0:
                    for k in cutlass.range_constexpr(TILE // 16):
                        if cutlass.const_expr(k == 0):
                            tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, kt_first == 0)
                            cute.gemm(
                                tiled_mma_kv,
                                tdVt,
                                uA_dO[None, None, k, buf],
                                uB_P[None, None, k, 0],
                                tdVt,
                            )
                        elif k * 16 < rlen:
                            tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tiled_mma_kv,
                                tdVt,
                                uA_dO[None, None, k, buf],
                                uB_P[None, None, k, 0],
                                tdVt,
                            )
                    for k in cutlass.range_constexpr(TILE // 16):
                        if cutlass.const_expr(k == 0):
                            tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, kt_first == 0)
                            cute.gemm(
                                tiled_mma_kv,
                                tdKt,
                                uA_Q[None, None, k, buf],
                                uB_dS[None, None, k, 0],
                                tdKt,
                            )
                        elif k * 16 < rlen:
                            tiled_mma_kv.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tiled_mma_kv,
                                tdKt,
                                uA_Q[None, None, k, buf],
                                uB_dS[None, None, k, 0],
                                tdKt,
                            )
                    if cutlass.const_expr(NW <= RUN_NW):
                        tdQs = cute.make_tensor(
                            tmem_ptr + 2 * TILE + TILE * (rt - rstart), accq_fake.layout
                        )
                        for k in cutlass.range_constexpr(TILE // 16):
                            if cutlass.const_expr(k == 0):
                                tiled_mma_q.set(tcgen05.Field.ACCUMULATE, ct != cstart)
                                cute.gemm(
                                    tiled_mma_q,
                                    tdQs,
                                    uA_K[None, None, k, kvs],
                                    uB_dSq[None, None, k, 0],
                                    tdQs,
                                )
                            elif k * 16 < clen:
                                tiled_mma_q.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tiled_mma_q,
                                    tdQs,
                                    uA_K[None, None, k, kvs],
                                    uB_dSq[None, None, k, 0],
                                    tdQs,
                                )
            if wi == 0:
                with cute.arch.elect_one():
                    tcgen05.commit(s_mb.iterator)
            acc_dQ = cute.make_rmem_tensor(thr_dq.partition_shape_C((TILE, DH_)), Float32)
            acc_dQ.fill(0.0)
            if cutlass.const_expr(DBG & 8 == 0):
                kk = (clen + 15) // 16
                if cutlass.const_expr(NW > RUN_NW):
                    gemm_ss_k(
                        tiled_mma_dq,
                        acc_dQ,
                        tdQrdS,
                        tdQrK,
                        tdQsdS,
                        tdQsKt[None, None, None, kvs],
                        cp_dS,
                        cp_Kt,
                        kk,
                    )
            if cutlass.const_expr(DBG & 128 == 0):
                if is_list:
                    pair_writeback(mPrec, s_pt, s_rs, s_k0, pbh, buf, wi, lane, REC_W, PT_RS_I)
            if cutlass.const_expr(DBG & 32 == 0):
                if has_next:
                    if not is_list:
                        load_dense_bias(
                            dg1_atom,
                            dg2_atom,
                            dg4_atom,
                            mDg,
                            s_pt,
                            p64,
                            N64,
                            DM,
                            r0n,
                            rln,
                            c0n,
                            clenn,
                            tidx,
                            cm_dgh,
                        )
                        cute.arch.cp_async_commit_group()
                    visit_prep_b(
                        mPrec,
                        cm_hp,
                        s_lse,
                        s_del,
                        s_rv,
                        s_rs,
                        s_bmw,
                        s_k0,
                        s_pt,
                        rec_atom,
                        pbh,
                        KMi,
                        c0n,
                        clenn,
                        csidn,
                        r0n,
                        rln,
                        1 - buf,
                        wi,
                        lane,
                        is_list,
                        n_lv,
                        n_dv,
                        n_hm,
                        n_b0,
                        n_b1,
                        n_b2,
                        n_pr,
                        REC_W,
                        PT_RS_I,
                        PT_PLANE_I,
                        s_lnz,
                    )
                    if is_list:
                        cute.arch.cp_async_commit_group()
            if cutlass.const_expr(NW > RUN_NW):
                odd = lane & 1 != 0
                for m4 in cutlass.range_constexpr(cute.size(acc_dQ) // 4):
                    x0 = acc_dQ[4 * m4] * scale
                    x1 = acc_dQ[4 * m4 + 1] * scale
                    x2 = acc_dQ[4 * m4 + 2] * scale
                    x3 = acc_dQ[4 * m4 + 3] * scale
                    s0 = x0 if odd else x2
                    s1 = x1 if odd else x3
                    g0 = cute.arch.shuffle_sync_bfly(s0, 1)
                    g1 = cute.arch.shuffle_sync_bfly(s1, 1)
                    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    v4[0] = g0 if odd else x0
                    v4[1] = g1 if odd else x1
                    v4[2] = x2 if odd else g0
                    v4[3] = x3 if odd else g1
                    r = Int32(tdQcdQ[4 * m4 + 2][0]) if odd else Int32(tdQcdQ[4 * m4][0])
                    dcol = Int32(tdQcdQ[4 * m4 + 2][1]) - 2 if odd else Int32(tdQcdQ[4 * m4][1])
                    if cutlass.const_expr(DBG & 64 == 0):
                        if s_rv[buf, r] != 0:
                            qo = (hb + Int64(r0 + r)) * Int64(DH_) + Int64(dcol)
                            cute.arch.atomic_add(gptr(mDqw, qo, Float32, 16), v4.load())
            cute.arch.mbarrier_wait(s_mb.iterator, mma_phase)
            mma_phase = mma_phase ^ 1
            if last_kt and cutlass.const_expr(DBG & 2048 == 0):
                vt = cute.make_rmem_tensor(tL16_c.shape, Float32)
                if wi >= 4:
                    cute.copy(tld16, tL16_k, vt)
                else:
                    cute.copy(tld16, tL16_v, vt)
                cute.arch.fence_view_async_tmem_load()
                stg = Int64(buf * (TILE * DH_))
                vbf16 = cute.make_rmem_tensor(tL16_c.shape, BFloat16)
                if wi >= 4:
                    vbf16.store((vt.load() * scale).to(BFloat16))
                    cute.copy(
                        tr2s,
                        thr_r2s.retile(vbf16),
                        thr_r2s.partition_D(
                            cute.zipped_divide(
                                mma_kv_slice0.partition_C(
                                    cute.make_tensor(gptr(sQ, stg, BFloat16, 16), stg_layout)
                                ),
                                epi_tiler,
                            )
                        )[None, None, 0],
                    )
                else:
                    vbf16.store(vt.load().to(BFloat16))
                    cute.copy(
                        tr2s,
                        thr_r2s.retile(vbf16),
                        thr_r2s.partition_D(
                            cute.zipped_divide(
                                mma_kv_slice0.partition_C(
                                    cute.make_tensor(gptr(sdO, stg, BFloat16, 16), stg_layout)
                                ),
                                epi_tiler,
                            )
                        )[None, None, 0],
                    )
                cute.arch.barrier()
                for u in cutlass.range_constexpr(TILE * DH_ // 8 // NTHR):
                    tq = tidx + NTHR * u
                    key = tq // (DH_ // 8)
                    c8 = (tq - key * (DH_ // 8)) * 8
                    if key < clen:
                        sw8 = key * DH_ + (c8 ^ (key & 7) << 3)
                        b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(sQ, stg + Int64(sw8), BFloat16, 16), cute.make_layout(8)
                            ),
                            b8,
                        )
                        cute.autovec_copy(
                            b8,
                            cute.make_tensor(
                                gptr(
                                    mDk,
                                    dkb + Int64(c0 + key) * Int64(sdk_n) + Int64(c8),
                                    BFloat16,
                                    16,
                                ),
                                cute.make_layout(8),
                            ),
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(sdO, stg + Int64(sw8), BFloat16, 16), cute.make_layout(8)
                            ),
                            b8,
                        )
                        cute.autovec_copy(
                            b8,
                            cute.make_tensor(
                                gptr(
                                    mDv,
                                    dvb + Int64(c0 + key) * Int64(sdv_n) + Int64(c8),
                                    BFloat16,
                                    16,
                                ),
                                cute.make_layout(8),
                            ),
                        )
                if cutlass.const_expr(NW <= RUN_NW):
                    split_run = False
                    if cutlass.const_expr(ASPL):
                        split_run = rt_end - rstart + 1 >= ATTN_SPLIT_MIN
                    if run_last and split_run:
                        _sge, _sle, sqe = attn_seg(
                            rt_end - rstart + 1, cstart - rstart, ASPL, h >= HL_
                        )
                        wslot = Int64(sqe) * Int64(cute.size(mHm)) * Int64(DH_)
                        for qs in cutlass.range(rt_end - rstart + 1):
                            vqf = cute.make_rmem_tensor(tLdq_c.shape, Float32)
                            tdQs3 = cute.make_tensor(
                                tmem_ptr + cute.assume(2 * TILE + TILE * qs, divby=TILE),
                                accq_fake.layout,
                            )
                            cute.copy(
                                tldq,
                                thr_ldq.partition_S(cute.zipped_divide(tdQs3, epi_q))[
                                    None, None, wi // 4
                                ],
                                vqf,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            qr0f = tt_get(e_st, mTT, ttb, rstart + qs, 0)
                            qrlf = tt_get(e_ln, mTT, ttb, rstart + qs, 1)
                            wrow = wslot + (hb + Int64(qr0f)) * Int64(DH_)
                            for e in cutlass.range_constexpr(cute.size(vqf)):
                                qd = tLdq_c[e][0]
                                qr = tLdq_c[e][1]
                                if qr < qrlf:
                                    st(
                                        mDqw,
                                        wrow + Int64(qr) * Int64(DH_) + Int64(qd),
                                        vqf[e] * scale,
                                    )
                    if run_last and not split_run:
                        dqb = p64 * Int64(sdq_p) + h64 * Int64(sdq_h)
                        qstg = Int64(kvs * (TILE * DH_))
                        for qs in cutlass.range(rt_end - rstart + 1):
                            vq = cute.make_rmem_tensor(tLq16_c.shape, Float32)
                            tdQs2 = cute.make_tensor(
                                tmem_ptr + cute.assume(2 * TILE + TILE * qs, divby=TILE),
                                accq_fake.layout,
                            )
                            cute.copy(
                                tldq16,
                                thr_ldq16.partition_S(cute.zipped_divide(tdQs2, epi_q))[
                                    None, None, wi // 4
                                ],
                                vq,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            vqb16 = cute.make_rmem_tensor(tLq16_c.shape, BFloat16)
                            vqb16.store((vq.load() * scale).to(BFloat16))
                            if qs & 1 == 0:
                                cute.copy(
                                    tr2sq,
                                    thr_r2sq.retile(vqb16),
                                    thr_r2sq.partition_D(
                                        cute.zipped_divide(
                                            mma_q_slice0.partition_C(
                                                cute.make_tensor(
                                                    gptr(sK, qstg, BFloat16, 16), stg_layout
                                                )
                                            ),
                                            epi_q,
                                        )
                                    )[None, None, wi // 4],
                                )
                            else:
                                cute.copy(
                                    tr2sq,
                                    thr_r2sq.retile(vqb16),
                                    thr_r2sq.partition_D(
                                        cute.zipped_divide(
                                            mma_q_slice0.partition_C(
                                                cute.make_tensor(
                                                    gptr(sV, qstg, BFloat16, 16), stg_layout
                                                )
                                            ),
                                            epi_q,
                                        )
                                    )[None, None, wi // 4],
                                )
                            cute.arch.barrier()
                            qr0 = tt_get(e_st, mTT, ttb, rstart + qs, 0)
                            qrl = tt_get(e_ln, mTT, ttb, rstart + qs, 1)
                            for u in cutlass.range_constexpr(TILE * DH_ // 8 // NTHR):
                                tq = tidx + NTHR * u
                                qrow = tq // (DH_ // 8)
                                c8 = (tq - qrow * (DH_ // 8)) * 8
                                if qrow < qrl:
                                    sq8 = qrow * DH_ + (c8 ^ (qrow & 7) << 3)
                                    b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                                    if qs & 1 == 0:
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(sK, qstg + Int64(sq8), BFloat16, 16),
                                                cute.make_layout(8),
                                            ),
                                            b8,
                                        )
                                    else:
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(sV, qstg + Int64(sq8), BFloat16, 16),
                                                cute.make_layout(8),
                                            ),
                                            b8,
                                        )
                                    cute.autovec_copy(
                                        b8,
                                        cute.make_tensor(
                                            gptr(
                                                mDq,
                                                dqb + Int64(qr0 + qrow) * Int64(sdq_n) + Int64(c8),
                                                BFloat16,
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        ),
                                    )
            kt_first = Int32(0)
            if newkt:
                kvs = 1 - kvs
                kt_first = Int32(1)
            ct = ctn
            rt = rtn
            rt_end = rt_endn
            rstart = rstartn
            cstart = cstartn
            cend = cendn
            c0 = c0n
            clen = clenn
            csid = csidn
            r0 = r0n
            rlen = rln
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if tidx == 0:
            if nitems == 0:
                nu_r = cute.arch.atomic_add(mCnt.iterator, Int32(1))
                if nu_r < U:
                    nuu_r = ld(mOrder, Int64(nu_r))
            s_unit[0] = nu_r
            s_unit[1] = nuu_r
        cute.arch.barrier()
        u = s_unit[0]
        uu = s_unit[1]
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS if cutlass.const_expr(NW <= RUN_NW) else 128)


@cute.jit
def tt_get(e_reg: Int32, mTT: cute.Tensor, ttb, t: Int32, f: cutlass.Constexpr[int]):
    v = cute.arch.shuffle_sync(e_reg, t & 31)
    if t >= 32:
        v = ld(mTT, ttb + Int64(t) * Int64(TT_W) + Int64(f))
    return v


@cute.jit
def zero_rows(
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDq: cute.Tensor,
    dkb,
    dvb,
    dqb,
    sdk_n,
    sdv_n,
    sdq_n,
    r0: Int32,
    nrows: Int32,
    tidx: Int32,
    with_dq: cutlass.Constexpr[bool],
):
    for t in cutlass.range(tidx, nrows * (DH_ // 8), NTHR):
        zr = t // (DH_ // 8)
        zc = (t - zr * (DH_ // 8)) * 8
        z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
        z8.fill(0.0)
        cute.autovec_copy(
            z8,
            cute.make_tensor(
                gptr(mDk, dkb + Int64(r0 + zr) * Int64(sdk_n) + Int64(zc), BFloat16, 16),
                cute.make_layout(8),
            ),
        )
        cute.autovec_copy(
            z8,
            cute.make_tensor(
                gptr(mDv, dvb + Int64(r0 + zr) * Int64(sdv_n) + Int64(zc), BFloat16, 16),
                cute.make_layout(8),
            ),
        )
        if cutlass.const_expr(with_dq):
            cute.autovec_copy(
                z8,
                cute.make_tensor(
                    gptr(mDq, dqb + Int64(r0 + zr) * Int64(sdq_n) + Int64(zc), BFloat16, 16),
                    cute.make_layout(8),
                ),
            )


@cute.jit
def load_dense_bias(
    dg1_atom: cute.CopyAtom,
    dg2_atom: cute.CopyAtom,
    dg4_atom: cute.CopyAtom,
    mDg: cute.Tensor,
    s_pt: cute.Tensor,
    p64,
    N64,
    DM: Int64,
    r0: Int32,
    rlen: Int32,
    c0: Int32,
    clen: Int32,
    tidx: Int32,
    cm_dgh,
):
    if c0 & 3 == 0:
        for t in cutlass.range(tidx, TILE * TILE // 4, NTHR):
            r = t // (TILE // 4)
            c = (t - r * (TILE // 4)) * 4
            if r < rlen and c < clen:
                gofs = (p64 * N64 + Int64(r0 + r)) * (Int64(2) * DM) + Int64(c0 + c)
                src = cute.make_tensor(gptr(mDg, gofs, Float32, 16), cute.make_layout(4))
                dst = cute.make_tensor(
                    gptr(s_pt, Int64(r * DRS + c), Float32, 16), cute.make_layout(4)
                )
                cute.copy(dg4_atom, src, dst)
                src_t = cute.make_tensor(gptr(mDg, cm_dgh + gofs, Float32, 16), cute.make_layout(4))
                dst_t = cute.make_tensor(
                    gptr(s_pt, Int64(TILE * DRS + r * DRS + c), Float32, 16), cute.make_layout(4)
                )
                cute.copy(dg4_atom, src_t, dst_t)
    elif c0 & 1 == 0:
        for t in cutlass.range(tidx, TILE * TILE // 2, NTHR):
            r = t // (TILE // 2)
            c = (t - r * (TILE // 2)) * 2
            if r < rlen and c < clen:
                gofs = (p64 * N64 + Int64(r0 + r)) * (Int64(2) * DM) + Int64(c0 + c)
                src = cute.make_tensor(gptr(mDg, gofs, Float32, 8), cute.make_layout(2))
                dst = cute.make_tensor(
                    gptr(s_pt, Int64(r * DRS + c), Float32, 8), cute.make_layout(2)
                )
                cute.copy(dg2_atom, src, dst)
                src_t = cute.make_tensor(gptr(mDg, cm_dgh + gofs, Float32, 8), cute.make_layout(2))
                dst_t = cute.make_tensor(
                    gptr(s_pt, Int64(TILE * DRS + r * DRS + c), Float32, 8), cute.make_layout(2)
                )
                cute.copy(dg2_atom, src_t, dst_t)
    else:
        for t in cutlass.range(tidx, TILE * TILE, NTHR):
            r = t // TILE
            c = t - r * TILE
            if r < rlen and c < clen:
                gofs = (p64 * N64 + Int64(r0 + r)) * (Int64(2) * DM) + Int64(c0 + c)
                src = cute.make_tensor(gptr(mDg, gofs, Float32, 4), cute.make_layout(1))
                dst = cute.make_tensor(
                    gptr(s_pt, Int64(r * DRS + c), Float32, 4), cute.make_layout(1)
                )
                cute.copy(dg1_atom, src, dst)
                src_t = cute.make_tensor(gptr(mDg, cm_dgh + gofs, Float32, 4), cute.make_layout(1))
                dst_t = cute.make_tensor(
                    gptr(s_pt, Int64(TILE * DRS + r * DRS + c), Float32, 4), cute.make_layout(1)
                )
                cute.copy(dg1_atom, src_t, dst_t)


@cute.jit
def item_rk(
    e: Int32,
    k0r: Int32,
    offl: Int32,
    off1: Int32,
    off2: Int32,
    off3: Int32,
    off4: Int32,
    off5: Int32,
    off6: Int32,
    off7: Int32,
):
    r_ = (
        (Int32(1) if off1 <= e else Int32(0))
        + (Int32(1) if off2 <= e else Int32(0))
        + (Int32(1) if off3 <= e else Int32(0))
        + (Int32(1) if off4 <= e else Int32(0))
        + (Int32(1) if off5 <= e else Int32(0))
        + (Int32(1) if off6 <= e else Int32(0))
        + (Int32(1) if off7 <= e else Int32(0))
    )
    kr = cute.arch.shuffle_sync(k0r, r_)
    orr = cute.arch.shuffle_sync(offl, r_)
    return (r_, kr + (e - orr))


@cute.kernel
def k_list_fwd2(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDD: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPst: cute.Tensor,
    mPcol: cute.Tensor,
    mPoff: cute.Tensor,
    mDelta: cute.Tensor,
    mPrec: cute.Tensor,
    mWst: cute.Tensor,
    mRowBits: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    N,
    scale: Float32,
    sq_p,
    sq_h,
    sq_n,
    sk_p,
    sk_h,
    sk_n,
    tiled_mma: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    mLoad: cute.Tensor,
    mOrder: cute.Tensor,
    mCnt: cute.Tensor,
    U: Int32,
    GX: Int32,
    head_base: Int32,
    head_count: Int32,
    NW: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[int] = 0,
    ORD: cutlass.Constexpr[bool] = False,
    ASPL: cutlass.Constexpr[int] = 0,
    LF2S: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    bx, by, bz = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    if cutlass.const_expr(ORD):
        nrbz = cute.ceil_div(N, TILE) * (LF_PARTS if cutlass.const_expr(LF2S) else 1)
        work = bx - 1
        hp = work // nrbz
        rbz = work - hp * nrbz
        p = hp // Int32(HL_)
        h = hp - p * Int32(HL_)
    else:
        h, p, rbz = bx, by, bz
    rb = rbz // LF_PARTS if cutlass.const_expr(LF2S) else rbz
    half = rbz % LF_PARTS if cutlass.const_expr(LF2S) else Int32(0)
    sQK_layout = cute.tile_to_shape(smem_atom(DH_), (TILE, DH_), (0, 1))
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(BFloat16, sQK_layout, byte_alignment=1024)
    sK = smem.allocate_tensor(BFloat16, sQK_layout, byte_alignment=1024)
    s_S = smem.allocate_tensor(
        Float32, cute.make_layout((TILE, TILE), stride=(TILE + 4, 1)), byte_alignment=16
    )
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(TILE), byte_alignment=16)
    s_np = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_tr = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    if cutlass.const_expr(not ORD):
        cute.arch.griddepcontrol_wait()
        if h == 0 and rbz == 0 and (wi == 0):
            build_tiles(mAmask, mSid, mRowBits, mTT, mTTn, p, N, NW * 32)
    if cutlass.const_expr(ORD) and bx == 0:
        cute.arch.griddepcontrol_wait()
        order_body(
            mTT,
            mTTn,
            mLoad,
            mOrder,
            mCnt,
            U,
            GX,
            head_base,
            head_count,
            cute.make_tensor(gptr(s_S, Int64(0), Int32, 16), cute.make_layout(ORD_B)),
            cute.make_tensor(gptr(s_np, Int64(0), Int32, 16), cute.make_layout(32)),
            cute.make_tensor(gptr(sQ, Int64(0), Int32, 16), cute.make_layout(ORD_SMEM2)),
            tidx,
            lane,
            wi,
            NW,
            ASPL,
        )
    else:
        p64 = Int64(p)
        N64 = Int64(N)
        h64 = Int64(h)
        KM = Int64(_km(NW))
        ntile = cute.ceil_div(N, TILE)
        r0 = rb * TILE
        scale2 = scale * Float32(LOG2E)
        hb = (p64 * Int64(H_) + h64) * N64
        gthr = gmem_copy.get_slice(tidx)
        cKV = cute.make_identity_tensor((TILE, DH_))
        tQcQ = gthr.partition_S(cKV)
        tQsQ = gthr.partition_D(sQ)
        tKsK = gthr.partition_D(sK)
        qb = p64 * Int64(sq_p) + h64 * Int64(sq_h)
        kb = p64 * Int64(sk_p) + h64 * Int64(sk_h)
        load_tile_async(gmem_copy, gthr, mQ, qb + Int64(r0) * Int64(sq_n), sq_n, N - r0, tQsQ, tQcQ)
        cute.arch.cp_async_commit_group()
        tf = Int32(1 << 30)
        tl = Int32(-1)
        if tidx < TILE:
            i = r0 + tidx
            lv = Float32(0.0)
            npr = Int32(0)
            if i < N:
                row = p64 * N64 + Int64(i)
                hm = ld(mHm, row * Int64(H_) + h64)
                am_i = ld(mAmask, row)
                sid_i = ld(mSid, row)
                lv = ld(mLse, hb + Int64(i))
                npr = ld(mPoff, row * Int64(ntile + 1) + Int64(ntile))
                rvalid = am_i != 0 and sid_i >= 0 and (hm != Float32(0.0))
                if not rvalid:
                    npr = Int32(0)
                if npr > 0:
                    tf = ld(mPcol, row * KM) // TILE
                    tl = ld(mPcol, row * KM + Int64(npr - 1)) // TILE
                    if tl > ntile - 1:
                        tl = ntile - 1
            s_lse[tidx] = lv * Float32(LOG2E)
            s_np[tidx] = npr
            for o in cutlass.range_constexpr(5):
                of = cute.arch.shuffle_sync_bfly(tf, 1 << o)
                ol = cute.arch.shuffle_sync_bfly(tl, 1 << o)
                tf = tf if tf <= of else of
                tl = tl if tl >= ol else ol
            if lane == 0:
                s_tr[2 * wi] = tf
                s_tr[2 * wi + 1] = tl
        cute.arch.barrier()
        tlo = s_tr[0] if s_tr[0] <= s_tr[2] else s_tr[2]
        thi = s_tr[1] if s_tr[1] >= s_tr[3] else s_tr[3]
        if cutlass.const_expr(LF2S):
            nct = thi - tlo + 1
            if nct > 0:
                tlo0 = tlo
                tlo = tlo0 + half * nct // LF_PARTS
                thi = tlo0 + (half + 1) * nct // LF_PARTS - 1
        thr = tiled_mma.get_slice(tidx)
        tSrQ = thr.make_fragment_A(thr.partition_A(sQ))
        tSrK = thr.make_fragment_B(thr.partition_B(sK))
        ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
        cp_A = cute.make_tiled_copy_A(ldm, tiled_mma).get_slice(tidx)
        cp_B = cute.make_tiled_copy_B(ldm, tiled_mma).get_slice(tidx)
        tSsQ = cp_A.partition_S(sQ)
        tSsK = cp_B.partition_S(sK)
        cS = cute.make_identity_tensor((TILE, TILE))
        tScS = thr.partition_C(cS)
        rl = lane & 7
        rloc = wi * 8 + rl
        accr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        accr.fill(0.0)
        hbl = (p64 * Int64(HL_) + h64) * N64
        cm_hp = cm_prec_half(mHm, Int64(_km(NW)))
        if tlo <= thi:
            load_tile_async(
                gmem_copy,
                gthr,
                mK,
                kb + Int64(tlo * TILE) * Int64(sk_n),
                sk_n,
                N - tlo * TILE,
                tKsK,
                tQcQ,
            )
            cute.arch.cp_async_commit_group()
        for t in cutlass.range(tlo, thi + 1):
            c0 = t * TILE
            k0r = Int32(0)
            cnt = Int32(0)
            if lane < 8:
                if s_np[rloc] > 0:
                    pb = (p64 * N64 + Int64(r0 + rloc)) * Int64(ntile + 1)
                    k0r = ld(mPoff, pb + Int64(t))
                    cnt = ld(mPoff, pb + Int64(t + 1)) - k0r
            cl = cnt
            for o in cutlass.range_constexpr(3):
                tv = cute.arch.shuffle_sync_up(cl, 1 << o)
                if lane >= 1 << o:
                    cl = cl + tv
            tot = cute.arch.shuffle_sync(cl, 7)
            offl = cl - cnt
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            acc_S = cute.make_rmem_tensor(thr.partition_shape_C((TILE, TILE)), Float32)
            acc_S.fill(0.0)
            if cutlass.const_expr(DBG & 1 == 0):
                gemm_ss(tiled_mma, acc_S, tSrQ, tSrK, tSsQ, tSsK, cp_A, cp_B)
            for e in cutlass.range_constexpr(cute.size(acc_S)):
                s_S[tScS[e][0], tScS[e][1]] = acc_S[e] * scale2
            cute.arch.barrier()
            if t < thi:
                load_tile_async(
                    gmem_copy,
                    gthr,
                    mK,
                    kb + Int64(c0 + TILE) * Int64(sk_n),
                    sk_n,
                    N - c0 - TILE,
                    tKsK,
                    tQcQ,
                )
                cute.arch.cp_async_commit_group()
            if t == tlo:
                cute.arch.griddepcontrol_wait()
            off1 = cute.arch.shuffle_sync(offl, 1)
            off2 = cute.arch.shuffle_sync(offl, 2)
            off3 = cute.arch.shuffle_sync(offl, 3)
            off4 = cute.arch.shuffle_sync(offl, 4)
            off5 = cute.arch.shuffle_sync(offl, 5)
            off6 = cute.arch.shuffle_sync(offl, 6)
            off7 = cute.arch.shuffle_sync(offl, 7)
            r_n, k_n = item_rk(lane, k0r, offl, off1, off2, off3, off4, off5, off6, off7)
            j_n = Int32(0)
            rec_n = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            rec_n.fill(0.0)
            tq_n = Float32(0.0)
            if lane < tot:
                rown = p64 * N64 + Int64(r0 + wi * 8 + r_n)
                j_n = ld(mPcol, rown * KM + Int64(k_n))
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mPrec,
                            ((hbl + Int64(r0 + wi * 8 + r_n)) * KM + Int64(k_n)) * Int64(4),
                            Float32,
                            8,
                        ),
                        cute.make_layout(2),
                    ),
                    rec_n,
                )
                tq_n = ld(
                    mPrec, cm_hp + ((hbl + Int64(r0 + wi * 8 + r_n)) * KM + Int64(k_n)) * Int64(4)
                )
            for e0 in cutlass.range(0, tot if cutlass.const_expr(DBG & 2 == 0) else 0, 32):
                e = e0 + lane
                r_ = r_n
                j = j_n
                k_ = k_n
                rw = wi * 8 + r_
                bias = rec_n[0]
                er = rec_n[1]
                tq = tq_n
                en = e + 32
                r_n, k_n = item_rk(en, k0r, offl, off1, off2, off3, off4, off5, off6, off7)
                if en < tot:
                    rown = p64 * N64 + Int64(r0 + wi * 8 + r_n)
                    j_n = ld(mPcol, rown * KM + Int64(k_n))
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(
                                mPrec,
                                ((hbl + Int64(r0 + wi * 8 + r_n)) * KM + Int64(k_n)) * Int64(4),
                                Float32,
                                8,
                            ),
                            cute.make_layout(2),
                        ),
                        rec_n,
                    )
                    tq_n = ld(
                        mPrec,
                        cm_hp + ((hbl + Int64(r0 + wi * 8 + r_n)) * KM + Int64(k_n)) * Int64(4),
                    )
                contrib = Float32(0.0)
                if e < tot:
                    cx2, cxd = cut_cap_l2(s_S[rw, j - c0])
                    pij = cute.math.exp2(tq * cx2 + (bias - s_lse[rw]), approx=True, ftz=True)
                    ro_ = ((hbl + Int64(r0 + rw)) * KM + Int64(k_)) * Int64(4)
                    st(mPrec, ro_, pij)
                    c2r = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    c2r[0] = cx2 * Float32(LN2)
                    c2r[1] = tq * cxd
                    cute.autovec_copy(
                        c2r,
                        cute.make_tensor(
                            gptr(mPrec, cm_hp + ro_ + Int64(2), Float32, 8), cute.make_layout(2)
                        ),
                    )
                    if er != Float32(0.0):
                        contrib = pij * er
                for q in cutlass.range_constexpr(8):
                    accr[q] = accr[q] + (contrib if r_ == q else Float32(0.0))
        cute.arch.cp_async_wait_group(0)
        for q in cutlass.range_constexpr(8):
            accr[q] = cute.arch.warp_reduction_sum(accr[q])
        if lane < 8:
            if cutlass.const_expr(LF2S):
                if half == 0:
                    if s_np[rloc] > 0:
                        accv = accr[0]
                        for q in cutlass.range_constexpr(1, 8):
                            accv = accr[q] if rl == q else accv
                        do_ = hb + Int64(r0 + rloc)
                        st(mDelta, do_, ld(mDelta, do_) + accv)
                else:
                    if r0 + rloc < N:
                        accv = accr[0]
                        for q in cutlass.range_constexpr(1, 8):
                            accv = accr[q] if rl == q else accv
                        st(
                            mDelta,
                            Int64(half) * Int64(cute.size(mHm)) + hb + Int64(r0 + rloc),
                            accv,
                        )
            else:
                if s_np[rloc] > 0:
                    accv = accr[0]
                    for q in cutlass.range_constexpr(1, 8):
                        accv = accr[q] if rl == q else accv
                    do_ = hb + Int64(r0 + rloc)
                    st(mDelta, do_, ld(mDelta, do_) + accv)


@cute.kernel
def k_build_tiles(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mRowBits: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    N,
    NW: cutlass.Constexpr[int],
):
    p, _, _ = cute.arch.block_idx()
    if cute.arch.warp_idx() == 0:
        build_tiles(mAmask, mSid, mRowBits, mTT, mTTn, p, N, NW * 32)


@cute.jit
def sparse_qkv_row(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPrec: cute.Tensor,
    mTcnt: cute.Tensor,
    mTlist: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    N,
    scale: Float32,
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
    sdq_p,
    sdq_h,
    sdq_n,
    i: Int32,
    p: Int32,
    h: Int32,
    lane: Int32,
    NR,
    row0,
    NW: cutlass.Constexpr[int],
    FILL_COLS: cutlass.Constexpr[bool],
    DIRECT: cutlass.Constexpr[bool],
    XREC: cutlass.Constexpr[bool] = False,
    RECT: cutlass.Constexpr[bool] = False,
    s_off: cute.Tensor = None,
    tfb=None,
    FSCAN: cutlass.Constexpr[bool] = False,
):
    g = lane >> 3
    l8 = lane & 7
    if i < (NR if cutlass.const_expr(RECT) else N):
        p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
        NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        live0 = Int32(0)
        np0 = Int32(0)
        if lane == 0:
            if (
                ld(mAmask, rowc) != 0
                and ld(mSid, rowc) >= 0
                and (ld(mHm, row * Int64(H_) + h64) != Float32(0.0))
            ):
                live0 = Int32(1)
                np0 = ld(mNpair, row)
        live = cute.arch.shuffle_sync(live0, 0)
        npair = cute.arch.shuffle_sync(np0, 0)
        KM = Int64(_km(NW))
        KMi = Int32(_km(NW))
        pbase = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * KM
        pcb = row * KM
        if cutlass.const_expr(FILL_COLS) and h == 0:
            npair_t = Int32(0)
            if ld(mAmask, rowc) != 0 and ld(mSid, rowc) >= 0:
                npair_t = ld(mNpair, row)
            cb = p64 * (N64 + Int64(1))
            lb = p64 * NR64 * KM
            for k0 in cutlass.range(0, npair_t, 128):
                j4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                s4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                for u in cutlass.range_constexpr(4):
                    kk = k0 + 32 * u + lane
                    j4[u] = Int32(0)
                    if kk < npair_t:
                        j4[u] = ld(mPcol, pcb + Int64(kk))
                for u in cutlass.range_constexpr(4):
                    kk = k0 + 32 * u + lane
                    s4[u] = Int32(0)
                    if kk < npair_t:
                        if cutlass.const_expr(FSCAN):
                            s4[u] = s_off[j4[u]] + cute.arch.atomic_add(
                                mTcnt.iterator + (tfb + cb + Int64(j4[u])), Int32(1)
                            )
                        else:
                            s4[u] = cute.arch.atomic_add(
                                mTcnt.iterator + cb + Int64(j4[u]), Int32(1)
                            )
                for u in cutlass.range_constexpr(4):
                    kk = k0 + 32 * u + lane
                    if kk < npair_t:
                        st(mTlist, lb + Int64(s4[u]), i * KMi + kk)
        q16 = cute.make_rmem_tensor(cute.make_layout((8, 2)), BFloat16)
        q16.fill(0.0)
        if live != 0:
            qb = p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(i) * Int64(sq_n) + Int64(16 * l8)
            cute.autovec_copy(
                cute.make_tensor(gptr(mQ, qb, BFloat16, 16), cute.make_layout(8)), q16[None, 0]
            )
            cute.autovec_copy(
                cute.make_tensor(gptr(mQ, qb + Int64(8), BFloat16, 16), cute.make_layout(8)),
                q16[None, 1],
            )
        qf = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        for c in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(8):
                qf[c * 8 + e] = Float32(q16[e, c])
        lse2 = ld(mLse, (p64 * Int64(H_) + h64) * NR64 + Int64(i)) * Float32(LOG2E)
        hp = cm_prec_half(mHm, Int64(_km(NW)))
        kbh = p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(16 * l8)
        delt = Float32(0.0)
        kbuf = cute.make_rmem_tensor(cute.make_layout((16, 2)), BFloat16)
        kbuf.fill(0.0)
        for kb0 in cutlass.range(0, npair, 32):
            kkl = kb0 + lane
            jl = Int32(0)
            bl = Float32(0.0)
            el = Float32(0.0)
            tl = Float32(0.0)
            if kkl < npair:
                jl = ld(mPcol, pcb + Int64(kkl))
                r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mPrec, (pbase + Int64(kkl)) * Int64(4), Float32, 8),
                        cute.make_layout(2),
                    ),
                    r2,
                )
                bl = r2[0]
                el = r2[1]
                tl = ld(mPrec, hp + (pbase + Int64(kkl)) * Int64(4))
            nbt = npair - kb0
            if nbt > 32:
                nbt = Int32(32)
            ngr = (nbt + 3) // 4
            j0 = cute.arch.shuffle_sync(jl, g)
            if g < nbt:
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mK, kbh + Int64(j0) * Int64(sk_n), BFloat16, 16), cute.make_layout(16)
                    ),
                    kbuf[None, 0],
                )
            for q0 in cutlass.range(0, ngr, 2):
                for u in cutlass.range_constexpr(2):
                    q = q0 + u
                    kn = 4 * (q + 1) + g
                    jn = cute.arch.shuffle_sync(jl, kn & 31)
                    if kn < nbt:
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mK, kbh + Int64(jn) * Int64(sk_n), BFloat16, 16),
                                cute.make_layout(16),
                            ),
                            kbuf[None, (u + 1) % 2],
                        )
                    kc = 4 * q + g
                    valid = kc < nbt
                    bias = cute.arch.shuffle_sync(bl, kc & 31)
                    er = cute.arch.shuffle_sync(el, kc & 31)
                    dot = Float32(0.0)
                    for e in cutlass.range_constexpr(16):
                        dot = dot + qf[e] * Float32(kbuf[e, u])
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, 1)
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, 2)
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, 4)
                    tq = cute.arch.shuffle_sync(tl, kc & 31)
                    cx, cxd = cut_cap(dot * scale)
                    pij = cute.math.exp2(
                        tq * cx * Float32(LOG2E) + bias - lse2, approx=True, ftz=True
                    )
                    if valid and l8 == 0:
                        st(mPrec, (pbase + Int64(kb0 + kc)) * Int64(4), pij)
                        c2r = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        c2r[0] = cx
                        c2r[1] = tq * cxd
                        cute.autovec_copy(
                            c2r,
                            cute.make_tensor(
                                gptr(
                                    mPrec,
                                    hp + (pbase + Int64(kb0 + kc)) * Int64(4) + Int64(2),
                                    Float32,
                                    8,
                                ),
                                cute.make_layout(2),
                            ),
                        )
                        delt = delt + pij * er
        delt = delt + cute.arch.shuffle_sync_bfly(delt, 8)
        delt = delt + cute.arch.shuffle_sync_bfly(delt, 16)
        delta = ld(mDelta, (p64 * Int64(H_) + h64) * NR64 + Int64(i)) + cute.arch.shuffle_sync(
            delt, 0
        )
        cute.arch.sync_warp()
        go16 = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
        go16.fill(0.0)
        if live != 0:
            gob = p64 * Int64(sgo_p) + Int64(i) * Int64(sgo_n) + h64 * Int64(sgo_h) + Int64(16 * l8)
            cute.autovec_copy(
                cute.make_tensor(gptr(mGo, gob, BFloat16, 16), cute.make_layout(16)), go16
            )
        dq16 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        dq16.fill(0.0)
        kvb = p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(16 * l8)
        vvb = p64 * Int64(sv_p) + h64 * Int64(sv_h) + Int64(16 * l8)
        for kb0 in cutlass.range(0, npair, 32):
            kkl = kb0 + lane
            jl = Int32(0)
            pl = Float32(0.0)
            el = Float32(0.0)
            fl = Float32(0.0)
            if kkl < npair:
                jl = ld(mPcol, pcb + Int64(kkl))
                r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mPrec, (pbase + Int64(kkl)) * Int64(4), Float32, 8),
                        cute.make_layout(2),
                    ),
                    r2,
                )
                pl = r2[0]
                el = r2[1]
                fl = ld(mPrec, hp + (pbase + Int64(kkl)) * Int64(4) + Int64(3))
            nbt = npair - kb0
            if nbt > 32:
                nbt = Int32(32)
            kg = cute.make_rmem_tensor(cute.make_layout((16, 2)), BFloat16)
            vg = cute.make_rmem_tensor(cute.make_layout((16, 2)), BFloat16)
            kg.fill(0.0)
            vg.fill(0.0)
            jfirst = cute.arch.shuffle_sync(jl, g)
            if g < nbt:
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mK, kvb + Int64(jfirst) * Int64(sk_n), BFloat16, 16),
                        cute.make_layout(16),
                    ),
                    kg[None, 0],
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mV, vvb + Int64(jfirst) * Int64(sv_n), BFloat16, 16),
                        cute.make_layout(16),
                    ),
                    vg[None, 0],
                )
            for q4 in cutlass.range(0, nbt, 8):
                for ub in cutlass.range_constexpr(2):
                    kc = q4 + 4 * ub + g
                    knext = kc + 4
                    jnext = cute.arch.shuffle_sync(jl, knext & 31)
                    if knext < nbt:
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mK, kvb + Int64(jnext) * Int64(sk_n), BFloat16, 16),
                                cute.make_layout(16),
                            ),
                            kg[None, 1 - ub],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mV, vvb + Int64(jnext) * Int64(sv_n), BFloat16, 16),
                                cute.make_layout(16),
                            ),
                            vg[None, 1 - ub],
                        )
                    valid = kc < nbt
                    _jc = cute.arch.shuffle_sync(jl, kc & 31)
                    pij = cute.arch.shuffle_sync(pl, kc & 31)
                    er = cute.arch.shuffle_sync(el, kc & 31)
                    fq = cute.arch.shuffle_sync(fl, kc & 31)
                    dp = Float32(0.0)
                    for cc in cutlass.range_constexpr(16):
                        dp = dp + Float32(go16[cc]) * Float32(vg[cc, ub])
                    for o in cutlass.range_constexpr(3):
                        dp = dp + cute.arch.shuffle_sync_bfly(dp, 1 << o)
                    ds = pij * (dp + er - delta)
                    ds = ds if valid else Float32(0.0)
                    sds = scale * ds * fq
                    for cc in cutlass.range_constexpr(16):
                        dq16[cc] = dq16[cc] + sds * Float32(kg[cc, ub])
                    if valid and l8 == 0:
                        if cutlass.const_expr(XREC):
                            st(
                                mPrec,
                                (pbase + Int64(kb0 + kc)) * Int64(4) + Int64(1),
                                pij * (dp + er),
                            )
                        else:
                            st(mPrec, (pbase + Int64(kb0 + kc)) * Int64(4) + Int64(1), ds)
        for o in cutlass.range_constexpr(2):
            for cc in cutlass.range_constexpr(16):
                dq16[cc] = dq16[cc] + cute.arch.shuffle_sync_bfly(dq16[cc], 8 << o)
        if cutlass.const_expr(XREC):
            if lane == 0:
                st(
                    mDelta,
                    (p64 * Int64(H_) + h64) * NR64 + Int64(i),
                    delta if live != 0 else Float32(UQ_DEAD),
                )
        if cutlass.const_expr(DIRECT):
            if g == 0:
                dqo = (
                    p64 * Int64(sdq_p)
                    + h64 * Int64(sdq_h)
                    + Int64(i) * Int64(sdq_n)
                    + Int64(16 * l8)
                )
                dqb16 = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
                dqb16.store(dq16.load().to(BFloat16))
                cute.autovec_copy(
                    dqb16, cute.make_tensor(gptr(mDq, dqo, BFloat16, 16), cute.make_layout(16))
                )
        elif live != 0 and g == 0:
            qoff = ((p64 * Int64(H_) + h64) * NR64 + Int64(i)) * Int64(DH_) + Int64(16 * l8)
            cute.autovec_copy(
                dq16, cute.make_tensor(gptr(mDqw, qoff, Float32, 16), cute.make_layout(16))
            )


@cute.kernel
def k_sparse_list_qkv(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPrec: cute.Tensor,
    mTcnt: cute.Tensor,
    mTlist: cute.Tensor,
    mDqw: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDq: cute.Tensor,
    N,
    scale: Float32,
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
    sdq_p,
    sdq_h,
    sdq_n,
    NW: cutlass.Constexpr[int],
    FILL_COLS: cutlass.Constexpr[bool],
    DIRECT: cutlass.Constexpr[bool],
    NR,
    row0,
    RECT: cutlass.Constexpr[bool],
    mToff: cute.Tensor = None,
    FSCAN: cutlass.Constexpr[bool] = False,
):
    cute.arch.griddepcontrol_wait()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    rb, p, h = cute.arch.block_idx()
    s_off = None
    tfb = None
    if cutlass.const_expr(FSCAN):
        smem = cutlass.utils.SmemAllocator()
        s_off = smem.allocate_tensor(Int32, cute.make_layout(NW * 32 + 4), byte_alignment=16)
        s_w = smem.allocate_tensor(Int32, cute.make_layout(SPW), byte_alignment=16)
        _, gyq, _ = cute.arch.grid_dim()
        tfb = Int64(gyq) * (Int64(N) + Int64(1)) + Int64(gyq) * (
            Int64(cute.ceil_div(N, 32)) + Int64(1)
        )
        if h == 0:
            tidx, _, _ = cute.arch.thread_idx()
            n1 = N + 1
            per = cute.ceil_div(n1, 32 * SPW)
            base = Int64(p) * (Int64(N) + Int64(1))
            SCAN_PER = (NW * 32 + 1 + 32 * SPW - 1) // (32 * SPW)
            cnt = cute.make_rmem_tensor(cute.make_layout(SCAN_PER), Int32)
            for e in cutlass.range_constexpr(SCAN_PER):
                idx = tidx * per + e
                cnt[e] = Int32(0)
                if e < per and idx < N:
                    cnt[e] = ld(mTcnt, base + Int64(idx))
            tot = Int32(0)
            for e in cutlass.range_constexpr(SCAN_PER):
                tot = tot + cnt[e]
            incl = warp_incl_scan(tot, lane)
            if lane == 31:
                s_w[wi] = incl
            cute.arch.barrier()
            woff = Int32(0)
            for w in cutlass.range_constexpr(SPW):
                woff = woff + (s_w[w] if w < wi else Int32(0))
            run = woff + incl - tot
            for e in cutlass.range_constexpr(SCAN_PER):
                idx = tidx * per + e
                if e < per and idx < n1:
                    s_off[idx] = run
                    if rb == 0:
                        st(mToff, base + Int64(idx), run)
                    run = run + cnt[e]
            cute.arch.barrier()
    sparse_qkv_row(
        mQ,
        mK,
        mV,
        mGo,
        mHm,
        mAmask,
        mSid,
        mLse,
        mDelta,
        mNpair,
        mPcol,
        mPrec,
        mTcnt,
        mTlist,
        mDqw,
        mDq,
        N,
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
        sdq_p,
        sdq_h,
        sdq_n,
        rb * SPW + wi,
        p,
        h,
        lane,
        NR if cutlass.const_expr(RECT) else N,
        row0 if cutlass.const_expr(RECT) else Int32(0),
        NW,
        FILL_COLS,
        DIRECT,
        False,
        RECT,
        s_off,
        tfb,
        FSCAN,
    )


UQ_RB = 32
SPW = 4
UQ_ECAP = 3072
UQ_UCAP = 512
UQ_HT = 1024
UQ_CW = 32
UQ_NT = 128
UQ_BUILD_NT = 512
UQ_ZERO_NT = 256
UQ_NCH = UQ_UCAP // UQ_CW
UQ_MW = 32
UQ_MIN_NW_BY_H = {8: 65}
UQ_MIN_NW = UQ_MIN_NW_BY_H.get(H_, 64)
UQ_PAIR_MAX = 1024
SPARSE_MAX_NW = 128
if not (UQ_MIN_NW <= SPARSE_MAX_NW + 1):
    raise AssertionError()
LB_SKIPW_MAX_NW = 160
UQ_DEAD = -3e38
UQ_CBL_GRID = 592
if not (UQ_RB == 32 and 8 + UQ_NCH + 1 <= UQ_MW and (UQ_HT >= 2 * UQ_UCAP) and (UQ_ECAP < 4096)):
    raise AssertionError()


@cute.jit
def ubuild_body(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mTcnt: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mUmeta: cute.Tensor,
    mUcol: cute.Tensor,
    mUent: cute.Tensor,
    mUfull: cute.Tensor,
    N,
    rb: Int32,
    p: Int32,
    gx: Int32,
    NW: cutlass.Constexpr[int],
    FILL_COLS: cutlass.Constexpr[bool],
    KEYS: cutlass.Constexpr[bool],
    NR,
    row0,
    RECT: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_ej = smem.allocate_tensor(Int32, cute.make_layout(UQ_ECAP), byte_alignment=16)
    s_full = s_ej
    if cutlass.const_expr(KEYS):
        s_full = smem.allocate_tensor(Int32, cute.make_layout(UQ_ECAP), byte_alignment=16)
    s_tbl = smem.allocate_tensor(Int32, cute.make_layout(UQ_HT), byte_alignment=16)
    s_tu = smem.allocate_tensor(Int32, cute.make_layout(UQ_HT), byte_alignment=16)
    s_ucol = smem.allocate_tensor(Int32, cute.make_layout(UQ_UCAP), byte_alignment=16)
    s_off = smem.allocate_tensor(Int32, cute.make_layout(UQ_RB + 1), byte_alignment=16)
    s_cs = smem.allocate_tensor(Int32, cute.make_layout(UQ_NCH + 1), byte_alignment=16)
    s_cf = smem.allocate_tensor(Int32, cute.make_layout(UQ_NCH), byte_alignment=16)
    s_mi = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    NRk = NR if cutlass.const_expr(RECT) else N
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    KM = Int64(_km(NW))
    KMi = Int32(_km(NW))
    r0 = rb * UQ_RB
    blk = p64 * Int64(gx) + Int64(rb)
    cb = p64 * (N64 + Int64(1))
    lb = p64 * NR64 * KM
    if cutlass.const_expr(FILL_COLS and (not KEYS)):
        for rr in cutlass.range_constexpr(UQ_RB // (UQ_BUILD_NT // 32)):
            i_f = r0 + wi * (UQ_RB // (UQ_BUILD_NT // 32)) + rr
            if i_f < NRk:
                row_f = p64 * NR64 + Int64(i_f)
                rowc_f = row_f if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i_f)
                npair_t = Int32(0)
                if ld(mAmask, rowc_f) != 0 and ld(mSid, rowc_f) >= 0:
                    npair_t = ld(mNpair, row_f)
                for k0 in cutlass.range(0, npair_t, 32):
                    kk_f = k0 + lane
                    if kk_f < npair_t:
                        j_t = ld(mPcol, row_f * KM + Int64(kk_f))
                        slot_t = cute.arch.atomic_add(mTcnt.iterator + cb + Int64(j_t), Int32(1))
                        st(mTlist, lb + Int64(slot_t), i_f * KMi + kk_f)
    if wi == 0:
        iw = r0 + lane
        cnt = Int32(0)
        if iw < (N if cutlass.const_expr(KEYS) else NRk):
            if cutlass.const_expr(KEYS):
                cnt = ld(mToff, cb + Int64(iw + 1)) - ld(mToff, cb + Int64(iw))
            else:
                row_w = p64 * NR64 + Int64(iw)
                rowc_w = row_w if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + iw)
                if ld(mAmask, rowc_w) != 0 and ld(mSid, rowc_w) >= 0:
                    cnt = ld(mNpair, row_w)
        s_off[lane + 1] = warp_incl_scan(cnt, lane)
        if lane == 0:
            s_off[0] = Int32(0)
            s_mi[0] = Int32(0)
            s_mi[1] = Int32(0)
            s_mi[2] = Int32(0)
            if cutlass.const_expr(KEYS):
                s_mi[3] = ld(mToff, cb + Int64(r0))
    for s in cutlass.range(tidx, UQ_HT, UQ_BUILD_NT):
        s_tbl[s] = Int32(-1)
    if tidx < UQ_NCH:
        s_cf[tidx] = Int32(0)
    cute.arch.barrier()
    E = s_off[UQ_RB]
    okE = E <= UQ_ECAP
    if okE:
        if cutlass.const_expr(KEYS):
            tb = Int64(s_mi[3])
            for e in cutlass.range(tidx, E, UQ_BUILD_NT):
                full = ld(mTlist, lb + tb + Int64(e))
                s_full[e] = full
                s_ej[e] = full // KMi
        else:
            for rr in cutlass.range_constexpr(UQ_RB // (UQ_BUILD_NT // 32)):
                r = wi * (UQ_RB // (UQ_BUILD_NT // 32)) + rr
                o0 = s_off[r]
                nr = s_off[r + 1] - o0
                pcb = (p64 * NR64 + Int64(r0 + r)) * KM
                for kk in cutlass.range(lane, nr, 32):
                    s_ej[o0 + kk] = ld(mPcol, pcb + Int64(kk))
    cute.arch.barrier()
    if okE:
        for e in cutlass.range(tidx, E, UQ_BUILD_NT):
            j = s_ej[e]
            hs = j * Int32(-1640531535) >> 16 & Int32(UQ_HT - 1)
            done = Int32(0)
            it = Int32(0)
            while done == 0 and it < UQ_HT:
                old = cute.arch.atomic_cas(s_tbl.iterator + hs, cmp=Int32(-1), val=j)
                if old == Int32(-1):
                    done = Int32(1)
                    cute.arch.atomic_add(s_mi.iterator, Int32(1))
                elif old == j:
                    done = Int32(1)
                else:
                    hs = hs + Int32(1) & Int32(UQ_HT - 1)
                it = it + Int32(1)
            if done == 0:
                s_mi[1] = Int32(1)
    cute.arch.barrier()
    U = s_mi[0]
    ok = okE and U <= UQ_UCAP and (s_mi[1] == 0)
    if ok:
        for s in cutlass.range(tidx, UQ_HT, UQ_BUILD_NT):
            v = s_tbl[s]
            if v != Int32(-1):
                pos = cute.arch.atomic_add(s_mi.iterator + 2, Int32(1))
                s_ucol[pos] = v
                s_tu[s] = pos
    cute.arch.barrier()
    if ok:
        for e in cutlass.range(tidx, E, UQ_BUILD_NT):
            j = s_ej[e]
            hs = j * Int32(-1640531535) >> 16 & Int32(UQ_HT - 1)
            it = Int32(0)
            while s_tbl[hs] != j and it < UQ_HT:
                hs = hs + Int32(1) & Int32(UQ_HT - 1)
                it = it + Int32(1)
            lo = s_tu[hs]
            r = Int32(0)
            for b in cutlass.range_constexpr(5):
                if s_off[r + (16 >> b)] <= e:
                    r = r + (16 >> b)
            if cutlass.const_expr(KEYS):
                s_ej[e] = r | lo << 5
            else:
                s_ej[e] = r | e - s_off[r] << 5 | lo << 15
            cute.arch.atomic_add(s_cf.iterator + (lo >> 5), Int32(1))
    cute.arch.barrier()
    if tidx == 0:
        acc = Int32(0)
        for c in cutlass.range_constexpr(UQ_NCH):
            s_cs[c] = acc
            acc = acc + s_cf[c]
            s_cf[c] = Int32(0)
        s_cs[UQ_NCH] = acc
    cute.arch.barrier()
    if ok:
        for e in cutlass.range(tidx, E, UQ_BUILD_NT):
            pk = s_ej[e]
            c = pk >> 10 if cutlass.const_expr(KEYS) else pk >> 20
            pos = s_cs[c] + cute.arch.atomic_add(s_cf.iterator + c, Int32(1))
            st(mUent, blk * Int64(UQ_ECAP) + Int64(pos), pk)
            if cutlass.const_expr(KEYS):
                st(mUfull, blk * Int64(UQ_ECAP) + Int64(pos), s_full[e])
        for u in cutlass.range(tidx, U, UQ_BUILD_NT):
            st(mUcol, blk * Int64(UQ_UCAP) + Int64(u), s_ucol[u])
        Up = U + Int32(3) & Int32(-4)
        for u in cutlass.range(U + tidx, Up, UQ_BUILD_NT):
            st(mUcol, blk * Int64(UQ_UCAP) + Int64(u), Int32(0))
    if tidx < UQ_MW:
        v = Int32(0)
        if tidx == 0:
            v = E
        if tidx == 1:
            v = U
        if tidx == 2:
            v = Int32(1) if ok else Int32(0)
        if tidx == 3:
            v = U + Int32(UQ_CW - 1) >> 5
        if tidx >= 8 and tidx <= 8 + UQ_NCH:
            v = s_cs[tidx - 8]
        st(mUmeta, blk * Int64(UQ_MW) + Int64(tidx), v)


@cute.kernel
def k_ubuild(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mTcnt: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mUmeta: cute.Tensor,
    mUcol: cute.Tensor,
    mUent: cute.Tensor,
    mUfull: cute.Tensor,
    mKmeta: cute.Tensor,
    mKcol: cute.Tensor,
    mKent: cute.Tensor,
    N,
    NR,
    row0,
    NW: cutlass.Constexpr[int],
    KEYS: cutlass.Constexpr[bool],
    FILL_COLS: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool],
    RECT: cutlass.Constexpr[bool] = False,
):
    cute.arch.griddepcontrol_wait()
    rb, p, z = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    if cutlass.const_expr(SPLIT):
        if cutlass.const_expr(KEYS and RECT):
            _, gyk, _ = cute.arch.grid_dim()
            ncbk = cute.ceil_div(N, UQ_RB)
            cbk = Int64(gyk) * (Int64(N) + Int64(1)) + Int64(p) * Int64(ncbk + 1)
            cntk = ld(mTcnt, cbk)
            for ibk in cutlass.range(rb, cntk, gx):
                rbk = ld(mTcnt, cbk + Int64(1) + Int64(ibk))
                ubuild_body(
                    mAmask,
                    mSid,
                    mNpair,
                    mPcol,
                    mTcnt,
                    mToff,
                    mTlist,
                    mKmeta,
                    mKcol,
                    mKent,
                    mUfull,
                    N,
                    rbk,
                    p,
                    ncbk,
                    NW,
                    False,
                    True,
                    NR,
                    row0,
                    RECT,
                )
                cute.arch.barrier()
        elif cutlass.const_expr(KEYS):
            ubuild_body(
                mAmask,
                mSid,
                mNpair,
                mPcol,
                mTcnt,
                mToff,
                mTlist,
                mKmeta,
                mKcol,
                mKent,
                mUfull,
                N,
                rb,
                p,
                gx,
                NW,
                False,
                True,
                NR,
                row0,
                RECT,
            )
        else:
            ubuild_body(
                mAmask,
                mSid,
                mNpair,
                mPcol,
                mTcnt,
                mToff,
                mTlist,
                mUmeta,
                mUcol,
                mUent,
                mUfull,
                N,
                rb,
                p,
                gx,
                NW,
                FILL_COLS,
                False,
                NR,
                row0,
                RECT,
            )
    elif z == 0:
        if cutlass.const_expr(RECT):
            gxr = cute.ceil_div(NR, UQ_RB)
            if rb < gxr:
                ubuild_body(
                    mAmask,
                    mSid,
                    mNpair,
                    mPcol,
                    mTcnt,
                    mToff,
                    mTlist,
                    mUmeta,
                    mUcol,
                    mUent,
                    mUfull,
                    N,
                    rb,
                    p,
                    gxr,
                    NW,
                    False,
                    False,
                    NR,
                    row0,
                    RECT,
                )
        else:
            ubuild_body(
                mAmask,
                mSid,
                mNpair,
                mPcol,
                mTcnt,
                mToff,
                mTlist,
                mUmeta,
                mUcol,
                mUent,
                mUfull,
                N,
                rb,
                p,
                gx,
                NW,
                False,
                False,
                NR,
                row0,
                RECT,
            )
    else:
        ubuild_body(
            mAmask,
            mSid,
            mNpair,
            mPcol,
            mTcnt,
            mToff,
            mTlist,
            mKmeta,
            mKcol,
            mKent,
            mUfull,
            N,
            rb,
            p,
            gx,
            NW,
            False,
            True,
            NR,
            row0,
            RECT,
        )


@cute.jit
def uq_gather2(
    atom: cute.CopyAtom,
    mX: cute.Tensor,
    xb,
    rsx: Int32,
    mY: cute.Tensor,
    yb,
    rsy: Int32,
    s_ucol: cute.Tensor,
    U: Int32,
    c0: Int32,
    sX: cute.Tensor,
    sY: cute.Tensor,
    soffx: Int32,
    soffy: Int32,
    tidx: Int32,
):
    NM = UQ_CW * (DH_ // 8) // UQ_NT
    cols = cute.make_rmem_tensor(cute.make_layout(NM), Int32)
    for m in cutlass.range_constexpr(NM):
        u = c0 + ((tidx + UQ_NT * m) >> 4)
        cols[m] = Int32(0)
        if u < U:
            cols[m] = s_ucol[u]
    for m in cutlass.range_constexpr(NM):
        idx = tidx + UQ_NT * m
        rw = idx >> 4
        ch = idx & 15
        ri = rw & 7
        off = ((rw >> 3) + UQ_CW // 8 * (ch >> 3)) * 512 + ri * 64 + (ch & 7 ^ ri) * 8
        dx = cute.make_tensor(gptr(sX, Int64(soffx + off), BFloat16, 16), cute.make_layout(8))
        dy = cute.make_tensor(gptr(sY, Int64(soffy + off), BFloat16, 16), cute.make_layout(8))
        u = c0 + rw
        if u < U:
            cute.copy(
                atom,
                cute.make_tensor(
                    gptr(mX, xb + Int64(cols[m]) * Int64(rsx) + Int64(ch * 8), BFloat16, 16),
                    cute.make_layout(8),
                ),
                dx,
            )
            cute.copy(
                atom,
                cute.make_tensor(
                    gptr(mY, yb + Int64(cols[m]) * Int64(rsy) + Int64(ch * 8), BFloat16, 16),
                    cute.make_layout(8),
                ),
                dy,
            )
        else:
            dx.fill(0.0)
            dy.fill(0.0)


@cute.jit
def uq_load_rows(
    gmem_copy: cute.TiledCopy,
    gthr,
    mX: cute.Tensor,
    xb,
    rs: Int32,
    nrows: Int32,
    tXsX: cute.Tensor,
    tXcX: cute.Tensor,
):
    gX = cute.make_tensor(
        gptr(mX, xb, BFloat16, 16),
        cute.make_layout((UQ_RB, DH_), stride=(cute.assume(rs, divby=8), 1)),
    )
    tXgX = gthr.partition_S(gX)
    for mm in cutlass.range_constexpr(cute.size(tXsX.shape[1])):
        if tXcX[0, mm, 0][0] < nrows:
            cute.copy(gmem_copy, tXgX[None, mm, None], tXsX[None, mm, None])
        else:
            tXsX[None, mm, None].fill(0.0)


@cute.jit
def uq_stage(mX: cute.Tensor, base, sX: cute.Tensor, n: Int32, tidx: Int32):
    atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Int32, num_bits_per_copy=128
    )
    for s in cutlass.range(tidx, n + 3 >> 2, UQ_NT):
        cute.copy(
            atom,
            cute.make_tensor(gptr(mX, base + Int64(4 * s), Int32, 16), cute.make_layout(4)),
            cute.make_tensor(gptr(sX, Int64(4 * s), Int32, 16), cute.make_layout(4)),
        )


@cute.jit
def uq_pf_ent(
    s_meta: cute.Tensor,
    mUent: cute.Tensor,
    ebase,
    c: Int32,
    nch: Int32,
    tidx: Int32,
    q: cutlass.Constexpr[int],
):
    cc = c if c < nch else Int32(0)
    xq = s_meta[8 + cc] + tidx + q * UQ_NT
    ok = c < nch and xq < s_meta[9 + cc]
    pkx = Int32(-1)
    if ok:
        pkx = ld(mUent, ebase + Int64(xq))
    return pkx


@cute.jit
def uq_pf_rec(pkx: Int32, s_hl: cute.Tensor, mPrec: cute.Tensor, uq_hp, hbl, r0: Int32, N, KM):
    pk = Int32(-1)
    r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    r2.fill(0.0)
    tT = Float32(0.0)
    if pkx >= 0:
        ri = r0 + (pkx & 31)
        ri = ri if ri < N else Int32(N) - Int32(1)
        ro = ((hbl + Int64(ri)) * KM + Int64(pkx >> 5 & 1023)) * Int64(4)
        cute.autovec_copy(cute.make_tensor(gptr(mPrec, ro, Float32, 8), cute.make_layout(2)), r2)
        tT = ld(mPrec, uq_hp + ro)
        if s_hl[pkx & 31] != 0:
            pk = pkx
    return (pk, r2[0], r2[1], tT)


@cute.jit
def uq_pf_kent(
    s_meta: cute.Tensor,
    mUent: cute.Tensor,
    mUfull: cute.Tensor,
    ebase,
    c: Int32,
    nch: Int32,
    tidx: Int32,
    q: cutlass.Constexpr[int],
):
    cc = c if c < nch else Int32(0)
    xq = s_meta[8 + cc] + tidx + q * UQ_NT
    ok = c < nch and xq < s_meta[9 + cc]
    pk = Int32(-1)
    fu = Int32(0)
    if ok:
        pk = ld(mUent, ebase + Int64(xq))
        fu = ld(mUfull, ebase + Int64(xq))
    return (pk, fu)


@cute.jit
def uq_pf_krec(
    pk: Int32, fu: Int32, mPrec: cute.Tensor, uq_hp, mDelta: cute.Tensor, hb, hbl, N, KM, KMi: Int32
):
    dl = Float32(0.0)
    r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    r2.fill(0.0)
    fk = Float32(0.0)
    if pk >= 0:
        iqr = fu // KMi
        kq = fu - iqr * KMi
        iq = iqr if iqr < N else Int32(N) - Int32(1)
        iq = iq if iq >= 0 else Int32(0)
        kq = kq if kq >= 0 and kq < KMi else Int32(0)
        dl = ld(mDelta, hb + Int64(iq))
        ro = ((hbl + Int64(iq)) * KM + Int64(kq)) * Int64(4)
        cute.autovec_copy(cute.make_tensor(gptr(mPrec, ro, Float32, 8), cute.make_layout(2)), r2)
        fk = ld(mPrec, uq_hp + ro + Int64(3))
    return (dl, r2[0], r2[1], fk)


@cute.jit
def st_bf2(mX: cute.Tensor, off, v0: Float32, v1: Float32):
    b2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
    b2[0] = BFloat16(v0)
    b2[1] = BFloat16(v1)
    cute.autovec_copy(b2, cute.make_tensor(gptr(mX, off, BFloat16, 4), cute.make_layout(2)))


@cute.jit
def st_bf4(mX: cute.Tensor, off, v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    b4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
    b4[0] = BFloat16(v0)
    b4[1] = BFloat16(v1)
    b4[2] = BFloat16(v2)
    b4[3] = BFloat16(v3)
    cute.autovec_copy(b4, cute.make_tensor(gptr(mX, off, BFloat16, 8), cute.make_layout(4)))


def smem_atom_cw():
    return cute.make_composed_layout(
        cute.make_swizzle(2, 3, 3), 0, cute.make_ordered_layout((8, UQ_CW), order=(1, 0))
    )


@cute.kernel
def k_ulist_qkv(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPrec: cute.Tensor,
    mTcnt: cute.Tensor,
    mTlist: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mUmeta: cute.Tensor,
    mUcol: cute.Tensor,
    mUent: cute.Tensor,
    N,
    NR,
    row0,
    scale: Float32,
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
    sdq_p,
    sdq_h,
    sdq_n,
    tiled_mma: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    NW: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool] = False,
    NOWAIT: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(not NOWAIT):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    rb, p, h = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    sQ_layout = cute.tile_to_shape(smem_atom(DH_), (UQ_RB, DH_), (0, 1))
    sK_layout = cute.tile_to_shape(smem_atom(DH_), (UQ_CW, DH_, 2), (0, 1, 2))
    sV_layout = cute.tile_to_shape(smem_atom(DH_), (UQ_CW, DH_), (0, 1))
    sX_layout = cute.tile_to_shape(smem_atom_cw(), (UQ_RB, UQ_CW), (0, 1))
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(BFloat16, sQ_layout, byte_alignment=1024)
    sGo = smem.allocate_tensor(BFloat16, sQ_layout, byte_alignment=1024)
    sK = smem.allocate_tensor(BFloat16, sK_layout, byte_alignment=1024)
    sV = smem.allocate_tensor(BFloat16, sV_layout, byte_alignment=1024)
    sXt = smem.allocate_tensor(BFloat16, sX_layout, byte_alignment=1024)
    sPt = smem.allocate_tensor(BFloat16, sX_layout, byte_alignment=1024)
    s_S = smem.allocate_tensor(
        Float32, cute.make_layout((UQ_RB, UQ_CW), stride=(UQ_CW + 1, 1)), byte_alignment=16
    )
    s_dP = smem.allocate_tensor(
        Float32, cute.make_layout((UQ_RB, UQ_CW), stride=(UQ_CW + 1, 1)), byte_alignment=16
    )
    s_ucol = smem.allocate_tensor(Int32, cute.make_layout(UQ_UCAP), byte_alignment=16)
    s_meta = smem.allocate_tensor(Int32, cute.make_layout(UQ_MW), byte_alignment=16)
    s_hl = smem.allocate_tensor(Int32, cute.make_layout(UQ_RB), byte_alignment=16)
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(UQ_RB), byte_alignment=16)
    s_del = smem.allocate_tensor(Float32, cute.make_layout(UQ_RB), byte_alignment=16)
    s_dac = smem.allocate_tensor(Float32, cute.make_layout(UQ_RB), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    NRk = NR if cutlass.const_expr(RECT) else N
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    h64 = Int64(h)
    KM = Int64(_km(NW))
    uq_hp = cm_prec_half(mHm, KM)
    r0 = rb * UQ_RB
    blk = p64 * Int64(gx) + Int64(rb)
    hb = (p64 * Int64(H_) + h64) * NR64
    hbl = (p64 * Int64(HL_) + h64) * NR64
    ebase = blk * Int64(UQ_ECAP)
    if tidx < UQ_MW:
        s_meta[tidx] = ld(mUmeta, blk * Int64(UQ_MW) + Int64(tidx))
    if wi == 0:
        iw = r0 + lane
        hlx = Int32(0)
        lsx = Float32(0.0)
        dlx = Float32(0.0)
        if iw < NRk:
            roww = p64 * NR64 + Int64(iw)
            rowcw = roww if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + iw)
            lsx = ld(mLse, hb + Int64(iw)) * Float32(LOG2E)
            dlx = ld(mDelta, hb + Int64(iw))
            if ld(mAmask, rowcw) != 0 and ld(mSid, rowcw) >= 0:
                if ld(mHm, roww * Int64(H_) + h64) != Float32(0.0):
                    hlx = Int32(1)
        s_hl[lane] = hlx
        s_lse[lane] = lsx
        s_del[lane] = dlx
        s_dac[lane] = Float32(0.0)
    cute.arch.barrier()
    U = s_meta[1]
    nch = s_meta[3]
    if s_meta[2] == 0:
        for rr in cutlass.range_constexpr(UQ_RB // (UQ_NT // 32)):
            sparse_qkv_row(
                mQ,
                mK,
                mV,
                mGo,
                mHm,
                mAmask,
                mSid,
                mLse,
                mDelta,
                mNpair,
                mPcol,
                mPrec,
                mTcnt,
                mTlist,
                mDqw,
                mDq,
                N,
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
                sdq_p,
                sdq_h,
                sdq_n,
                r0 + wi * (UQ_RB // (UQ_NT // 32)) + rr,
                p,
                h,
                lane,
                NR,
                row0,
                NW,
                False,
                True,
                True,
                RECT,
            )
    else:
        uq_stage(mUcol, blk * Int64(UQ_UCAP), s_ucol, U, tidx)
        gthr = gmem_copy.get_slice(tidx)
        tQcQ = gthr.partition_S(cute.make_identity_tensor((UQ_RB, DH_)))
        tQsQ = gthr.partition_D(sQ)
        tGsG = gthr.partition_D(sGo)
        uq_load_rows(
            gmem_copy,
            gthr,
            mQ,
            p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(r0) * Int64(sq_n),
            sq_n,
            NRk - r0,
            tQsQ,
            tQcQ,
        )
        uq_load_rows(
            gmem_copy,
            gthr,
            mGo,
            p64 * Int64(sgo_p) + h64 * Int64(sgo_h) + Int64(r0) * Int64(sgo_n),
            sgo_n,
            NRk - r0,
            tGsG,
            tQcQ,
        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        kb = p64 * Int64(sk_p) + h64 * Int64(sk_h)
        vb = p64 * Int64(sv_p) + h64 * Int64(sv_h)
        uq_gather2(
            atom, mK, kb, sk_n, mV, vb, sv_n, s_ucol, U, Int32(0), sK, sV, Int32(0), Int32(0), tidx
        )
        cute.arch.cp_async_commit_group()
        thr = tiled_mma.get_slice(tidx)
        sKt = tview(sK)
        tSrA = thr.make_fragment_A(thr.partition_A(sQ))
        tSrB = thr.make_fragment_B(thr.partition_B(sK[None, None, 0]))
        tdQrX = thr.make_fragment_A(thr.partition_A(sXt))
        tdQrK = thr.make_fragment_B(thr.partition_B(sKt[None, None, 0]))
        ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
        ldmT = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
        cp_A = cute.make_tiled_copy_A(ldm, tiled_mma).get_slice(tidx)
        cp_B = cute.make_tiled_copy_B(ldm, tiled_mma).get_slice(tidx)
        cp_Bt = cute.make_tiled_copy_B(ldmT, tiled_mma).get_slice(tidx)
        tSsQ = cp_A.partition_S(sQ)
        tSsGo = cp_A.partition_S(sGo)
        tSsK = cp_B.partition_S(sK)
        tSsV = cp_B.partition_S(sV)
        tdQsX = cp_A.partition_S(sXt)
        tdQsP = cp_A.partition_S(sPt)
        tdQsKt = cp_Bt.partition_S(sKt)
        tScS = thr.partition_C(cute.make_identity_tensor((UQ_RB, UQ_CW)))
        tdQcdQ = thr.partition_C(cute.make_identity_tensor((UQ_RB, DH_)))
        scale2 = scale * Float32(LOG2E)
        acc_X = cute.make_rmem_tensor(thr.partition_shape_C((UQ_RB, DH_)), Float32)
        acc_B = cute.make_rmem_tensor(thr.partition_shape_C((UQ_RB, DH_)), Float32)
        acc_X.fill(0.0)
        acc_B.fill(0.0)
        nx0 = uq_pf_ent(s_meta, mUent, ebase, Int32(0), nch, tidx, 0)
        nx1 = uq_pf_ent(s_meta, mUent, ebase, Int32(0), nch, tidx, 1)
        for c in cutlass.range(nch):
            pk0, a0, e0, t0 = uq_pf_rec(nx0, s_hl, mPrec, uq_hp, hbl, r0, NRk, KM)
            pk1, a1, e1, t1 = uq_pf_rec(nx1, s_hl, mPrec, uq_hp, hbl, r0, NRk, KM)
            nx0 = uq_pf_ent(s_meta, mUent, ebase, c + 1, nch, tidx, 0)
            nx1 = uq_pf_ent(s_meta, mUent, ebase, c + 1, nch, tidx, 1)
            buf = c & 1
            c0 = c * UQ_CW
            cs0 = s_meta[8 + c]
            cs1 = s_meta[9 + c]
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            if tidx == 0:
                prims.st_bulk(gptr(sXt, Int64(0), BFloat16, 16), UQ_RB * UQ_CW * 2, init_val=0)
                prims.st_bulk(gptr(sPt, Int64(0), BFloat16, 16), UQ_RB * UQ_CW * 2, init_val=0)
            acc_S = cute.make_rmem_tensor(thr.partition_shape_C((UQ_RB, UQ_CW)), Float32)
            acc_P = cute.make_rmem_tensor(thr.partition_shape_C((UQ_RB, UQ_CW)), Float32)
            acc_S.fill(0.0)
            acc_P.fill(0.0)
            gemm_ss(tiled_mma, acc_S, tSrA, tSrB, tSsQ, tSsK[None, None, None, buf], cp_A, cp_B)
            gemm_ss(tiled_mma, acc_P, tSrA, tSrB, tSsGo, tSsV, cp_A, cp_B)
            for e in cutlass.range_constexpr(cute.size(acc_S)):
                s_S[tScS[e][0], tScS[e][1]] = acc_S[e] * scale2
                s_dP[tScS[e][0], tScS[e][1]] = acc_P[e]
            cute.arch.barrier()
            if c + 1 < nch:
                uq_gather2(
                    atom,
                    mK,
                    kb,
                    sk_n,
                    mV,
                    vb,
                    sv_n,
                    s_ucol,
                    U,
                    (c + 1) * UQ_CW,
                    sK,
                    sV,
                    (1 - buf) * (UQ_CW * DH_),
                    Int32(0),
                    tidx,
                )
            cute.arch.cp_async_commit_group()
            for q in cutlass.range_constexpr(2):
                pk = pk0 if q == 0 else pk1
                if pk >= 0:
                    r = pk & 31
                    ul = (pk >> 15) - c0
                    ro = ((hbl + Int64(r0 + r)) * KM + Int64(pk >> 5 & 1023)) * Int64(4)
                    bq = a0 if q == 0 else a1
                    eq = e0 if q == 0 else e1
                    tq = t0 if q == 0 else t1
                    cx2, cxd = cut_cap_l2(s_S[r, ul])
                    pij = cute.math.exp2(tq * cx2 + bq - s_lse[r], approx=True, ftz=True)
                    xij = pij * (s_dP[r, ul] + eq)
                    fq = tq * cxd
                    cute.arch.atomic_add(s_dac.iterator + r, pij * eq)
                    w2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    w2[0] = pij
                    w2[1] = xij
                    cute.autovec_copy(
                        w2, cute.make_tensor(gptr(mPrec, ro, Float32, 8), cute.make_layout(2))
                    )
                    w2[0] = cx2 * Float32(LN2)
                    w2[1] = fq
                    cute.autovec_copy(
                        w2,
                        cute.make_tensor(
                            gptr(mPrec, uq_hp + ro + Int64(2), Float32, 8), cute.make_layout(2)
                        ),
                    )
                    sXt[r, ul] = BFloat16(xij * fq)
                    sPt[r, ul] = BFloat16(pij * fq)
            for x in cutlass.range(cs0 + 2 * UQ_NT + tidx, cs1, UQ_NT):
                pk = ld(mUent, ebase + Int64(x))
                r = pk & 31
                if s_hl[r] != 0:
                    ul = (pk >> 15) - c0
                    ro = ((hbl + Int64(r0 + r)) * KM + Int64(pk >> 5 & 1023)) * Int64(4)
                    r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mPrec, ro, Float32, 8), cute.make_layout(2)), r2
                    )
                    tq = ld(mPrec, uq_hp + ro)
                    cx2, cxd = cut_cap_l2(s_S[r, ul])
                    pij = cute.math.exp2(tq * cx2 + r2[0] - s_lse[r], approx=True, ftz=True)
                    xij = pij * (s_dP[r, ul] + r2[1])
                    fq = tq * cxd
                    cute.arch.atomic_add(s_dac.iterator + r, pij * r2[1])
                    r2[0] = pij
                    r2[1] = xij
                    cute.autovec_copy(
                        r2, cute.make_tensor(gptr(mPrec, ro, Float32, 8), cute.make_layout(2))
                    )
                    r2[0] = cx2 * Float32(LN2)
                    r2[1] = fq
                    cute.autovec_copy(
                        r2,
                        cute.make_tensor(
                            gptr(mPrec, uq_hp + ro + Int64(2), Float32, 8), cute.make_layout(2)
                        ),
                    )
                    sXt[r, ul] = BFloat16(xij * fq)
                    sPt[r, ul] = BFloat16(pij * fq)
            cute.arch.barrier()
            gemm_ss(
                tiled_mma, acc_X, tdQrX, tdQrK, tdQsX, tdQsKt[None, None, None, buf], cp_A, cp_Bt
            )
            gemm_ss(
                tiled_mma, acc_B, tdQrX, tdQrK, tdQsP, tdQsKt[None, None, None, buf], cp_A, cp_Bt
            )
        cute.arch.cp_async_wait_group(0)
        if wi == 0:
            iw = r0 + lane
            if iw < NRk:
                st(
                    mDelta,
                    hb + Int64(iw),
                    s_del[lane] + s_dac[lane] if s_hl[lane] != 0 else Float32(UQ_DEAD),
                )
        dqb = p64 * Int64(sdq_p) + h64 * Int64(sdq_h)
        for e2 in cutlass.range_constexpr(cute.size(acc_X) // 2):
            e = 2 * e2
            rr2 = Int32(tdQcdQ[e][0])
            ii = r0 + rr2
            cl = Int32(tdQcdQ[e][1])
            if ii < NRk:
                dlt = s_del[rr2] + s_dac[rr2]
                v0 = (acc_X[e] - dlt * acc_B[e]) * scale
                v1 = (acc_X[e + 1] - dlt * acc_B[e + 1]) * scale
                if (
                    Int32(tdQcdQ[e + 1][1]) == cl + 1
                    and Int32(tdQcdQ[e + 1][0]) == rr2
                    and (cl & 1 == 0)
                ):
                    st_bf2(mDq, dqb + Int64(ii) * Int64(sdq_n) + Int64(cl), v0, v1)
                else:
                    st(mDq, dqb + Int64(ii) * Int64(sdq_n) + Int64(cl), BFloat16(v0))
                    i2 = r0 + Int32(tdQcdQ[e + 1][0])
                    if i2 < NRk:
                        dl2 = s_del[i2 - r0] + s_dac[i2 - r0]
                        st(
                            mDq,
                            dqb + Int64(i2) * Int64(sdq_n) + Int64(Int32(tdQcdQ[e + 1][1])),
                            BFloat16((acc_X[e + 1] - dl2 * acc_B[e + 1]) * scale),
                        )


@cute.jit
def ulist_kv_body(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mPrec: cute.Tensor,
    mDelta: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mUmeta: cute.Tensor,
    mUcol: cute.Tensor,
    mUent: cute.Tensor,
    mUfull: cute.Tensor,
    N,
    NR,
    scale: Float32,
    sq_p,
    sq_h,
    sq_n,
    sgo_p,
    sgo_n,
    sgo_h,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    tiled_mma: cute.TiledMma,
    NW: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool],
    rb: Int32,
    p: Int32,
    h: Int32,
    gx: Int32,
    KVWB: cutlass.Constexpr[bool] = True,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    sR_layout = cute.tile_to_shape(smem_atom(DH_), (UQ_CW, DH_, 2), (0, 1, 2))
    sX_layout = cute.tile_to_shape(smem_atom_cw(), (UQ_RB, UQ_CW, 2), (0, 1, 2))
    smem = cutlass.utils.SmemAllocator()
    sQc = smem.allocate_tensor(BFloat16, sR_layout, byte_alignment=1024)
    sGc = smem.allocate_tensor(BFloat16, sR_layout, byte_alignment=1024)
    sPT = smem.allocate_tensor(BFloat16, sX_layout, byte_alignment=1024)
    sdST = smem.allocate_tensor(BFloat16, sX_layout, byte_alignment=1024)
    s_ucol = smem.allocate_tensor(Int32, cute.make_layout(UQ_UCAP), byte_alignment=16)
    s_meta = smem.allocate_tensor(Int32, cute.make_layout(UQ_MW), byte_alignment=16)
    p64 = Int64(p)
    N64 = Int64(N)
    NRk = NR if cutlass.const_expr(RECT) else N
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    h64 = Int64(h)
    KM = Int64(_km(NW))
    uq_hp = cm_prec_half(mHm, KM)
    KMi = Int32(_km(NW))
    r0 = rb * UQ_RB
    blk = p64 * Int64(gx) + Int64(rb)
    ebase = blk * Int64(UQ_ECAP)
    hbl = (p64 * Int64(HL_) + h64) * NR64
    hb = (p64 * Int64(H_) + h64) * NR64
    if tidx < UQ_MW:
        s_meta[tidx] = ld(mUmeta, blk * Int64(UQ_MW) + Int64(tidx))
    cute.arch.barrier()
    U = s_meta[1]
    nch = s_meta[3]
    if s_meta[2] == 0:
        for rr in cutlass.range_constexpr(UQ_RB // (UQ_NT // 32)):
            sparse_kv_col(
                mQ,
                mGo,
                mHm,
                mToff,
                mTlist,
                mPrec,
                mDelta,
                mDk,
                mDv,
                N,
                scale,
                sq_p,
                sq_h,
                sq_n,
                sgo_p,
                sgo_n,
                sgo_h,
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                r0 + wi * (UQ_RB // (UQ_NT // 32)) + rr,
                p,
                h,
                lane,
                NR,
                NW,
                True,
                RECT,
                KVWB,
            )
    else:
        uq_stage(mUcol, blk * Int64(UQ_UCAP), s_ucol, U, tidx)
        cute.arch.cp_async_commit_group()
        _sP32 = cute.make_tensor(gptr(sPT, Int64(0), Int32, 16), cute.make_layout(UQ_RB * UQ_CW))
        _sD32 = cute.make_tensor(gptr(sdST, Int64(0), Int32, 16), cute.make_layout(UQ_RB * UQ_CW))
        if tidx == 0:
            prims.st_bulk(gptr(sPT, Int64(0), BFloat16, 16), UQ_RB * UQ_CW * 2, init_val=0)
            prims.st_bulk(gptr(sdST, Int64(0), BFloat16, 16), UQ_RB * UQ_CW * 2, init_val=0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        qb = p64 * Int64(sq_p) + h64 * Int64(sq_h)
        gb = p64 * Int64(sgo_p) + h64 * Int64(sgo_h)
        uq_gather2(
            atom,
            mQ,
            qb,
            sq_n,
            mGo,
            gb,
            sgo_n,
            s_ucol,
            U,
            Int32(0),
            sQc,
            sGc,
            Int32(0),
            Int32(0),
            tidx,
        )
        cute.arch.cp_async_commit_group()
        thr = tiled_mma.get_slice(tidx)
        sQt = tview(sQc)
        sGt = tview(sGc)
        tKrA = thr.make_fragment_A(thr.partition_A(sdST[None, None, 0]))
        tKrB = thr.make_fragment_B(thr.partition_B(sQt[None, None, 0]))
        ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
        ldmT = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
        cp_A = cute.make_tiled_copy_A(ldm, tiled_mma).get_slice(tidx)
        cp_Bt = cute.make_tiled_copy_B(ldmT, tiled_mma).get_slice(tidx)
        tKsdS = cp_A.partition_S(sdST)
        tKsP = cp_A.partition_S(sPT)
        tKsQt = cp_Bt.partition_S(sQt)
        tKsGt = cp_Bt.partition_S(sGt)
        tKcK = thr.partition_C(cute.make_identity_tensor((UQ_RB, DH_)))
        acc_K = cute.make_rmem_tensor(thr.partition_shape_C((UQ_RB, DH_)), Float32)
        acc_V = cute.make_rmem_tensor(thr.partition_shape_C((UQ_RB, DH_)), Float32)
        acc_K.fill(0.0)
        acc_V.fill(0.0)
        nk0, nf0 = uq_pf_kent(s_meta, mUent, mUfull, ebase, Int32(0), nch, tidx, 0)
        nk1, nf1 = uq_pf_kent(s_meta, mUent, mUfull, ebase, Int32(0), nch, tidx, 1)
        for c in cutlass.range(nch):
            pk0 = nk0
            f0 = nf0
            pk1 = nk1
            f1 = nf1
            d0, p0, x0, g0 = uq_pf_krec(pk0, f0, mPrec, uq_hp, mDelta, hb, hbl, NRk, KM, KMi)
            d1, p1, x1, g1 = uq_pf_krec(pk1, f1, mPrec, uq_hp, mDelta, hb, hbl, NRk, KM, KMi)
            nk0, nf0 = uq_pf_kent(s_meta, mUent, mUfull, ebase, c + 1, nch, tidx, 0)
            nk1, nf1 = uq_pf_kent(s_meta, mUent, mUfull, ebase, c + 1, nch, tidx, 1)
            buf = c & 1
            c0 = c * UQ_CW
            cs0 = s_meta[8 + c]
            cs1 = s_meta[9 + c]
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            if tidx == 0:
                boff = Int64((1 - buf) * (UQ_RB * UQ_CW))
                prims.st_bulk(gptr(sPT, boff, BFloat16, 16), UQ_RB * UQ_CW * 2, init_val=0)
                prims.st_bulk(gptr(sdST, boff, BFloat16, 16), UQ_RB * UQ_CW * 2, init_val=0)
            if c + 1 < nch:
                uq_gather2(
                    atom,
                    mQ,
                    qb,
                    sq_n,
                    mGo,
                    gb,
                    sgo_n,
                    s_ucol,
                    U,
                    (c + 1) * UQ_CW,
                    sQc,
                    sGc,
                    (1 - buf) * (UQ_CW * DH_),
                    (1 - buf) * (UQ_CW * DH_),
                    tidx,
                )
            cute.arch.cp_async_commit_group()
            for q in cutlass.range_constexpr(2):
                pk = pk0 if q == 0 else pk1
                dq_ = d0 if q == 0 else d1
                if pk >= 0:
                    if dq_ > Float32(0.5 * UQ_DEAD):
                        fq = f0 if q == 0 else f1
                        pq = p0 if q == 0 else p1
                        xq_ = x0 if q == 0 else x1
                        gq_ = g0 if q == 0 else g1
                        iq = fq // KMi
                        ds = xq_ - pq * dq_
                        if cutlass.const_expr(KVWB):
                            st(
                                mPrec,
                                ((hbl + Int64(iq)) * KM + Int64(fq - iq * KMi)) * Int64(4)
                                + Int64(1),
                                ds,
                            )
                        ul = (pk >> 5) - c0
                        sPT[pk & 31, ul, buf] = BFloat16(pq)
                        sdST[pk & 31, ul, buf] = BFloat16(ds * gq_)
            for x in cutlass.range(cs0 + 2 * UQ_NT + tidx, cs1, UQ_NT):
                pk = ld(mUent, ebase + Int64(x))
                fu = ld(mUfull, ebase + Int64(x))
                iq = fu // KMi
                dl = ld(mDelta, hb + Int64(iq))
                if dl > Float32(0.5 * UQ_DEAD):
                    ro = ((hbl + Int64(iq)) * KM + Int64(fu - iq * KMi)) * Int64(4)
                    r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mPrec, ro, Float32, 8), cute.make_layout(2)), r2
                    )
                    ds = r2[1] - r2[0] * dl
                    if cutlass.const_expr(KVWB):
                        st(mPrec, ro + Int64(1), ds)
                    ul = (pk >> 5) - c0
                    sPT[pk & 31, ul, buf] = BFloat16(r2[0])
                    sdST[pk & 31, ul, buf] = BFloat16(ds * ld(mPrec, uq_hp + ro + Int64(3)))
            cute.arch.barrier()
            gemm_ss(
                tiled_mma,
                acc_K,
                tKrA,
                tKrB,
                tKsdS[None, None, None, buf],
                tKsQt[None, None, None, buf],
                cp_A,
                cp_Bt,
            )
            gemm_ss(
                tiled_mma,
                acc_V,
                tKrA,
                tKrB,
                tKsP[None, None, None, buf],
                tKsGt[None, None, None, buf],
                cp_A,
                cp_Bt,
            )
        cute.arch.cp_async_wait_group(0)
        dkb = p64 * Int64(sdk_p) + h64 * Int64(sdk_h)
        dvb = p64 * Int64(sdv_p) + h64 * Int64(sdv_h)
        assert cute.size(acc_K) % 4 == 0  # noqa: S101
        for e4 in cutlass.range_constexpr(cute.size(acc_K) // 4):
            e = 4 * e4
            jj = r0 + Int32(tKcK[e][0])
            cl = Int32(tKcK[e][1])
            four = (
                Int32(tKcK[e + 1][0]) == Int32(tKcK[e][0])
                and Int32(tKcK[e + 2][0]) == Int32(tKcK[e][0])
                and (Int32(tKcK[e + 3][0]) == Int32(tKcK[e][0]))
                and (Int32(tKcK[e + 1][1]) == cl + 1)
                and (Int32(tKcK[e + 2][1]) == cl + 2)
                and (Int32(tKcK[e + 3][1]) == cl + 3)
                and (cl & 3 == 0)
            )
            if jj < N and four:
                st_bf4(
                    mDk,
                    dkb + Int64(jj) * Int64(sdk_n) + Int64(cl),
                    acc_K[e] * scale,
                    acc_K[e + 1] * scale,
                    acc_K[e + 2] * scale,
                    acc_K[e + 3] * scale,
                )
                st_bf4(
                    mDv,
                    dvb + Int64(jj) * Int64(sdv_n) + Int64(cl),
                    acc_V[e],
                    acc_V[e + 1],
                    acc_V[e + 2],
                    acc_V[e + 3],
                )
            else:
                for pp in cutlass.range_constexpr(2):
                    ep = e + 2 * pp
                    jp = r0 + Int32(tKcK[ep][0])
                    cp = Int32(tKcK[ep][1])
                    if jp < N:
                        if (
                            Int32(tKcK[ep + 1][1]) == cp + 1
                            and Int32(tKcK[ep + 1][0]) == Int32(tKcK[ep][0])
                            and (cp & 1 == 0)
                        ):
                            st_bf2(
                                mDk,
                                dkb + Int64(jp) * Int64(sdk_n) + Int64(cp),
                                acc_K[ep] * scale,
                                acc_K[ep + 1] * scale,
                            )
                            st_bf2(
                                mDv,
                                dvb + Int64(jp) * Int64(sdv_n) + Int64(cp),
                                acc_V[ep],
                                acc_V[ep + 1],
                            )
                        else:
                            j2 = r0 + Int32(tKcK[ep + 1][0])
                            c2 = Int64(Int32(tKcK[ep + 1][1]))
                            st(
                                mDk,
                                dkb + Int64(jp) * Int64(sdk_n) + Int64(cp),
                                BFloat16(acc_K[ep] * scale),
                            )
                            st(mDv, dvb + Int64(jp) * Int64(sdv_n) + Int64(cp), BFloat16(acc_V[ep]))
                            if j2 < N:
                                st(
                                    mDk,
                                    dkb + Int64(j2) * Int64(sdk_n) + c2,
                                    BFloat16(acc_K[ep + 1] * scale),
                                )
                                st(
                                    mDv,
                                    dvb + Int64(j2) * Int64(sdv_n) + c2,
                                    BFloat16(acc_V[ep + 1]),
                                )


@cute.kernel
def k_ulist_kv(
    mCbl: cute.Tensor,
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mPrec: cute.Tensor,
    mDelta: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mUmeta: cute.Tensor,
    mUcol: cute.Tensor,
    mUent: cute.Tensor,
    mUfull: cute.Tensor,
    N,
    NR,
    scale: Float32,
    sq_p,
    sq_h,
    sq_n,
    sgo_p,
    sgo_n,
    sgo_h,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    tiled_mma: cute.TiledMma,
    NW: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool] = False,
    KVWB: cutlass.Constexpr[bool] = True,
    EARLY: cutlass.Constexpr[bool] = False,
):
    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(EARLY):
        cute.arch.griddepcontrol_launch_dependents()
    rb, p, h = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    if cutlass.const_expr(RECT):
        _, gyv, _ = cute.arch.grid_dim()
        ncbv = cute.ceil_div(N, UQ_RB)
        cbv = Int64(gyv) * (Int64(N) + Int64(1)) + Int64(p) * Int64(ncbv + 1)
        cntv = ld(mCbl, cbv)
        for ibv in cutlass.range(rb, cntv, gx):
            rbv = ld(mCbl, cbv + Int64(1) + Int64(ibv))
            ulist_kv_body(
                mQ,
                mGo,
                mHm,
                mToff,
                mTlist,
                mPrec,
                mDelta,
                mDk,
                mDv,
                mUmeta,
                mUcol,
                mUent,
                mUfull,
                N,
                NR,
                scale,
                sq_p,
                sq_h,
                sq_n,
                sgo_p,
                sgo_n,
                sgo_h,
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                tiled_mma,
                NW,
                RECT,
                rbv,
                p,
                h,
                ncbv,
                KVWB,
            )
            cute.arch.barrier()
    else:
        ulist_kv_body(
            mQ,
            mGo,
            mHm,
            mToff,
            mTlist,
            mPrec,
            mDelta,
            mDk,
            mDv,
            mUmeta,
            mUcol,
            mUent,
            mUfull,
            N,
            NR,
            scale,
            sq_p,
            sq_h,
            sq_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            tiled_mma,
            NW,
            RECT,
            rb,
            p,
            h,
            gx,
            KVWB,
        )


@cute.kernel
def k_zero_list_outputs(
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mToff: cute.Tensor,
    P: Int32,
    N,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_zero = smem.allocate_tensor(BFloat16, cute.make_layout(HL_ * DH_), byte_alignment=128)
    z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    z8.fill(0.0)
    for zi in cutlass.range_constexpr((HL_ * (DH_ // 8) + UQ_ZERO_NT - 1) // UQ_ZERO_NT):
        zc = tidx + zi * UQ_ZERO_NT
        if zc < HL_ * (DH_ // 8):
            cute.autovec_copy(
                z8, cute.make_tensor(gptr(s_zero, Int64(zc * 8), BFloat16, 16), cute.make_layout(8))
            )
    cute.arch.fence_view_async_shared()
    cute.arch.barrier()
    nwarp = Int64(gx) * Int64(UQ_ZERO_NT // 32)
    w0 = Int64(bx) * Int64(UQ_ZERO_NT // 32) + Int64(wi)
    nb = Int64(cute.ceil_div(N, UQ_RB))
    units = Int64(P) * nb
    nit = (units - w0 + nwarp - Int64(1)) // nwarp
    for it in cutlass.range(nit):
        u = w0 + Int64(it) * nwarp
        p64 = u // nb
        b64 = u - p64 * nb
        n0 = Int32(b64) * UQ_RB
        ncol = Int32(N - n0) if N - n0 < UQ_RB else Int32(UQ_RB)
        cb = p64 * (Int64(N) + Int64(1))
        if ld(mToff, cb + Int64(n0)) == ld(mToff, cb + Int64(n0 + ncol)):
            for jj in cutlass.range(ncol):
                if lane == 0:
                    n64 = Int64(n0 + jj)
                    dkb = p64 * Int64(sdk_p) + n64 * Int64(sdk_n)
                    dvb = p64 * Int64(sdv_p) + n64 * Int64(sdv_n)
                    if sdk_h == DH_ and sdv_h == DH_:
                        prims.cp_async_bulk_global_shared_cta(
                            gptr(mDk, dkb, BFloat16, 16), s_zero.iterator, HL_ * DH_ * 2
                        )
                        prims.cp_async_bulk_global_shared_cta(
                            gptr(mDv, dvb, BFloat16, 16), s_zero.iterator, HL_ * DH_ * 2
                        )
                    else:
                        for h in cutlass.range_constexpr(HL_):
                            prims.cp_async_bulk_global_shared_cta(
                                gptr(mDk, dkb + Int64(h) * Int64(sdk_h), BFloat16, 16),
                                s_zero.iterator,
                                DH_ * 2,
                            )
                            prims.cp_async_bulk_global_shared_cta(
                                gptr(mDv, dvb + Int64(h) * Int64(sdv_h), BFloat16, 16),
                                s_zero.iterator,
                                DH_ * 2,
                            )
                    cute.arch.cp_async_bulk_commit_group()
                    if jj & 7 == 7:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
    if lane == 0:
        cute.arch.cp_async_bulk_wait_group(0, read=True)


@cute.kernel
def k_tcount(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mTcnt: cute.Tensor,
    N,
    NR,
    row0,
    NW: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool] = False,
):
    cute.arch.griddepcontrol_wait()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    bx, p, _ = cute.arch.block_idx()
    i = bx * (NTHR // 32) + wi
    if i < (NR if cutlass.const_expr(RECT) else N):
        p64, N64 = (Int64(p), Int64(N))
        row = p64 * (Int64(NR) if cutlass.const_expr(RECT) else N64) + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        if ld(mAmask, rowc) != 0 and ld(mSid, rowc) >= 0:
            KM = Int64(_km(NW))
            npair = ld(mNpair, row)
            cb = p64 * (N64 + Int64(1))
            for k0 in cutlass.range(0, npair, 32):
                kk = k0 + lane
                if kk < npair:
                    j = ld(mPcol, row * KM + Int64(kk))
                    cute.arch.atomic_add(mTcnt.iterator + (cb + Int64(j)), Int32(1))


@cute.kernel
def k_tscan(mTcnt: cute.Tensor, mToff: cute.Tensor, N):
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    p, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_w = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    n1 = N + 1
    per = cute.ceil_div(n1, NTHR)
    base = Int64(p) * Int64(n1)
    tot = Int32(0)
    for e in cutlass.range(per):
        idx = tidx * per + e
        if idx < N:
            tot = tot + ld(mTcnt, base + Int64(idx))
    incl = warp_incl_scan(tot, lane)
    if lane == 31:
        s_w[wi] = incl
    cute.arch.barrier()
    woff = Int32(0)
    for w in cutlass.range_constexpr(NTHR // 32):
        woff = woff + (s_w[w] if w < wi else Int32(0))
    run = woff + incl - tot
    for e in cutlass.range(per):
        idx = tidx * per + e
        if idx < n1:
            c = Int32(0)
            if idx < N:
                c = ld(mTcnt, base + Int64(idx))
            st(mToff, base + Int64(idx), run)
            st(mTcnt, base + Int64(idx), run)
            run = run + c


TS_PER = 4
TS_CH = NTHR * TS_PER


@cute.kernel
def k_tscan_a(mTcnt: cute.Tensor, mTsum: cute.Tensor, N, CBL: cutlass.Constexpr[bool] = False):
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    c, p, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_w = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_b = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    base = Int64(p) * Int64(N + 1)
    tot = Int32(0)
    for e in cutlass.range_constexpr(TS_PER):
        idx = c * TS_CH + tidx * TS_PER + e
        if idx < N:
            tot = tot + ld(mTcnt, base + Int64(idx))
    balc = cute.arch.vote_ballot_sync(tot > Int32(0))
    bmask = (
        (Int32(1) if (balc & Int32(255)) != 0 else Int32(0))
        | (Int32(1 << 8) if ((balc >> 8) & Int32(255)) != 0 else Int32(0))
        | (Int32(1 << 16) if ((balc >> 16) & Int32(255)) != 0 else Int32(0))
        | (Int32(1 << 24) if ((balc >> 24) & Int32(255)) != 0 else Int32(0))
    )
    bcnt = cute.arch.popc(bmask)
    tot = cute.arch.warp_reduction_sum(tot)
    bcnt = cute.arch.warp_reduction_sum(bcnt if lane == 0 else Int32(0))
    if lane == 0:
        s_w[wi] = tot
        s_b[wi] = bcnt
    cute.arch.barrier()
    if tidx == 0:
        acc = Int32(0)
        bacc = Int32(0)
        for w in cutlass.range_constexpr(NTHR // 32):
            acc = acc + s_w[w]
            bacc = bacc + s_b[w]
        sb = Int64(p) * Int64(2 * gx if cutlass.const_expr(CBL) else gx)
        st(mTsum, sb + Int64(c), acc)
        if cutlass.const_expr(CBL):
            st(mTsum, sb + Int64(gx + c), bacc)


@cute.kernel
def k_tscan_b(
    mTcnt: cute.Tensor,
    mToff: cute.Tensor,
    mTsum: cute.Tensor,
    N,
    CBL: cutlass.Constexpr[bool] = False,
):
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    c, p, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_w = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_v = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_bc = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_bp = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    n1 = N + 1
    base = Int64(p) * Int64(n1)
    sb = Int64(p) * Int64(2 * gx if cutlass.const_expr(CBL) else gx)
    pre = Int32(0)
    bpre = Int32(0)
    for c2 in cutlass.range(tidx, c, NTHR):
        pre = pre + ld(mTsum, sb + Int64(c2))
        if cutlass.const_expr(CBL):
            bpre = bpre + ld(mTsum, sb + Int64(gx + c2))
    pre = cute.arch.warp_reduction_sum(pre)
    bpre = cute.arch.warp_reduction_sum(bpre)
    tot = Int32(0)
    for e in cutlass.range_constexpr(TS_PER):
        idx = c * TS_CH + tidx * TS_PER + e
        if idx < N:
            tot = tot + ld(mTcnt, base + Int64(idx))
    if cutlass.const_expr(CBL):
        _, gyc, _ = cute.arch.grid_dim()
        balc = cute.arch.vote_ballot_sync(tot > Int32(0))
        bmask = (
            (Int32(1) if (balc & Int32(255)) != 0 else Int32(0))
            | (Int32(1 << 8) if ((balc >> 8) & Int32(255)) != 0 else Int32(0))
            | (Int32(1 << 16) if ((balc >> 16) & Int32(255)) != 0 else Int32(0))
            | (Int32(1 << 24) if ((balc >> 24) & Int32(255)) != 0 else Int32(0))
        )
        if lane == 0:
            s_bc[wi] = cute.arch.popc(bmask)
            s_bp[wi] = bpre
    incl = warp_incl_scan(tot, lane)
    if lane == 31:
        s_w[wi] = incl
    if lane == 0:
        s_v[wi] = pre
    cute.arch.barrier()
    if cutlass.const_expr(CBL):
        if lane & 7 == 0 and (bmask & (Int32(1) << lane)) != 0:
            boff = Int32(0)
            for w in cutlass.range_constexpr(NTHR // 32):
                boff = boff + s_bp[w] + (s_bc[w] if w < wi else Int32(0))
            boff = boff + cute.arch.popc(bmask & ((Int32(1) << lane) - Int32(1)))
            _, gyc, _ = cute.arch.grid_dim()
            cbb = Int64(gyc) * Int64(n1) + Int64(p) * Int64(cute.ceil_div(N, 32) + 1)
            st(mTcnt, cbb + Int64(1) + Int64(boff), (c * TS_CH + tidx * TS_PER) >> 5)
        if c == gx - 1 and tidx == 0:
            btot = Int32(0)
            for w in cutlass.range_constexpr(NTHR // 32):
                btot = btot + s_bp[w] + s_bc[w]
            _, gyc, _ = cute.arch.grid_dim()
            cbb = Int64(gyc) * Int64(n1) + Int64(p) * Int64(cute.ceil_div(N, 32) + 1)
            st(mTcnt, cbb, btot)
    woff = Int32(0)
    for w in cutlass.range_constexpr(NTHR // 32):
        woff = woff + (s_w[w] if w < wi else Int32(0)) + s_v[w]
    run = woff + incl - tot
    for e in cutlass.range_constexpr(TS_PER):
        idx = c * TS_CH + tidx * TS_PER + e
        if idx < n1:
            cc = Int32(0)
            if idx < N:
                cc = ld(mTcnt, base + Int64(idx))
            st(mToff, base + Int64(idx), run)
            st(mTcnt, base + Int64(idx), run)
            run = run + cc


@cute.kernel
def k_tfill(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mTcnt: cute.Tensor,
    mTlist: cute.Tensor,
    N,
    NR,
    row0,
    NW: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool] = False,
):
    cute.arch.griddepcontrol_wait()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    bx, p, _ = cute.arch.block_idx()
    i = bx * (NTHR // 32) + wi
    if i < (NR if cutlass.const_expr(RECT) else N):
        p64, N64 = (Int64(p), Int64(N))
        NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        if ld(mAmask, rowc) != 0 and ld(mSid, rowc) >= 0:
            KM = Int64(_km(NW))
            KMi = Int32(_km(NW))
            npair = ld(mNpair, row)
            cb = p64 * (N64 + Int64(1))
            lb = p64 * NR64 * KM
            for k0 in cutlass.range(0, npair, 32):
                kk = k0 + lane
                if kk < npair:
                    j = ld(mPcol, row * KM + Int64(kk))
                    slot = cute.arch.atomic_add(mTcnt.iterator + (cb + Int64(j)), Int32(1))
                    st(mTlist, lb + Int64(slot), i * KMi + kk)


@cute.jit
def sparse_kv_col(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mPrec: cute.Tensor,
    mDelta: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    N,
    scale: Float32,
    sq_p,
    sq_h,
    sq_n,
    sgo_p,
    sgo_n,
    sgo_h,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    j: Int32,
    p: Int32,
    h: Int32,
    lane: Int32,
    NR,
    NW: cutlass.Constexpr[int],
    XREC: cutlass.Constexpr[bool] = False,
    RECT: cutlass.Constexpr[bool] = False,
    KVWB: cutlass.Constexpr[bool] = True,
):
    g = lane >> 3
    l8 = lane & 7
    if j < N:
        p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
        NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
        KM = Int64(_km(NW))
        KMi = Int32(_km(NW))
        cb = p64 * (N64 + Int64(1)) + Int64(j)
        t0 = ld(mToff, cb)
        t1 = ld(mToff, cb + Int64(1))
        lb = p64 * NR64 * KM
        acck = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        accv = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        acck.fill(0.0)
        accv.fill(0.0)
        qbh = p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(16 * l8)
        gobh = p64 * Int64(sgo_p) + h64 * Int64(sgo_h) + Int64(16 * l8)
        pbh = (p64 * Int64(HL_) + h64) * NR64
        hp = cm_prec_half(mHm, Int64(_km(NW)))
        for tb0 in cutlass.range(t0, t1, 32):
            tl = tb0 + lane
            il = Int32(0)
            pl = Float32(0.0)
            dl = Float32(0.0)
            fl = Float32(0.0)
            if tl < t1:
                ent = ld(mTlist, lb + Int64(tl))
                il = ent // KMi
                kk = ent - il * KMi
                if ld(mHm, (p64 * NR64 + Int64(il)) * Int64(H_) + h64) != Float32(0.0):
                    r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(
                                mPrec, ((pbh + Int64(il)) * KM + Int64(kk)) * Int64(4), Float32, 8
                            ),
                            cute.make_layout(2),
                        ),
                        r2,
                    )
                    pl = r2[0]
                    dl = r2[1]
                    fl = ld(mPrec, hp + ((pbh + Int64(il)) * KM + Int64(kk)) * Int64(4) + Int64(3))
                    if cutlass.const_expr(XREC):
                        dl = dl - pl * ld(mDelta, (p64 * Int64(H_) + h64) * NR64 + Int64(il))
                        if cutlass.const_expr(KVWB):
                            st(
                                mPrec,
                                ((pbh + Int64(il)) * KM + Int64(kk)) * Int64(4) + Int64(1),
                                dl,
                            )
            nbt = t1 - tb0
            if nbt > 32:
                nbt = Int32(32)
            for q4 in cutlass.range(0, nbt, 4):
                kc = q4 + g
                valid = kc < nbt
                ic = cute.arch.shuffle_sync(il, kc & 31)
                pij = cute.arch.shuffle_sync(pl, kc & 31)
                ds = cute.arch.shuffle_sync(dl, kc & 31)
                fq = cute.arch.shuffle_sync(fl, kc & 31)
                if valid and (pij != Float32(0.0) or ds != Float32(0.0)):
                    q16 = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
                    go16 = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mQ, qbh + Int64(ic) * Int64(sq_n), BFloat16, 16),
                            cute.make_layout(16),
                        ),
                        q16,
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mGo, gobh + Int64(ic) * Int64(sgo_n), BFloat16, 16),
                            cute.make_layout(16),
                        ),
                        go16,
                    )
                    sds = scale * ds * fq
                    acck.store(acck.load() + q16.load().to(Float32) * sds)
                    accv.store(accv.load() + go16.load().to(Float32) * pij)
        if t0 < t1:
            for o in cutlass.range_constexpr(2):
                for cc in cutlass.range_constexpr(16):
                    acck[cc] = acck[cc] + cute.arch.shuffle_sync_bfly(acck[cc], 8 << o)
                    accv[cc] = accv[cc] + cute.arch.shuffle_sync_bfly(accv[cc], 8 << o)
        if g == 0:
            bk = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
            bv = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
            bk.store(acck.load().to(BFloat16))
            bv.store(accv.load().to(BFloat16))
            dkoff = (
                p64 * Int64(sdk_p) + h64 * Int64(sdk_h) + Int64(j) * Int64(sdk_n) + Int64(16 * l8)
            )
            dvoff = (
                p64 * Int64(sdv_p) + h64 * Int64(sdv_h) + Int64(j) * Int64(sdv_n) + Int64(16 * l8)
            )
            cute.autovec_copy(
                bk, cute.make_tensor(gptr(mDk, dkoff, BFloat16, 16), cute.make_layout(16))
            )
            cute.autovec_copy(
                bv, cute.make_tensor(gptr(mDv, dvoff, BFloat16, 16), cute.make_layout(16))
            )


@cute.kernel
def k_sparse_list_kv(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mPrec: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    N,
    scale: Float32,
    sq_p,
    sq_h,
    sq_n,
    sgo_p,
    sgo_n,
    sgo_h,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    NW: cutlass.Constexpr[int],
    NR,
    RECT: cutlass.Constexpr[bool],
    EARLY: cutlass.Constexpr[bool] = False,
    LATE: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(LATE):
        cute.arch.griddepcontrol_launch_dependents()
    else:
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(EARLY):
            cute.arch.griddepcontrol_launch_dependents()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    jb, p, h = cute.arch.block_idx()
    sparse_kv_col(
        mQ,
        mGo,
        mHm,
        mToff,
        mTlist,
        mPrec,
        mPrec,
        mDk,
        mDv,
        N,
        scale,
        sq_p,
        sq_h,
        sq_n,
        sgo_p,
        sgo_n,
        sgo_h,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        jb * SPW + wi,
        p,
        h,
        lane,
        NR if cutlass.const_expr(RECT) else N,
        NW,
        False,
        RECT,
    )
    if cutlass.const_expr(LATE):
        gxk, gyk, gzk = cute.arch.grid_dim()
        if jb == gxk - 1 and p == gyk - 1 and h == gzk - 1:
            cute.arch.griddepcontrol_wait()


@cute.kernel
def k_pre(
    mGo: cute.Tensor,
    mO: cute.Tensor,
    mHm: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mPar: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNin: cute.Tensor,
    mNpair: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPst: cute.Tensor,
    mPcol: cute.Tensor,
    mPoff: cute.Tensor,
    mBm: cute.Tensor,
    mPre: cute.Tensor,
    mRowBits: cute.Tensor,
    mIwE: cute.Tensor,
    mPos: cute.Tensor,
    mDg: cute.Tensor,
    mDnbr: cute.Tensor,
    mDposw: cute.Tensor,
    mTcnt: cute.Tensor,
    mZw: cute.Tensor,
    nzw,
    N,
    NR,
    row0,
    NSB: Int32,
    NPB: Int32,
    sgo_p,
    sgo_n,
    sgo_h,
    list_cutoff: Float32,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    NW: cutlass.Constexpr[int],
    ZERO_GEOM: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool] = True,
    ZERO_TC: cutlass.Constexpr[bool] = False,
    LIST_ONLY: cutlass.Constexpr[bool] = False,
    RECT: cutlass.Constexpr[bool] = False,
    TFZ: cutlass.Constexpr[bool] = False,
):
    bx, p, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    ntile = cute.ceil_div(N, TILE)
    if bx < NSB:
        if nzw > 0:
            tzw, _, _ = cute.arch.thread_idx()
            _, gyw, _ = cute.arch.grid_dim()
            t0w = (p * NSB + bx) * NTHR + tzw
            nsw = gyw * NSB * NTHR
            for itw in cutlass.range((nzw - t0w + nsw - 1) // nsw):
                st(mZw, Int64(t0w) + Int64(itw) * Int64(nsw), Int32(0))
        if cutlass.const_expr(ZERO_TC and (not RECT)):
            tz, _, _ = cute.arch.thread_idx()
            if tz < 5:
                iz = bx * 4 + tz if tz < 4 else Int32(N)
                if tz < 4 and iz < N or (tz == 4 and bx == 0):
                    st(mTcnt, Int64(p) * (Int64(N) + Int64(1)) + Int64(iz), Int32(0))
                    if cutlass.const_expr(TFZ):
                        _, gyt, _ = cute.arch.grid_dim()
                        tfb = Int64(gyt) * (Int64(N) + Int64(1)) + Int64(gyt) * (
                            Int64(cute.ceil_div(N, 32)) + Int64(1)
                        )
                        st(mTcnt, tfb + Int64(p) * (Int64(N) + Int64(1)) + Int64(iz), Int32(0))
        stream_body(
            mGo,
            mO,
            mHm,
            mDelta,
            mDqw,
            mDgk,
            mDpar,
            mDposw,
            Int64(sgo_p),
            Int64(sgo_n),
            Int64(sgo_h),
            NR if cutlass.const_expr(RECT) else N,
            bx,
            p,
            NW > RUN_NW and (not (ZERO_TC and LIST_ONLY)),
            ZERO_GEOM and (not RECT),
            HL_ if cutlass.const_expr(LIST_ONLY) else H_,
        )
    elif bx < NSB + NPB:
        prep_body(
            mDisp,
            mDist,
            mCol,
            mPar,
            mHm,
            mAmask,
            mSid,
            mNin,
            mNpair,
            mIwI,
            mIwG,
            mPst,
            mPcol,
            mPoff,
            mBm,
            mPre,
            mRowBits,
            mIwE,
            N,
            list_cutoff,
            NW,
            bx - NSB,
            p,
            NR,
            row0,
            RECT,
        )
    elif cutlass.const_expr(RECT):
        tz, _, _ = cute.arch.thread_idx()
        gxz, gyz, _ = cute.arch.grid_dim()
        nzc = gxz - NSB - NPB
        nstep = Int64(gyz) * Int64(nzc) * Int64(NTHR)
        t0 = (Int64(p) * Int64(nzc) + Int64(bx - NSB - NPB)) * Int64(NTHR) + Int64(tz)
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        P64z = Int64(gyz)
        N64z = Int64(N)
        n4g = P64z * N64z * Int64(HL_ * NB_ // 4)
        itg = Int32((n4g - t0 + nstep - Int64(1)) // nstep)
        for it in cutlass.range(itg):
            t = t0 + Int64(it) * nstep
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDgk, t * Int64(4), Float32, 16), cute.make_layout(4))
            )
        nDp = P64z * N64z * Int64(3)
        nDp4 = nDp // Int64(4)
        itp = Int32((nDp4 - t0 + nstep - Int64(1)) // nstep)
        for it in cutlass.range(itp):
            t = t0 + Int64(it) * nstep
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDposw, t * Int64(4), Float32, 16), cute.make_layout(4))
            )
        if t0 < nDp - nDp4 * Int64(4):
            st(mDposw, nDp4 * Int64(4) + t0, Float32(0.0))
        nTc = P64z * (N64z + Int64(1)) + P64z * (Int64(cute.ceil_div(N, 32)) + Int64(1))
        itc = Int32((nTc - t0 + nstep - Int64(1)) // nstep)
        for it in cutlass.range(itc):
            st(mTcnt, t0 + Int64(it) * nstep, Int32(0))
        if cutlass.const_expr(NW < UQ_MIN_NW):
            z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            z8.fill(0.0)
            lanez = cute.arch.lane_idx()
            wiz = cute.arch.warp_idx()
            gwz = (p * nzc + (bx - NSB - NPB)) * (NTHR // 32) + wiz
            nwz = gyz * nzc * (NTHR // 32)
            for pz in cutlass.range(gyz):
                for nz in cutlass.range(gwz, Int32(N), nwz):
                    dkz = (
                        Int64(pz) * Int64(sdk_p)
                        + Int64(nz) * Int64(sdk_n)
                        + Int64((lanez & 15) * 8)
                    )
                    dvz = (
                        Int64(pz) * Int64(sdv_p)
                        + Int64(nz) * Int64(sdv_n)
                        + Int64((lanez & 15) * 8)
                    )
                    for qz in cutlass.range_constexpr(HL_ * (DH_ // 8) // 32):
                        hz = qz * 2 + (lanez >> 4)
                        dko = dkz + Int64(hz) * Int64(sdk_h)
                        dvo = dvz + Int64(hz) * Int64(sdv_h)
                        for e8 in cutlass.range_constexpr(8):
                            st(mDk, dko + Int64(e8), BFloat16(0.0))
                            st(mDv, dvo + Int64(e8), BFloat16(0.0))
    else:
        dblk = bx - NSB - NPB
        dense_body(
            mPos, mAmask, mSid, mPar, mHm, mDg, N, NW * 32, dblk // ntile, dblk % ntile, p, SPLIT
        )


@cute.jit
def split_dq_cast(
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mHm: cute.Tensor,
    N,
    sdq_p,
    sdq_h,
    sdq_n,
    bq2: Int32,
    p: Int32,
    SQ_G: Int32,
    NW: cutlass.Constexpr[int],
    SMODE: cutlass.Constexpr[int] = 1,
):
    tidx, _, _ = cute.arch.thread_idx()
    nthr = cute.arch.block_dim()[0]
    hg = bq2 % (H_ // SQ_HPB)
    g = bq2 // (H_ // SQ_HPB)
    p64 = Int64(p)
    ttb = p64 * Int64(NW * 32 + 1) * Int64(TT_W)
    ntl = ld(mTTn, p64)
    wslot = Int64(cute.size(mHm)) * Int64(DH_)
    for ht in cutlass.range(SQ_HPB * ((ntl - g + SQ_G - 1) // SQ_G)):
        h = hg * SQ_HPB + ht % SQ_HPB
        t = g + ht // SQ_HPB * SQ_G
        hb = (p64 * Int64(H_) + Int64(h)) * Int64(N)
        dqb = p64 * Int64(sdq_p) + Int64(h) * Int64(sdq_h)
        if True:
            eb = ttb + Int64(t) * Int64(TT_W)
            tf = ld(mTT, eb + Int64(3))
            fb = ttb + Int64(tf) * Int64(TT_W)
            rcf = ld(mTT, fb + Int64(5))
            if (
                rcf >= ATTN_SPLIT_MIN
                and ld(mTT, eb + Int64(2)) >= 0
                and (ld(mTT, fb + Int64(4)) >> h & 1 != 0)
            ):
                capf = (
                    Int32(ATTN_SPLIT_ND if SMODE == 2 else ATTN_SPLIT_NL)
                    if h >= HL_
                    else Int32(ATTN_SPLIT_NL)
                )
                parts = rcf if rcf < capf else capf
                st0 = ld(mTT, eb)
                ln = ld(mTT, eb + Int64(1))
                NPS = ATTN_SPLIT_NL if cutlass.const_expr(SMODE != 2) else ATTN_SPLIT_N
                SQU = 4 if cutlass.const_expr(SMODE != 2) else 2
                tot = ln * (DH_ // 8)
                for idx0 in cutlass.range(tidx, tot, nthr * SQU):
                    fs = cute.make_rmem_tensor(cute.make_layout((8, SQU, NPS)), Float32)
                    srcs = []
                    oks = []
                    rws = []
                    cs = []
                    for u in cutlass.range_constexpr(SQU):
                        idx = idx0 + u * nthr
                        ok = idx < tot
                        idc = idx if ok else idx0
                        r = idc // (DH_ // 8)
                        c8 = (idc - r * (DH_ // 8)) * 8
                        src = (hb + Int64(st0 + r)) * Int64(DH_) + Int64(c8)
                        srcs.append(src)
                        oks.append(ok)
                        rws.append(r)
                        cs.append(c8)
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mDqw, src, Float32, 16), cute.make_layout(8)),
                            fs[None, u, 0],
                        )
                    for q in cutlass.range_constexpr(1, NPS):
                        if q < parts:
                            for u in cutlass.range_constexpr(SQU):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(mDqw, Int64(q) * wslot + srcs[u], Float32, 16),
                                        cute.make_layout(8),
                                    ),
                                    fs[None, u, q],
                                )
                    for u in cutlass.range_constexpr(SQU):
                        fa = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        fa.store(fs[None, u, 0].load())
                        for q in cutlass.range_constexpr(1, NPS):
                            if q < parts:
                                fa.store(fa.load() + fs[None, u, q].load())
                        if oks[u]:
                            b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                            b8.store(fa.load().to(BFloat16))
                            cute.autovec_copy(
                                b8,
                                cute.make_tensor(
                                    gptr(
                                        mDq,
                                        dqb + Int64(st0 + rws[u]) * Int64(sdq_n) + Int64(cs[u]),
                                        BFloat16,
                                        16,
                                    ),
                                    cute.make_layout(8),
                                ),
                            )


@cute.jit
def dq_cast_body(
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mHm: cute.Tensor,
    N,
    sdq_p,
    sdq_h,
    sdq_n,
    bx: Int32,
    p: Int32,
    NHC: cutlass.Constexpr[int] = H_,
):
    tidx, _, _ = cute.arch.thread_idx()
    for rq in cutlass.range_constexpr(DQ_ROWS // 16):
        r = bx * DQ_ROWS + rq * 16 + tidx // 16
        dq_cast_row(mDqw, mDq, mHm, N, sdq_p, sdq_h, sdq_n, r, tidx % 16 * 8, p, NHC)


@cute.jit
def dq_cast_body_128(
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mHm: cute.Tensor,
    N,
    sdq_p,
    sdq_h,
    sdq_n,
    bx: Int32,
    p: Int32,
    NHC: cutlass.Constexpr[int] = H_,
):
    tidx, _, _ = cute.arch.thread_idx()
    for rq in cutlass.range_constexpr(DQ_ROWS // 8):
        r = bx * DQ_ROWS + rq * 8 + tidx // 16
        dq_cast_row(mDqw, mDq, mHm, N, sdq_p, sdq_h, sdq_n, r, tidx % 16 * 8, p, NHC)


@cute.jit
def dq_cast_row(
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mHm: cute.Tensor,
    N,
    sdq_p,
    sdq_h,
    sdq_n,
    r: Int32,
    c8: Int32,
    p: Int32,
    NHC: cutlass.Constexpr[int] = H_,
):
    if r < NHC * N:
        h = r // N
        n = r - h * N
        p64 = Int64(p)
        src = (p64 * Int64(H_) * Int64(N) + Int64(r)) * Int64(DH_) + Int64(c8)
        f8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        f8.fill(0.0)
        if ld(mHm, (p64 * Int64(N) + Int64(n)) * Int64(H_) + Int64(h)) != Float32(0.0):
            cute.autovec_copy(
                cute.make_tensor(gptr(mDqw, src, Float32, 16), cute.make_layout(8)), f8
            )
        b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
        b8.store(f8.load().to(BFloat16))
        dst = p64 * Int64(sdq_p) + Int64(h) * Int64(sdq_h) + Int64(n) * Int64(sdq_n) + Int64(c8)
        cute.autovec_copy(b8, cute.make_tensor(gptr(mDq, dst, BFloat16, 16), cute.make_layout(8)))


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
    mO: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mDD: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDnbr: cute.Tensor,
    mDnbrAcc: cute.Tensor,
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    mBm: cute.Tensor,
    mPre: cute.Tensor,
    mRowBits: cute.Tensor,
    mTT: cute.Tensor,
    mTTn: cute.Tensor,
    mIwE: cute.Tensor,
    mDelta: cute.Tensor,
    mNin: cute.Tensor,
    mNpair: cute.Tensor,
    mIwI: cute.Tensor,
    mIwG: cute.Tensor,
    mPst: cute.Tensor,
    mPcol: cute.Tensor,
    mPoff: cute.Tensor,
    mPrec: cute.Tensor,
    mWst: cute.Tensor,
    mDqw: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDg: cute.Tensor,
    mDnbrw: cute.Tensor,
    mDposw: cute.Tensor,
    mUload: cute.Tensor,
    mUorder: cute.Tensor,
    mUcnt: cute.Tensor,
    mTcnt: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mUmeta: cute.Tensor,
    mUcol: cute.Tensor,
    mUent: cute.Tensor,
    mUfull: cute.Tensor,
    mKmeta: cute.Tensor,
    mKcol: cute.Tensor,
    mKent: cute.Tensor,
    mTsum: cute.Tensor,
    mEpiDqw: cute.Tensor,
    mEpiDkw: cute.Tensor,
    mEpiDvw: cute.Tensor,
    mEpiBm: cute.Tensor,
    P: Int32,
    N,
    NR,
    row0,
    scale: Float32,
    list_cutoff: Float32,
    cubic: Float32,
    n_sm: Int32,
    nzw,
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
    sdq_p,
    sdq_h,
    sdq_n,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    epi_nsplit: Int32,
    epi_tlm: Int32,
    stream: cuda.CUstream,
    NW: cutlass.Constexpr[int],
    which: cutlass.Constexpr[int] = -1,
    dbg: cutlass.Constexpr[int] = 0,
    want_geom: cutlass.Constexpr[bool] = True,
    want_params: cutlass.Constexpr[bool] = True,
    list_only: cutlass.Constexpr[bool] = False,
    sparse: cutlass.Constexpr[bool] = False,
    lb_occ4: cutlass.Constexpr[bool] = False,
    rsplit: cutlass.Constexpr[int] = 1,
    gsplit: cutlass.Constexpr[int] = 1,
    rect: cutlass.Constexpr[bool] = False,
    lb_nowait: cutlass.Constexpr[bool] = False,
    stage: cutlass.Constexpr[int] = 0,
    asplit: cutlass.Constexpr[int] = 0,
    lf2s: cutlass.Constexpr[bool] = False,
    lbs: cutlass.Constexpr[int] = 0,
    grp: cutlass.Constexpr[int] = 0,
    fuse_dense: cutlass.Constexpr[bool] = False,
    epi_tail: cutlass.Constexpr[bool] = False,
):
    G1 = grp == 0 or grp == 1
    G2 = grp == 0 or grp == 2
    G3 = grp == 0 or grp == 3
    SP = NW > (CB_ + 31) // 32 or sparse
    ASPL = asplit if (NW <= RUN_NW and (not SP) and (not list_only)) else 0
    LF2S = lf2s and (not SP) and (not list_only)
    LB_NOWAIT = lb_nowait and SP and list_only and (not NW >= UQ_MIN_NW)
    FUSE_TRANSPOSE = SP and (NW <= (CB_ + 31) // 32 or (list_only and NW < UQ_MIN_NW))
    FUSE_TFILL = SP and NW <= 129 and (not (list_only and NW >= UQ_MIN_NW))
    NRk = NR if cutlass.const_expr(rect) else N
    ntile = cute.ceil_div(N, TILE)
    nrb = cute.ceil_div(NRk, 8)
    ngb = cute.ceil_div(N, SPW)
    lb_rows = TILE
    lb_tiles = cute.ceil_div(NRk, lb_rows)
    RING_LB = (want_geom or _LB_RING_NOGEOM) and (NW <= (CB_ + 31) // 32 or HL_ >= LB_RING_LARGE_HL)
    lb_threads = 128 if cutlass.const_expr(want_geom or RING_LB) else NTHR
    lb_minblocks = 3
    GSPL = gsplit if cutlass.const_expr(GATE_W == 1) else 1
    LBSPL = (
        (lbs if cutlass.const_expr(lbs > 0) else min(rsplit, 4))
        if cutlass.const_expr(RING_LB)
        else 1
    )
    UQ_LIST = SP and list_only and (NW >= UQ_MIN_NW)
    LB_DSELF = UQ_LIST and want_geom and HL_ >= LB_RING_LARGE_HL
    LB_SKIPW = LB_DSELF and not rect and NW <= LB_SKIPW_MAX_NW
    GATE_CSC = UQ_LIST and GSPL == 1
    FSCAN = LB_NOWAIT and FUSE_TRANSPOSE and FUSE_TFILL and (not rect) and grp != 0
    if cutlass.const_expr((which < 0 or which >= 0) and stage != 2 and G1):
        _nDn = Int64(P) * Int64(N) * Int64(CS_ * 3)
        _nDp = Int64(P) * Int64(N) * Int64(3)
        NSB = cute.ceil_div(NRk, 4)
        gx_pre = NSB + nrb + (ntile * ntile if cutlass.const_expr(not SP) else 0)
        if cutlass.const_expr(rect):
            gx_pre = gx_pre + cute.ceil_div(N, 32)
        k_pre(
            mGo,
            mO,
            mHm,
            mDelta,
            mDqw,
            mDgk,
            mDpar,
            mDisp,
            mDist,
            mCol,
            mPar,
            mAmask,
            mSid,
            mNin,
            mNpair,
            mIwI,
            mIwG,
            mPst,
            mPcol,
            mPoff,
            mBm,
            mPre,
            mRowBits,
            mIwE,
            mPos,
            mDg,
            mDnbr,
            mDpos,
            mTcnt,
            mUcnt,
            nzw,
            N,
            NR,
            row0,
            NSB,
            nrb,
            sgo_p,
            sgo_n,
            sgo_h,
            list_cutoff,
            mDk,
            mDv,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            NW,
            list_only,
            True,
            SP,
            list_only,
            rect,
            FSCAN,
        ).launch(
            grid=(gx_pre, P, 1),
            block=(NTHR, 1, 1),
            stream=stream,
            **{"min_blocks_per_mp": PRE_MINB} if cutlass.const_expr(_MINBLK and (not SP)) else {},
        )
        if cutlass.const_expr(SP and (not FUSE_TRANSPOSE) and (not GATE_CSC)):
            k_tcount(mAmask, mSid, mNpair, mPcol, mTcnt, N, NR, row0, NW, rect).launch(
                grid=(cute.ceil_div(NRk, NTHR // 32), P, 1),
                block=(NTHR, 1, 1),
                stream=stream,
                use_pdl=True,
            )
            if cutlass.const_expr(list_only and NW >= UQ_MIN_NW):
                k_tscan_a(mTcnt, mTsum, N, rect).launch(
                    grid=(cute.ceil_div(N + 1, TS_CH), P, 1),
                    block=(NTHR, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
                k_tscan_b(mTcnt, mToff, mTsum, N, rect).launch(
                    grid=(cute.ceil_div(N + 1, TS_CH), P, 1),
                    block=(NTHR, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
            else:
                k_tscan(mTcnt, mToff, N).launch(
                    grid=(P, 1, 1), block=(NTHR, 1, 1), stream=stream, use_pdl=True
                )
            if cutlass.const_expr(not FUSE_TFILL):
                k_tfill(mAmask, mSid, mNpair, mPcol, mTcnt, mTlist, N, NR, row0, NW, rect).launch(
                    grid=(cute.ceil_div(NRk, NTHR // 32), P, 1),
                    block=(NTHR, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
    tiled_mma_sdp = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (4, 2, 1), permutation_mnk=(64, 32, 16)
    )
    gmem_copy = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        ),
        cute.make_ordered_layout((NTHR // 8, 8), order=(1, 0)),
        cute.make_layout((1, 8)),
    )
    ORDF = not SP and (not list_only)
    n_units_o = Int32(H_) * P * ntile
    if cutlass.const_expr((which < 0 or which >= 1) and stage != 2 and G1):
        k_gate(
            mGq,
            mGk,
            mHm,
            mPar,
            mNin,
            mIwI,
            mIwG,
            mIwE,
            mWst,
            mDD,
            mPrec,
            mDnbr,
            mDnbrAcc,
            mDgk,
            mTcnt,
            N,
            NR,
            row0,
            list_cutoff,
            cubic,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            mAmask,
            mSid,
            mRowBits,
            mTT,
            mTTn,
            NW,
            want_geom,
            0,
            GATE_PF,
            ORDF,
            FUSE_TRANSPOSE or GATE_CSC,
            mPst,
            mNpair,
            GSPL,
            rect,
        ).launch(
            grid=(cute.ceil_div(NRk, GATE_W) * GSPL + (1 if cutlass.const_expr(ORDF) else 0), P, 1),
            block=(32 * GATE_W, 1, 1),
            stream=stream,
            use_pdl=True,
            **{"min_blocks_per_mp": GATE_MINB} if _MINBLK else {},
        )
    if cutlass.const_expr((which < 0 or which >= 1) and stage != 2 and G2):
        if cutlass.const_expr(FUSE_TRANSPOSE and not FSCAN):
            k_tscan(mTcnt, mToff, N).launch(
                grid=(P, 1, 1), block=(NTHR, 1, 1), stream=stream, use_pdl=True
            )
    if cutlass.const_expr((which < 0 or which >= 1) and stage != 2 and G1):
        if cutlass.const_expr(GATE_CSC):
            k_tscan_a(mTcnt, mTsum, N, rect).launch(
                grid=(cute.ceil_div(N + 1, TS_CH), P, 1),
                block=(NTHR, 1, 1),
                stream=stream,
                use_pdl=True,
            )
            k_tscan_b(mTcnt, mToff, mTsum, N, rect).launch(
                grid=(cute.ceil_div(N + 1, TS_CH), P, 1),
                block=(NTHR, 1, 1),
                stream=stream,
                use_pdl=True,
            )
    if cutlass.const_expr((which < 0 or which >= 2) and stage != 2 and grp == 0):
        if cutlass.const_expr(not SP):
            lf_parts = LF_PARTS if cutlass.const_expr(LF2S) else 1
            lf_grid = (HL_, P, ntile * lf_parts)
            if cutlass.const_expr(ORDF):
                lf_grid = (Int32(1) + Int32(HL_) * P * ntile * lf_parts, 1, 1)
            k_list_fwd2(
                mQ,
                mK,
                mHm,
                mAmask,
                mSid,
                mLse,
                mDD,
                mIwI,
                mIwG,
                mPst,
                mPcol,
                mPoff,
                mDelta,
                mPrec,
                mWst,
                mRowBits,
                mTT,
                mTTn,
                N,
                scale,
                sq_p,
                sq_h,
                sq_n,
                sk_p,
                sk_h,
                sk_n,
                tiled_mma_sdp,
                gmem_copy,
                mUload,
                mUorder,
                mUcnt,
                n_units_o,
                ntile,
                Int32(0),
                Int32(H_),
                NW,
                0,
                ORDF,
                ASPL,
                LF2S,
            ).launch(
                grid=lf_grid,
                block=(NTHR, 1, 1),
                stream=stream,
                use_pdl=True,
                **{"min_blocks_per_mp": (3 if cutlass.const_expr(rsplit >= 4) else 4)}
                if _MINBLK
                else {},
            )
        elif cutlass.const_expr(not list_only):
            k_build_tiles(mAmask, mSid, mRowBits, mTT, mTTn, N, NW).launch(
                grid=(P, 1, 1), block=(32, 1, 1), stream=stream
            )
    tiled_mma_dkv = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (2, 4, 1), permutation_mnk=(32, 64, 16)
    )
    tiled_mma_dq = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (2, 4, 1), permutation_mnk=(32, 64, 16)
    )
    tiled_mma_kv = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.MN,
        OperandMajorMode.MN,
        Float32,
        tcgen05.CtaGroup.ONE,
        (DH_, TILE),
    )
    tiled_mma_q = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.MN,
        OperandMajorMode.K,
        Float32,
        tcgen05.CtaGroup.ONE,
        (DH_, TILE),
    )
    if cutlass.const_expr(
        (which < 0 or which >= 3) and stage != 2 and (G2 or grp == 4 or grp == 5)
    ):
        attn_x = ntile
        if cutlass.const_expr(not list_only):
            head_base = Int32(HL_) if cutlass.const_expr(SP) else Int32(0)
            head_count = Int32(H_ - HL_) if cutlass.const_expr(SP) else Int32(H_)
            n_units = head_count * P * attn_x
            if cutlass.const_expr(not ORDF):
                k_order(
                    mTT, mTTn, mUload, mUorder, mUcnt, n_units, attn_x, head_base, head_count, NW
                ).launch(grid=(1, 1, 1), block=(ORD_B, 1, 1), stream=stream, use_pdl=True)
            k_attn(
                mQ,
                mK,
                mV,
                mGo,
                mLse,
                mDelta,
                mHm,
                mAmask,
                mSid,
                mTT,
                mTTn,
                mPrec,
                mBm,
                mPre,
                mDg,
                mPos,
                mPar,
                mDqw,
                mDk,
                mDv,
                mDpar,
                mDpos,
                N,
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
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                mDq,
                sdq_p,
                sdq_h,
                sdq_n,
                mUorder,
                mUcnt,
                n_units,
                attn_x,
                head_base,
                head_count,
                tiled_mma_sdp,
                tiled_mma_dkv,
                tiled_mma_dq,
                gmem_copy,
                tiled_mma_kv,
                tiled_mma_q,
                NW,
                want_geom,
                want_params,
                dbg,
                ASPL,
                LF2S,
                not SP,
                False,
            ).launch(
                grid=(cutlass.min(n_units, n_sm), 1, 1),
                block=(NTHR, 1, 1),
                stream=stream,
                use_pdl=True,
            )
        if cutlass.const_expr(SP and list_only and (NW >= UQ_MIN_NW)):
            tiled_mma_u = cute.make_tiled_mma(
                warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
                (2, 2, 1),
                permutation_mnk=(32, 32, 16),
            )
            gmem_copy_u = cute.make_tiled_copy_tv(
                cute.make_copy_atom(
                    cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                    BFloat16,
                    num_bits_per_copy=128,
                ),
                cute.make_ordered_layout((UQ_NT // 8, 8), order=(1, 0)),
                cute.make_layout((1, 8)),
            )
            if cutlass.const_expr(GATE_CSC):
                k_ubuild(
                    mAmask,
                    mSid,
                    mNpair,
                    mPcol,
                    mTcnt,
                    mToff,
                    mTlist,
                    mUmeta,
                    mUcol,
                    mUent,
                    mUfull,
                    mKmeta,
                    mKcol,
                    mKent,
                    N,
                    NR,
                    row0,
                    NW,
                    False,
                    True,
                    True,
                    rect,
                ).launch(
                    grid=(cute.ceil_div(NRk, UQ_RB), P, 1),
                    block=(UQ_BUILD_NT, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
                k_ubuild(
                    mAmask,
                    mSid,
                    mNpair,
                    mPcol,
                    mTcnt,
                    mToff,
                    mTlist,
                    mUmeta,
                    mUcol,
                    mUent,
                    mUfull,
                    mKmeta,
                    mKcol,
                    mKent,
                    N,
                    NR,
                    row0,
                    NW,
                    True,
                    False,
                    True,
                    rect,
                ).launch(
                    grid=(
                        (
                            cutlass.min(cute.ceil_div(N, UQ_RB), UQ_CBL_GRID)
                            if cutlass.const_expr(rect)
                            else cute.ceil_div(N, UQ_RB)
                        ),
                        P,
                        1,
                    ),
                    block=(UQ_BUILD_NT, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
            elif cutlass.const_expr(rect):
                k_ubuild(
                    mAmask,
                    mSid,
                    mNpair,
                    mPcol,
                    mTcnt,
                    mToff,
                    mTlist,
                    mUmeta,
                    mUcol,
                    mUent,
                    mUfull,
                    mKmeta,
                    mKcol,
                    mKent,
                    N,
                    NR,
                    row0,
                    NW,
                    False,
                    False,
                    True,
                    rect,
                ).launch(
                    grid=(cute.ceil_div(NRk, UQ_RB), P, 1),
                    block=(UQ_BUILD_NT, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
                k_ubuild(
                    mAmask,
                    mSid,
                    mNpair,
                    mPcol,
                    mTcnt,
                    mToff,
                    mTlist,
                    mUmeta,
                    mUcol,
                    mUent,
                    mUfull,
                    mKmeta,
                    mKcol,
                    mKent,
                    N,
                    NR,
                    row0,
                    NW,
                    True,
                    False,
                    True,
                    rect,
                ).launch(
                    grid=(cutlass.min(cute.ceil_div(N, UQ_RB), UQ_CBL_GRID), P, 1),
                    block=(UQ_BUILD_NT, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
            else:
                k_ubuild(
                    mAmask,
                    mSid,
                    mNpair,
                    mPcol,
                    mTcnt,
                    mToff,
                    mTlist,
                    mUmeta,
                    mUcol,
                    mUent,
                    mUfull,
                    mKmeta,
                    mKcol,
                    mKent,
                    N,
                    NR,
                    row0,
                    NW,
                    False,
                    False,
                    False,
                    rect,
                ).launch(
                    grid=(cute.ceil_div(N, UQ_RB), P, 2),
                    block=(UQ_BUILD_NT, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )
            if cutlass.const_expr(rect):
                zero_grid = cute.ceil_div(P * cute.ceil_div(N, UQ_RB), UQ_ZERO_NT // 32)
                k_zero_list_outputs(
                    mDk, mDv, mToff, P, N, sdk_p, sdk_h, sdk_n, sdv_p, sdv_h, sdv_n
                ).launch(
                    grid=(zero_grid, 1, 1), block=(UQ_ZERO_NT, 1, 1), stream=stream, use_pdl=True
                )
            k_ulist_qkv(
                mQ,
                mK,
                mV,
                mGo,
                mHm,
                mAmask,
                mSid,
                mLse,
                mDelta,
                mNpair,
                mPcol,
                mPrec,
                mTcnt,
                mTlist,
                mDqw,
                mDq,
                mUmeta,
                mUcol,
                mUent,
                N,
                NR,
                row0,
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
                sdq_p,
                sdq_h,
                sdq_n,
                tiled_mma_u,
                gmem_copy_u,
                NW,
                rect,
                rect,
            ).launch(
                grid=(cute.ceil_div(NRk, UQ_RB), P, HL_),
                block=(UQ_NT, 1, 1),
                stream=stream,
                use_pdl=True,
                **{"min_blocks_per_mp": 3} if _MINBLK else {},
            )
            k_ulist_kv(
                mTcnt,
                mQ,
                mGo,
                mHm,
                mToff,
                mTlist,
                mPrec,
                mDelta,
                mDk,
                mDv,
                mKmeta,
                mKcol,
                mKent,
                mUfull,
                N,
                NR,
                scale,
                sq_p,
                sq_h,
                sq_n,
                sgo_p,
                sgo_n,
                sgo_h,
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                tiled_mma_u,
                NW,
                rect,
                not LB_DSELF,
                LB_SKIPW,
            ).launch(
                grid=(
                    (
                        cutlass.min(cute.ceil_div(N, UQ_RB), UQ_CBL_GRID)
                        if cutlass.const_expr(rect)
                        else cute.ceil_div(N, UQ_RB)
                    ),
                    P,
                    HL_,
                ),
                block=(UQ_NT, 1, 1),
                stream=stream,
                use_pdl=True,
                **{"min_blocks_per_mp": (3 if cutlass.const_expr(rect) else 4)} if _MINBLK else {},
            )
        elif cutlass.const_expr(SP and grp != 4):
            k_sparse_list_qkv(
                mQ,
                mK,
                mV,
                mGo,
                mHm,
                mAmask,
                mSid,
                mLse,
                mDelta,
                mNpair,
                mPcol,
                mPrec,
                mTcnt,
                mTlist,
                mDqw,
                mDkw,
                mDvw,
                mDq,
                N,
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
                sdq_p,
                sdq_h,
                sdq_n,
                NW,
                FUSE_TFILL,
                list_only,
                NR,
                row0,
                rect,
                mToff,
                FSCAN,
            ).launch(
                grid=(cute.ceil_div(NRk, SPW), P, HL_),
                block=(32 * SPW, 1, 1),
                stream=stream,
                use_pdl=True,
            )
        if cutlass.const_expr(SP and (not (list_only and NW >= UQ_MIN_NW)) and grp != 5):
            k_sparse_list_kv(
                mQ,
                mGo,
                mHm,
                mToff,
                mTlist,
                mPrec,
                mDk,
                mDv,
                N,
                scale,
                sq_p,
                sq_h,
                sq_n,
                sgo_p,
                sgo_n,
                sgo_h,
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                NW,
                NR,
                rect,
                LB_NOWAIT,
                grp == 4,
            ).launch(grid=(ngb, P, HL_), block=(32 * SPW, 1, 1), stream=stream, use_pdl=True)
    if cutlass.const_expr((which < 0 or which >= 4) and stage != 1 and G3):
        nlb = (
            cute.ceil_div(NRk * LBSPL, 4)
            if cutlass.const_expr(want_geom or RING_LB)
            else HL_ * lb_tiles
        )
        ndq = (
            cute.ceil_div((HL_ if cutlass.const_expr(list_only) else H_) * N, DQ_ROWS)
            if cutlass.const_expr(NW > RUN_NW and (not (SP and list_only)))
            else 0
        )
        n_final = (
            cute.ceil_div(N, lb_threads // (16 if cutlass.const_expr(ASPL and want_geom) else 8))
            if cutlass.const_expr(not list_only)
            else 0
        )
        sq_g = cute.ceil_div(N, TILE)
        n_sq = H_ // SQ_HPB * sq_g if cutlass.const_expr(ASPL) else 0
        nepi = (
            cute.ceil_div(cutlass.max(HL_ * NRk * (DH_ // 8), N), lb_threads)
            if cutlass.const_expr(fuse_dense)
            else 0
        )
        nwait = (
            0
            if cutlass.const_expr(fuse_dense)
            else (1 if cutlass.const_expr(LB_NOWAIT or stage == 2) else 0)
        )
        k_list_bwd(
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mHm,
            mAmask,
            mSid,
            mRowBits,
            mTT,
            mTTn,
            mPar,
            mDD,
            mNin,
            mIwI,
            mIwG,
            mPrec,
            mWst,
            mIwE,
            mDgq,
            mDgk,
            mDpar,
            mDqw,
            mDq,
            mDnbr,
            mDg,
            mPos,
            mDpos,
            mDposAcc,
            mDposOut,
            N,
            NR,
            row0,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
            sdq_p,
            sdq_h,
            sdq_n,
            nlb,
            list_cutoff,
            cubic,
            NW,
            want_geom,
            want_params,
            dbg,
            list_only,
            SP and list_only,
            LBSPL,
            rect,
            LB_NOWAIT or stage == 2,
            not list_only,
            want_geom or lb_minblocks == 3,
            mDelta,
            LB_DSELF,
            LB_SKIPW,
            ASPL,
            sq_g,
            mEpiDqw,
            mEpiDkw,
            mEpiDvw,
            mEpiBm,
            mDk,
            mDv,
            P,
            epi_nsplit,
            epi_tlm,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            scale,
            fuse_dense,
            epi_tail,
        ).launch(
            grid=(nlb + nwait + ndq + n_final + n_sq + nepi, P, 1),
            block=(lb_threads, 1, 1),
            stream=stream,
            use_pdl=True,
            **{"min_blocks_per_mp": lb_minblocks} if _MINBLK else {},
        )


def _vh_al(n, a=16):
    return (n + a - 1) // a * a


_VH_SMEM_DENSE_HDR = _vh_al(2 * 4) + _vh_al(8 * 4) + 2 * _vh_al((2 + (TILE - 1) * 4 + 1) * 4)
_VH_SMEM_LB_GEO = (
    _vh_al(640 * 4 * 4)
    + _vh_al(20 * HL_ * 4 * 4)
    + _vh_al(3 * 4 * 4)
    + _vh_al(32 * 4 * 4)
    + _vh_al((NB_ + 31 * SC_RS2 + 3 * SC_RS2 * 32) * 4)
    + _vh_al(ST_RS * 32 * 4 * 4)
    + (_vh_al(2 * (HL_ // 2) * 32 * 4 * 2 * 4, 128) if HL_ == VARHEAD_HL_MAX else 0)
)
_VH_SMEM_LB_R3 = (
    _vh_al(640 * 4 * 4)
    + _vh_al(20 * HL_ * 4 * 4)
    + _vh_al(3 * 4 * 4)
    + _vh_al(32 * 4 * 4)
    + _vh_al((NB_ + 31 * SC_RS + 3 * SC_RS * 32) * 4)
)
_VH_SMEM_LB_PH = _vh_al(640 * 8 * 4) + _vh_al(NCHAN * 8 * 8 * 4) + _vh_al(3 * 8 * 4)
_VH_SMEM_BYTES = {
    "k_pre": 2 * _vh_al(CB_ // 32 * 8 * 4) + 2 * _vh_al(CB_ * 8 * 4) + _VH_SMEM_DENSE_HDR,
    "k_gate": 4 * _vh_al(32 * GATE_W * 4)
    + _vh_al(128 * GATE_W * 4)
    + _vh_al(20 * HL_ * GATE_W * 4)
    + _vh_al(GQ_RS * HL_ * GATE_W * 4)
    + _vh_al(2048 * GATE_W * 4, 128)
    + _vh_al(24 * HL_ * GATE_W * 4),
    "k_list_fwd2": 2 * _vh_al(TILE * DH_ * 2, 1024)
    + _vh_al(((TILE - 1) * (TILE + 4) + TILE) * 4)
    + 2 * _vh_al(TILE * 4)
    + _vh_al(4 * 4),
    "k_order": _vh_al(ORD_B * 4) + _vh_al(32 * 4) + _vh_al(ORD_SMEM * 4),
    "k_attn": 4 * _vh_al(TILE * DH_ * 2 * 2, 1024)
    + 2 * _vh_al(TILE * TILE * 2, 1024)
    + 4 * _vh_al(2 * TILE * 4)
    + _vh_al(TILE * 4)
    + 2 * _vh_al(4 * 4)
    + _vh_al(2 * TILE * 2 * 4)
    + _vh_al(2 * TILE * 4)
    + _vh_al(((TILE - 1) * PT_RS + (TILE - 1) * 4 + 4) * 4)
    + _vh_al(4 * 4)
    + _vh_al(2 * 8),
    "k_tscan": _vh_al(NTHR // 32 * 4),
    "k_list_bwd/list_bwd_body": _VH_SMEM_LB_GEO + _VH_SMEM_DENSE_HDR,
    "k_list_bwd/list_bwd_body_r3": _VH_SMEM_LB_R3,
    "k_list_bwd/list_bwd_body_ph": _VH_SMEM_LB_PH,
}
_VH_SMEM_LIMIT = 232448
_VH_SMEM_PER_SM = 233472
if not (all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values())):
    raise AssertionError(("compact_dual: static smem over budget", _VH_SMEM_BYTES))
_VH_LB_OCC4 = 4 * (_VH_SMEM_BYTES["k_list_bwd/list_bwd_body"] + 1024) <= _VH_SMEM_PER_SM
_VH_LB_OCC4_R3 = 4 * (_VH_SMEM_BYTES["k_list_bwd/list_bwd_body_r3"] + 1024) <= _VH_SMEM_PER_SM
_VH_SMEM_LB_RING = (
    _VH_SMEM_LB_GEO
    + _VH_SMEM_DENSE_HDR
    + (0 if LB_SRING else _vh_al(2 * (HL_ // 2) * 32 * 4 * 2 * 4, 128))
)
if not (_VH_SMEM_LB_RING <= _VH_SMEM_LIMIT):
    raise AssertionError()
_VH_LB_OCC4_RING = 4 * (_VH_SMEM_LB_RING + 1024) <= _VH_SMEM_PER_SM
if not (TMEM_COLS <= 512):
    raise AssertionError(
        "compact_dual: TMEM has 512 columns (head-independent: dV^T | dK^T | dQ^T query tiles)"
    )
if not (NTHR <= 1024 and ORD_B <= 1024):
    raise AssertionError("compact_dual: block size (head-independent)")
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
    Float32,
    BFloat16,
    Float32,
    BFloat16,
    BFloat16,
    BFloat16,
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
    Float32,
    Float32,
    Int32,
    Int32,
    Int32,
    Float32,
    Int32,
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
]
_DTS.insert(24, Float32)
_DTS.insert(26, Float32)
_DTS.insert(27, Float32)
_DTS.extend((Float32, Float32, Float32, Int32))
_NSTRIDES = 27
_SCALAR_CONTIG = frozenset(
    (
        "nbr_disp",
        "nbr_dist",
        "nbr_col",
        "pos",
        "amask",
        "sid",
        "params",
        "head_mask",
        "lse",
        "dD",
        "dparams",
    )
)
_SCALAR_ARGS = frozenset((3, 4, 5, 8, 9, 10, 11, 12, 14, 16, 22, 23, 25))


def _fake(dtype, align=16):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


_NW_BUCKET = True


def _nw_key(nw):
    nw = int(nw)
    sat = max(256, (CS_ + 31) // 32)
    if not _NW_BUCKET or nw <= sat:
        return nw
    step = max(16, (1 << (nw.bit_length() - 1)) // 16)
    return -(-nw // step) * step


def _get_compiled(
    nw,
    which=-1,
    dbg=0,
    want_geom=True,
    want_params=True,
    list_only=False,
    sparse=False,
    lb_occ4=False,
    rsplit=1,
    gsplit=1,
    rect=False,
    lb_nowait=False,
    stage=0,
    asplit=0,
    lf2s=False,
    wide=False,
    lbs=0,
    grp=0,
    fuse_dense=False,
    epi_tail=False,
):
    wide = bool(wide or rect)
    key = (
        nw,
        which,
        dbg,
        bool(want_geom),
        bool(want_params),
        bool(list_only),
        bool(sparse),
        bool(lb_occ4),
        int(rsplit),
        int(gsplit),
        bool(rect),
        bool(lb_nowait),
        int(stage),
        int(asplit),
        bool(lf2s),
        wide,
        int(lbs),
        int(grp),
        bool(fuse_dense),
        bool(epi_tail),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, 4 if i in _SCALAR_ARGS else 16) for i, d in enumerate(_DTS)]
        IT = Int64 if wide else Int32
        fn = cute.compile(
            host,
            *fakes,
            Int32(1),
            IT(1),
            IT(1),
            IT(0),
            Float32(1.0),
            Float32(6.0),
            Float32(1.0 / 36.0),
            Int32(148),
            IT(0),
            *[IT(8)] * _NSTRIDES,
            Int32(1),
            Int32(0),
            make_fake_stream(),
            nw,
            which,
            dbg,
            bool(want_geom),
            bool(want_params),
            bool(list_only),
            bool(sparse),
            bool(lb_occ4),
            int(rsplit),
            int(gsplit),
            bool(rect),
            bool(lb_nowait),
            int(stage),
            int(asplit),
            bool(lf2s),
            int(lbs),
            int(grp),
            bool(fuse_dense),
            bool(epi_tail),
            options="--enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


_I32_MAX = (1 << 31) - 1


def _extent64(name, *dims):
    extent = 1
    for dim in dims:
        dim = int(dim)
        if dim < 0 or (dim and extent > ((1 << 63) - 1) // dim):
            raise ValueError(f"{name} workspace extent overflows int64")
        extent *= dim
    return extent


def _flat_view(t):
    return t.as_strided((min(t.numel(), _I32_EXT),), (1,))


_WS_I64 = ("prec", "wst")


def _check_ws_extents(buffers):
    for name, t in buffers.items():
        if name not in _WS_I64 and t.numel() > _I32_MAX:
            raise ValueError(
                f"list backward workspace {name!r} has {t.numel()} elements, past the int32 index range {_I32_MAX} (rows too many for this slot capacity)"
            )


def _workspace_raw(P, N, dev, sparse=False, NR=None, aspl=0, lf2s=False):
    NR = N if NR is None else int(NR)
    nt = (N + TILE - 1) // TILE
    nw = _nw_key((N + 31) // 32)
    km = nw * 32
    pair_cap = _km(nw)
    nw_cap = min(nw, (CB_ + 31) // 32)
    nt_cap = min(nt, (CB_ + TILE - 1) // TILE)
    i32, f32 = (torch.int32, torch.float32)
    prof = False
    lo_unused = bool(sparse) and (not prof)
    lo_nobm = lo_unused and nw > (CB_ + 31) // 32
    uq = sparse and nw >= UQ_MIN_NW
    csc = nw > (CB_ + 31) // 32 or sparse
    nrb = (NR + 31) // 32
    ncb = (N + 31) // 32
    E = _extent64
    buffers = dict(
        bm=torch.empty(16 if lo_nobm else E("bm", P, NR, nw_cap), dtype=i32, device=dev),
        pre=torch.empty(16 if lo_nobm else E("pre", P, NR, nw_cap), dtype=i32, device=dev),
        rowbits=torch.empty(E("rowbits", P, NR), dtype=i32, device=dev),
        tt=torch.empty(16 if lo_unused else E("tt", P, km + 1, TT_W), dtype=i32, device=dev),
        ttn=torch.empty(E("ttn", P), dtype=i32, device=dev),
        iwe=torch.empty(E("iwe", P, NR, CS_, 4), dtype=f32, device=dev),
        delta=torch.empty(E("delta", LF_PARTS if lf2s else 1, P, H_, NR), dtype=f32, device=dev),
        nin=torch.empty(E("nin", P, NR), dtype=i32, device=dev),
        npair=torch.empty(E("npair", P, NR), dtype=i32, device=dev),
        iwi=torch.empty(E("iwi", P, NR, CS_, 4), dtype=i32, device=dev),
        iwg=torch.empty(E("iwg", P, NR, CS_, 4), dtype=f32, device=dev),
        pst=torch.empty(E("pst", P, NR, pair_cap + 1), dtype=i32, device=dev),
        pcol=torch.empty(E("pcol", P, NR, pair_cap), dtype=i32, device=dev),
        poff=torch.empty(16 if lo_nobm else E("poff", P, NR, nt_cap + 1), dtype=i32, device=dev),
        prec=torch.empty(E("prec", P, HL_, NR, pair_cap, 4), dtype=f32, device=dev),
        wst=torch.empty(E("wst", P, HL_, NR, CS_), dtype=f32, device=dev),
        dqw=torch.empty(
            E("dqw", ATTN_SPLIT_ND if aspl == 2 else ATTN_SPLIT_NL, P, H_, N, DH_)
            if aspl
            else E("dqw", P, H_, N, DH_)
            if (N + 31) // 32 > RUN_NW and (not sparse)
            else 16,
            dtype=f32,
            device=dev,
        ),
        dkw=torch.empty(16, dtype=f32, device=dev),
        dvw=torch.empty(16, dtype=f32, device=dev),
        tcnt=torch.empty(
            E("tcnt", P, N + 1) + E("cbl", P, ncb + 1) + E("tfill", P, N + 1) if csc else 16,
            dtype=i32,
            device=dev,
        ),
        toff=torch.empty(E("toff", P, N + 1) if csc else 16, dtype=i32, device=dev),
        tlist=torch.empty(E("tlist", P, NR, pair_cap) if csc else 16, dtype=i32, device=dev),
        dg=torch.empty(
            E("dg", P, N, km, 4) if nw <= (CB_ + 31) // 32 and (not sparse) else 16,
            dtype=f32,
            device=dev,
        ),
        dnbrw=torch.empty(16, dtype=f32, device=dev),
        dposw=torch.empty(E("dposw", P, HL_, N, 4) if prof else 16, dtype=f32, device=dev),
        uload=torch.empty(16 if lo_unused else E("uload", H_ * nt, P), dtype=i32, device=dev),
        uorder=torch.empty(16 if lo_unused else E("uorder", H_ * nt, P), dtype=i32, device=dev),
        ucnt=torch.empty(16, dtype=i32, device=dev),
        umeta=torch.empty(E("umeta", P, nrb, 32) if uq else 16, dtype=i32, device=dev),
        ucol=torch.empty(E("ucol", P, nrb, UQ_UCAP) if uq else 16, dtype=i32, device=dev),
        uent=torch.empty(E("uent", P, nrb, UQ_ECAP) if uq else 16, dtype=i32, device=dev),
        ufull=torch.empty(E("ufull", P, ncb, UQ_ECAP) if uq else 16, dtype=i32, device=dev),
        kmeta=torch.empty(E("kmeta", P, ncb, 32) if uq else 16, dtype=i32, device=dev),
        kcol=torch.empty(E("kcol", P, ncb, UQ_UCAP) if uq else 16, dtype=i32, device=dev),
        kent=torch.empty(E("kent", P, ncb, UQ_ECAP) if uq else 16, dtype=i32, device=dev),
        tsum=torch.empty(
            E("tsum", P, 2 * ((N + TS_CH) // TS_CH)) if uq else 16, dtype=i32, device=dev
        ),
    )
    buffers["prec"] = torch.empty(E("prec", 2, P, HL_, NR, pair_cap, 4), dtype=f32, device=dev)
    buffers["wst"] = torch.empty(E("wst", P, HL_, NR, CS_, 2), dtype=f32, device=dev)
    _check_ws_extents(buffers)
    return {name: _flat_view(t) for name, t in buffers.items()}


def _workspace(P, N, dev, sparse=False, NR=None, aspl=0, lf2s=False):
    return _workspace_raw(P, N, dev, sparse, NR, aspl, lf2s)


def _contig(name, t):
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    align = 4 if name in _SCALAR_CONTIG else 16
    if t.numel() and t.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")
    return _flat_view(t)


def _strided(name, t, dtype, row_dim):
    if t.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    st = t.stride()
    if st[-1] != 1:
        raise ValueError(f"{name}: the last dim must be unit-stride")
    if any(s_ % 8 != 0 or s_ < 0 for s_ in st[:-1]):
        raise ValueError(
            f"{name}: strides must be non-negative multiples of 8 elements (16-byte rows)"
        )
    if t.data_ptr() & 15:
        raise ValueError(f"{name} must be 16-byte aligned")
    span = 1 + sum(((sz - 1) * s_ for sz, s_ in zip(t.shape, st))) if t.numel() else 1
    sts = tuple(0 if sz == 1 else int(s_) for sz, s_ in zip(t.shape[:-1], st[:-1]))
    return (t.as_strided((min(span, _I32_EXT),), (1,)), sts)


_NSM = {}
_I32_EXT = (1 << 31) - 1


def _num_sms(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _NSM.get(key)
    if n is None:
        n = int(torch.cuda.get_device_properties(key).multi_processor_count)
        _NSM[key] = n
    return n


def _check_sparse_route(N, list_only):
    """Contract guard of the sparse-list route (``k_sparse_list_qkv`` / ``_kv``, list_only with nw < UQ_MIN_NW): its workspace and the fused transpose fill are sized for nw <= SPARSE_MAX_NW."""
    nw = (int(N) + 31) // 32
    if list_only and nw < UQ_MIN_NW and nw > SPARSE_MAX_NW:
        raise ValueError(
            f"run_list_only: the sparse-list route serves N <= {SPARSE_MAX_NW * 32} columns (got N={N}, UQ_MIN_NW={UQ_MIN_NW}); keep UQ_MIN_NW <= {SPARSE_MAX_NW + 1} so larger N takes the unique-list route"
        )
    if list_only and nw >= UQ_MIN_NW and CS_ > UQ_PAIR_MAX:
        raise ValueError(
            f"run_list_only: the unique-list route (N >= {UQ_MIN_NW * 32} columns, got N={N}) packs a row pair index in 10 bits: "
            f"a list capacity of {CS_} slots > {UQ_PAIR_MAX} could alias columns; build the list with at most {UQ_PAIR_MAX} slots"
        )


def _run_impl(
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
    o32,
    lse,
    go,
    dD,
    d_nbr_disp_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    list_only,
    row0=0,
    zero_ws=None,
    dpos_acc=None,
    dpos_out=None,
    stage=0,
    dense_epilogue=None,
):
    P, H, NR, Dh = q.shape
    N = int(k.shape[2])
    r0 = int(row0)
    rect = NR != N or r0 != 0
    if (
        H != H_
        or Dh != DH_
        or gq.shape[2] != HL_
        or (gq.shape[3] != NB_)
        or (nbr_dist.shape[2] != CS_)
        or (dD.shape[3] != CD_)
    ):
        raise ValueError("fixed-axis shape mismatch")
    if P == 0:
        return
    if N < 1:
        raise ValueError("N must be positive")
    if not list_only and (dpos_acc is None or dpos_out is None):
        raise ValueError("full list path requires dpos_acc and dpos_out epilogue tensors")
    if list_only:
        dpos_acc = dpos
        dpos_out = dpos
    nw = (N + 31) // 32
    _check_sparse_route(N, list_only)
    if not list_only and nw > (CB_ + 31) // 32:
        raise ValueError(
            f"run (the dense-sweep train path) serves N <= {CB_} columns (got {N}): use run_list_only + the dense bundle"
        )
    if params.dtype != torch.float32 or params.numel() < 8:
        raise ValueError("params must be the fp32 (2, 4) buffer")
    if rect:
        if not list_only:
            raise ValueError(
                f"rectangular rows (row0 {r0}, NR {NR}, N {N}) are only supported by run_list_only"
            )
        if NR < 1 or r0 < 0 or r0 + NR > N:
            raise ValueError(f"row range [{r0}, {r0 + NR}) outside the columns [0, {N})")
        if k.shape[0] != P or k.shape[1] != H or amask.shape[-1] != N:
            raise ValueError("rectangular shape mismatch (k must be (P, H, N, DH), amask (P, N))")
    bf = torch.bfloat16
    fq, (sq_p, sq_h, sq_n) = _strided("q", q, bf, 2)
    fk, (sk_p, sk_h, sk_n) = _strided("k", k, bf, 2)
    fv, (sv_p, sv_h, sv_n) = _strided("v", v, bf, 2)
    fgo, (sgo_p, sgo_n, sgo_h) = _strided("go", go, bf, 1)
    fgq, (sgq_p, sgq_n, sgq_h) = _strided("gq", gq, bf, 1)
    fgk, (sgk_p, sgk_n, sgk_h) = _strided("gk", gk, bf, 1)
    fdq, (sdq_p, sdq_h, sdq_n) = _strided("dq", dq, bf, 2)
    fdk, (sdk_p, sdk_h, sdk_n) = _strided("dk", dk, bf, 2)
    fdv, (sdv_p, sdv_h, sdv_n) = _strided("dv", dv, bf, 2)
    nsm = _num_sms(q.device)
    asplit = _ATTN_SPLIT and (not list_only) and (not rect) and nw <= RUN_NW
    asplit = (2 if P <= _ASPL_D6_P else _ASPL_HI) if asplit else 0
    lf2s = _LF2_SPLIT and (not list_only) and (not rect) and P * N <= _LF2_ROWS
    ws = _workspace(P, N, q.device, bool(list_only), NR, asplit, lf2s)
    nzw = 0
    if zero_ws is not None and list_only:
        if zero_ws.dtype != torch.int32 or not zero_ws.is_contiguous():
            raise ValueError("zero_ws must be a contiguous int32 buffer")
        ws["ucnt"] = _flat_view(zero_ws)
        nzw = int(zero_ws.numel())
    stream = cuda.CUstream(int(torch.cuda.current_stream(q.device).cuda_stream))
    c = _contig
    args = (
        fq,
        fk,
        fv,
        c("nbr_disp", nbr_disp),
        c("nbr_dist", nbr_dist),
        c("nbr_col", nbr_col),
        fgq,
        fgk,
        c("pos", pos),
        c("amask", amask),
        c("sid", sid),
        c("params", params),
        c("head_mask", head_mask),
        c("o32", o32),
        c("lse", lse),
        fgo,
        c("dD", dD),
        fdq,
        fdk,
        fdv,
        c("dgq", dgq),
        c("dgk", dgk),
        c("dparams", dparams),
        c("d_nbr_disp", d_nbr_disp),
        c("d_nbr_disp_acc", d_nbr_disp_acc),
        c("dpos_grad", dpos),
        c("dpos_acc", dpos_acc),
        c("dpos_out", dpos_out),
        ws["bm"],
        ws["pre"],
        ws["rowbits"],
        ws["tt"],
        ws["ttn"],
        ws["iwe"],
        ws["delta"],
        ws["nin"],
        ws["npair"],
        ws["iwi"],
        ws["iwg"],
        ws["pst"],
        ws["pcol"],
        ws["poff"],
        ws["prec"],
        ws["wst"],
        ws["dqw"],
        ws["dkw"],
        ws["dvw"],
        ws["dg"],
        ws["dnbrw"],
        ws["dposw"],
        ws["uload"],
        ws["uorder"],
        ws["ucnt"],
        ws["tcnt"],
        ws["toff"],
        ws["tlist"],
        ws["umeta"],
        ws["ucol"],
        ws["uent"],
        ws["ufull"],
        ws["kmeta"],
        ws["kcol"],
        ws["kent"],
        ws["tsum"],
        ws["dkw"],
        ws["dvw"],
        ws["dnbrw"],
        ws["bm"],
        int(P),
        int(N),
        int(NR),
        int(r0),
        float(scale),
        float(list_cutoff),
        float(dv_cubic_scale),
        nsm,
        nzw,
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
        sdq_p,
        sdq_h,
        sdq_n,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        1,
        0,
        stream,
    )
    rows = NR if rect else N
    rsplit = _row_split(P * rows) if _RSPLIT_OVERRIDE is None else _RSPLIT_OVERRIDE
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
        sdq_p,
        sdq_h,
        sdq_n,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
    )
    wide = rect or max(N, NR, r0, nzw, *strides) > _I32_MAX
    lbs = 0
    if not list_only and not rect and _RSPLIT_OVERRIDE is None:
        lbs = _lb_split(P, rows, N, rsplit, asplit, want_geom, nsm)
    ckw = dict(
        which=4,
        want_geom=bool(want_geom),
        want_params=bool(want_params),
        list_only=bool(list_only),
        sparse=bool(list_only),
        lb_occ4=_LB_OCC4
        and P == 1
        and P * rows <= _LB_OCC4_ROWS
        and _lb_occ4_rounds(P, rows, N, lbs if lbs else rsplit, asplit, want_geom, nsm),
        rsplit=rsplit,
        gsplit=min(_gate_split(P, rsplit, P * rows, nsm, 0 if list_only else P), GATE_SPLIT_CAP)
        if _GSPLIT_OVERRIDE is None
        else _GSPLIT_OVERRIDE,
        lbs=lbs,
        rect=rect,
        lb_nowait=bool(list_only) and (not rect) and (P == 1) and (nw < UQ_MIN_NW),
        asplit=asplit,
        lf2s=lf2s,
        wide=wide,
    )
    if stage == -1:
        if not ckw["lb_nowait"]:
            raise ValueError(
                "the interleaved list-only schedule serves the square P 1 sparse-list class only"
            )
        if dense_epilogue is not None:
            dws, epi_acc, epi_out, epi_width = dense_epilogue
            ebm, _, _, _, edqw, edkw, edvw, ensplit = dws
            etlm = int(P == 1 and int(epi_width) < (N + 127) // 128)
            eargs = list(args)
            eargs[26] = c("dpos_acc", epi_acc)
            eargs[27] = c("dpos_out", epi_out)
            eargs[64:68] = [_flat_view(edqw), _flat_view(edkw), _flat_view(edvw), _flat_view(ebm)]
            eargs[-3], eargs[-2] = int(ensplit), etlm
            eargs = tuple(eargs)
            return lambda g: _get_compiled(
                _nw_key(nw), stage=0, grp=int(g), fuse_dense=int(g) == 3, epi_tail=N >= 4096, **ckw
            )(*(eargs if int(g) == 3 else args))
        return lambda g: _get_compiled(_nw_key(nw), stage=0, grp=int(g), **ckw)(*args)
    _get_compiled(_nw_key(nw), stage=stage, **ckw)(*args)
    if stage == 1:
        return lambda: _get_compiled(_nw_key(nw), stage=2, **ckw)(*args)
    return None


def _lb_occ4_rounds(P, rows, N, rsplit, asplit, want_geom, nsm):
    lbs = min(int(rsplit), 4)
    per_pack = (rows * lbs + 3) // 4 + (N + 128 // (16 if asplit and want_geom else 8) - 1) // (
        128 // (16 if asplit and want_geom else 8)
    )
    if asplit:
        per_pack += H_ // SQ_HPB * ((N + TILE - 1) // TILE)
    ctas = int(P) * per_pack
    r4 = (ctas + 4 * nsm - 1) // (4 * nsm)
    r3 = (ctas + 3 * nsm - 1) // (3 * nsm)
    return r4 < r3


_LB_WAVE_FIT = True
_LB_WAVE_FIT_MAX_C = 128


def _gate_split(packs, rsplit, rows=0, nsm=0, extra=0):
    gs = rsplit
    if packs > 1 and rsplit == 1:
        gs = 2
    elif packs > 1 and rsplit == 2:
        gs = 4
    wave = GATE_MINB * nsm
    if rows > 0 and wave > 0 and gs > 1 and rows * gs > wave:
        gw = gs
        while gw > 1 and rows * gw > wave:
            gw -= 1
        if gw >= gs - 1 and rows * gw <= wave:
            gs = gw
    return gs


def _lb_ctas(P, rows, N, lbs, asplit, want_geom):
    per_pack = (rows * lbs + 3) // 4 + (N + 128 // (16 if asplit and want_geom else 8) - 1) // (
        128 // (16 if asplit and want_geom else 8)
    )
    if asplit:
        per_pack += H_ // SQ_HPB * ((N + TILE - 1) // TILE)
    return int(P) * per_pack


def _lb_split(P, rows, N, rsplit, asplit, want_geom, nsm):
    lbs0 = min(int(rsplit), 4)
    if not _LB_WAVE_FIT or CS_ > _LB_WAVE_FIT_MAX_C:
        return lbs0
    if (
        lbs0 == 4
        and _lb_ctas(P, rows, N, 4, asplit, want_geom) > 4 * nsm
        and _lb_ctas(P, rows, N, 2, asplit, want_geom) <= 4 * nsm
    ):
        return 2
    return lbs0


def _row_split(rows):
    if rows <= 128:
        return 16
    if rows <= 384:
        return 8
    if rows <= 768:
        return 4
    if rows <= (1536 if HL_ <= 4 else 3072):
        return 2
    return 1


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
    o32,
    lse,
    go,
    dD,
    d_nbr_disp_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    dpos_acc,
    dpos_out,
):
    _run_impl(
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
        o32,
        lse,
        go,
        dD,
        d_nbr_disp_acc,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos,
        False,
        dpos_acc=dpos_acc,
        dpos_out=dpos_out,
    )


@_varhead_entry
def run_list_only(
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
    o32,
    lse,
    go,
    dD,
    d_nbr_disp_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    row0=0,
    zero_ws=None,
    stage=0,
    dense_epilogue=None,
):
    return _run_impl(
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
        o32,
        lse,
        go,
        dD,
        d_nbr_disp_acc,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos,
        True,
        row0,
        zero_ws,
        stage=stage,
        dense_epilogue=dense_epilogue,
    )
