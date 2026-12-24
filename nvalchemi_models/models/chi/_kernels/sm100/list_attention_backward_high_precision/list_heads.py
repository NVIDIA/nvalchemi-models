# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math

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
from cutlass.base_dsl.array import LoadCacheModifier as _LCM  # noqa: E402
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05, warp  # noqa: E402
from cutlass.experimental import primitives as prims  # noqa: E402

VARHEAD_DH = 128
VARHEAD_HL_MIN = 4
VARHEAD_HL_MAX = 24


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
C_ = int(globals()["_RX_SLOTS"])
_RX_PERIODIC = bool(globals().get("_RX_PERIODIC", False))
if not (C_ % 32 == 0 and 32 <= C_):
    raise AssertionError(C_)
NWT = 32
CD_ = 24
NB_ = 64
NCHAN = 19
DGEOM_PLANES = 1
HARD = -10000.0
CLAMP = 10.0
RAD_CLAMP_SOFT_KNEE = 9.0  # the soft-clamp knee (checked against gate_clamp.KNEE at load)
_GC_A = 9.0
_GC_W = 1.0
_GC_K = -2.0 * 1.4426950408889634 / _GC_W


@cute.jit
def gate_soft(x):
    ax = cute.arch.fmax(x, -x)
    r = x
    if ax > Float32(_GC_A):
        e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
        y = Float32(_GC_A) + Float32(_GC_W) * ((Float32(1.0) - e) / (Float32(1.0) + e))
        r = y if x >= Float32(0.0) else -y
    return r


ATTN_CUTOFF_SMOOTH = True
CM_DELTA = 0.5
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = -2.0 * 1.4426950408889634 / _CM_W

_SMOOTH_ONLY_OK = {}


def smooth_only_check():
    """Raise unless this process runs the smooth attention cutoff (smooth-only bundle)."""
    return
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cm

    key = _cm.attn_cutoff_mode()
    if _SMOOTH_ONLY_OK.get(key):
        return
    if key != "smooth":
        raise RuntimeError(
            f"list_attn_bwd_six_term is smooth-only (SMOOTH_CUTOFF.md): process cutoff mode is {key!r}"
        )
    _SMOOTH_ONLY_OK[key] = True


LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
TILE = 64
NTHR = 256
SP_NT = 128
SP_BIG = 256
SP_BIG_MINB = 4
SP_BIG_ROWS = 2048
KNT2_ROWS = 8192
KV_CARVEOUT2 = 50
QNT2_MULTI = 0
KVB_DEF = 3
KVB_BIG = 2
GTRIG_OFF_HL4 = True
QNT_TINY = 512
SP_MINB = 8
QKV_UNROLL = 2
RBMAJ_MULTI = True
KV_UNROLL = 1
KV_2H = True
KV_GRID_CAP = 4096
DQ_ROWS = 128
GATE_PF = 0
GATE_ST = 2
GATE_W = 1
GATE_UNROLL = 2
GZ_F = 96 * max(d for d in (6, 5, 4, 3, 2, 1) if (C_ // 32) % d == 0)
GZ_G = 128 * max(d for d in (4, 3, 2, 1) if (HL_ // 2) % d == 0)
GZ_S = max((max(GZ_F, GZ_G) + 127) // 128 * 128, 256)
GZ_ALIAS = GZ_S <= 640
PRE_MINB = 4 if C_ >= 224 else 6
PRE_PREP_FIRST = True
KV_CARVEOUT = 50 if C_ > 128 else 100
PRE_CARVEOUT = 100
LBF_ROWS = 2048
PFS_ROWS = 2048
PREP_PF = C_ <= 320
PRE_HOIST = True
PRE_DISP_HOIST = HL_ <= 8 and C_ <= 192
GATE_IPS = 1 if HL_ >= 8 else max(1, 32 // (2 * HL_))
GATE_DIRECT = GATE_IPS == 1 and HL_ <= 16
GATE_DPF = 1
GATE_PRE = True
GATE_MINB_DIRECT = 16
GATE_MINB = 16 if HL_ <= 16 else 6
GATE_GROUPS = True
GATE_SPLIT = False
GATE_SPLIT3_ROWS = 3072
ZCB = 4
DNBR_ZERO = False
DNBR_ATOMIC_ACC = (HL_ == 12 and C_ == 160) or (HL_ == 8 and C_ == 192) or (HL_ == 4 and C_ == 160)
ZACC = True
if not (C_ * 3 % GZ_F == 0 and HL_ * NB_ % GZ_G == 0 and (GZ_G <= GZ_S) and (GZ_F <= GZ_S)):
    raise AssertionError()
_PROF_DBG = []
_PROF_LIST = []
_KSKIP = True
_UMMA_KV = True
_WSKIP = True


@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


@cute.jit
def log2_one_minus(t: Float32, inner: Float32, ipos):
    l2r = cute.math.log2(inner if ipos else Float32(1.0))
    om = inner - Float32(1.0)
    omz = om == Float32(0.0)
    res = l2r * (-t / (Float32(-1.0) if omz else om))
    return -t * Float32(1.4426950408889634) if omz else res


@cute.jit
def envelope(
    d: Float32, c: Float32, a: Float32, b: Float32, WANT_PARAMS: cutlass.Constexpr[bool] = True
):
    x = d / c
    inside = x < Float32(1.0)
    xs = x if inside else Float32(0.5)
    xpos = xs > Float32(0.0)
    l2x = cute.math.log2(xs if xpos else Float32(1.0))
    t = cute.math.exp2(a * l2x, approx=True) if xpos else Float32(0.0)
    inner = Float32(1.0) - t
    ipos = inner > Float32(0.0)
    l2i = log2_one_minus(t, inner, ipos)
    env = cute.math.exp2(b * l2i, approx=True) if ipos else Float32(0.0)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True) if ipos else Float32(0.0)
    dc = b * ipm1 * a * t / c
    z = Float32(0.0)
    da = z
    db = z
    if cutlass.const_expr(WANT_PARAMS):
        da = -b * ipm1 * t * (l2x * Float32(LN2))
        db = env * (l2i * Float32(LN2))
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
    N: Int32,
    list_cutoff: Float32,
    NW: cutlass.Constexpr[int],
    rb: Int32,
    p: Int32,
    NR: Int32,
    row0: Int32,
    RECT: cutlass.Constexpr[bool] = False,
    WANT_PARAMS: cutlass.Constexpr[bool] = True,
    LIST_ONLY: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    KMc = min(NW * 32, C_)
    NWc = min(NW, NWT)
    smem = cutlass.utils.SmemAllocator()
    s_bm = smem.allocate_tensor(
        Int32, cute.make_layout((NWc, 8), stride=(1, NWc)), byte_alignment=16
    )
    s_pre = smem.allocate_tensor(
        Int32, cute.make_layout((NWc, 8), stride=(1, NWc)), byte_alignment=16
    )
    KMs = KMc if cutlass.const_expr(NW <= NWT) else 4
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
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    i = rb * 8 + wi
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        base = row * Int64(C_)
        am = ld(mAmask, rowc)
        sd = ld(mSid, rowc)
        vrow = am != 0 and sd >= 0
        nl = Int32(0)
        done = Int32(0) if vrow else Int32(1)
        L0 = Int32(0)
        viol = Int32(0)
        prevc = Int32(-1)
        while L0 < C_ and done == 0:
            off = base + Int64(L0 + lane)
            dv = ld(mDist, off)
            cv = Int32(0)
            if dv < Float32(2.0) * list_cutoff:
                cv = ld(mCol, off)
            bal = cute.arch.vote_ballot_sync(dv < Float32(2.0) * list_cutoff)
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
        if cutlass.const_expr(H_ > 32):
            if vrow and lane < HL_:
                hmv = ld(mHm, row * Int64(H_) + Int64(HL_ + lane))
        else:
            if vrow and lane < H_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
        if lane == 0:
            st(mRowBits, row, hbits)
        npair = Int32(0)
        nin = Int32(0)
        lmask = ~(Int32(-1) << lane)
        lmask_le = ~(Int32(-2) << lane)
        if viol == 0:
            ck = Int32(0)
            cpos = Int32(0)
            lastc = Int32(-1)
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                inw = False
                j = Int32(0)
                rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rg.fill(0.0)
                re = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                re.fill(0.0)
                if L < nl:
                    off = base + Int64(L)
                    rg[0] = ld(mDist, off)
                    j = ld(mCol, off)
                    rg[1] = ld(mDisp, off * Int64(3))
                    rg[2] = ld(mDisp, off * Int64(3) + Int64(1))
                    rg[3] = ld(mDisp, off * Int64(3) + Int64(2))
                    env, edc, eda, edb = envelope(rg[0], c0, a0, b0, WANT_PARAMS)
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
                    jrow = p64 * N64 + Int64(j)
                    vp = vrow and ld(mAmask, jrow) != 0 and (ld(mSid, jrow) == sd)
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
                ck = ck + cute.arch.popc(smask)
                cpos = cpos + cute.arch.popc(mask)
                hi_ = cute.arch.shuffle_sync(v, 31)
                jl = cute.arch.shuffle_sync(j, hi_ if hi_ >= 0 else Int32(0))
                if hi_ >= 0:
                    lastc = jl
            npair = ck
            nin = cpos
            cute.arch.sync_warp()
        elif cutlass.const_expr(NW <= NWT):
            for w in cutlass.range(lane, NWc, 32):
                s_bm[w, wi] = Int32(0)
            cute.arch.sync_warp()
            for t in cutlass.range(lane, KMc, 32):
                s_cnt[t, wi] = Int32(0)
            cute.arch.sync_warp()
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                if L < nl:
                    off = base + Int64(L)
                    d = ld(mDist, off)
                    jw = ld(mCol, off)
                    env, _dc, _da, _db = envelope(d, c0, a0, b0, False)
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
                    env, _dc, _da, _db = envelope(ld(mDist, off), c0, a0, b0, False)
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
                    envk, _dck, _dak, _dbk = envelope(ld(mDist, off), c0, a0, b0, False)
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
                        env2, edc2, eda2, edb2 = envelope(rg[0], c0, a0, b0, WANT_PARAMS)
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
            for kk in cutlass.range(C_):
                best = N
                if active != 0:
                    for L0b in cutlass.range(0, nl, 32):
                        L = L0b + lane
                        cand = N
                        if L < nl:
                            off = base + Int64(L)
                            ev, _x0, _x1, _x2 = envelope(ld(mDist, off), c0, a0, b0, False)
                            jc = ld(mCol, off)
                            if ev > Float32(0.0) and jc > last:
                                cand = jc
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
                            ev, ec, ea, eb = envelope(rg[0], c0, a0, b0, WANT_PARAMS)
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


@cute.jit
def prep_body_pf(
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
    N: Int32,
    list_cutoff: Float32,
    NW: cutlass.Constexpr[int],
    rb: Int32,
    p: Int32,
    NR: Int32,
    row0: Int32,
    RECT: cutlass.Constexpr[bool] = False,
    WANT_PARAMS: cutlass.Constexpr[bool] = True,
    LIST_ONLY: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    KMc = min(NW * 32, C_)
    NWc = min(NW, NWT)
    smem = cutlass.utils.SmemAllocator()
    s_bm = smem.allocate_tensor(
        Int32, cute.make_layout((NWc, 8), stride=(1, NWc)), byte_alignment=16
    )
    s_pre = smem.allocate_tensor(
        Int32, cute.make_layout((NWc, 8), stride=(1, NWc)), byte_alignment=16
    )
    KMs = KMc if cutlass.const_expr(NW <= NWT) else 4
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
    c0 = ld(mPar, Int64(0))
    a0 = ld(mPar, Int64(1))
    b0 = ld(mPar, Int64(2))
    i = rb * 8 + wi
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        base = row * Int64(C_)
        am = ld(mAmask, rowc)
        sd = ld(mSid, rowc)
        PFC = C_ // 32
        dvs = cute.make_rmem_tensor(cute.make_layout(PFC), Float32)
        cvs = cute.make_rmem_tensor(cute.make_layout(PFC), Int32)
        dsx = cute.make_rmem_tensor(cute.make_layout(PFC), Float32)
        dsy = cute.make_rmem_tensor(cute.make_layout(PFC), Float32)
        dsz = cute.make_rmem_tensor(cute.make_layout(PFC), Float32)
        hmv = Float32(0.0)
        if cutlass.const_expr(PRE_HOIST):
            for c in cutlass.range_constexpr(PFC):
                dvs[c] = ld(mDist, base + Int64(32 * c) + Int64(lane))
            if lane < H_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        vrow = am != 0 and sd >= 0
        nl = Int32(0)
        done = Int32(0) if vrow else Int32(1)
        L0 = Int32(0)
        viol = Int32(0)
        prevc = Int32(-1)
        if cutlass.const_expr(True) and vrow:
            if cutlass.const_expr(not PRE_HOIST):
                for c in cutlass.range_constexpr(PFC):
                    dvs[c] = ld(mDist, base + Int64(32 * c) + Int64(lane))
            for c in cutlass.range_constexpr(PFC):
                if done == 0:
                    balc = cute.arch.vote_ballot_sync(dvs[c] < Float32(2.0) * list_cutoff)
                    invc = ~balc
                    cntc = cute.arch.popc((invc & -invc) - 1)
                    nl = nl + cntc
                    if cntc < 32:
                        done = Int32(1)
            for c in cutlass.range_constexpr(PFC):
                cvs[c] = Int32(0)
                if 32 * c + lane < nl:
                    cvs[c] = ld(mCol, base + Int64(32 * c) + Int64(lane))
            if cutlass.const_expr(PRE_DISP_HOIST):
                for c in cutlass.range_constexpr(PFC):
                    dsx[c] = Float32(0.0)
                    dsy[c] = Float32(0.0)
                    dsz[c] = Float32(0.0)
                    if 32 * c + lane < nl:
                        offh = base + Int64(32 * c + lane)
                        dsx[c] = ld(mDisp, offh * Int64(3))
                        dsy[c] = ld(mDisp, offh * Int64(3) + Int64(1))
                        dsz[c] = ld(mDisp, offh * Int64(3) + Int64(2))
            for c in cutlass.range_constexpr(PFC):
                if 32 * c < nl:
                    cntv = nl - 32 * c
                    cpv = cute.arch.shuffle_sync_up(cvs[c], 1)
                    if lane == 0:
                        cpv = prevc
                    viol = viol | cute.arch.vote_ballot_sync(lane < cntv and cvs[c] < cpv)
                    prevc = cute.arch.shuffle_sync(cvs[c], 31)
            done = Int32(1)
        while L0 < C_ and done == 0:
            off = base + Int64(L0 + lane)
            dv = ld(mDist, off)
            cv = Int32(0)
            if dv < Float32(2.0) * list_cutoff:
                cv = ld(mCol, off)
            bal = cute.arch.vote_ballot_sync(dv < Float32(2.0) * list_cutoff)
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
        if cutlass.const_expr(PRE_HOIST):
            if not vrow:
                hmv = Float32(0.0)
        else:
            if vrow and lane < H_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        if cutlass.const_expr(H_ > 32):
            hmv = Float32(0.0)
            if vrow and lane < HL_:
                hmv = ld(mHm, row * Int64(H_) + Int64(HL_ + lane))
        hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
        if lane == 0:
            st(mRowBits, row, hbits)
        npair = Int32(0)
        nin = Int32(0)
        lmask = ~(Int32(-1) << lane)
        lmask_le = ~(Int32(-2) << lane)
        if viol == 0:
            ck = Int32(0)
            cpos = Int32(0)
            lastc = Int32(-1)
            amc = cute.make_rmem_tensor(cute.make_layout(PFC), Int32)
            sdc = cute.make_rmem_tensor(cute.make_layout(PFC), Int32)
            for c in cutlass.range_constexpr(PFC):
                if cutlass.const_expr(not PRE_DISP_HOIST):
                    dsx[c] = Float32(0.0)
                    dsy[c] = Float32(0.0)
                    dsz[c] = Float32(0.0)
                amc[c] = Int32(0)
                sdc[c] = Int32(-1)
                if 32 * c + lane < nl:
                    offc = base + Int64(32 * c + lane)
                    if cutlass.const_expr(not PRE_DISP_HOIST):
                        dsx[c] = ld(mDisp, offc * Int64(3))
                        dsy[c] = ld(mDisp, offc * Int64(3) + Int64(1))
                        dsz[c] = ld(mDisp, offc * Int64(3) + Int64(2))
                    jrc = p64 * N64 + Int64(cvs[c])
                    amc[c] = ld(mAmask, jrc)
                    sdc[c] = ld(mSid, jrc)
            for c in cutlass.range_constexpr(PFC):
                if 32 * c < nl:
                    L = 32 * c + lane
                    inw = False
                    j = Int32(0)
                    rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    rg.fill(0.0)
                    re = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    re.fill(0.0)
                    if L < nl:
                        rg[0] = dvs[c]
                        j = cvs[c]
                        rg[1] = dsx[c]
                        rg[2] = dsy[c]
                        rg[3] = dsz[c]
                        env, edc, eda, edb = envelope(rg[0], c0, a0, b0, WANT_PARAMS)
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
                        vp = vrow and amc[c] != 0 and (sdc[c] == sd)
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
                    ck = ck + cute.arch.popc(smask)
                    cpos = cpos + cute.arch.popc(mask)
                    hi_ = cute.arch.shuffle_sync(v, 31)
                    jl = cute.arch.shuffle_sync(j, hi_ if hi_ >= 0 else Int32(0))
                    if hi_ >= 0:
                        lastc = jl
            npair = ck
            nin = cpos
            cute.arch.sync_warp()
        elif cutlass.const_expr(False):
            ck = Int32(0)
            cpos = Int32(0)
            lastc = Int32(-1)
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                inw = False
                j = Int32(0)
                rg = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rg.fill(0.0)
                re = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                re.fill(0.0)
                if L < nl:
                    off = base + Int64(L)
                    rg[0] = ld(mDist, off)
                    j = ld(mCol, off)
                    rg[1] = ld(mDisp, off * Int64(3))
                    rg[2] = ld(mDisp, off * Int64(3) + Int64(1))
                    rg[3] = ld(mDisp, off * Int64(3) + Int64(2))
                    env, edc, eda, edb = envelope(rg[0], c0, a0, b0, WANT_PARAMS)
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
                    jrow = p64 * N64 + Int64(j)
                    vp = vrow and ld(mAmask, jrow) != 0 and (ld(mSid, jrow) == sd)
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
                ck = ck + cute.arch.popc(smask)
                cpos = cpos + cute.arch.popc(mask)
                hi_ = cute.arch.shuffle_sync(v, 31)
                jl = cute.arch.shuffle_sync(j, hi_ if hi_ >= 0 else Int32(0))
                if hi_ >= 0:
                    lastc = jl
            npair = ck
            nin = cpos
            cute.arch.sync_warp()
        elif cutlass.const_expr(NW <= NWT):
            for w in cutlass.range(lane, NWc, 32):
                s_bm[w, wi] = Int32(0)
            cute.arch.sync_warp()
            for t in cutlass.range(lane, KMc, 32):
                s_cnt[t, wi] = Int32(0)
            cute.arch.sync_warp()
            for L0b in cutlass.range(0, nl, 32):
                L = L0b + lane
                if L < nl:
                    off = base + Int64(L)
                    d = ld(mDist, off)
                    jw = ld(mCol, off)
                    env, _dc, _da, _db = envelope(d, c0, a0, b0, False)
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
                    env, _dc, _da, _db = envelope(ld(mDist, off), c0, a0, b0, False)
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
                    envk, _dck, _dak, _dbk = envelope(ld(mDist, off), c0, a0, b0, False)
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
                        env2, edc2, eda2, edb2 = envelope(rg[0], c0, a0, b0, WANT_PARAMS)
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
            for kk in cutlass.range(C_):
                best = N
                if active != 0:
                    for L0b in cutlass.range(0, nl, 32):
                        L = L0b + lane
                        cand = N
                        if L < nl:
                            off = base + Int64(L)
                            ev, _x0, _x1, _x2 = envelope(ld(mDist, off), c0, a0, b0, False)
                            jc = ld(mCol, off)
                            if ev > Float32(0.0) and jc > last:
                                cand = jc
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
                            ev, ec, ea, eb = envelope(rg[0], c0, a0, b0, WANT_PARAMS)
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


@cute.jit
def dense_delta_zero_body(
    mGo: cute.Tensor,
    mO: cute.Tensor,
    mHm: cute.Tensor,
    mDelta: cute.Tensor,
    mDq: cute.Tensor,
    sgo_p,
    sgo_n,
    sgo_h,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    NR: Int32,
    rb: Int32,
    p: Int32,
    NO_DQZ: cutlass.Constexpr[bool] = False,
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    p64 = Int64(p)
    NR64 = Int64(NR)
    hmt = []
    for hh in cutlass.range_constexpr((HL_ + 7) // 8):
        hc = HL_ + hh * 8 + wi
        hc = hc if hc < H_ else Int32(H_ - 1)
        for ii in cutlass.range_constexpr(4):
            i = rb * 4 + ii
            ic = i if i < NR else NR - 1
            hmt.append(ld(mHm, (p64 * NR64 + Int64(ic)) * Int64(H_) + Int64(hc)))
    for hh in cutlass.range_constexpr((HL_ + 7) // 8):
        h = HL_ + hh * 8 + wi
        if h < H_:
            h64 = Int64(h)
            fg = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            fo = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            fg.fill(0.0)
            fo.fill(0.0)
            for ii in cutlass.range_constexpr(4):
                i = rb * 4 + ii
                if i < NR:
                    row = p64 * NR64 + Int64(i)
                    if hmt[hh * 4 + ii] != Float32(0.0):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(
                                    mGo,
                                    p64 * sgo_p + Int64(i) * sgo_n + h64 * sgo_h + Int64(4 * lane),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                            fg[None, ii],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(
                                    mO,
                                    (row * Int64(H_) + h64) * Int64(DH_) + Int64(4 * lane),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                            fo[None, ii],
                        )
            for ii in cutlass.range_constexpr(4):
                i = rb * 4 + ii
                if i < NR:
                    acc = (
                        fg[0, ii] * fo[0, ii]
                        + fg[1, ii] * fo[1, ii]
                        + (fg[2, ii] * fo[2, ii] + fg[3, ii] * fo[3, ii])
                    )
                    acc = cute.arch.warp_reduction_sum(acc)
                    if lane == 0:
                        st(mDelta, (p64 * Int64(H_) + h64) * NR64 + Int64(i), acc)
                    if cutlass.const_expr(not NO_DQZ):
                        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        z4.fill(0.0)
                        cute.autovec_copy(
                            z4,
                            cute.make_tensor(
                                gptr(
                                    mDq,
                                    p64 * Int64(sdq_p)
                                    + h64 * Int64(sdq_h)
                                    + Int64(i) * Int64(sdq_n)
                                    + Int64(4 * lane),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )


@cute.jit
def dense_body(
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mDg: cute.Tensor,
    N: Int32,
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
    s_sr = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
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
        rlo = Int32(2147483647)
        rhi = Int32(-1)
        clo = Int32(2147483647)
        chi = Int32(-1)
        if ir < N:
            rowr = p64 * N64 + Int64(ir)
            for hh in cutlass.range_constexpr(HL_, H_):
                if ld(mHm, rowr * Int64(H_) + Int64(hh)) != Float32(0.0):
                    live = Int32(1)
            for q in cutlass.range_constexpr(3):
                s_rp[q, tidx] = ld(mPos, rowr * Int64(3) + Int64(q))
            sr_ = ld(mSid, rowr)
            if ld(mAmask, rowr) != 0 and sr_ >= 0:
                rlo = sr_
                rhi = sr_
        if jc < N:
            rowc = p64 * N64 + Int64(jc)
            for q in cutlass.range_constexpr(3):
                s_cp[q, tidx] = ld(mPos, rowc * Int64(3) + Int64(q))
            sc_ = ld(mSid, rowc)
            if ld(mAmask, rowc) != 0 and sc_ >= 0:
                clo = sc_
                chi = sc_
        for o in cutlass.range_constexpr(5):
            t0_ = cute.arch.shuffle_sync_bfly(rlo, 1 << o)
            t1_ = cute.arch.shuffle_sync_bfly(rhi, 1 << o)
            t2_ = cute.arch.shuffle_sync_bfly(clo, 1 << o)
            t3_ = cute.arch.shuffle_sync_bfly(chi, 1 << o)
            rlo = rlo if rlo <= t0_ else t0_
            rhi = rhi if rhi >= t1_ else t1_
            clo = clo if clo <= t2_ else t2_
            chi = chi if chi >= t3_ else t3_
        bal = cute.arch.vote_ballot_sync(live != 0)
        if lane == 0:
            s_flag[wi] = bal
            s_sr[4 * wi] = rlo
            s_sr[4 * wi + 1] = rhi
            s_sr[4 * wi + 2] = clo
            s_sr[4 * wi + 3] = chi
    cute.arch.barrier()
    blo_r = s_sr[0] if s_sr[0] <= s_sr[4] else s_sr[4]
    bhi_r = s_sr[1] if s_sr[1] >= s_sr[5] else s_sr[5]
    blo_c = s_sr[2] if s_sr[2] <= s_sr[6] else s_sr[6]
    bhi_c = s_sr[3] if s_sr[3] >= s_sr[7] else s_sr[7]
    if s_flag[0] | s_flag[1] != 0 and bhi_r >= blo_c and (bhi_c >= blo_r):
        c1 = ld(mPar, Int64(4))
        a1 = ld(mPar, Int64(5))
        b1 = ld(mPar, Int64(6))
        m = ld(mPar, Int64(7))
        rc1 = Float32(1.0) / c1
        l2rc1 = cute.math.log2(rc1, approx=False)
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
                    if cutlass.const_expr(SPLIT):
                        gb_ = (p64 * N64 + Int64(i)) * Int64(2 * DM) + Int64(j)
                        st(
                            mDg,
                            gb_,
                            (m * (Float32(1.0) - env) if env > Float32(0.0) else Float32(HARD))
                            * Float32(LOG2E),
                        )
                        st(mDg, gb_ + Int64(DM), Float32(0.0))
                    else:
                        rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        rec[0] = (
                            m * (Float32(1.0) - env) if env > Float32(0.0) else Float32(HARD)
                        ) * Float32(LOG2E)
                        rec[1] = itm
                        rec[2] = itm * l2x
                        rec[3] = env * l2i
                        cute.autovec_copy(
                            rec,
                            cute.make_tensor(
                                gptr(
                                    mDg,
                                    ((p64 * N64 + Int64(i)) * Int64(DM) + Int64(j)) * Int64(4),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )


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
    N: Int32,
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
    s_sr = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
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
        rlo = Int32(2147483647)
        rhi = Int32(-1)
        clo = Int32(2147483647)
        chi = Int32(-1)
        if ir < N:
            rowr = p64 * N64 + Int64(ir)
            for hh in cutlass.range_constexpr(HL_, H_):
                if ld(mHm, rowr * Int64(H_) + Int64(hh)) != Float32(0.0):
                    live = Int32(1)
            for q in cutlass.range_constexpr(3):
                s_rp[q, tidx] = ld(mPos, rowr * Int64(3) + Int64(q))
            sr_ = ld(mSid, rowr)
            if ld(mAmask, rowr) != 0 and sr_ >= 0:
                rlo = sr_
                rhi = sr_
        if jc < N:
            rowc = p64 * N64 + Int64(jc)
            for q in cutlass.range_constexpr(3):
                s_cp[q, tidx] = ld(mPos, rowc * Int64(3) + Int64(q))
            sc_ = ld(mSid, rowc)
            if ld(mAmask, rowc) != 0 and sc_ >= 0:
                clo = sc_
                chi = sc_
        for o in cutlass.range_constexpr(5):
            t0_ = cute.arch.shuffle_sync_bfly(rlo, 1 << o)
            t1_ = cute.arch.shuffle_sync_bfly(rhi, 1 << o)
            t2_ = cute.arch.shuffle_sync_bfly(clo, 1 << o)
            t3_ = cute.arch.shuffle_sync_bfly(chi, 1 << o)
            rlo = rlo if rlo <= t0_ else t0_
            rhi = rhi if rhi >= t1_ else t1_
            clo = clo if clo <= t2_ else t2_
            chi = chi if chi >= t3_ else t3_
        bal = cute.arch.vote_ballot_sync(live != 0)
        if lane == 0:
            s_flag[wi] = bal
            s_sr[4 * wi] = rlo
            s_sr[4 * wi + 1] = rhi
            s_sr[4 * wi + 2] = clo
            s_sr[4 * wi + 3] = chi
    cute.arch.barrier()
    blo_r = s_sr[0] if s_sr[0] <= s_sr[4] else s_sr[4]
    bhi_r = s_sr[1] if s_sr[1] >= s_sr[5] else s_sr[5]
    blo_c = s_sr[2] if s_sr[2] <= s_sr[6] else s_sr[6]
    bhi_c = s_sr[3] if s_sr[3] >= s_sr[7] else s_sr[7]
    if s_flag[0] | s_flag[1] != 0 and bhi_r >= blo_c and (bhi_c >= blo_r):
        c1 = ld(mPar, Int64(4))
        a1 = ld(mPar, Int64(5))
        b1 = ld(mPar, Int64(6))
        m1 = ld(mPar, Int64(7))
        rc1 = Float32(1.0) / c1
        l2rc1 = cute.math.log2(rc1, approx=False)
        kpos = m1 * b1 * a1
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
                g = ld(mDg, (p64 * N64 + Int64(i)) * Int64(2 * DM) + Int64(DM) + Int64(j))
                if g != Float32(0.0):
                    dx = s_rp[0, r] - pjx
                    dy = s_rp[1, r] - pjy
                    dz = s_rp[2, r] - pjz
                    d2 = dx * dx + dy * dy + dz * dz
                    env, itm, l2x, l2i = envelope_terms(d2, rc1, l2rc1, a1, b1)
                    if cutlass.const_expr(WANT_PARAMS):
                        pa = pa + g * itm
                        pb = pb + g * (itm * l2x)
                        pc = pc + g * (env * l2i)
                    if cutlass.const_expr(WANT_GEOM):
                        gok = itm != Float32(0.0) and d2 > Float32(1e-12)
                        fac = (
                            g
                            * kpos
                            * itm
                            * cute.math.rcp(
                                d2 if d2 > Float32(1e-12) else Float32(1.0), approx=True
                            )
                        )
                        fac = fac if gok else Float32(0.0)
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
            pa = cute.arch.warp_reduction_sum(pa) * (-m1 * b1 * a1 * rc1)
            pb = cute.arch.warp_reduction_sum(pb) * (m1 * b1 * Float32(LN2))
            pc = cute.arch.warp_reduction_sum(pc) * (-m1 * Float32(LN2))
            if lane == 0:
                cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(3)), pa)
                cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(4)), pb)
                cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(5)), pc)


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
def gate_gk_request(
    mGk: cute.Tensor,
    s_gk: cute.Tensor,
    gkb0,
    jcol: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sgw,
    stg,
    lane: Int32,
):
    hl = lane >> 4
    r0 = 2 * hl + (lane >> 3 & 1)
    jb = gkb0 + Int64(jcol) * Int64(sgk_n) + Int64(hl) * Int64(sgk_h) + Int64(4 * (lane & 15))
    hstep = Int64(2) * Int64(sgk_h)
    d_ev = sgw + Int64(stg + r0 * 32 + 4 * (lane & 7 ^ r0))
    d_od = sgw + Int64(stg + r0 * 32 + 4 * (lane & 7 ^ r0 + 4))
    for cst in cutlass.range_constexpr(HL_ // 2):
        dst = (d_ev if cst % 2 == 0 else d_od) + Int64(128 * cst)
        prims.cp_async_shared_global(
            gptr(s_gk, dst, Float32, 16),
            gptr(mGk, jb + Int64(cst) * hstep, Float32, 16),
            16,
            _LCM.CG,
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
    mDgk: cute.Tensor,
    mTcnt: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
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
    NOWAIT_PRE: cutlass.Constexpr[bool] = False,
    GTRIG: cutlass.Constexpr[bool] = False,
    GTRIG_END: cutlass.Constexpr[bool] = False,
    mDnbrA: cute.Tensor = None,
    mDqZ: cute.Tensor = None,
    mDkZ: cute.Tensor = None,
    mDvZ: cute.Tensor = None,
    sdq_p: Int32 = 0,
    sdq_h: Int32 = 0,
    sdq_n: Int32 = 0,
    sdk_p: Int32 = 0,
    sdk_h: Int32 = 0,
    sdk_n: Int32 = 0,
    sdv_p: Int32 = 0,
    sdv_h: Int32 = 0,
    sdv_n: Int32 = 0,
    ZDK2: cutlass.Constexpr[bool] = False,
    COPY_ACC: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    rbx, p, ht = cute.arch.block_idx()
    hoff = 16 * ht if cutlass.const_expr(HL_ > 16) else Int32(0)
    rb = rbx // GS if cutlass.const_expr(GS > 1) else rbx
    part = rbx - rb * GS if cutlass.const_expr(GS > 1) else Int32(0)
    iz = rb * GATE_W + wi
    NRk = NR if cutlass.const_expr(RECT) else N
    smem = cutlass.utils.SmemAllocator()
    s_mono = smem.allocate_tensor(
        Float32, cute.make_layout((20, 32, GATE_W), stride=(1, 20, 640)), byte_alignment=128
    )
    if cutlass.const_expr(GZ_ALIAS):
        s_zero = cute.make_tensor(s_mono.iterator, cute.make_layout(GZ_S * GATE_W))
    else:
        s_zero = smem.allocate_tensor(Float32, cute.make_layout(GZ_S * GATE_W), byte_alignment=128)
    if tidx == 0:
        prims.st_bulk(gptr(s_zero, Int64(0), Float32, 128), GZ_S * GATE_W * 4, init_val=0)
    cute.arch.fence_view_async_shared()
    prims.barrier_cta_sync(0)
    if cutlass.const_expr(COPY_ACC):
        if iz < NRk and hoff == 0:
            zb = (Int64(p) * Int64(NRk) + Int64(iz)) * Int64(C_ * 3)
            for zq0 in cutlass.range(part * 32 + lane, C_ * 3 // 4, GS * 32 * ZCB, unroll=1):
                a4 = cute.make_rmem_tensor(cute.make_layout((4, ZCB)), Float32)
                if cutlass.const_expr(DNBR_ZERO):
                    a4.fill(0.0)
                for zu in cutlass.range_constexpr(ZCB):
                    zq = zq0 + zu * (GS * 32)
                    if cutlass.const_expr(not DNBR_ZERO):
                        if zq < C_ * 3 // 4:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mDnbrA, zb + Int64(zq) * Int64(4), Float32, 16),
                                    cute.make_layout(4),
                                ),
                                a4[None, zu],
                            )
                for zu in cutlass.range_constexpr(ZCB):
                    zq = zq0 + zu * (GS * 32)
                    if zq < C_ * 3 // 4:
                        cute.autovec_copy(
                            a4[None, zu],
                            cute.make_tensor(
                                gptr(mDnbr, zb + Int64(zq) * Int64(4), Float32, 16),
                                cute.make_layout(4),
                            ),
                        )
    if iz < NRk and lane == 0 and hoff == 0:
        if cutlass.const_expr(not RECT):
            gkz = (Int64(p) * Int64(N) + Int64(iz)) * Int64(HL_ * NB_)
            for qz in cutlass.range_constexpr(HL_ * NB_ // GZ_G):
                if cutlass.const_expr(GS == 1):
                    prims.cp_async_bulk_global_shared_cta(
                        gptr(mDgk, gkz + Int64(qz * GZ_G), Float32, 16),
                        gptr(s_zero, Int64(wi * GZ_S), Float32, 16),
                        GZ_G * 4,
                    )
                elif qz % GS == part:
                    prims.cp_async_bulk_global_shared_cta(
                        gptr(mDgk, gkz + Int64(qz * GZ_G), Float32, 16),
                        gptr(s_zero, Int64(wi * GZ_S), Float32, 16),
                        GZ_G * 4,
                    )
            if cutlass.const_expr(ZDK2):
                if part == 0:
                    for hz in cutlass.range_constexpr(H_ - HL_):
                        qzo = (
                            Int64(p) * Int64(sdq_p)
                            + Int64(HL_ + hz) * Int64(sdq_h)
                            + Int64(iz) * Int64(sdq_n)
                        )
                        prims.cp_async_bulk_global_shared_cta(
                            gptr(mDqZ, qzo, Float32, 16),
                            gptr(s_zero, Int64(wi * GZ_S), Float32, 16),
                            DH_ * 4,
                            l2_cache_hint=ZL2_HINT,
                        )
                        kzo = (
                            Int64(p) * Int64(sdk_p)
                            + Int64(HL_ + hz) * Int64(sdk_h)
                            + Int64(iz) * Int64(sdk_n)
                        )
                        vzo = (
                            Int64(p) * Int64(sdv_p)
                            + Int64(HL_ + hz) * Int64(sdv_h)
                            + Int64(iz) * Int64(sdv_n)
                        )
                        prims.cp_async_bulk_global_shared_cta(
                            gptr(mDkZ, kzo, Float32, 16),
                            gptr(s_zero, Int64(wi * GZ_S), Float32, 16),
                            DH_ * 4,
                            l2_cache_hint=ZL2_HINT,
                        )
                        prims.cp_async_bulk_global_shared_cta(
                            gptr(mDvZ, vzo, Float32, 16),
                            gptr(s_zero, Int64(wi * GZ_S), Float32, 16),
                            DH_ * 4,
                            l2_cache_hint=ZL2_HINT,
                        )
        cute.arch.cp_async_bulk_commit_group()
    if cutlass.const_expr(RECT):
        if lane == 0 and hoff == 0:
            gxz, _, _ = cute.arch.grid_dim()
            cpb = (N + gxz - 1) // gxz
            jz0 = rbx * cpb
            jz1 = jz0 + cpb
            if jz1 > N:
                jz1 = N
            for jz in cutlass.range(jz0, jz1):
                gkz = (Int64(p) * Int64(N) + Int64(jz)) * Int64(HL_ * NB_)
                for qz in cutlass.range_constexpr(HL_ * NB_ // GZ_G):
                    prims.cp_async_bulk_global_shared_cta(
                        gptr(mDgk, gkz + Int64(qz * GZ_G), Float32, 16),
                        gptr(s_zero, Int64(wi * GZ_S), Float32, 16),
                        GZ_G * 4,
                    )
            cute.arch.cp_async_bulk_commit_group()
    pre_p64 = Int64(p)
    pre_NR64 = Int64(NR) if cutlass.const_expr(RECT) else Int64(N)
    pre_ug = lane // (2 * HL_) if cutlass.const_expr(GATE_IPS > 1) else Int32(0)
    pre_hh = (
        lane - pre_ug * (2 * HL_) >> 1
        if cutlass.const_expr(GATE_IPS > 1)
        else (
            2 * ((lane & 15) >> 1) + (lane >> 4) if cutlass.const_expr(GATE_DIRECT) else lane >> 1
        )
    )
    pre_hh = pre_hh + hoff
    pre_half = lane & 1
    pre_i = rb * GATE_W + wi
    pre_hmv = Float32(0.0)
    pre_hbits = Int32(0)
    pre_gq32 = cute.make_rmem_tensor(cute.make_layout(32), Float32)
    pre_gq32.fill(0.0)
    pre_gqd = cute.make_rmem_tensor(cute.make_layout((4, 8)), Float32)
    pre_gqd.fill(0.0)
    pre_dd10 = cute.make_rmem_tensor(cute.make_layout(10), Float32)
    pre_dd10.fill(0.0)
    if cutlass.const_expr(GATE_PRE):
        if pre_i < NRk:
            pre_row = pre_p64 * pre_NR64 + Int64(pre_i)
            if lane < HL_:
                pre_hmv = ld(mHm, pre_row * Int64(H_) + Int64(lane))
            pre_hbits = cute.arch.vote_ballot_sync(pre_hmv != Float32(0.0))
            pre_live = pre_hh < HL_ and pre_hbits >> pre_hh & 1 != 0
            pre_hc = pre_hh if pre_hh < HL_ else Int32(0)
            if pre_live:
                if cutlass.const_expr(not GATE_DIRECT):
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(
                                mGq,
                                pre_p64 * Int64(sgq_p)
                                + Int64(pre_i) * Int64(sgq_n)
                                + Int64(pre_hc) * Int64(sgq_h)
                                + Int64(32 * pre_half),
                                Float32,
                                16,
                            ),
                            cute.make_layout(32),
                        ),
                        pre_gq32,
                    )
                pre_hmh = ld(mHm, pre_row * Int64(H_) + Int64(pre_hc))
                pre_ddb = (pre_row * Int64(HL_) + Int64(pre_hc)) * Int64(CD_) + Int64(10 * pre_half)
                for c in cutlass.range_constexpr(9):
                    pre_dd10[c] = ld(mDD, pre_ddb + Int64(c)) * pre_hmh
                if pre_half == 0:
                    pre_dd10[9] = ld(mDD, pre_ddb + Int64(9)) * pre_hmh
            if cutlass.const_expr(GATE_DIRECT):
                if pre_hbits != 0:
                    pre_gqb = (
                        pre_p64 * Int64(sgq_p)
                        + Int64(pre_i) * Int64(sgq_n)
                        + Int64(lane >> 4) * Int64(sgq_h)
                        + Int64(4 * (lane & 15))
                    )
                    for cq in cutlass.range_constexpr(HL_ // 2):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mGq, pre_gqb + Int64(2 * cq) * Int64(sgq_h), Float32, 16),
                                cute.make_layout(4),
                            ),
                            pre_gqd[None, cq],
                        )
    if cutlass.const_expr(not NOWAIT_PRE):
        cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(GTRIG):
        cute.arch.griddepcontrol_launch_dependents()
    if cutlass.const_expr(BT):
        if part == 0 and iz == N and hoff == 0:
            build_tiles(mAmask, mSid, mRowBits, mTT, mTTn, p, N, NW * 32)
    if cutlass.const_expr(GZ_ALIAS):
        if lane == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        prims.barrier_cta_sync(0)
    s_geo = smem.allocate_tensor(
        Float32, cute.make_layout((20, 32, GATE_W), stride=(1, 20, 640)), byte_alignment=16
    )
    s_j = smem.allocate_tensor(
        Int32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_x = smem.allocate_tensor(
        Float32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_t = smem.allocate_tensor(
        Float32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_y = smem.allocate_tensor(
        Float32, cute.make_layout((HL_, 32, GATE_W), stride=(33, 1, 33 * HL_)), byte_alignment=16
    )
    tcut = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    tcut[0] = Float32(-1.0)
    tcut[1] = Float32(0.0)
    cm_c0 = ld(mPar, Int64(0))
    cm_dl = Float32(CM_DELTA)
    cm_m = ld(mPar, Int64(3))
    _cm_hw = cm_plane_halves(mHm, NW)[1]
    cm_hp = cm_plane_halves(mHm, NW)[0]
    s_w = smem.allocate_tensor(
        Float32, cute.make_layout((HL_, 32, GATE_W), stride=(33, 1, 33 * HL_)), byte_alignment=16
    )
    s_kv = smem.allocate_tensor(
        Int32, cute.make_layout((32, GATE_W), stride=(1, 32)), byte_alignment=16
    )
    s_idx = None
    if cutlass.const_expr(GATE_IPS > 1 and GATE_GROUPS):
        s_idx = smem.allocate_tensor(
            Int32,
            cute.make_layout((32 * GATE_IPS, GATE_W), stride=(1, 32 * GATE_IPS)),
            byte_alignment=16,
        )
    if cutlass.const_expr(GATE_DIRECT):
        s_gk = s_mono
    else:
        s_gk = smem.allocate_tensor(
            Float32, cute.make_layout(GATE_ST * HL_ * 64 * GATE_W), byte_alignment=128
        )
    m = ld(mPar, Int64(3))
    KM = Int64(min(NW * 32, C_))
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    ug = lane // (2 * HL_) if cutlass.const_expr(GATE_IPS > 1) else Int32(0)
    hh = (
        lane - ug * (2 * HL_) >> 1
        if cutlass.const_expr(GATE_IPS > 1)
        else (
            2 * ((lane & 15) >> 1) + (lane >> 4) if cutlass.const_expr(GATE_DIRECT) else lane >> 1
        )
    )
    hh = hh + hoff
    half = lane & 1
    i = rb * GATE_W + wi
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        hmv = Float32(0.0)
        hbits = Int32(0)
        if cutlass.const_expr(GATE_PRE):
            hmv = pre_hmv
            hbits = pre_hbits
        else:
            if lane < HL_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
            hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
        nin = ld(mNin, row)
        ilo = Int32(0)
        if cutlass.const_expr(GS > 1):
            npr = ld(mNpair, row)
            psb = row * (Int64(min(NW * 32, C_)) + Int64(1))
            ilo = ld(mPst, psb + Int64(npr * part // GS))
            nin = ld(mPst, psb + Int64(npr * (part + 1) // GS))
        if hbits == 0:
            nin = Int32(0)
            ilo = Int32(0)
        live = hh < HL_ and hbits >> hh & 1 != 0
        wlive = live
        hc = hh if hh < HL_ else Int32(0)
        base = row * Int64(C_)
        gq32 = pre_gq32
        if cutlass.const_expr(not GATE_PRE):
            gq32 = cute.make_rmem_tensor(cute.make_layout(32), Float32)
            gq32.fill(0.0)
            if live:
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mGq,
                            p64 * Int64(sgq_p)
                            + Int64(i) * Int64(sgq_n)
                            + Int64(hc) * Int64(sgq_h)
                            + Int64(32 * half),
                            Float32,
                            16,
                        ),
                        cute.make_layout(32),
                    ),
                    gq32,
                )
        gqd = pre_gqd
        if cutlass.const_expr(not GATE_PRE):
            gqd = cute.make_rmem_tensor(cute.make_layout((4, 8)), Float32)
            gqd.fill(0.0)
        if cutlass.const_expr(GATE_DIRECT and not GATE_PRE) and hbits != 0 and nin > ilo:
            gqb = (
                p64 * Int64(sgq_p)
                + Int64(i) * Int64(sgq_n)
                + Int64(lane >> 4) * Int64(sgq_h)
                + Int64(4 * (lane & 15))
            )
            for cq in cutlass.range_constexpr(HL_ // 2):
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mGq, gqb + Int64(2 * cq) * Int64(sgq_h), Float32, 16),
                        cute.make_layout(4),
                    ),
                    gqd[None, cq],
                )
        gkl = p64 * Int64(sgk_p) + Int64(hc) * Int64(sgk_h) + Int64(32 * half)
        _wsr = ((p64 * Int64(HL_) + Int64(hc)) * NR64 + Int64(i)) * Int64(C_)
        dd10 = pre_dd10
        if cutlass.const_expr(not GATE_PRE):
            dd10 = cute.make_rmem_tensor(cute.make_layout(10), Float32)
            dd10.fill(0.0)
        if cutlass.const_expr(not GATE_PRE) and live:
            hmh = ld(mHm, row * Int64(H_) + Int64(hc))
            ddb = (row * Int64(HL_) + Int64(hc)) * Int64(CD_) + Int64(10 * half)
            for c in cutlass.range_constexpr(9):
                dd10[c] = ld(mDD, ddb + Int64(c)) * hmh
            if half == 0:
                dd10[9] = ld(mDD, ddb + Int64(9)) * hmh
        num10 = cute.make_rmem_tensor(cute.make_layout(10), Float32)
        num10.fill(0.0)
        tcut[0] = Float32(-1.0)
        tcut[1] = Float32(0.0)
        den = Float32(0.0)
        cur_k = Int32(-1)
        cur_v = Int32(0)
        carry_k = Int32(-1)
        pbr = ((p64 * Int64(HL_) + Int64(hc)) * NR64 + Int64(i)) * KM
        for m0 in cutlass.range(ilo, nin, 32):
            nb = nin - m0
            if nb > 32:
                nb = Int32(32)
            mi = m0 + lane
            if lane < nb:
                _slot, kv_, j, d, rx, ry, rz = load_rec(mIwI, mIwG, base + Int64(mi))
                env = ld(mIwE, (base + Int64(mi)) * Int64(4))
                s_x[lane, wi] = m * (Float32(1.0) - env)
                s_t[lane, wi] = cut_taper(d, cm_c0, cm_dl)[0]
                if cutlass.const_expr(DBG & 2 == 0):
                    store_geo(s_geo, wi, lane, d, rx, ry, rz, list_cutoff)
                s_j[lane, wi] = j
                s_kv[lane, wi] = kv_
                f19 = monomials(-rx, -ry, -rz, cubic)
                m20 = cute.make_rmem_tensor(cute.make_layout(20), Float32)
                for c in cutlass.range_constexpr(NCHAN):
                    m20[c] = f19[c]
                m20[NCHAN] = Float32(0.0)
                cute.autovec_copy(
                    m20,
                    cute.make_tensor(
                        gptr(s_mono, Int64(wi * 640 + lane * 20), Float32, 16), cute.make_layout(20)
                    ),
                )
            cute.arch.sync_warp()
            if cutlass.const_expr(COUNT_COLS) and hoff == 0:
                ktc = s_kv[lane, wi] & Int32((1 << 30) - 1) if lane < nb else carry_k
                prev = cute.arch.shuffle_sync_up(ktc, offset=1)
                if lane == 0:
                    prev = carry_k
                if lane < nb and ktc != prev:
                    cb = p64 * (N64 + Int64(1))
                    cute.arch.atomic_add(mTcnt.iterator + cb + Int64(s_j[lane, wi]), Int32(1))
                carry_k = cute.arch.shuffle_sync(ktc, nb - 1)
            if cutlass.const_expr(GATE_IPS > 1 and GATE_GROUPS):
                kim = s_kv[lane, wi] & Int32((1 << 30) - 1)
                gim = kim & Int32(GATE_IPS - 1)
                ltm = ~(Int32(-1) << lane)
                mycnt = Int32(0)
                nst = Int32(0)
                for u in cutlass.range_constexpr(GATE_IPS):
                    mu = cute.arch.vote_ballot_sync(lane < nb and gim == u)
                    if lane < nb and gim == u:
                        s_idx[u * 32 + cute.arch.popc(mu & ltm), wi] = lane
                    cu = cute.arch.popc(mu)
                    if ug == u:
                        mycnt = cu
                    nst = nst if nst >= cu else cu
                cute.arch.sync_warp()
                NBUF = GPF + 1
                g2 = cute.make_rmem_tensor(cute.make_layout((32, NBUF)), Float32)
                if live:
                    for pf in cutlass.range_constexpr(GPF):
                        if pf < mycnt:
                            tp = s_idx[ug * 32 + pf, wi]
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mGk, gkl + Int64(s_j[tp, wi]) * Int64(sgk_n), Float32, 16),
                                    cute.make_layout(32),
                                ),
                                g2[None, pf],
                            )
                for k0 in cutlass.range(0, nst, NBUF):
                    for u in cutlass.range_constexpr(NBUF):
                        kk = k0 + u
                        kn = kk + GPF
                        if kn < mycnt and live:
                            tn = s_idx[ug * 32 + kn, wi]
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mGk, gkl + Int64(s_j[tn, wi]) * Int64(sgk_n), Float32, 16),
                                    cute.make_layout(32),
                                ),
                                g2[None, (u + GPF) % NBUF],
                            )
                        gv = kk < mycnt
                        tt = Int32(0)
                        if gv:
                            tt = s_idx[ug * 32 + kk, wi]
                        y16 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_geo, Int64(wi * 640 + tt * 20), Float32, 16),
                                cute.make_layout(16),
                            ),
                            y16,
                        )
                        sh0 = s_geo[16 + 2 * half, tt, wi]
                        sh1 = s_geo[17 + 2 * half, tt, wi]
                        acc0 = (Float32(0.0), Float32(0.0))
                        acc1 = (Float32(0.0), Float32(0.0))
                        for m2 in cutlass.range_constexpr(8):
                            a = 2 * m2
                            y2 = (y16[a], y16[a + 1])
                            qy0 = cute.arch.mul_packed_f32x2((gq32[a], gq32[a + 1]), y2)
                            qy1 = cute.arch.mul_packed_f32x2((gq32[16 + a], gq32[17 + a]), y2)
                            acc0 = cute.arch.fma_packed_f32x2(qy0, (g2[a, u], g2[a + 1, u]), acc0)
                            acc1 = cute.arch.fma_packed_f32x2(
                                qy1, (g2[16 + a, u], g2[17 + a, u]), acc1
                            )
                        sv = (acc0[0] + acc0[1]) * sh0 + (acc1[0] + acc1[1]) * sh1
                        sv = sv + cute.arch.shuffle_sync_bfly(sv, 1)
                        sc = gate_soft(sv)
                        w = cute.math.exp2(
                            (s_x[tt, wi] + sc) * Float32(LOG2E), approx=True, ftz=True
                        )
                        w = cute.math.exp2(
                            (s_x[tt, wi] + s_t[tt, wi] * sc) * Float32(LOG2E), approx=True, ftz=True
                        )
                        cm_sc = sc
                        if gv and half == 0 and live:
                            s_w[hh, tt, wi] = (
                                w if sv <= Float32(_GC_A) and sv >= Float32(-_GC_A) else -w
                            )
                            s_y[hh, tt, wi] = cm_sc
                        kvt = s_kv[tt, wi]
                        kt = kvt & Int32((1 << 30) - 1)
                        newp = gv and kt != cur_k
                        clos = newp and cur_k >= 0
                        wst = live and clos
                        if cute.arch.vote_ballot_sync(clos) != 0:
                            pair_finalize_cm(
                                mPrec,
                                pbr,
                                cur_k,
                                cur_v,
                                den,
                                num10,
                                dd10,
                                half,
                                wst,
                                tcut,
                                cm_m,
                                cm_hp,
                            )
                        if newp:
                            cur_k = kt
                            cur_v = kvt >> 30 & Int32(1)
                            den = Float32(0.0)
                            num10.fill(0.0)
                            tcut[0] = Float32(-1.0)
                            tcut[1] = Float32(0.0)
                        mo = cute.make_rmem_tensor(cute.make_layout(10), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_mono, Int64(wi * 640 + tt * 20 + 10 * half), Float32, 8),
                                cute.make_layout(10),
                            ),
                            mo,
                        )
                        wl = w if live and gv else Float32(0.0)
                        den = den + wl
                        cm_ti = s_t[tt, wi]
                        if gv and cm_ti > tcut[0]:
                            tcut[0] = cm_ti
                            tcut[1] = Float32(1.0)
                        elif gv and cm_ti == tcut[0]:
                            tcut[1] = tcut[1] + Float32(1.0)
                        for c2 in cutlass.range_constexpr(5):
                            nv = cute.arch.fma_packed_f32x2(
                                (wl, wl),
                                (mo[2 * c2], mo[2 * c2 + 1]),
                                (num10[2 * c2], num10[2 * c2 + 1]),
                            )
                            num10[2 * c2] = nv[0]
                            num10[2 * c2 + 1] = nv[1]
            elif cutlass.const_expr(GATE_DIRECT and DBG & 1 == 0):
                hs_d = lane >> 4
                c4_d = lane & 15
                gkd = cute.make_rmem_tensor(cute.make_layout((4, 8)), Float32)
                gkd.fill(0.0)
                gkb0 = p64 * Int64(sgk_p) + Int64(hs_d) * Int64(sgk_h) + Int64(4 * c4_d)
                if nb > 0:
                    gbp = gkb0 + Int64(s_j[0, wi]) * Int64(sgk_n)
                    for cq in cutlass.range_constexpr(HL_ // 2):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mGk, gbp + Int64(2 * cq) * Int64(sgk_h), Float32, 16),
                                cute.make_layout(4),
                            ),
                            gkd[None, cq],
                        )
                for t0 in cutlass.range(0, nb, 1, unroll=GATE_UNROLL):
                    for u in cutlass.range_constexpr(1):
                        t = t0 + u
                        tt = t if t < nb else Int32(0)
                        y4 = load_y4(s_geo, wi, tt, 4 * (c4_d & 3))
                        shv = s_geo[16 + (c4_d >> 2), tt, wi]
                        pv = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        pv.fill(0.0)
                        for cq in cutlass.range_constexpr(HL_ // 2):
                            qy0 = cute.arch.mul_packed_f32x2(
                                (gqd[0, cq], gqd[1, cq]), (y4[0], y4[1])
                            )
                            qy1 = cute.arch.mul_packed_f32x2(
                                (gqd[2, cq], gqd[3, cq]), (y4[2], y4[3])
                            )
                            a2 = cute.arch.mul_packed_f32x2(qy0, (gkd[0, cq], gkd[1, cq]))
                            a2 = cute.arch.fma_packed_f32x2(qy1, (gkd[2, cq], gkd[3, cq]), a2)
                            pv[cq] = (a2[0] + a2[1]) * shv
                        if t + 1 < nb:
                            jn = s_j[t + 1, wi]
                            if jn != s_j[tt, wi]:
                                gbn = gkb0 + Int64(jn) * Int64(sgk_n)
                                for cq in cutlass.range_constexpr(HL_ // 2):
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(
                                                mGk, gbn + Int64(2 * cq) * Int64(sgk_h), Float32, 16
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        gkd[None, cq],
                                    )
                        sv = tr_reduce_h16(pv, lane)
                        sc = gate_soft(sv)
                        w = cute.math.exp2(
                            (s_x[tt, wi] + s_t[tt, wi] * sc) * Float32(LOG2E), approx=True, ftz=True
                        )
                        cm_sc = sc
                        if t < nb and half == 0 and live:
                            s_w[hh, tt, wi] = (
                                w if sv <= Float32(_GC_A) and sv >= Float32(-_GC_A) else -w
                            )
                            s_y[hh, tt, wi] = cm_sc
                        if t < nb:
                            kvt = s_kv[tt, wi]
                            kt = kvt & Int32((1 << 30) - 1)
                            if kt != cur_k:
                                if cur_k >= 0:
                                    pair_finalize_cm(
                                        mPrec,
                                        pbr,
                                        cur_k,
                                        cur_v,
                                        den,
                                        num10,
                                        dd10,
                                        half,
                                        live,
                                        tcut,
                                        cm_m,
                                        cm_hp,
                                    )
                                cur_k = kt
                                cur_v = kvt >> 30 & Int32(1)
                                den = Float32(0.0)
                                num10.fill(0.0)
                                tcut[0] = Float32(-1.0)
                                tcut[1] = Float32(0.0)
                            mo = cute.make_rmem_tensor(cute.make_layout(10), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(s_mono, Int64(wi * 640 + tt * 20 + 10 * half), Float32, 8),
                                    cute.make_layout(10),
                                ),
                                mo,
                            )
                            wl = w if live else Float32(0.0)
                            den = den + wl
                            cm_ti = s_t[tt, wi]
                            if cm_ti > tcut[0]:
                                tcut[0] = cm_ti
                                tcut[1] = Float32(1.0)
                            elif cm_ti == tcut[0]:
                                tcut[1] = tcut[1] + Float32(1.0)
                            for c2 in cutlass.range_constexpr(5):
                                nv = cute.arch.fma_packed_f32x2(
                                    (wl, wl),
                                    (mo[2 * c2], mo[2 * c2 + 1]),
                                    (num10[2 * c2], num10[2 * c2 + 1]),
                                )
                                num10[2 * c2] = nv[0]
                                num10[2 * c2 + 1] = nv[1]
            elif cutlass.const_expr(DBG & 1 == 0):
                NBUF = GPF + 1
                g2 = cute.make_rmem_tensor(cute.make_layout((32, NBUF)), Float32)
                if cutlass.const_expr(GPF > 0):
                    if live:
                        for pf in cutlass.range_constexpr(GPF):
                            if pf < nb:
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(
                                            mGk,
                                            gkl + Int64(s_j[pf, wi]) * Int64(sgk_n),
                                            Float32,
                                            16,
                                        ),
                                        cute.make_layout(32),
                                    ),
                                    g2[None, pf],
                                )
                gkb0 = p64 * Int64(sgk_p)
                sgw = Int64(wi * (GATE_ST * HL_ * 64))
                if cutlass.const_expr(GPF == 0):
                    for ps in cutlass.range_constexpr(GATE_ST - 1):
                        if ps < nb:
                            gate_gk_request(
                                mGk,
                                s_gk,
                                gkb0,
                                s_j[ps, wi],
                                sgk_n,
                                sgk_h,
                                sgw,
                                ps * (HL_ * 64),
                                lane,
                            )
                        prims.cp_async_commit_group()
                for t0 in cutlass.range(0, nb, NBUF, unroll=GATE_UNROLL):
                    for u in cutlass.range_constexpr(NBUF):
                        t = t0 + u
                        tn = t + GPF
                        if cutlass.const_expr(GPF == 0):
                            if t < nb:
                                cute.arch.sync_warp()
                                if t + (GATE_ST - 1) < nb:
                                    gate_gk_request(
                                        mGk,
                                        s_gk,
                                        gkb0,
                                        s_j[t + (GATE_ST - 1), wi],
                                        sgk_n,
                                        sgk_h,
                                        sgw,
                                        ((t + (GATE_ST - 1)) % GATE_ST) * (HL_ * 64),
                                        lane,
                                    )
                                prims.cp_async_commit_group()
                                prims.cp_async_wait_group(GATE_ST - 1)
                                cute.arch.sync_warp()
                                stg = (t % GATE_ST) * (HL_ * 64)
                                if live:
                                    for q_ in cutlass.range_constexpr(8):
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(
                                                    s_gk,
                                                    sgw
                                                    + Int64(
                                                        stg
                                                        + (lane + 2 * hoff) * 32
                                                        + 4 * (q_ ^ lane & 7)
                                                    ),
                                                    Float32,
                                                    16,
                                                ),
                                                cute.make_layout(4),
                                            ),
                                            cute.make_tensor(
                                                g2.iterator + 4 * q_, cute.make_layout(4)
                                            ),
                                        )
                        elif tn < nb and live:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mGk, gkl + Int64(s_j[tn, wi]) * Int64(sgk_n), Float32, 16),
                                    cute.make_layout(32),
                                ),
                                g2[None, (u + GPF) % NBUF],
                            )
                        tt = t if t < nb else Int32(0)
                        y16 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_geo, Int64(wi * 640 + tt * 20), Float32, 16),
                                cute.make_layout(16),
                            ),
                            y16,
                        )
                        sh0 = s_geo[16 + 2 * half, tt, wi]
                        sh1 = s_geo[17 + 2 * half, tt, wi]
                        acc0 = (Float32(0.0), Float32(0.0))
                        acc1 = (Float32(0.0), Float32(0.0))
                        for m2 in cutlass.range_constexpr(8):
                            a = 2 * m2
                            y2 = (y16[a], y16[a + 1])
                            qy0 = cute.arch.mul_packed_f32x2((gq32[a], gq32[a + 1]), y2)
                            qy1 = cute.arch.mul_packed_f32x2((gq32[16 + a], gq32[17 + a]), y2)
                            acc0 = cute.arch.fma_packed_f32x2(qy0, (g2[a, u], g2[a + 1, u]), acc0)
                            acc1 = cute.arch.fma_packed_f32x2(
                                qy1, (g2[16 + a, u], g2[17 + a, u]), acc1
                            )
                        sv = (acc0[0] + acc0[1]) * sh0 + (acc1[0] + acc1[1]) * sh1
                        sv = sv + cute.arch.shuffle_sync_bfly(sv, 1)
                        sc = gate_soft(sv)
                        w = cute.math.exp2(
                            (s_x[tt, wi] + sc) * Float32(LOG2E), approx=True, ftz=True
                        )
                        w = cute.math.exp2(
                            (s_x[tt, wi] + s_t[tt, wi] * sc) * Float32(LOG2E), approx=True, ftz=True
                        )
                        cm_sc = sc
                        if t < nb and half == 0 and live:
                            s_w[hh, tt, wi] = (
                                w if sv <= Float32(_GC_A) and sv >= Float32(-_GC_A) else -w
                            )
                            s_y[hh, tt, wi] = cm_sc
                        if t < nb:
                            kvt = s_kv[tt, wi]
                            kt = kvt & Int32((1 << 30) - 1)
                            if kt != cur_k:
                                if cur_k >= 0:
                                    pair_finalize_cm(
                                        mPrec,
                                        pbr,
                                        cur_k,
                                        cur_v,
                                        den,
                                        num10,
                                        dd10,
                                        half,
                                        live,
                                        tcut,
                                        cm_m,
                                        cm_hp,
                                    )
                                cur_k = kt
                                cur_v = kvt >> 30 & Int32(1)
                                den = Float32(0.0)
                                num10.fill(0.0)
                                tcut[0] = Float32(-1.0)
                                tcut[1] = Float32(0.0)
                            mo = cute.make_rmem_tensor(cute.make_layout(10), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(s_mono, Int64(wi * 640 + tt * 20 + 10 * half), Float32, 8),
                                    cute.make_layout(10),
                                ),
                                mo,
                            )
                            wl = w if live else Float32(0.0)
                            den = den + wl
                            cm_ti = s_t[tt, wi]
                            if cm_ti > tcut[0]:
                                tcut[0] = cm_ti
                                tcut[1] = Float32(1.0)
                            elif cm_ti == tcut[0]:
                                tcut[1] = tcut[1] + Float32(1.0)
                            for c2 in cutlass.range_constexpr(5):
                                nv = cute.arch.fma_packed_f32x2(
                                    (wl, wl),
                                    (mo[2 * c2], mo[2 * c2 + 1]),
                                    (num10[2 * c2], num10[2 * c2 + 1]),
                                )
                                num10[2 * c2] = nv[0]
                                num10[2 * c2 + 1] = nv[1]
            cute.arch.sync_warp()
            if lane < nb:
                for hq in cutlass.range_constexpr(HL_):
                    if hbits >> hq & 1 != 0 and (HL_ <= 16 or (hq >= hoff and hq < hoff + 16)):
                        wy2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        wy2[0] = s_w[hq, lane, wi]
                        wy2[1] = s_y[hq, lane, wi]
                        cute.autovec_copy(
                            wy2,
                            cute.make_tensor(
                                gptr(
                                    mWst,
                                    (
                                        ((p64 * Int64(HL_) + Int64(hq)) * NR64 + Int64(i))
                                        * Int64(C_)
                                        + Int64(m0 + lane)
                                    )
                                    * Int64(2),
                                    Float32,
                                    8,
                                ),
                                cute.make_layout(2),
                            ),
                        )
            cute.arch.sync_warp()
        if cutlass.const_expr(GATE_IPS > 1 and GATE_GROUPS):
            wfin = live and cur_k >= 0
            pair_finalize_cm(
                mPrec, pbr, cur_k, cur_v, den, num10, dd10, half, wfin, tcut, cm_m, cm_hp
            )
        elif cur_k >= 0:
            pair_finalize_cm(
                mPrec, pbr, cur_k, cur_v, den, num10, dd10, half, wlive, tcut, cm_m, cm_hp
            )
    if lane == 0:
        cute.arch.cp_async_bulk_wait_group(0, read=True)
    if cutlass.const_expr(GTRIG_END):
        cute.arch.cp_async_bulk_wait_group(0, read=False)
        cute.arch.fence_acq_rel_gpu()
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def pair_finalize_cm(
    mPrec: cute.Tensor,
    pbr,
    k: Int32,
    valid: Int32,
    den: Float32,
    num10: cute.Tensor,
    dd10: cute.Tensor,
    half: Int32,
    live,
    tcut: cute.Tensor,
    m: Float32,
    hp,
):
    dsafe = den if den > Float32(0.0) else Float32(1.0)
    l2d = cute.math.log2(den, approx=True)
    rden = cute.math.rcp(dsafe, approx=True)
    er = Float32(0.0)
    for c in cutlass.range_constexpr(10):
        g = num10[c] * rden
        er = er + dd10[c] * g
    er = er + cute.arch.shuffle_sync_bfly(er, 1)
    if half == 0 and live:
        r4 = (pbr + Int64(k)) * Int64(4)
        rr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rr4[0] = cute.arch.fmax(l2d, m * Float32(LOG2E))
        rr4[1] = er if valid != 0 else Float32(0.0)
        rr4[2] = er
        rr4[3] = rden if valid != 0 else -rden
        cute.autovec_copy(rr4, cute.make_tensor(gptr(mPrec, r4, Float32, 16), cute.make_layout(4)))
        t2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        t2[0] = tcut[0]
        t2[1] = tcut[1]
        cute.autovec_copy(
            t2, cute.make_tensor(gptr(mPrec, hp + r4, Float32, 8), cute.make_layout(2))
        )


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
    invd = cute.math.rcp(d if d > Float32(1e-06) else Float32(1e-06), approx=True)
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
def load_f8_into(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(
        cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)),
        cute.make_tensor(frag.iterator, cute.make_layout(4)),
    )
    cute.autovec_copy(
        cute.make_tensor(gptr(t, off + Int64(32), Float32, 16), cute.make_layout(4)),
        cute.make_tensor(frag.iterator + 4, cute.make_layout(4)),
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
    if idx < nin:
        slot, kv, j, d, rx, ry, rz = load_rec(mIwI, mIwG, base + Int64(idx))
        re = load_geo4(mIwE, base + Int64(idx))
        edc = re[1]
        eda = re[2]
        edb = re[3]
        ws = ld(mWst, (wsb + Int64(idx)) * Int64(2))
    return (slot, kv, j, d, rx, ry, rz, edc, eda, edb, ws)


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
    mDpar64: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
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
    LBWK: cutlass.Constexpr[int] = 4,
    LBH: cutlass.Constexpr[int] = 1,
    ATOMIC_ACC: cutlass.Constexpr[bool] = False,
    SRING_REUSE: cutlass.Constexpr[bool] = False,
):
    bx, p, hz = cute.arch.block_idx()
    if cutlass.const_expr(NOWAIT):
        cute.arch.griddepcontrol_launch_dependents()
    else:
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    if bx < NLB:
        if cutlass.const_expr(WANT_GEOM and (NW <= NWT or HL_ >= LB_RING_LARGE_HL)):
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
                mDpar64,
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
                (LB_SRING and NOWAIT if cutlass.const_expr(NW <= NWT) else LB_RING_BIG)
                and LBH == 1,
                LIST_ONLY,
                LBWK,
                LBH,
                hz,
                ATOMIC_ACC,
                SRING_REUSE,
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
                mDpar64,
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
                mDpar64,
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
    elif cutlass.const_expr(not NOWAIT):
        NHC = HL_
        ndq = (
            cute.ceil_div(NHC * N, DQ_ROWS)
            if cutlass.const_expr(NW > RUN_NW and (not DQ_DIRECT))
            else Int32(0)
        )
        bq = bx - NLB
        if hz != 0:
            bq = Int32(1 << 30)
        if bq < ndq:
            if cutlass.const_expr(WANT_GEOM):
                dq_cast_body_128(mDqw, mDq, mHm, N, sdq_p, sdq_h, sdq_n, bq, p, NHC)
            else:
                dq_cast_body(mDqw, mDq, mHm, N, sdq_p, sdq_h, sdq_n, bq, p, NHC)
        elif cutlass.const_expr(NW <= NWT and WANT_GEOM):
            ntl = cute.ceil_div(N, TILE)
            bd = bq - ndq
            if bd < Int32(1 << 29):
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
                    min(NW * 32, C_),
                    bd // ntl,
                    bd - bd // ntl * ntl,
                    p,
                    128 if cutlass.const_expr(WANT_GEOM) else NTHR,
                    WANT_GEOM,
                    WANT_PARAMS,
                )
    if cutlass.const_expr(NOWAIT):
        if bx == NLB - 1 and p == 0 and hz == 0:
            cute.arch.griddepcontrol_wait()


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
    N: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    p: Int32,
    rb: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    LBS: cutlass.Constexpr[int] = 1,
    NR: Int32 = 0,
    row0: Int32 = 0,
    RECT: cutlass.Constexpr[bool] = False,
    SRING: cutlass.Constexpr[bool] = False,
    PF0: cutlass.Constexpr[bool] = False,
    LBWp: cutlass.Constexpr[int] = 4,
    LBH: cutlass.Constexpr[int] = 1,
    hz: Int32 = 0,
    ATOMIC_ACC: cutlass.Constexpr[bool] = False,
    SRING_REUSE: cutlass.Constexpr[bool] = False,
):
    LBPF = (
        0
        if cutlass.const_expr(SRING or PF0)
        else (LB_PF if cutlass.const_expr(LBH == 1) else LBH_PF)
    )
    HPLh = LB_HPL // LBH
    NHG = 2 * HPLh
    LBHG = math.gcd(min(LB_HG8 if cutlass.const_expr(LBWp >= 8) else LB_HG, NHG), NHG)
    assert NHG % LBHG == 0 and LB_HPL % LBH == 0 and not (SRING and LBH > 1)  # noqa: S101
    hzh = hz * Int32(NHG)
    hzp = hz * Int32(HPLh)
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    LBW = LBWp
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
    s_c = s_dp
    if cutlass.const_expr(WANT_GEOM):
        s_c = smem.allocate_tensor(
            Float32,
            cute.make_layout((NB_, 32, LBW), stride=(1, SC_RS2, SC_RS2 * 32)),
            byte_alignment=16,
        )
    s_gqred = s_c
    if cutlass.const_expr(LBS > 1 and 4 * HPLh > 32):
        assert 32 * (4 * HPLh) <= NB_ * 32  # noqa: S101
        s_gqred = cute.make_tensor(
            s_c.iterator, cute.make_layout((32, 4 * HPLh, LBW), stride=(1, 32, SC_RS2 * 32))
        )
    m = ld(mPar, Int64(3))
    c0 = ld(mPar, Int64(0))
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    NRk = NR if cutlass.const_expr(RECT) else N
    KM = Int64(min(NW * 32, C_))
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
            Float32, cute.make_layout((2 * LB_HPL * 32 * 4 * LBW,)), byte_alignment=128
        )
    gs_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), Float32, num_bits_per_copy=128
    )
    gq24 = cute.make_rmem_tensor(cute.make_layout(4 * HPLh), Float32)
    gq24.fill(0.0)
    dgq24 = cute.make_rmem_tensor(cute.make_layout(4 * HPLh), Float32)
    dgq24.fill(0.0)
    dp0 = Float32(0.0)
    dp1 = Float32(0.0)
    dp2 = Float32(0.0)
    fpar = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    fpar.fill(0.0)
    cm_tt = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cm_ext = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    cm_m = m
    cm_dl = Float32(CM_DELTA)
    _cm_hw = cm_plane_halves(mHm, NW)[1]
    cm_hp = cm_plane_halves(mHm, NW)[0]
    cm_c0 = c0
    cm_T = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cm_prec = mPrec
    i = rb * (LBW // LBS) + wi // LBS
    part = wi % LBS
    if i < NRk:
        row = p64 * NR64 + Int64(i)
        nin = ld(mNin, row)
        hmv = Float32(0.0)
        t = Int32(0)
        if cutlass.const_expr(HL_ <= 4):
            if nin > 0 and lane < HL_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
            hbits = cute.arch.vote_ballot_sync(lane < HL_ and hmv != Float32(0.0))
            if hbits != 0:
                for t0 in cutlass.range_constexpr(0, HL_ * 20, 32):
                    t = t0 + lane
                    hh = t // 20
                    c_ = t - hh * 20
                    hm_ = cute.arch.shuffle_sync(hmv, hh if hh < HL_ else Int32(0))
                    if t < HL_ * 20:
                        v_ = Float32(0.0)
                        if c_ < NCHAN:
                            v_ = (
                                ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(c_))
                                * hm_
                            )
                        s_dd[c_, hh, wi] = v_
                cute.arch.sync_warp()
        else:
            rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
            am = ld(mAmask, rowc)
            sd = ld(mSid, rowc)
            if lane < HL_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
            hbits = cute.arch.vote_ballot_sync(lane < HL_ and hmv != Float32(0.0))
            if am == 0 or sd < 0 or nin <= 0:
                hbits = Int32(0)
            if hbits != 0:
                for t0 in cutlass.range_constexpr(0, HL_ * 20, 32):
                    t = t0 + lane
                    hh = t // 20
                    c_ = t - hh * 20
                    hm_ = cute.arch.shuffle_sync(hmv, hh if hh < HL_ else Int32(0))
                    if t < HL_ * 20:
                        v_ = Float32(0.0)
                        if c_ < NCHAN:
                            v_ = (
                                ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(c_))
                                * hm_
                            )
                        s_dd[c_, hh, wi] = v_
                cute.arch.sync_warp()
        nend = nin if hbits != 0 else Int32(0)
        ilo = Int32(0)
        if cutlass.const_expr(LBS > 1):
            ilo = nend * part // LBS
            nend = nend * (part + 1) // LBS
        base = row * Int64(C_)
        prw = (p64 * Int64(HL_) * NR64 + Int64(i)) * KM
        wsw = (p64 * Int64(HL_) * NR64 + Int64(i)) * Int64(C_)
        prB = gbase(mPrec, prw * Int64(4), Float32)
        hsP = NR64 * KM * Int64(16)
        gkp = p64 * Int64(sgk_p) + Int64(hsel) * Int64(sgk_h) + Int64(4 * c4)
        gkpB = gbase(mGk, gkp, Float32)
        gkn4 = sgk_n * Int32(4)
        gkh8 = Int64(8) * Int64(sgk_h)
        dkp = p64 * N64 * Int64(HL_ * NB_) + Int64(hsel * NB_ + 4 * c4)
        gqr = (
            p64 * Int64(sgq_p)
            + Int64(i) * Int64(sgq_n)
            + Int64(hsel) * Int64(sgq_h)
            + Int64(4 * c4)
        )
        if nend > ilo:
            for k in cutlass.range_constexpr(HPLh):
                f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mGq, gqr + Int64(2 * (hzp + k)) * Int64(sgq_h), Float32, 16),
                        cute.make_layout(4),
                    ),
                    f4,
                )
                for c in cutlass.range_constexpr(4):
                    gq24[4 * k + c] = f4[c]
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
            pa0 = Float32(0.0)
            pa1 = Float32(0.0)
            pa2 = Float32(0.0)
            if inb:
                slot, kv, j, d, rx, ry, rz = load_rec(mIwI, mIwG, base + Int64(m0 + lane))
                re = load_geo4(mIwE, base + Int64(m0 + lane))
                edc = re[1]
                eda = re[2]
                edb = re[3]
                if cutlass.const_expr(WANT_GEOM and LBH == 1 and not DNBR_ZERO and not ATOMIC_ACC):
                    dpa = (base + Int64(slot)) * Int64(3)
                    pa0 = ld(mDnbr, dpa)
                    pa1 = ld(mDnbr, dpa + Int64(1))
                    pa2 = ld(mDnbr, dpa + Int64(2))
                store_geo(s_geo, wi, lane, d, rx, ry, rz, list_cutoff)
            cm_tt[0], cm_tt[1] = cut_taper(d, cm_c0, cm_dl)
            cm_em = cute.math.exp2(cm_m * Float32(LOG2E))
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
                cm_T[1] = cute.math.rcp(ld(mPrec, cm_q0 + Int64(1)), approx=True)
            cm_pb = cm_hp + (prw + kq) * Int64(4) + Int64(2)
            cm_hs = NR64 * KM * Int64(4)
            f19 = monomials(-rx, -ry, -rz, cubic)
            sds = Float32(0.0)
            ddg = cute.make_rmem_tensor(cute.make_layout(NCHAN), Float32)
            ddg.fill(0.0)
            rkB = prB + kq * Int64(16)
            for hg in cutlass.range_constexpr(NHG // LBHG):
                prg = cute.make_rmem_tensor(cute.make_layout((4, LBHG)), Float32)
                prg.fill(0.0)
                wsg = cute.make_rmem_tensor(cute.make_layout(LBHG), Float32)
                wsg.fill(0.0)
                cm_yq = cute.make_rmem_tensor(cute.make_layout(LBHG), Float32)
                cm_yq.fill(0.0)
                cm_xq = cute.make_rmem_tensor(cute.make_layout(LBHG), Float32)
                cm_xq.fill(0.0)
                for hq in cutlass.range_constexpr(LBHG):
                    h = (LBHG * hg + hq) if cutlass.const_expr(LBH == 1) else hzh + (LBHG * hg + hq)
                    if hbits >> h & 1 != 0:
                        if valid:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        Float32,
                                        rkB + Int64(h) * hsP,
                                        mPrec.memspace,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(4),
                                ),
                                prg[None, hq],
                            )
                            if cm_tt[1] != Float32(0.0):
                                cm_xq[hq] = ld(cm_prec, cm_pb + Int64(h) * cm_hs)
                        if inb:
                            wy = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(
                                        mWst,
                                        (wsw + Int64(h) * NR64 * Int64(C_) + Int64(m0 + lane))
                                        * Int64(2),
                                        Float32,
                                        8,
                                    ),
                                    cute.make_layout(2),
                                ),
                                wy,
                            )
                            wsg[hq] = wy[0]
                            cm_yq[hq] = wy[1]
                for hq in cutlass.range_constexpr(LBHG):
                    h = (LBHG * hg + hq) if cutlass.const_expr(LBH == 1) else hzh + (LBHG * hg + hq)
                    tv = Float32(0.0)
                    if hbits >> h & 1 != 0:
                        if valid:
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
                            ds = wr * (prg[1, hq] + prg[0, hq] * (F - prg[2, hq]))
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
                                cm_ext[0] = cm_ext[0] + prg[1, hq] * cm_xq[hq] * cm_T[1]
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
                invde = cute.math.rcp(d, approx=True)
                ef = sds * m * c0 * edc * (invde * invde)
                ef = ef + cm_tt[1] * cm_ext[0] * invde
                if cutlass.const_expr(WANT_PARAMS):
                    fpar[0] = fpar[0] - cm_tt[1] * cm_ext[0]
                mgx, mgy, mgz = mono_grad_dot(ddg, -rx, -ry, -rz, cubic)
                gbx = ef * rx + mgx
                gby = ef * ry + mgy
                gbz = ef * rz + mgz
            cute.arch.sync_warp()
            NBUF = LBPF + 1
            g6 = cute.make_rmem_tensor(cute.make_layout((4, HPLh, NBUF)), Float32)
            gkpH = gkpB + Int64(hzp) * gkh8
            if cutlass.const_expr(SRING and LBPF == 0):
                jq = cute.arch.shuffle_sync(j, 0)
                for k in cutlass.range_constexpr(LB_HPL):
                    cute.copy(
                        gs_atom,
                        cute.make_tensor(
                            gptr(
                                mGk,
                                gkp + Int64(jq) * Int64(sgk_n) + Int64(2 * k) * Int64(sgk_h),
                                Float32,
                                16,
                            ),
                            cute.make_layout(4),
                        ),
                        cute.make_tensor(
                            gptr(s_gs, Int64((wi * 2 * LB_HPL + k) * 128 + lane * 4), Float32, 16),
                            cute.make_layout(4),
                        ),
                    )
                cute.arch.cp_async_commit_group()
            for pf in cutlass.range_constexpr(LBPF):
                jp = cute.arch.shuffle_sync(j, pf)
                if pf < nb:
                    for k in cutlass.range_constexpr(HPLh):
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.make_ptr(
                                    Float32,
                                    gkpH + Int64(jp) * Int64(gkn4) + Int64(k) * gkh8,
                                    mGk.memspace,
                                    assumed_align=16,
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
                        for k in cutlass.range_constexpr(HPLh):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(
                                        Float32,
                                        gkpH + Int64(jn) * Int64(gkn4) + Int64(k) * gkh8,
                                        mGk.memspace,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(4),
                                ),
                                g6[None, k, (u + LBPF) % NBUF],
                            )
                    if cutlass.const_expr(SRING and LBPF == 0):
                        t1 = t + 1
                        j1 = cute.arch.shuffle_sync(j, t1 & 31)
                        if cutlass.const_expr(SRING_REUSE):
                            if t1 < nb and j1 != cute.arch.shuffle_sync(j, t & 31):
                                for k in cutlass.range_constexpr(LB_HPL):
                                    cute.copy(
                                        gs_atom,
                                        cute.make_tensor(
                                            gptr(
                                                mGk,
                                                gkp
                                                + Int64(j1) * Int64(sgk_n)
                                                + Int64(2 * k) * Int64(sgk_h),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        cute.make_tensor(
                                            gptr(
                                                s_gs,
                                                Int64(
                                                    ((wi * 2 + (t1 & 1)) * LB_HPL + k) * 128
                                                    + lane * 4
                                                ),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                    )
                        else:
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
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        cute.make_tensor(
                                            gptr(
                                                s_gs,
                                                Int64(
                                                    ((wi * 2 + (t1 & 1)) * LB_HPL + k) * 128
                                                    + lane * 4
                                                ),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                    )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                        if cutlass.const_expr(SRING_REUSE):
                            same_gk = t > 0 and cute.arch.shuffle_sync(
                                j, t & 31
                            ) == cute.arch.shuffle_sync(j, (t - 1) & 31)
                            if t < nb and not same_gk:
                                for k in cutlass.range_constexpr(LB_HPL):
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(
                                                s_gs,
                                                Int64(
                                                    ((wi * 2 + (t & 1)) * LB_HPL + k) * 128
                                                    + lane * 4
                                                ),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        g6[None, k, u],
                                    )
                        else:
                            if t < nb:
                                for k in cutlass.range_constexpr(LB_HPL):
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(
                                                s_gs,
                                                Int64(
                                                    ((wi * 2 + (t & 1)) * LB_HPL + k) * 128
                                                    + lane * 4
                                                ),
                                                Float32,
                                                16,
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
                        for k in cutlass.range_constexpr(HPLh):
                            tv = (
                                s_t[t * ST_RS + 2 * (hzp + k) + hsel, wi]
                                if cutlass.const_expr(LBH > 1)
                                else s_t[t * ST_RS + 2 * k + hsel, wi]
                            )
                            g0 = g6[0, k, u]
                            g1 = g6[1, k, u]
                            g2 = g6[2, k, u]
                            g3 = g6[3, k, u]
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
                                gptr(
                                    mDgk,
                                    gkb
                                    + Int64(2 * k * NB_)
                                    + (
                                        Int64(hzp) * Int64(2 * NB_)
                                        if cutlass.const_expr(LBH > 1)
                                        else Int64(0)
                                    ),
                                    Float32,
                                    16,
                                ),
                                va.load(),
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
                        invd = cute.math.rcp(
                            d if d > Float32(1e-06) else Float32(1e-06), approx=True
                        )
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
                        x = -rx * invd
                        y = -ry * invd
                        z = -rz * invd
                        x2, y2, z2 = (x * x, y * y, z * z)
                        xy, xz, yz = (x * y, x * z, y * z)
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
                            + A[15] * (Float32(3.0) * (x2 - y2))
                        )
                        wy = A[2] + A[4] * x + A[5] * z - Float32(2.0) * (A[6] + A[8]) * y
                        wy = (
                            wy
                            + A[9] * (Float32(3.0) * (x2 - y2))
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
                            + A[14] * (x2 - y2)
                        )
                        f = -invd
                        px = gbx + f * (wx + e * x)
                        py = gby + f * (wy + e * y)
                        pz = gbz + f * (wz + e * z)
                    db = (base + Int64(slot)) * Int64(3)
                    if cutlass.const_expr(LBH > 1 or ATOMIC_ACC):
                        cute.arch.atomic_add(gptr(mDnbr, db, Float32, 4), px)
                        cute.arch.atomic_add(gptr(mDnbr, db + Int64(1), Float32, 4), py)
                        cute.arch.atomic_add(gptr(mDnbr, db + Int64(2), Float32, 4), pz)
                    elif cutlass.const_expr(DNBR_ZERO):
                        st(mDnbr, db, px)
                        st(mDnbr, db + Int64(1), py)
                        st(mDnbr, db + Int64(2), pz)
                    else:
                        st(mDnbr, db, pa0 + px)
                        st(mDnbr, db + Int64(1), pa1 + py)
                        st(mDnbr, db + Int64(2), pa2 + pz)
            cute.arch.sync_warp()
        if cutlass.const_expr(LBS == 1):
            for k in cutlass.range_constexpr(HPLh):
                ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for c in cutlass.range_constexpr(4):
                    ov[c] = dgq24[4 * k + c]
                cute.autovec_copy(
                    ov,
                    cute.make_tensor(
                        gptr(
                            mDgq,
                            (row * Int64(HL_) + Int64(2 * (hzp + k) + hsel)) * Int64(NB_)
                            + Int64(4 * c4),
                            Float32,
                            16,
                        ),
                        cute.make_layout(4),
                    ),
                )
    if cutlass.const_expr(LBS > 1):
        for k in cutlass.range_constexpr(4 * HPLh):
            s_gqred[lane, k, wi] = dgq24[k]
    if cutlass.const_expr(WANT_PARAMS):
        dp0 = cute.arch.warp_reduction_sum(dp0 * -m)
        dp1 = cute.arch.warp_reduction_sum(dp1 * -m)
        dp2 = cute.arch.warp_reduction_sum(dp2 * -m)
        dp0 = dp0 + cute.arch.warp_reduction_sum(fpar[0])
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
            cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(lane)), Float32(dpa))
    if cutlass.const_expr(LBS > 1):
        if part == 0 and i < NRk:
            rowq = p64 * NR64 + Int64(i)
            for q in cutlass.range_constexpr(1, LBS):
                for k in cutlass.range_constexpr(4 * HPLh):
                    dgq24[k] = dgq24[k] + s_gqred[lane, k, wi + q]
            for k in cutlass.range_constexpr(HPLh):
                ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for c in cutlass.range_constexpr(4):
                    ov[c] = dgq24[4 * k + c]
                cute.autovec_copy(
                    ov,
                    cute.make_tensor(
                        gptr(
                            mDgq,
                            (rowq * Int64(HL_) + Int64(2 * (hzp + k) + hsel)) * Int64(NB_)
                            + Int64(4 * c4),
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
    N: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    p: Int32,
    rb: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    NR: Int32,
    row0: Int32,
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
    KM = Int64(min(NW * 32, C_))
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
    cm_m = m
    cm_dl = Float32(CM_DELTA)
    _cm_hw = cm_plane_halves(mHm, NW)[1]
    cm_hp = cm_plane_halves(mHm, NW)[0]
    cm_c0 = c0
    cm_rec = cute.make_rmem_tensor(cute.make_layout((3, 2)), Float32)
    cm_yg = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cm_rec.fill(0.0)
    cm_yg.fill(0.0)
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
        base = row * Int64(C_)
        gqr = p64 * Int64(sgq_p) + Int64(i) * Int64(sgq_n) + Int64(4 * q8)
        gkp = p64 * Int64(sgk_p) + Int64(4 * q8)
        dkp = p64 * N64 * Int64(HL_ * NB_) + Int64(4 * q8)
        prw = (p64 * Int64(HL_) * NR64 + Int64(i)) * KM
        wsw = (p64 * Int64(HL_) * NR64 + Int64(i)) * Int64(C_)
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
                store_geo(s_geo, wi, lane, d, rx, ry, rz, list_cutoff)
            cm_tt[0], cm_tt[1] = cut_taper(d, cm_c0, cm_dl)
            cm_em = cute.math.exp2(cm_m * Float32(LOG2E))
            cm_ext[0] = Float32(0.0)
            valid = inb and kv >> 30 != 0
            kq = Int64(kv & Int32((1 << 30) - 1))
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
            if valid:
                prA.store(load_geo4(mPrec, prw + Int64(h0) * NR64 * KM + kq).load())
                cm_r0 = cm_hp + (prw + Int64(h0) * NR64 * KM + kq) * Int64(4)
                cm_rec[0, 0] = ld(mPrec, cm_r0)
                cm_rec[1, 0] = ld(mPrec, cm_r0 + Int64(1))
                cm_rec[2, 0] = ld(mPrec, cm_r0 + Int64(2))
            if inb:
                wyA = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mWst,
                            (wsw + Int64(h0) * NR64 * Int64(C_) + Int64(m0 + lane)) * Int64(2),
                            Float32,
                            8,
                        ),
                        cute.make_layout(2),
                    ),
                    wyA,
                )
                wsA = wyA[0]
                cm_yg[0] = wyA[1]
            for hi in cutlass.range(nlive):
                h = cute.arch.popc((hrem & -hrem) - 1)
                hrem = hrem & hrem - 1
                hn = cute.arch.popc((hrem & -hrem) - 1) if hrem != 0 else h
                prB = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                prB.fill(0.0)
                wsB = Float32(0.0)
                if hrem != 0:
                    if valid:
                        prB.store(load_geo4(mPrec, prw + Int64(hn) * NR64 * KM + kq).load())
                        cm_r1 = cm_hp + (prw + Int64(hn) * NR64 * KM + kq) * Int64(4)
                        cm_rec[0, 1] = ld(mPrec, cm_r1)
                        cm_rec[1, 1] = ld(mPrec, cm_r1 + Int64(1))
                        cm_rec[2, 1] = ld(mPrec, cm_r1 + Int64(2))
                    if inb:
                        wyB = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(
                                    mWst,
                                    (wsw + Int64(hn) * NR64 * Int64(C_) + Int64(m0 + lane))
                                    * Int64(2),
                                    Float32,
                                    8,
                                ),
                                cute.make_layout(2),
                            ),
                            wyB,
                        )
                        wsB = wyB[0]
                        cm_yg[1] = wyB[1]
                gkh = gkp + Int64(h) * Int64(sgk_h)
                dkh = dkp + Int64(h * NB_)
                gkr = cute.make_rmem_tensor(cute.make_layout((8, 4, 2)), Float32)
                jtr = cute.make_rmem_tensor(cute.make_layout((4, 2)), Int32)
                for u in cutlass.range_constexpr(4):
                    t = 4 * u + ig
                    tt = t if t < nb else Int32(0)
                    jt = cute.arch.shuffle_sync(j, tt)
                    jtr[u, 0] = jt
                    load_f8_into(mGk, gkh + Int64(jt) * Int64(sgk_n), gkr[None, u, 0])
                gq8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                load_f8_into(mGq, gqr + Int64(h) * Int64(sgq_h), gq8)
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
                    ds = wr * (prA[1] + prA[0] * (F - prA[2]))
                    ds = wr * (
                        prA[1] * (Float32(0.0) if prA[3] * cm_em > Float32(1.0) else Float32(1.0))
                        + prA[0] * (F - prA[2])
                    )
                    gs = ds * cm_tt[0] * cm_satp(wsA, cm_yg[0])
                    cm_ext[0] = cm_ext[0] + ds * cm_yg[0]
                    if cm_tt[0] == cm_rec[0, 0]:
                        cm_ext[0] = cm_ext[0] + prA[1] * cm_rec[2, 0] / cm_rec[1, 0]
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
                        load_f8_into(mGk, gkh + Int64(jt) * Int64(sgk_n), gkr[None, u, 1])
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
                                    gk8[c] = gkr[c, u, hb]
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
                for cm_e in cutlass.range_constexpr(3):
                    cm_rec[cm_e, 0] = cm_rec[cm_e, 1]
                cm_yg[0] = cm_yg[1]
            if cutlass.const_expr(WANT_GEOM):
                cute.arch.sync_warp()
                gvalid = valid and d > Float32(0.0)
                gbx = Float32(0.0)
                gby = Float32(0.0)
                gbz = Float32(0.0)
                if gvalid:
                    invde = cute.math.rcp(d, approx=True)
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
                        invd = cute.math.rcp(
                            d if d > Float32(1e-06) else Float32(1e-06), approx=True
                        )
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
                        x = -rx * invd
                        y = -ry * invd
                        z = -rz * invd
                        x2, y2, z2 = (x * x, y * y, z * z)
                        xy, xz, yz = (x * y, x * z, y * z)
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
                            + A[15] * (Float32(3.0) * (x2 - y2))
                        )
                        wy = A[2] + A[4] * x + A[5] * z - Float32(2.0) * (A[6] + A[8]) * y
                        wy = (
                            wy
                            + A[9] * (Float32(3.0) * (x2 - y2))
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
                            + A[14] * (x2 - y2)
                        )
                        f = -invd
                        px = gbx + f * (wx + e * x)
                        py = gby + f * (wy + e * y)
                        pz = gbz + f * (wz + e * z)
                    db = (base + Int64(slot)) * Int64(3)
                    if cutlass.const_expr(DNBR_ZERO):
                        st(mDnbr, db, px)
                        st(mDnbr, db + Int64(1), py)
                        st(mDnbr, db + Int64(2), pz)
                    else:
                        st(mDnbr, db, ld(mDnbr, db) + px)
                        st(mDnbr, db + Int64(1), ld(mDnbr, db + Int64(1)) + py)
                        st(mDnbr, db + Int64(2), ld(mDnbr, db + Int64(2)) + pz)
            cute.arch.sync_warp()
    if cutlass.const_expr(WANT_PARAMS):
        dp0 = cute.arch.warp_reduction_sum(dp0 * -m)
        dp1 = cute.arch.warp_reduction_sum(dp1 * -m)
        dp2 = cute.arch.warp_reduction_sum(dp2 * -m)
        dp0 = dp0 + cute.arch.warp_reduction_sum(fpar[0])
        if lane == 0:
            s_dp[0, wi] = dp0
            s_dp[1, wi] = dp1
            s_dp[2, wi] = dp2
        cute.arch.barrier()
        if wi == 0 and lane < 3:
            dpa = Float32(0.0)
            for w in cutlass.range_constexpr(LBW):
                dpa = dpa + s_dp[lane, w]
            cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(lane)), Float32(dpa))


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
    N: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    h: Int32,
    p: Int32,
    rb: Int32,
    list_cutoff: Float32,
    cubic: Float32,
    NW: cutlass.Constexpr[int],
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    DBG: cutlass.Constexpr[int],
    NR: Int32,
    row0: Int32,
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
    KM = Int64(min(NW * 32, C_))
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
    _cm_ext = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    cm_m = m
    cm_dl = Float32(CM_DELTA)
    _cm_hw = cm_plane_halves(mHm, NW)[1]
    cm_hp = cm_plane_halves(mHm, NW)[0]
    cm_c0 = c0
    cm_rec = cute.make_rmem_tensor(cute.make_layout((3, 1)), Float32)
    cm_yg = cute.make_rmem_tensor(cute.make_layout(1), Float32)
    cm_rec.fill(0.0)
    cm_yg.fill(0.0)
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
                load_f8_into(
                    mGq,
                    p64 * Int64(sgq_p)
                    + Int64(i) * Int64(sgq_n)
                    + h64 * Int64(sgq_h)
                    + Int64(4 * q8),
                    gq8,
                )
                pbase = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * KM
                base = row * Int64(C_)
                wsb = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * Int64(C_)
                gkh = p64 * Int64(sgk_p) + h64 * Int64(sgk_h)
                dkh = (p64 * N64 * Int64(HL_) + h64) * Int64(NB_)
                slotA, kvA, jA, dA, rxA, ryA, rzA, edcA, edaA, edbA, wsA = load_img1(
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
                        cm_r0 = cm_hp + (pbase + Int64(k)) * Int64(4)
                        cm_rec[0, 0] = ld(mPrec, cm_r0)
                        cm_rec[1, 0] = ld(mPrec, cm_r0 + Int64(1))
                        cm_rec[2, 0] = ld(mPrec, cm_r0 + Int64(2))
                    slotB, kvB, jB, dB, rxB, ryB, rzB, edcB, edaB, edbB, wsB = load_img1(
                        mIwI, mIwG, mIwE, mWst, base, wsb, m0 + 32 + lane, nin
                    )
                    cm_yg[0] = ld(mWst, (wsb + Int64(m0 + lane)) * Int64(2) + Int64(1))
                    cm_tt[0], cm_tt[1] = cut_taper(dA, cm_c0, cm_dl)
                    cm_em = cute.math.exp2(cm_m * Float32(LOG2E))
                    if lane < nb and cutlass.const_expr(DBG & 4 == 0):
                        store_geo(s_geo, wi, lane, dA, rxA, ryA, rzA, list_cutoff)
                    gs = Float32(0.0)
                    j = jA
                    if valid:
                        w = wsA if wsA > Float32(0.0) else -wsA
                        dd = [s_dd[c, rr, wi] for c in range(NCHAN)]
                        F = mono_dot(dd, -rxA, -ryA, -rzA, cubic)
                        ds = w * pr3 * (pr1 + pr0 * (F - pr2))
                        ds = (
                            w
                            * pr3
                            * (
                                pr1 * (Float32(0.0) if pr3 * cm_em > Float32(1.0) else Float32(1.0))
                                + pr0 * (F - pr2)
                            )
                        )
                        gs = ds * cm_tt[0] * cm_satp(wsA, cm_yg[0])
                        cm_e1 = ds * cm_yg[0]
                        if cm_tt[0] == cm_rec[0, 0]:
                            cm_e1 = cm_e1 + pr1 * cm_rec[2, 0] / cm_rec[1, 0]
                        fpar[0] = fpar[0] - cm_tt[1] * cm_e1
                        if cutlass.const_expr(WANT_PARAMS):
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
                            load_f8_into(mGk, gkb, gk8s[None, u])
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
        dp1 = cute.arch.warp_reduction_sum(dp1 * -m)
        dp2 = cute.arch.warp_reduction_sum(dp2 * -m)
        dp0 = dp0 + cute.arch.warp_reduction_sum(fpar[0])
        if lane == 0:
            s_dp[0, wi] = dp0
            s_dp[1, wi] = dp1
            s_dp[2, wi] = dp2
        cute.arch.barrier()
        if wi == 0 and lane < 3:
            dpa = Float32(0.0)
            for w in cutlass.range_constexpr(LBW):
                dpa = dpa + s_dp[lane, w]
            cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(lane)), Float32(dpa))


ST_RS = HL_ + 1
LB_PF = 0 if HL_ == 16 else 1
LB_HG = 6 if HL_ == 12 else 4
LB_HG8 = 6 if HL_ == 12 else LB_HG
if not (HL_ % LB_HG == 0 and LB_HG <= 8):
    raise AssertionError("compact_dual: LB_HG must divide HL_")
LB_HPL = HL_ // 2
LB_GQ = 4 * LB_HPL
SC_RS2 = 64
LB_SRING = HL_ == 16
LB_RING_LARGE_HL = 12
LB_RING_BIG = False
LB_OCC4_HL = 16
LB_RING_BIG = False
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
    N: Int32,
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


ORD_B = 1024
ORD_SMEM = 8192
ORD_SMEM2 = 4096


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + off_elems * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def tr_reduce8(v: cute.Tensor, lane: Int32):
    b4 = lane >> 4 & 1
    b3 = lane >> 3 & 1
    b2 = lane >> 2 & 1
    w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for i in cutlass.range_constexpr(4):
        snd = v[i] if b4 != 0 else v[i + 4]
        kep = v[i + 4] if b4 != 0 else v[i]
        w4[i] = kep + cute.arch.shuffle_sync_bfly(snd, 16)
    w2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    for i in cutlass.range_constexpr(2):
        snd = w4[i] if b3 != 0 else w4[i + 2]
        kep = w4[i + 2] if b3 != 0 else w4[i]
        w2[i] = kep + cute.arch.shuffle_sync_bfly(snd, 8)
    snd = w2[0] if b2 != 0 else w2[1]
    kep = w2[1] if b2 != 0 else w2[0]
    w1 = kep + cute.arch.shuffle_sync_bfly(snd, 4)
    w1 = w1 + cute.arch.shuffle_sync_bfly(w1, 2)
    w1 = w1 + cute.arch.shuffle_sync_bfly(w1, 1)
    return w1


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
    s_keep: cute.Tensor,
    s_jbe: cute.Tensor,
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    i: Int32,
    p: Int32,
    h: Int32,
    lane: Int32,
    wi: Int32,
    NR: Int32,
    row0: Int32,
    NW: cutlass.Constexpr[int],
    FILL_COLS: cutlass.Constexpr[bool],
    DIRECT: cutlass.Constexpr[bool],
    XREC: cutlass.Constexpr[bool] = False,
    RECT: cutlass.Constexpr[bool] = False,
    QUNR: cutlass.Constexpr[int] = QKV_UNROLL,
    FSCAN: cutlass.Constexpr[bool] = False,
    s_scan: cute.Tensor = None,
):
    if i < (NR if cutlass.const_expr(RECT) else N):
        p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
        NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        amv = ld(mAmask, rowc)
        sdv = ld(mSid, rowc)
        hmf = ld(mHm, row * Int64(H_) + h64)
        npr = ld(mNpair, row)
        qf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        go16 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        qf.fill(0.0)
        go16.fill(0.0)
        lse_n = Float32(0.0)
        vrow = Int32(0)
        if amv != 0:
            if sdv >= 0:
                vrow = Int32(1)
        live = Int32(0)
        npair = Int32(0)
        if vrow != 0:
            if hmf != Float32(0.0):
                live = Int32(1)
                npair = npr
        if live != 0:
            qb = p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(i) * Int64(sq_n) + Int64(4 * lane)
            cute.autovec_copy(cute.make_tensor(gptr(mQ, qb, Float32, 16), cute.make_layout(4)), qf)
            gob = (
                p64 * Int64(sgo_p) + Int64(i) * Int64(sgo_n) + h64 * Int64(sgo_h) + Int64(4 * lane)
            )
            cute.autovec_copy(
                cute.make_tensor(gptr(mGo, gob, Float32, 16), cute.make_layout(4)), go16
            )
            lse_n = ld(mLse, (p64 * Int64(H_) + h64) * NR64 + Int64(i))
        KM = Int64(min(NW * 32, C_))
        KMi = Int32(min(NW * 32, C_))
        pbase = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * KM
        pcb = row * KM
        if cutlass.const_expr(FILL_COLS) and h == 0:
            if live == 0:
                npair_t = Int32(0)
                if vrow != 0:
                    npair_t = npr
                cb = p64 * (N64 + Int64(1))
                lb = p64 * NR64 * KM
                for k0 in cutlass.range(0, npair_t, 32):
                    kk = k0 + lane
                    if kk < npair_t:
                        j_t = ld(mPcol, pcb + Int64(kk))
                        if cutlass.const_expr(FSCAN):
                            _, npk_t, _ = cute.arch.grid_dim()
                            slot_t = s_scan[j_t] + cute.arch.atomic_add(
                                mTcnt.iterator + Int64(npk_t) * (N64 + Int64(1)) + cb + Int64(j_t),
                                Int32(1),
                            )
                        else:
                            slot_t = cute.arch.atomic_add(
                                mTcnt.iterator + cb + Int64(j_t), Int32(1)
                            )
                        st(mTlist, lb + Int64(slot_t), i * KMi + kk)
        own = (lane >> 3 & 1) * 2 + (lane >> 2 & 1)
        holder = lane & 19 == 0
        kvb = p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(4 * lane)
        vvb = p64 * Int64(sv_p) + h64 * Int64(sv_h) + Int64(4 * lane)
        delt = Float32(0.0)
        cm_hp = cm_plane_halves(mHm, NW)[0]
        cmt = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        cm_sc2 = scale * Float32(LOG2E)
        lse_l2 = lse_n * Float32(LOG2E)
        zsum = Float32(0.0)
        xsum = Float32(0.0)
        mA = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        mB = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        mA.fill(0.0)
        mB.fill(0.0)
        skbase = wi * 64
        QPF = QUNR == 4
        pf_j = Int32(0)
        pf_b = Float32(0.0)
        pf_e = Float32(0.0)
        pf_c = Float32(0.0)
        if cutlass.const_expr(QPF):
            if lane < npair:
                pf_j = ld(mPcol, pcb + Int64(lane))
                r2p = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mPrec, (pbase + Int64(lane)) * Int64(4), Float32, 8),
                        cute.make_layout(2),
                    ),
                    r2p,
                )
                pf_b = r2p[0]
                pf_e = r2p[1]
                pf_c = ld(mPrec, cm_hp + (pbase + Int64(lane)) * Int64(4))
        for kb0 in cutlass.range(0, npair, 32):
            kkl = kb0 + lane
            jl = Int32(0)
            bl = Float32(0.0)
            el = Float32(0.0)
            cmt[0] = Float32(0.0)
            if cutlass.const_expr(QPF):
                jl = pf_j
                bl = pf_b
                el = pf_e
                cmt[0] = pf_c
                nj = Int32(0)
                nbv = Float32(0.0)
                nev = Float32(0.0)
                ncv = Float32(0.0)
                knx = kkl + 32
                if knx < npair:
                    nj = ld(mPcol, pcb + Int64(knx))
                    r2n = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mPrec, (pbase + Int64(knx)) * Int64(4), Float32, 8),
                            cute.make_layout(2),
                        ),
                        r2n,
                    )
                    nbv = r2n[0]
                    nev = r2n[1]
                    ncv = ld(mPrec, cm_hp + (pbase + Int64(knx)) * Int64(4))
                pf_j = nj
                pf_b = nbv
                pf_e = nev
                pf_c = ncv
                if kkl < npair:
                    if cutlass.const_expr(FILL_COLS) and h == 0:
                        cb_q = p64 * (N64 + Int64(1))
                        lb_q = p64 * NR64 * KM
                        if cutlass.const_expr(FSCAN):
                            _, npk_q, _ = cute.arch.grid_dim()
                            slot_q = s_scan[jl] + cute.arch.atomic_add(
                                mTcnt.iterator + Int64(npk_q) * (N64 + Int64(1)) + cb_q + Int64(jl),
                                Int32(1),
                            )
                        else:
                            slot_q = cute.arch.atomic_add(
                                mTcnt.iterator + cb_q + Int64(jl), Int32(1)
                            )
                        st(mTlist, lb_q + Int64(slot_q), i * KMi + kkl)
            elif kkl < npair:
                jl = ld(mPcol, pcb + Int64(kkl))
                if cutlass.const_expr(FILL_COLS) and h == 0:
                    cb_i = p64 * (N64 + Int64(1))
                    lb_i = p64 * NR64 * KM
                    if cutlass.const_expr(FSCAN):
                        _, npk_i, _ = cute.arch.grid_dim()
                        slot_i = s_scan[jl] + cute.arch.atomic_add(
                            mTcnt.iterator + Int64(npk_i) * (N64 + Int64(1)) + cb_i + Int64(jl),
                            Int32(1),
                        )
                    else:
                        slot_i = cute.arch.atomic_add(mTcnt.iterator + cb_i + Int64(jl), Int32(1))
                    st(mTlist, lb_i + Int64(slot_i), i * KMi + kkl)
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
                cmt[0] = ld(mPrec, cm_hp + (pbase + Int64(kkl)) * Int64(4))
            sjb = Int64(wi * 96)
            gptr(s_jbe, sjb + Int64(lane), Int32, 4).store(jl)
            s_jbe[wi * 96 + 32 + 2 * lane] = bl
            s_jbe[wi * 96 + 33 + 2 * lane] = el
            cute.arch.sync_warp()
            nbt = npair - kb0
            if nbt > 32:
                nbt = Int32(32)
            for q0 in cutlass.range(0, nbt, 4, unroll=QUNR):
                kr = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                vr = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                kr.fill(0.0)
                vr.fill(0.0)
                j4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                cute.autovec_copy(
                    cute.make_tensor(gptr(s_jbe, sjb + Int64(q0), Int32, 16), cute.make_layout(4)),
                    j4,
                )
                for u in cutlass.range_constexpr(4):
                    ju = j4[u]
                    if q0 + u < nbt:
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mK, kvb + Int64(ju) * Int64(sk_n), Float32, 16),
                                cute.make_layout(4),
                            ),
                            kr[None, u],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mV, vvb + Int64(ju) * Int64(sv_n), Float32, 16),
                                cute.make_layout(4),
                            ),
                            vr[None, u],
                        )
                part = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                for u in cutlass.range_constexpr(4):
                    d2 = cute.arch.fma_packed_f32x2(
                        (qf[0], qf[1]), (kr[0, u], kr[1, u]), (Float32(0.0), Float32(0.0))
                    )
                    d2 = cute.arch.fma_packed_f32x2((qf[2], qf[3]), (kr[2, u], kr[3, u]), d2)
                    part[u] = d2[0] + d2[1]
                    e2 = cute.arch.fma_packed_f32x2(
                        (go16[0], go16[1]), (vr[0, u], vr[1, u]), (Float32(0.0), Float32(0.0))
                    )
                    e2 = cute.arch.fma_packed_f32x2((go16[2], go16[3]), (vr[2, u], vr[3, u]), e2)
                    part[4 + u] = e2[0] + e2[1]
                red = tr_reduce8(part, lane)
                oth = cute.arch.shuffle_sync_bfly(red, 16)
                hi = lane >> 4 & 1 != 0
                dot = oth if hi else red
                dp = red if hi else oth
                kc = q0 + own
                valid = kc < nbt
                be2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(s_jbe, sjb + Int64(32 + 2 * (kc & 31)), Float32, 8),
                        cute.make_layout(2),
                    ),
                    be2,
                )
                bias = be2[0]
                er = be2[1]
                cmTp = cute.arch.shuffle_sync(cmt[0], kc & 31)
                cdot, ccd = cut_cap_l2(dot * cm_sc2)
                cmf = cmTp * ccd
                zc = cute.arch.fma_packed_f32x2((cmTp, cmTp), (cdot, cdot), (-lse_l2, -lse_l2))
                pij = cute.math.exp2(zc[0] + bias, approx=True, ftz=True)
                dpe = dp + er
                pv = pij if valid else Float32(0.0)
                xv = pv * dpe
                pv = pv * cmf
                xv = xv * cmf
                if valid and holder:
                    sk = skbase + 2 * (q0 + own)
                    s_keep[sk] = pij
                    s_keep[sk + 1] = dpe
                    delt = delt + pij * er
                    st(
                        mPrec,
                        cm_hp + (pbase + Int64(kb0 + kc)) * Int64(4) + Int64(2),
                        cdot * Float32(LN2),
                    )
                    st(mPrec, cm_hp + (pbase + Int64(kb0 + kc)) * Int64(4) + Int64(3), cmf)
                    zsum = zsum + pij
                    xsum = xsum + pij * dpe
                for u in cutlass.range_constexpr(4):
                    src_l = 4 * u
                    pu = cute.arch.shuffle_sync(pv, src_l)
                    xu = cute.arch.shuffle_sync(xv, src_l)
                    for cc2 in cutlass.range_constexpr(2):
                        cc = 2 * cc2
                        a2 = cute.arch.fma_packed_f32x2(
                            (xu, xu), (kr[cc, u], kr[cc + 1, u]), (mA[cc], mA[cc + 1])
                        )
                        b2 = cute.arch.fma_packed_f32x2(
                            (pu, pu), (kr[cc, u], kr[cc + 1, u]), (mB[cc], mB[cc + 1])
                        )
                        mA[cc], mA[cc + 1] = (a2[0], a2[1])
                        mB[cc], mB[cc + 1] = (b2[0], b2[1])
            if npair > 32:
                cute.arch.sync_warp()
                if lane < nbt:
                    st(mPrec, (pbase + Int64(kb0 + lane)) * Int64(4), s_keep[skbase + 2 * lane])
                    st(
                        mPrec,
                        (pbase + Int64(kb0 + lane)) * Int64(4) + Int64(1),
                        s_keep[skbase + 2 * lane + 1],
                    )
                cute.arch.sync_warp()
        for o in cutlass.range_constexpr(2):
            sh = 4 << o
            delt = delt + cute.arch.shuffle_sync_bfly(delt, sh)
            zsum = zsum + cute.arch.shuffle_sync_bfly(zsum, sh)
            xsum = xsum + cute.arch.shuffle_sync_bfly(xsum, sh)
        delt = cute.arch.shuffle_sync(delt, 0)
        zsum = cute.arch.shuffle_sync(zsum, 0)
        xsum = cute.arch.shuffle_sync(xsum, 0)
        delta = delt
        rz = Float32(1.0)
        if zsum > Float32(0.0):
            rz = Float32(1.0) / zsum
            delta = xsum * rz
        dq16 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for cc in cutlass.range_constexpr(4):
            dq16[cc] = scale * rz * (mA[cc] - delta * mB[cc])
        cute.arch.sync_warp()
        if npair <= 32:
            if holder:
                for t in cutlass.range_constexpr(8):
                    kk = 4 * t + own
                    if kk < npair:
                        sk = skbase + 2 * kk
                        pv = s_keep[sk]
                        yp = s_keep[sk + 1]
                        st(mPrec, (pbase + Int64(kk)) * Int64(4), pv)
                        if cutlass.const_expr(XREC):
                            st(mPrec, (pbase + Int64(kk)) * Int64(4) + Int64(1), pv * yp)
                        else:
                            st(
                                mPrec,
                                (pbase + Int64(kk)) * Int64(4) + Int64(1),
                                pv * (yp - delta) * rz,
                            )
        else:
            for kb0 in cutlass.range(0, npair, 32):
                kkl = kb0 + lane
                if kkl < npair:
                    r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mPrec, (pbase + Int64(kkl)) * Int64(4), Float32, 8),
                            cute.make_layout(2),
                        ),
                        r2,
                    )
                    if cutlass.const_expr(XREC):
                        st(mPrec, (pbase + Int64(kkl)) * Int64(4) + Int64(1), r2[0] * r2[1])
                    else:
                        st(
                            mPrec,
                            (pbase + Int64(kkl)) * Int64(4) + Int64(1),
                            r2[0] * (r2[1] - delta) * rz,
                        )
        if cutlass.const_expr(XREC):
            if lane == 0:
                st(
                    mDelta,
                    (p64 * Int64(H_) + h64) * NR64 + Int64(i),
                    delta if live != 0 else Float32(UQ_DEAD),
                )
        if cutlass.const_expr(DIRECT):
            dqo = (
                p64 * Int64(sdq_p) + h64 * Int64(sdq_h) + Int64(i) * Int64(sdq_n) + Int64(4 * lane)
            )
            ost = cute.make_copy_atom(
                cute.nvgpu.CopyR2GOp(),
                Float32,
                num_bits_per_copy=128,
                store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
            )
            cute.copy(ost, dq16, cute.make_tensor(gptr(mDq, dqo, Float32, 16), cute.make_layout(4)))
        elif live != 0:
            qoff = ((p64 * Int64(H_) + h64) * NR64 + Int64(i)) * Int64(DH_) + Int64(4 * lane)
            cute.autovec_copy(
                dq16, cute.make_tensor(gptr(mDqw, qoff, Float32, 16), cute.make_layout(4))
            )


@cute.jit
def sparse_qkv_row_sp(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPrec: cute.Tensor,
    mTcnt: cute.Tensor,
    mTlist: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    s_keep: cute.Tensor,
    s_jbe: cute.Tensor,
    s_red: cute.Tensor,
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    i: Int32,
    p: Int32,
    h: Int32,
    lane: Int32,
    wi: Int32,
    qsub: Int32,
    NR: Int32,
    row0: Int32,
    NW: cutlass.Constexpr[int],
    FILL_COLS: cutlass.Constexpr[bool],
    DIRECT: cutlass.Constexpr[bool],
    RECT: cutlass.Constexpr[bool],
    QUNR: cutlass.Constexpr[int],
    QSP: cutlass.Constexpr[int],
    FSCAN: cutlass.Constexpr[bool] = False,
    s_scan: cute.Tensor = None,
    PRELOAD: cutlass.Constexpr[bool] = False,
    qf_pre: cute.Tensor = None,
    go_pre: cute.Tensor = None,
    lse_pre: Float32 = 0.0,
):
    NRow = NR if cutlass.const_expr(RECT) else N
    inr = i < NRow
    p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    row = p64 * NR64 + Int64(i)
    rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
    amv = Int32(0)
    sdv = Int32(-1)
    hmf = Float32(0.0)
    npr = Int32(0)
    if cutlass.const_expr(PRELOAD):
        lse_n = lse_pre
        qf = qf_pre
        go16 = go_pre
    else:
        lse_n = Float32(0.0)
        qf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        go16 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        qf.fill(0.0)
        go16.fill(0.0)
    if inr:
        amv = ld(mAmask, rowc)
        sdv = ld(mSid, rowc)
        hmf = ld(mHm, row * Int64(H_) + h64)
        npr = ld(mNpair, row)
    vrow = Int32(0)
    if inr:
        if amv != 0:
            if sdv >= 0:
                vrow = Int32(1)
    live = Int32(0)
    npair = Int32(0)
    if vrow != 0:
        if hmf != Float32(0.0):
            live = Int32(1)
            npair = npr
    if live != 0 and cutlass.const_expr(not PRELOAD):
        qb = p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(i) * Int64(sq_n) + Int64(4 * lane)
        cute.autovec_copy(cute.make_tensor(gptr(mQ, qb, Float32, 16), cute.make_layout(4)), qf)
        gob = p64 * Int64(sgo_p) + Int64(i) * Int64(sgo_n) + h64 * Int64(sgo_h) + Int64(4 * lane)
        cute.autovec_copy(cute.make_tensor(gptr(mGo, gob, Float32, 16), cute.make_layout(4)), go16)
        lse_n = ld(mLse, (p64 * Int64(H_) + h64) * NR64 + Int64(i))
    mine = (lane >> 2) % QSP == qsub
    KM = Int64(min(NW * 32, C_))
    KMi = Int32(min(NW * 32, C_))
    pbase = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * KM
    pcb = row * KM
    if cutlass.const_expr(FILL_COLS) and h == 0:
        if live == 0:
            npair_t = Int32(0)
            if vrow != 0:
                npair_t = npr
            cb = p64 * (N64 + Int64(1))
            lb = p64 * NR64 * KM
            for k0 in cutlass.range(0, npair_t, 32):
                kk = k0 + lane
                if kk < npair_t and mine:
                    j_t = ld(mPcol, pcb + Int64(kk))
                    if cutlass.const_expr(FSCAN):
                        _, npk_t, _ = cute.arch.grid_dim()
                        slot_t = s_scan[j_t] + cute.arch.atomic_add(
                            mTcnt.iterator + Int64(npk_t) * (N64 + Int64(1)) + cb + Int64(j_t),
                            Int32(1),
                        )
                    else:
                        slot_t = cute.arch.atomic_add(mTcnt.iterator + cb + Int64(j_t), Int32(1))
                    st(mTlist, lb + Int64(slot_t), i * KMi + kk)
    own = (lane >> 3 & 1) * 2 + (lane >> 2 & 1)
    holder = lane & 19 == 0
    kvb = p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(4 * lane)
    vvb = p64 * Int64(sv_p) + h64 * Int64(sv_h) + Int64(4 * lane)
    delt = Float32(0.0)
    cm_hp = cm_plane_halves(mHm, NW)[0]
    cmt = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    cm_sc2 = scale * Float32(LOG2E)
    lse_l2 = lse_n * Float32(LOG2E)
    zsum = Float32(0.0)
    xsum = Float32(0.0)
    mA = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    mB = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    mA.fill(0.0)
    mB.fill(0.0)
    skbase = wi * 64
    QPF = QUNR == 4
    pf_j = Int32(0)
    pf_b = Float32(0.0)
    pf_e = Float32(0.0)
    pf_c = Float32(0.0)
    if cutlass.const_expr(QPF):
        if lane < npair:
            pf_j = ld(mPcol, pcb + Int64(lane))
            r2p = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            cute.autovec_copy(
                cute.make_tensor(
                    gptr(mPrec, (pbase + Int64(lane)) * Int64(4), Float32, 8), cute.make_layout(2)
                ),
                r2p,
            )
            pf_b = r2p[0]
            pf_e = r2p[1]
            pf_c = ld(mPrec, cm_hp + (pbase + Int64(lane)) * Int64(4))
    for kb0 in cutlass.range(0, npair, 32):
        kkl = kb0 + lane
        jl = Int32(0)
        bl = Float32(0.0)
        el = Float32(0.0)
        cmt[0] = Float32(0.0)
        if cutlass.const_expr(QPF):
            jl = pf_j
            bl = pf_b
            el = pf_e
            cmt[0] = pf_c
            nj = Int32(0)
            nbv = Float32(0.0)
            nev = Float32(0.0)
            ncv = Float32(0.0)
            knx = kkl + 32
            if knx < npair:
                nj = ld(mPcol, pcb + Int64(knx))
                r2n = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mPrec, (pbase + Int64(knx)) * Int64(4), Float32, 8),
                        cute.make_layout(2),
                    ),
                    r2n,
                )
                nbv = r2n[0]
                nev = r2n[1]
                ncv = ld(mPrec, cm_hp + (pbase + Int64(knx)) * Int64(4))
            pf_j = nj
            pf_b = nbv
            pf_e = nev
            pf_c = ncv
            if kkl < npair and mine:
                if cutlass.const_expr(FILL_COLS) and h == 0:
                    cb_q = p64 * (N64 + Int64(1))
                    lb_q = p64 * NR64 * KM
                    if cutlass.const_expr(FSCAN):
                        _, npk_q, _ = cute.arch.grid_dim()
                        slot_q = s_scan[jl] + cute.arch.atomic_add(
                            mTcnt.iterator + Int64(npk_q) * (N64 + Int64(1)) + cb_q + Int64(jl),
                            Int32(1),
                        )
                    else:
                        slot_q = cute.arch.atomic_add(mTcnt.iterator + cb_q + Int64(jl), Int32(1))
                    st(mTlist, lb_q + Int64(slot_q), i * KMi + kkl)
        elif kkl < npair:
            jl = ld(mPcol, pcb + Int64(kkl))
            if cutlass.const_expr(FILL_COLS) and h == 0:
                if mine:
                    cb_i = p64 * (N64 + Int64(1))
                    lb_i = p64 * NR64 * KM
                    if cutlass.const_expr(FSCAN):
                        _, npk_i, _ = cute.arch.grid_dim()
                        slot_i = s_scan[jl] + cute.arch.atomic_add(
                            mTcnt.iterator + Int64(npk_i) * (N64 + Int64(1)) + cb_i + Int64(jl),
                            Int32(1),
                        )
                    else:
                        slot_i = cute.arch.atomic_add(mTcnt.iterator + cb_i + Int64(jl), Int32(1))
                    st(mTlist, lb_i + Int64(slot_i), i * KMi + kkl)
            r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            cute.autovec_copy(
                cute.make_tensor(
                    gptr(mPrec, (pbase + Int64(kkl)) * Int64(4), Float32, 8), cute.make_layout(2)
                ),
                r2,
            )
            bl = r2[0]
            el = r2[1]
            cmt[0] = ld(mPrec, cm_hp + (pbase + Int64(kkl)) * Int64(4))
        sjb = Int64(wi * 96)
        gptr(s_jbe, sjb + Int64(lane), Int32, 4).store(jl)
        s_jbe[wi * 96 + 32 + 2 * lane] = bl
        s_jbe[wi * 96 + 33 + 2 * lane] = el
        cute.arch.sync_warp()
        nbt = npair - kb0
        if nbt > 32:
            nbt = Int32(32)
        for q0 in cutlass.range(4 * qsub, nbt, 4 * QSP, unroll=QUNR):
            kr = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            vr = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
            kr.fill(0.0)
            vr.fill(0.0)
            j4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            cute.autovec_copy(
                cute.make_tensor(gptr(s_jbe, sjb + Int64(q0), Int32, 16), cute.make_layout(4)), j4
            )
            for u in cutlass.range_constexpr(4):
                ju = j4[u]
                if q0 + u < nbt:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mK, kvb + Int64(ju) * Int64(sk_n), Float32, 16),
                            cute.make_layout(4),
                        ),
                        kr[None, u],
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mV, vvb + Int64(ju) * Int64(sv_n), Float32, 16),
                            cute.make_layout(4),
                        ),
                        vr[None, u],
                    )
            part = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            for u in cutlass.range_constexpr(4):
                d2 = cute.arch.fma_packed_f32x2(
                    (qf[0], qf[1]), (kr[0, u], kr[1, u]), (Float32(0.0), Float32(0.0))
                )
                d2 = cute.arch.fma_packed_f32x2((qf[2], qf[3]), (kr[2, u], kr[3, u]), d2)
                part[u] = d2[0] + d2[1]
                e2 = cute.arch.fma_packed_f32x2(
                    (go16[0], go16[1]), (vr[0, u], vr[1, u]), (Float32(0.0), Float32(0.0))
                )
                e2 = cute.arch.fma_packed_f32x2((go16[2], go16[3]), (vr[2, u], vr[3, u]), e2)
                part[4 + u] = e2[0] + e2[1]
            red = tr_reduce8(part, lane)
            oth = cute.arch.shuffle_sync_bfly(red, 16)
            hi = lane >> 4 & 1 != 0
            dot = oth if hi else red
            dp = red if hi else oth
            kc = q0 + own
            valid = kc < nbt
            be2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            cute.autovec_copy(
                cute.make_tensor(
                    gptr(s_jbe, sjb + Int64(32 + 2 * (kc & 31)), Float32, 8), cute.make_layout(2)
                ),
                be2,
            )
            bias = be2[0]
            er = be2[1]
            cmTp = cute.arch.shuffle_sync(cmt[0], kc & 31)
            cdot, ccd = cut_cap_l2(dot * cm_sc2)
            cmf = cmTp * ccd
            zc = cute.arch.fma_packed_f32x2((cmTp, cmTp), (cdot, cdot), (-lse_l2, -lse_l2))
            pij = cute.math.exp2(zc[0] + bias, approx=True, ftz=True)
            dpe = dp + er
            pv = pij if valid else Float32(0.0)
            xv = pv * dpe
            pv = pv * cmf
            xv = xv * cmf
            if valid and holder:
                sk = skbase + 2 * (q0 + own)
                s_keep[sk] = pij
                s_keep[sk + 1] = dpe
                delt = delt + pij * er
                st(
                    mPrec,
                    cm_hp + (pbase + Int64(kb0 + kc)) * Int64(4) + Int64(2),
                    cdot * Float32(LN2),
                )
                st(mPrec, cm_hp + (pbase + Int64(kb0 + kc)) * Int64(4) + Int64(3), cmf)
                zsum = zsum + pij
                xsum = xsum + pij * dpe
            for u in cutlass.range_constexpr(4):
                src_l = 4 * u
                pu = cute.arch.shuffle_sync(pv, src_l)
                xu = cute.arch.shuffle_sync(xv, src_l)
                for cc2 in cutlass.range_constexpr(2):
                    cc = 2 * cc2
                    a2 = cute.arch.fma_packed_f32x2(
                        (xu, xu), (kr[cc, u], kr[cc + 1, u]), (mA[cc], mA[cc + 1])
                    )
                    b2 = cute.arch.fma_packed_f32x2(
                        (pu, pu), (kr[cc, u], kr[cc + 1, u]), (mB[cc], mB[cc + 1])
                    )
                    mA[cc], mA[cc + 1] = (a2[0], a2[1])
                    mB[cc], mB[cc + 1] = (b2[0], b2[1])
        if npair > 32:
            cute.arch.sync_warp()
            if lane < nbt and mine:
                st(mPrec, (pbase + Int64(kb0 + lane)) * Int64(4), s_keep[skbase + 2 * lane])
                st(
                    mPrec,
                    (pbase + Int64(kb0 + lane)) * Int64(4) + Int64(1),
                    s_keep[skbase + 2 * lane + 1],
                )
            cute.arch.sync_warp()
    for o in cutlass.range_constexpr(2):
        sh = 4 << o
        delt = delt + cute.arch.shuffle_sync_bfly(delt, sh)
        zsum = zsum + cute.arch.shuffle_sync_bfly(zsum, sh)
        xsum = xsum + cute.arch.shuffle_sync_bfly(xsum, sh)
    delt = cute.arch.shuffle_sync(delt, 0)
    zsum = cute.arch.shuffle_sync(zsum, 0)
    xsum = cute.arch.shuffle_sync(xsum, 0)
    rbase = wi * 264
    for cc in cutlass.range_constexpr(4):
        s_red[rbase + 8 * lane + cc] = mA[cc]
        s_red[rbase + 8 * lane + 4 + cc] = mB[cc]
    if lane == 0:
        s_red[rbase + 256] = delt
        s_red[rbase + 257] = zsum
        s_red[rbase + 258] = xsum
    cute.arch.barrier()
    gbase = (wi - qsub) * 264
    for cc in cutlass.range_constexpr(4):
        mA[cc] = s_red[gbase + 8 * lane + cc]
        mB[cc] = s_red[gbase + 8 * lane + 4 + cc]
    delt = s_red[gbase + 256]
    zsum = s_red[gbase + 257]
    xsum = s_red[gbase + 258]
    for s in cutlass.range_constexpr(QSP - 1):
        ob = gbase + (s + 1) * 264
        for cc in cutlass.range_constexpr(4):
            mA[cc] = mA[cc] + s_red[ob + 8 * lane + cc]
            mB[cc] = mB[cc] + s_red[ob + 8 * lane + 4 + cc]
        delt = delt + s_red[ob + 256]
        zsum = zsum + s_red[ob + 257]
        xsum = xsum + s_red[ob + 258]
    delta = delt
    rz = Float32(1.0)
    if zsum > Float32(0.0):
        rz = Float32(1.0) / zsum
        delta = xsum * rz
    dq16 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for cc in cutlass.range_constexpr(4):
        dq16[cc] = scale * rz * (mA[cc] - delta * mB[cc])
    cute.arch.sync_warp()
    if npair <= 32:
        if holder:
            for t in cutlass.range_constexpr(8):
                kk = 4 * t + own
                if kk < npair and Int32(t % QSP) == qsub:
                    sk = skbase + 2 * kk
                    pv = s_keep[sk]
                    yp = s_keep[sk + 1]
                    st(mPrec, (pbase + Int64(kk)) * Int64(4), pv)
                    st(mPrec, (pbase + Int64(kk)) * Int64(4) + Int64(1), pv * (yp - delta) * rz)
    else:
        for kb0 in cutlass.range(0, npair, 32):
            kkl = kb0 + lane
            if kkl < npair and mine:
                r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mPrec, (pbase + Int64(kkl)) * Int64(4), Float32, 8),
                        cute.make_layout(2),
                    ),
                    r2,
                )
                st(mPrec, (pbase + Int64(kkl)) * Int64(4) + Int64(1), r2[0] * (r2[1] - delta) * rz)
    if inr and qsub == 0:
        if cutlass.const_expr(DIRECT):
            dqo = (
                p64 * Int64(sdq_p) + h64 * Int64(sdq_h) + Int64(i) * Int64(sdq_n) + Int64(4 * lane)
            )
            ost = cute.make_copy_atom(
                cute.nvgpu.CopyR2GOp(),
                Float32,
                num_bits_per_copy=128,
                store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
            )
            cute.copy(ost, dq16, cute.make_tensor(gptr(mDq, dqo, Float32, 16), cute.make_layout(4)))
        elif live != 0:
            qoff = ((p64 * Int64(H_) + h64) * NR64 + Int64(i)) * Int64(DH_) + Int64(4 * lane)
            cute.autovec_copy(
                dq16, cute.make_tensor(gptr(mDqw, qoff, Float32, 16), cute.make_layout(4))
            )


@cute.jit
def gbase(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr):
    return t.iterator.toint() + off_elems * Int64(dtype.width // 8)


@cute.jit
def gptr_b(
    t: cute.Tensor,
    base_bytes,
    idx: Int32,
    stride_bytes: Int32,
    dtype: cutlass.Constexpr,
    align: cutlass.Constexpr[int],
):
    return cute.make_ptr(
        dtype, base_bytes + Int64(idx) * Int64(stride_bytes), t.memspace, assumed_align=align
    )


QKV_2H = True
QKV1H_TINY = True
QKV1H_WIDE = True
QKV1H_WIDE_CMIN = 96
QKV2_MINB = 4
QKV2_NPB = 4
QKV2_LG = QKV2_NPB.bit_length() - 1
QKV2_JS = 288
QKV2_KB = 3
QKV2_KS = 256 * QKV2_KB


@cute.jit
def tr_reduce_h16(v: cute.Tensor, lane: Int32):
    """``tr_reduce8`` over the 16 lanes of a half warp for QKV2_NPB pairs (2 QKV2_NPB values: q.k then go.v): lane bit 3 picks the value type, the next log2(QKV2_NPB) bits the pair, so every lane ends with the full 16-lane sum of one value."""
    b3 = lane >> 3 & 1
    w = []
    for i in cutlass.range_constexpr(QKV2_NPB):
        snd = v[i] if b3 != 0 else v[i + QKV2_NPB]
        kep = v[i + QKV2_NPB] if b3 != 0 else v[i]
        w.append(kep + cute.arch.shuffle_sync_bfly(snd, 8))
    for t in cutlass.range_constexpr(QKV2_LG):
        bb = lane >> (2 - t) & 1
        hf = QKV2_NPB >> (t + 1)
        w2 = []
        for i in cutlass.range_constexpr(hf):
            snd = w[i] if bb != 0 else w[i + hf]
            kep = w[i + hf] if bb != 0 else w[i]
            w2.append(kep + cute.arch.shuffle_sync_bfly(snd, 4 >> t))
        w = w2
    x = w[0]
    for t in cutlass.range_constexpr(QKV2_LG, 3):
        x = x + cute.arch.shuffle_sync_bfly(x, 4 >> t)
    return x


@cute.jit
def sparse_qkv_row2(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mPrec: cute.Tensor,
    mTcnt: cute.Tensor,
    mTlist: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    s_keep: cute.Tensor,
    s_jbe: cute.Tensor,
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    i: Int32,
    p: Int32,
    hp: Int32,
    lane: Int32,
    wi: Int32,
    NR: Int32,
    row0: Int32,
    NW: cutlass.Constexpr[int],
    FILL_COLS: cutlass.Constexpr[bool],
    DIRECT: cutlass.Constexpr[bool],
    RECT: cutlass.Constexpr[bool] = False,
    QUNR: cutlass.Constexpr[int] = 1,
    FSCAN: cutlass.Constexpr[bool] = False,
    s_scan: cute.Tensor = None,
    PRELOAD: cutlass.Constexpr[bool] = False,
    qf_pre: cute.Tensor = None,
    go_pre: cute.Tensor = None,
    lse_pre: Float32 = 0.0,
):
    if i < (NR if cutlass.const_expr(RECT) else N):
        hs = lane >> 4
        l16 = lane & 15
        h = 2 * hp + hs
        p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
        NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
        row = p64 * NR64 + Int64(i)
        rowc = row if cutlass.const_expr(not RECT) else p64 * N64 + Int64(row0 + i)
        amv = ld(mAmask, rowc)
        sdv = ld(mSid, rowc)
        hmf = ld(mHm, row * Int64(H_) + h64)
        npr = ld(mNpair, row)
        if cutlass.const_expr(PRELOAD):
            qf = qf_pre
            go16 = go_pre
            lse_n = lse_pre
        else:
            qf = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
            go16 = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
            qf.fill(0.0)
            go16.fill(0.0)
            lse_n = Float32(0.0)
        vrow = Int32(0)
        if amv != 0:
            if sdv >= 0:
                vrow = Int32(1)
        live = Int32(0)
        if vrow != 0:
            if hmf != Float32(0.0):
                live = Int32(1)
        if live != 0 and cutlass.const_expr(not PRELOAD):
            qb = p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(i) * Int64(sq_n) + Int64(4 * l16)
            gob = p64 * Int64(sgo_p) + Int64(i) * Int64(sgo_n) + h64 * Int64(sgo_h) + Int64(4 * l16)
            for sg in cutlass.range_constexpr(2):
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mQ, qb + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                    ),
                    qf[None, sg],
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mGo, gob + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                    ),
                    go16[None, sg],
                )
            lse_n = ld(mLse, (p64 * Int64(H_) + h64) * NR64 + Int64(i))
        lw = cute.arch.vote_ballot_sync(live != 0)
        lA = lw & 1
        lB = lw >> 16 & 1
        lvs = [lA, lB]
        npair = Int32(0)
        if lw != 0:
            npair = npr
        KM = Int64(min(NW * 32, C_))
        KMi = Int32(min(NW * 32, C_))
        _pbase = ((p64 * Int64(HL_) + h64) * NR64 + Int64(i)) * KM
        pbA = ((p64 * Int64(HL_) + Int64(2 * hp)) * NR64 + Int64(i)) * KM
        pbB = pbA + NR64 * KM
        pcb = row * KM
        if cutlass.const_expr(FILL_COLS):
            if hp == 0 and lA == 0:
                npair_t = Int32(0)
                if vrow != 0:
                    npair_t = npr
                cb = p64 * (N64 + Int64(1))
                lb = p64 * NR64 * KM
                for k0 in cutlass.range(0, npair_t, 32):
                    kk = k0 + lane
                    if kk < npair_t:
                        j_t = ld(mPcol, pcb + Int64(kk))
                        if cutlass.const_expr(FSCAN):
                            _, npk_t, _ = cute.arch.grid_dim()
                            slot_t = s_scan[j_t] + cute.arch.atomic_add(
                                mTcnt.iterator + Int64(npk_t) * (N64 + Int64(1)) + cb + Int64(j_t),
                                Int32(1),
                            )
                        else:
                            slot_t = cute.arch.atomic_add(
                                mTcnt.iterator + cb + Int64(j_t), Int32(1)
                            )
                        st(mTlist, lb + Int64(slot_t), i * KMi + kk)
        b3 = lane >> 3 & 1
        own = (lane & 7) >> (3 - QKV2_LG)
        holder = lane & (8 | (8 // QKV2_NPB - 1)) == 0
        kvb = p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(4 * l16)
        vvb = p64 * Int64(sv_p) + h64 * Int64(sv_h) + Int64(4 * l16)
        kB = gbase(mK, kvb, Float32)
        vB = gbase(mV, vvb, Float32)
        skn4 = sk_n * Int32(4)
        svn4 = sv_n * Int32(4)
        cm_hp = cm_plane_halves(mHm, NW)[0]
        cm_sc2 = scale * Float32(LOG2E)
        lse_l2 = lse_n * Float32(LOG2E)
        zsum = Float32(0.0)
        xsum = Float32(0.0)
        mA = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
        mB = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
        mA.fill(0.0)
        mB.fill(0.0)
        sjb = wi * QKV2_JS
        srec = sjb + 32 + hs * 128
        for kb0 in cutlass.range(0, npair, 32):
            kkl = kb0 + lane
            jl = Int32(0)
            kslot = wi * QKV2_KS + (kb0 >> 5) % QKV2_KB * 256
            skbase = kslot + hs * 128
            ra = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            rbm = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            ra.fill(0.0)
            rbm.fill(0.0)
            if kkl < npair:
                jl = ld(mPcol, pcb + Int64(kkl))
                if cutlass.const_expr(FILL_COLS):
                    if hp == 0 and lA != 0:
                        cb_i = p64 * (N64 + Int64(1))
                        lb_i = p64 * NR64 * KM
                        if cutlass.const_expr(FSCAN):
                            _, npk_i, _ = cute.arch.grid_dim()
                            slot_i = s_scan[jl] + cute.arch.atomic_add(
                                mTcnt.iterator + Int64(npk_i) * (N64 + Int64(1)) + cb_i + Int64(jl),
                                Int32(1),
                            )
                        else:
                            slot_i = cute.arch.atomic_add(
                                mTcnt.iterator + cb_i + Int64(jl), Int32(1)
                            )
                        st(mTlist, lb_i + Int64(slot_i), i * KMi + kkl)
                if lA != 0:
                    r2a = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mPrec, (pbA + Int64(kkl)) * Int64(4), Float32, 8),
                            cute.make_layout(2),
                        ),
                        r2a,
                    )
                    ra[0] = r2a[0]
                    ra[1] = r2a[1]
                    ra[2] = ld(mPrec, cm_hp + (pbA + Int64(kkl)) * Int64(4))
                if lB != 0:
                    r2b = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mPrec, (pbB + Int64(kkl)) * Int64(4), Float32, 8),
                            cute.make_layout(2),
                        ),
                        r2b,
                    )
                    rbm[0] = r2b[0]
                    rbm[1] = r2b[1]
                    rbm[2] = ld(mPrec, cm_hp + (pbB + Int64(kkl)) * Int64(4))
            j0 = cute.arch.shuffle_sync(jl, 0)
            jst = jl if kkl < npair else j0
            gptr(s_jbe, Int64(sjb + lane), Int32, 4).store(jst)
            cute.autovec_copy(
                ra,
                cute.make_tensor(
                    gptr(s_jbe, Int64(sjb + 32 + 4 * lane), Float32, 16), cute.make_layout(4)
                ),
            )
            cute.autovec_copy(
                rbm,
                cute.make_tensor(
                    gptr(s_jbe, Int64(sjb + 160 + 4 * lane), Float32, 16), cute.make_layout(4)
                ),
            )
            cute.arch.sync_warp()
            nbt = npair - kb0
            if nbt > 32:
                nbt = Int32(32)
            for q0 in cutlass.range(0, nbt, QKV2_NPB, unroll=QUNR):
                kr = cute.make_rmem_tensor(cute.make_layout((4, 2, QKV2_NPB)), Float32)
                vr = cute.make_rmem_tensor(cute.make_layout((4, 2, QKV2_NPB)), Float32)
                j4 = cute.make_rmem_tensor(cute.make_layout(QKV2_NPB), Int32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(s_jbe, Int64(sjb + q0), Int32, 4 * QKV2_NPB),
                        cute.make_layout(QKV2_NPB),
                    ),
                    j4,
                )
                for u in cutlass.range_constexpr(QKV2_NPB):
                    ju = j4[u]
                    for sg in cutlass.range_constexpr(2):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr_b(mK, kB + Int64(256 * sg), ju, skn4, Float32, 16),
                                cute.make_layout(4),
                            ),
                            kr[None, sg, u],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr_b(mV, vB + Int64(256 * sg), ju, svn4, Float32, 16),
                                cute.make_layout(4),
                            ),
                            vr[None, sg, u],
                        )
                part = cute.make_rmem_tensor(cute.make_layout(2 * QKV2_NPB), Float32)
                for u in cutlass.range_constexpr(QKV2_NPB):
                    d2 = cute.arch.fma_packed_f32x2(
                        (qf[0, 0], qf[1, 0]),
                        (kr[0, 0, u], kr[1, 0, u]),
                        (Float32(0.0), Float32(0.0)),
                    )
                    e2 = cute.arch.fma_packed_f32x2(
                        (go16[0, 0], go16[1, 0]),
                        (vr[0, 0, u], vr[1, 0, u]),
                        (Float32(0.0), Float32(0.0)),
                    )
                    for c2 in cutlass.range_constexpr(1, 4):
                        ca = 2 * c2 % 4
                        sa = 2 * c2 // 4
                        d2 = cute.arch.fma_packed_f32x2(
                            (qf[ca, sa], qf[ca + 1, sa]), (kr[ca, sa, u], kr[ca + 1, sa, u]), d2
                        )
                        e2 = cute.arch.fma_packed_f32x2(
                            (go16[ca, sa], go16[ca + 1, sa]), (vr[ca, sa, u], vr[ca + 1, sa, u]), e2
                        )
                    part[u] = d2[0] + d2[1]
                    part[QKV2_NPB + u] = e2[0] + e2[1]
                red = tr_reduce_h16(part, lane)
                oth = cute.arch.shuffle_sync_bfly(red, 8)
                dot = oth if b3 != 0 else red
                dp = red if b3 != 0 else oth
                kc = q0 + own
                valid = kc < nbt and live != 0
                rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(s_jbe, Int64(srec + 4 * (kc & 31)), Float32, 16), cute.make_layout(4)
                    ),
                    rec,
                )
                bias = rec[0]
                er = rec[1]
                cmTp = rec[2]
                cdot, ccd = cut_cap_l2(dot * cm_sc2)
                cmf = cmTp * ccd
                zc = cute.arch.fma_packed_f32x2((cmTp, cmTp), (cdot, cdot), (-lse_l2, -lse_l2))
                pij = cute.math.exp2(zc[0] + bias, approx=True, ftz=True)
                dpe = dp + er
                if holder:
                    r4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    r4[0] = pij if valid else Float32(0.0)
                    r4[1] = dpe if valid else Float32(0.0)
                    r4[2] = cdot * Float32(LN2) if valid else Float32(0.0)
                    r4[3] = cmf if valid else Float32(0.0)
                    cute.autovec_copy(
                        r4,
                        cute.make_tensor(
                            gptr(s_keep, Int64(skbase + 4 * kc), Float32, 16), cute.make_layout(4)
                        ),
                    )
                    if valid:
                        zsum = zsum + pij
                        xsum = xsum + pij * dpe
                cute.arch.sync_warp()
                for u in cutlass.range_constexpr(QKV2_NPB):
                    ru = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_keep, Int64(skbase + 4 * (q0 + u)), Float32, 16),
                            cute.make_layout(4),
                        ),
                        ru,
                    )
                    pu = ru[0] * ru[3]
                    xu = ru[0] * ru[1]
                    xu = xu * ru[3]
                    for cc2 in cutlass.range_constexpr(4):
                        cc = 2 * cc2 % 4
                        sc = 2 * cc2 // 4
                        a2 = cute.arch.fma_packed_f32x2(
                            (xu, xu),
                            (kr[cc, sc, u], kr[cc + 1, sc, u]),
                            (mA[cc, sc], mA[cc + 1, sc]),
                        )
                        b2 = cute.arch.fma_packed_f32x2(
                            (pu, pu),
                            (kr[cc, sc, u], kr[cc + 1, sc, u]),
                            (mB[cc, sc], mB[cc + 1, sc]),
                        )
                        mA[cc, sc], mA[cc + 1, sc] = (a2[0], a2[1])
                        mB[cc, sc], mB[cc + 1, sc] = (b2[0], b2[1])
            cute.arch.sync_warp()
            if lane < nbt:
                for hz in cutlass.range_constexpr(2):
                    pbz = [pbA, pbB][hz]
                    if lvs[hz] != 0:
                        rf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(s_keep, Int64(kslot + hz * 128 + 4 * lane), Float32, 16),
                                cute.make_layout(4),
                            ),
                            rf,
                        )
                        c2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        c2[0] = rf[2]
                        c2[1] = rf[3]
                        cute.copy(
                            cute.make_copy_atom(
                                cute.nvgpu.CopyR2GOp(),
                                Float32,
                                num_bits_per_copy=64,
                                store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
                            ),
                            c2,
                            cute.make_tensor(
                                gptr(
                                    mPrec,
                                    cm_hp + (pbz + Int64(kb0 + lane)) * Int64(4) + Int64(2),
                                    Float32,
                                    8,
                                ),
                                cute.make_layout(2),
                            ),
                        )
                        if npair > 32 * QKV2_KB:
                            c2[0] = rf[0]
                            c2[1] = rf[1]
                            cute.copy(
                                cute.make_copy_atom(
                                    cute.nvgpu.CopyR2GOp(),
                                    Float32,
                                    num_bits_per_copy=64,
                                    store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
                                ),
                                c2,
                                cute.make_tensor(
                                    gptr(mPrec, (pbz + Int64(kb0 + lane)) * Int64(4), Float32, 8),
                                    cute.make_layout(2),
                                ),
                            )
            cute.arch.sync_warp()
        for o in cutlass.range_constexpr(QKV2_LG):
            sh = (8 // QKV2_NPB) << o
            zsum = zsum + cute.arch.shuffle_sync_bfly(zsum, sh)
            xsum = xsum + cute.arch.shuffle_sync_bfly(xsum, sh)
        zsum = cute.arch.shuffle_sync(zsum, lane & 16)
        xsum = cute.arch.shuffle_sync(xsum, lane & 16)
        delta = Float32(0.0)
        rz = Float32(1.0)
        if zsum > Float32(0.0):
            rz = Float32(1.0) / zsum
            delta = xsum * rz
        dq16 = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
        for cc in cutlass.range_constexpr(8):
            dq16[cc % 4, cc // 4] = scale * rz * (mA[cc % 4, cc // 4] - delta * mB[cc % 4, cc // 4])
        cute.arch.sync_warp()
        dA = cute.arch.shuffle_sync(delta, 0)
        rA = cute.arch.shuffle_sync(rz, 0)
        dB = cute.arch.shuffle_sync(delta, 16)
        rB = cute.arch.shuffle_sync(rz, 16)
        if npair <= 32 * QKV2_KB:
            for kb1 in cutlass.range(0, npair, 32):
                if kb1 + lane < npair:
                    for hz in cutlass.range_constexpr(2):
                        if lvs[hz] != 0:
                            rf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(
                                        s_keep,
                                        Int64(
                                            wi * QKV2_KS + (kb1 >> 5) * 256 + hz * 128 + 4 * lane
                                        ),
                                        Float32,
                                        16,
                                    ),
                                    cute.make_layout(4),
                                ),
                                rf,
                            )
                            w2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            w2[0] = rf[0]
                            w2[1] = rf[0] * (rf[1] - [dA, dB][hz]) * [rA, rB][hz]
                            cute.copy(
                                cute.make_copy_atom(
                                    cute.nvgpu.CopyR2GOp(),
                                    Float32,
                                    num_bits_per_copy=64,
                                    store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
                                ),
                                w2,
                                cute.make_tensor(
                                    gptr(
                                        mPrec,
                                        ([pbA, pbB][hz] + Int64(kb1 + lane)) * Int64(4),
                                        Float32,
                                        8,
                                    ),
                                    cute.make_layout(2),
                                ),
                            )
        else:
            for kb0 in cutlass.range(0, npair, 32):
                kkl = kb0 + lane
                if kkl < npair:
                    for hz in cutlass.range_constexpr(2):
                        pbz = [pbA, pbB][hz]
                        dz = [dA, dB][hz]
                        rzz = [rA, rB][hz]
                        if lvs[hz] != 0:
                            r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mPrec, (pbz + Int64(kkl)) * Int64(4), Float32, 8),
                                    cute.make_layout(2),
                                ),
                                r2,
                            )
                            st(
                                mPrec,
                                (pbz + Int64(kkl)) * Int64(4) + Int64(1),
                                r2[0] * (r2[1] - dz) * rzz,
                            )
        if cutlass.const_expr(DIRECT):
            dqo = p64 * Int64(sdq_p) + h64 * Int64(sdq_h) + Int64(i) * Int64(sdq_n) + Int64(4 * l16)
            ost = cute.make_copy_atom(
                cute.nvgpu.CopyR2GOp(),
                Float32,
                num_bits_per_copy=128,
                store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
            )
            for sg in cutlass.range_constexpr(2):
                cute.copy(
                    ost,
                    dq16[None, sg],
                    cute.make_tensor(
                        gptr(mDq, dqo + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                    ),
                )
        elif live != 0:
            qoff = ((p64 * Int64(H_) + h64) * NR64 + Int64(i)) * Int64(DH_) + Int64(4 * l16)
            for sg in cutlass.range_constexpr(2):
                cute.autovec_copy(
                    dq16[None, sg],
                    cute.make_tensor(
                        gptr(mDqw, qoff + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                    ),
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
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    NW: cutlass.Constexpr[int],
    FILL_COLS: cutlass.Constexpr[bool],
    DIRECT: cutlass.Constexpr[bool],
    NR: Int32,
    row0: Int32,
    RECT: cutlass.Constexpr[bool],
    QUNR: cutlass.Constexpr[int] = QKV_UNROLL,
    mDk: cute.Tensor = None,
    mDv: cute.Tensor = None,
    sdk_p: Int32 = 0,
    sdk_h: Int32 = 0,
    sdk_n: Int32 = 0,
    sdv_p: Int32 = 0,
    sdv_h: Int32 = 0,
    sdv_n: Int32 = 0,
    ZOV: cutlass.Constexpr[bool] = False,
    ZH0: cutlass.Constexpr[int] = 0,
    ZNH: cutlass.Constexpr[int] = 0,
    ZF: cutlass.Constexpr[int] = 0,
    QTRIG: cutlass.Constexpr[bool] = False,
    QNT: cutlass.Constexpr[int] = SP_NT,
    FSCAN: cutlass.Constexpr[bool] = False,
    mToffQ: cute.Tensor = None,
    QNOWAIT: cutlass.Constexpr[bool] = False,
    QTRIG_END: cutlass.Constexpr[bool] = False,
    QSP: cutlass.Constexpr[int] = 1,
    Q2H: cutlass.Constexpr[bool] = False,
    RBMAJ: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(QTRIG):
        cute.arch.griddepcontrol_launch_dependents()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    if cutlass.const_expr(RBMAJ):
        h, p, rb = cute.arch.block_idx()
    else:
        rb, p, h = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    s_keep = smem.allocate_tensor(
        Float32,
        cute.make_layout((QKV2_KS if cutlass.const_expr(Q2H) else 64) * (QNT // 32)),
        byte_alignment=16,
    )
    s_jbe = smem.allocate_tensor(
        Float32,
        cute.make_layout((QKV2_JS if cutlass.const_expr(Q2H) else 96) * (QNT // 32)),
        byte_alignment=16,
    )
    s_red = None
    if cutlass.const_expr(QSP > 1):
        s_red = smem.allocate_tensor(
            Float32, cute.make_layout(264 * (QNT // 32)), byte_alignment=16
        )
    s_scan = None
    if cutlass.const_expr(FSCAN):
        s_scan = smem.allocate_tensor(Int32, cute.make_layout(FS_MAX), byte_alignment=16)
        s_ws = smem.allocate_tensor(Int32, cute.make_layout(QNT // 32), byte_alignment=16)
    qsp_q_pre = None
    qsp_go_pre = None
    qsp_lse_pre = Float32(0.0)
    if cutlass.const_expr(QSP > 1):
        qsp_q_pre = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        qsp_go_pre = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        qsp_q_pre.fill(0.0)
        qsp_go_pre.fill(0.0)
        qsi = rb * (QNT // 32 // QSP) + wi // QSP
        qsn = NR if cutlass.const_expr(RECT) else N
        if qsi < qsn:
            qsp64, qsh64 = Int64(p), Int64(h)
            qsnr64 = Int64(NR) if cutlass.const_expr(RECT) else Int64(N)
            qsb = (
                qsp64 * Int64(sq_p)
                + qsh64 * Int64(sq_h)
                + Int64(qsi) * Int64(sq_n)
                + Int64(4 * lane)
            )
            qsgob = (
                qsp64 * Int64(sgo_p)
                + Int64(qsi) * Int64(sgo_n)
                + qsh64 * Int64(sgo_h)
                + Int64(4 * lane)
            )
            cute.autovec_copy(
                cute.make_tensor(gptr(mQ, qsb, Float32, 16), cute.make_layout(4)), qsp_q_pre
            )
            cute.autovec_copy(
                cute.make_tensor(gptr(mGo, qsgob, Float32, 16), cute.make_layout(4)), qsp_go_pre
            )
            qsp_lse_pre = ld(mLse, (qsp64 * Int64(H_) + qsh64) * qsnr64 + Int64(qsi))
    qf_pre = None
    go_pre = None
    lse_pre = Float32(0.0)
    if cutlass.const_expr(Q2H and NW >= 4):
        qf_pre = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
        go_pre = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
        qf_pre.fill(0.0)
        go_pre.fill(0.0)
        qi = rb * (QNT // 32) + wi
        qn = NR if cutlass.const_expr(RECT) else N
        if qi < qn:
            qhs = lane >> 4
            ql16 = lane & 15
            qh = 2 * h + qhs
            qp64, qh64 = Int64(p), Int64(qh)
            qnr64 = Int64(NR) if cutlass.const_expr(RECT) else Int64(N)
            qb = qp64 * Int64(sq_p) + qh64 * Int64(sq_h) + Int64(qi) * Int64(sq_n) + Int64(4 * ql16)
            gob = (
                qp64 * Int64(sgo_p)
                + Int64(qi) * Int64(sgo_n)
                + qh64 * Int64(sgo_h)
                + Int64(4 * ql16)
            )
            for sg in cutlass.range_constexpr(2):
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mQ, qb + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                    ),
                    qf_pre[None, sg],
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mGo, gob + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                    ),
                    go_pre[None, sg],
                )
            lse_pre = ld(mLse, (qp64 * Int64(H_) + qh64) * qnr64 + Int64(qi))
    if cutlass.const_expr(not QNOWAIT):
        cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(FSCAN):
        if h == 0:
            tq, _, _ = cute.arch.thread_idx()
            n1 = N + 1
            per = cute.ceil_div(n1, QNT)
            sbase = Int64(p) * Int64(n1)
            tot = Int32(0)
            for e in cutlass.range(per):
                idx = tq * per + e
                if idx < N:
                    tot = tot + ld(mTcnt, sbase + Int64(idx))
            incl = warp_incl_scan(tot, lane)
            if lane == 31:
                s_ws[wi] = incl
            cute.arch.barrier()
            woff = Int32(0)
            for w in cutlass.range_constexpr(QNT // 32):
                woff = woff + (s_ws[w] if w < wi else Int32(0))
            run = woff + incl - tot
            for e in cutlass.range(per):
                idx = tq * per + e
                if idx < n1:
                    c = Int32(0)
                    if idx < N:
                        c = ld(mTcnt, sbase + Int64(idx))
                    s_scan[idx] = run
                    if rb == 0:
                        st(mToffQ, sbase + Int64(idx), run)
                    run = run + c
            cute.arch.barrier()
    if cutlass.const_expr(QSP > 1):
        sparse_qkv_row_sp(
            mQ,
            mK,
            mV,
            mGo,
            mHm,
            mAmask,
            mSid,
            mLse,
            mNpair,
            mPcol,
            mPrec,
            mTcnt,
            mTlist,
            mDqw,
            mDq,
            s_keep,
            s_jbe,
            s_red,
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
            rb * (QNT // 32 // QSP) + wi // QSP,
            p,
            h,
            lane,
            wi,
            wi % QSP,
            NR if cutlass.const_expr(RECT) else N,
            row0 if cutlass.const_expr(RECT) else Int32(0),
            NW,
            FILL_COLS,
            DIRECT,
            RECT,
            QUNR,
            QSP,
            FSCAN,
            s_scan,
            True,
            qsp_q_pre,
            qsp_go_pre,
            qsp_lse_pre,
        )
    elif cutlass.const_expr(Q2H):
        sparse_qkv_row2(
            mQ,
            mK,
            mV,
            mGo,
            mHm,
            mAmask,
            mSid,
            mLse,
            mNpair,
            mPcol,
            mPrec,
            mTcnt,
            mTlist,
            mDqw,
            mDq,
            s_keep,
            s_jbe,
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
            rb * (QNT // 32) + wi,
            p,
            h,
            lane,
            wi,
            NR if cutlass.const_expr(RECT) else N,
            row0 if cutlass.const_expr(RECT) else Int32(0),
            NW,
            FILL_COLS,
            DIRECT,
            RECT,
            4 if cutlass.const_expr(QUNR == 4) else 1,
            FSCAN,
            s_scan,
            NW >= 4,
            qf_pre,
            go_pre,
            lse_pre,
        )
    else:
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
            s_keep,
            s_jbe,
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
            rb * (QNT // 32) + wi,
            p,
            h,
            lane,
            wi,
            NR if cutlass.const_expr(RECT) else N,
            row0 if cutlass.const_expr(RECT) else Int32(0),
            NW,
            FILL_COLS,
            DIRECT,
            False,
            RECT,
            QUNR,
            FSCAN,
            s_scan,
        )
    if cutlass.const_expr(QTRIG_END):
        cute.arch.fence_acq_rel_gpu()
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()


UQ_RB = 32
UQ_ECAP = 3072
UQ_UCAP = 512
UQ_HT = 1024
UQ_CW = 32
UQ_NT = 128
UQ_BUILD_NT = 512
UQ_NCH = UQ_UCAP // UQ_CW
UQ_MW = 32
UQ_PAD = 2147483647
UQ_MIN_NW = 1 << 30
UQ_DEAD = -3e38
if not (UQ_RB == 32 and 8 + UQ_NCH + 1 <= UQ_MW and (UQ_HT >= 2 * UQ_UCAP) and (UQ_ECAP < 4096)):
    raise AssertionError()


@cute.kernel
def k_tscan(
    mTcnt: cute.Tensor, mToff: cute.Tensor, N: Int32, TTRIG: cutlass.Constexpr[bool] = False
):
    if cutlass.const_expr(TTRIG):
        cute.arch.griddepcontrol_launch_dependents()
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
FS_MAX = 1088
FSCAN_MULTI = True
FSCAN_ALL = True
TS_CH = NTHR * TS_PER
TS_PAR_NW = 128


@cute.kernel
def k_tscan_a(mTcnt: cute.Tensor, mTsum: cute.Tensor, N: Int32):
    cute.arch.griddepcontrol_launch_dependents()
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    c, p, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_w = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    base = Int64(p) * Int64(N + 1)
    tot = Int32(0)
    for e in cutlass.range_constexpr(TS_PER):
        idx = c * TS_CH + tidx * TS_PER + e
        if idx < N:
            tot = tot + ld(mTcnt, base + Int64(idx))
    tot = cute.arch.warp_reduction_sum(tot)
    if lane == 0:
        s_w[wi] = tot
    cute.arch.barrier()
    if tidx == 0:
        acc = Int32(0)
        for w in cutlass.range_constexpr(NTHR // 32):
            acc = acc + s_w[w]
        st(mTsum, Int64(p) * Int64(gx) + Int64(c), acc)


@cute.kernel
def k_tscan_b(mTcnt: cute.Tensor, mToff: cute.Tensor, mTsum: cute.Tensor, N: Int32):
    cute.arch.griddepcontrol_launch_dependents()
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    c, p, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    s_w = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_v = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    n1 = N + 1
    base = Int64(p) * Int64(n1)
    pre = Int32(0)
    for c2 in cutlass.range(tidx, c, NTHR):
        pre = pre + ld(mTsum, Int64(p) * Int64(gx) + Int64(c2))
    pre = cute.arch.warp_reduction_sum(pre)
    tot = Int32(0)
    for e in cutlass.range_constexpr(TS_PER):
        idx = c * TS_CH + tidx * TS_PER + e
        if idx < N:
            tot = tot + ld(mTcnt, base + Int64(idx))
    incl = warp_incl_scan(tot, lane)
    if lane == 31:
        s_w[wi] = incl
    if lane == 0:
        s_v[wi] = pre
    cute.arch.barrier()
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
    s_kr: cute.Tensor,
    wi: Int32,
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    j: Int32,
    p: Int32,
    h: Int32,
    lane: Int32,
    NR: Int32,
    NW: cutlass.Constexpr[int],
    XREC: cutlass.Constexpr[bool] = False,
    RECT: cutlass.Constexpr[bool] = False,
    PREZ: cutlass.Constexpr[bool] = False,
    KVB: cutlass.Constexpr[int] = 1,
):
    g = Int32(0)
    l8 = lane
    if j < N:
        p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
        NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
        KM = Int64(min(NW * 32, C_))
        KMi = Int32(min(NW * 32, C_))
        cb = p64 * (N64 + Int64(1)) + Int64(j)
        t0 = ld(mToff, cb)
        t1 = ld(mToff, cb + Int64(1))
        lb = p64 * NR64 * KM
        acck = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        accv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        acck.fill(0.0)
        accv.fill(0.0)
        qbh = p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(4 * l8)
        gobh = p64 * Int64(sgo_p) + h64 * Int64(sgo_h) + Int64(4 * l8)
        qB = gbase(mQ, qbh, Float32)
        goB = gbase(mGo, gobh, Float32)
        sqn4 = sq_n * Int32(4)
        sgon4 = sgo_n * Int32(4)
        pbh = (p64 * Int64(HL_) + h64) * NR64
        kv_hp = cm_plane_halves(mHm, NW)[0]
        for tb0 in cutlass.range(t0, t1, 32):
            tl = tb0 + lane
            il = Int32(0)
            pl = Float32(0.0)
            dl = Float32(0.0)
            cl = Float32(0.0)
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
                    cl = ld(
                        mPrec, kv_hp + ((pbh + Int64(il)) * KM + Int64(kk)) * Int64(4) + Int64(3)
                    )
                    if cutlass.const_expr(XREC):
                        dl = dl - pl * ld(mDelta, (p64 * Int64(H_) + h64) * NR64 + Int64(il))
                        st(mPrec, ((pbh + Int64(il)) * KM + Int64(kk)) * Int64(4) + Int64(1), dl)
            nbt = t1 - tb0
            if nbt > 32:
                nbt = Int32(32)
            fw = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            fw[0] = pl
            fw[1] = dl
            fw[2] = Float32(0.0)
            fw[3] = cl
            iw = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            iw.store(fw.load().bitcast(Int32))
            iw[2] = il
            cute.arch.sync_warp()
            cute.autovec_copy(
                iw, cute.make_tensor(s_kr.iterator + (wi * 32 + lane) * 4, cute.make_layout(4))
            )
            cute.arch.sync_warp()
            if cutlass.const_expr(KVB > 1):
                for q4 in cutlass.range(0, nbt, KVB, unroll=1):
                    q16 = cute.make_rmem_tensor(cute.make_layout((4, KVB)), Float32)
                    go16 = cute.make_rmem_tensor(cute.make_layout((4, KVB)), Float32)
                    cfk = cute.make_rmem_tensor(cute.make_layout(KVB), Float32)
                    cfv = cute.make_rmem_tensor(cute.make_layout(KVB), Float32)
                    q16.fill(0.0)
                    go16.fill(0.0)
                    cfk.fill(0.0)
                    cfv.fill(0.0)
                    for u in cutlass.range_constexpr(KVB):
                        kc = q4 + u + g
                        if kc < nbt:
                            ir = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    s_kr.iterator + (wi * 32 + kc) * 4, cute.make_layout(4)
                                ),
                                ir,
                            )
                            fr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            fr.store(ir.load().bitcast(Float32))
                            ic = ir[2]
                            pij = fr[0]
                            ds = fr[1]
                            if pij != Float32(0.0) or ds != Float32(0.0):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr_b(mQ, qB, ic, sqn4, Float32, 16), cute.make_layout(4)
                                    ),
                                    q16[None, u],
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr_b(mGo, goB, ic, sgon4, Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    go16[None, u],
                                )
                                cfk[u] = scale * ds * fr[3]
                                cfv[u] = pij
                    for u in cutlass.range_constexpr(KVB):
                        sds = cfk[u]
                        pij = cfv[u]
                        for c2 in cutlass.range_constexpr(2):
                            c = 2 * c2
                            ak = cute.arch.fma_packed_f32x2(
                                (sds, sds), (q16[c, u], q16[c + 1, u]), (acck[c], acck[c + 1])
                            )
                            av = cute.arch.fma_packed_f32x2(
                                (pij, pij), (go16[c, u], go16[c + 1, u]), (accv[c], accv[c + 1])
                            )
                            acck[c] = ak[0]
                            acck[c + 1] = ak[1]
                            accv[c] = av[0]
                            accv[c + 1] = av[1]
            else:
                for q4 in cutlass.range(nbt, unroll=KV_UNROLL):
                    kc = q4 + g
                    valid = kc < nbt
                    ir = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    cute.autovec_copy(
                        cute.make_tensor(s_kr.iterator + (wi * 32 + kc) * 4, cute.make_layout(4)),
                        ir,
                    )
                    fr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    fr.store(ir.load().bitcast(Float32))
                    ic = ir[2]
                    pij = fr[0]
                    ds = fr[1]
                    dsc = fr[3]
                    if valid and (pij != Float32(0.0) or ds != Float32(0.0)):
                        q16 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        go16 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr_b(mQ, qB, ic, sqn4, Float32, 16), cute.make_layout(4)
                            ),
                            q16,
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr_b(mGo, goB, ic, sgon4, Float32, 16), cute.make_layout(4)
                            ),
                            go16,
                        )
                        sds = scale * ds * dsc
                        for c2 in cutlass.range_constexpr(2):
                            c = 2 * c2
                            ak = cute.arch.fma_packed_f32x2(
                                (sds, sds), (q16[c], q16[c + 1]), (acck[c], acck[c + 1])
                            )
                            av = cute.arch.fma_packed_f32x2(
                                (pij, pij), (go16[c], go16[c + 1]), (accv[c], accv[c + 1])
                            )
                            acck[c] = ak[0]
                            acck[c + 1] = ak[1]
                            accv[c] = av[0]
                            accv[c + 1] = av[1]
        if g == 0:
            dkoff = (
                p64 * Int64(sdk_p) + h64 * Int64(sdk_h) + Int64(j) * Int64(sdk_n) + Int64(4 * l8)
            )
            dvoff = (
                p64 * Int64(sdv_p) + h64 * Int64(sdv_h) + Int64(j) * Int64(sdv_n) + Int64(4 * l8)
            )
            ost = cute.make_copy_atom(
                cute.nvgpu.CopyR2GOp(),
                Float32,
                num_bits_per_copy=128,
                store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
            )
            cute.copy(
                ost, acck, cute.make_tensor(gptr(mDk, dkoff, Float32, 16), cute.make_layout(4))
            )
            cute.copy(
                ost, accv, cute.make_tensor(gptr(mDv, dvoff, Float32, 16), cute.make_layout(4))
            )


@cute.jit
def sparse_kv_col2(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mPrec: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    s_kr: cute.Tensor,
    wi: Int32,
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    j: Int32,
    p: Int32,
    hp: Int32,
    lane: Int32,
    NR: Int32,
    NW: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool] = False,
    KVB: cutlass.Constexpr[int] = 2,
):
    if j < N:
        hs = lane >> 4
        l16 = lane & 15
        h = 2 * hp + hs
        p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
        NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
        KM = Int64(min(NW * 32, C_))
        KMi = Int32(min(NW * 32, C_))
        cb = p64 * (N64 + Int64(1)) + Int64(j)
        t0 = ld(mToff, cb)
        t1 = ld(mToff, cb + Int64(1))
        lb = p64 * NR64 * KM
        acck = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
        accv = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
        acck.fill(0.0)
        accv.fill(0.0)
        qB = gbase(mQ, p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(4 * l16), Float32)
        goB = gbase(mGo, p64 * Int64(sgo_p) + h64 * Int64(sgo_h) + Int64(4 * l16), Float32)
        sqn4 = sq_n * Int32(4)
        sgon4 = sgo_n * Int32(4)
        prec0 = (p64 * Int64(HL_) + Int64(2 * hp)) * NR64 * KM * Int64(4)
        prec_hs = NR64 * KM * Int64(4)
        kv_hp = cm_plane_halves(mHm, NW)[0]
        for tb0 in cutlass.range(t0, t1, 32):
            tl = tb0 + lane
            il = Int32(0)
            fw = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            fw.fill(0.0)
            if tl < t1:
                ent = ld(mTlist, lb + Int64(tl))
                il = ent // KMi
                roff = Int64(ent) * Int64(4)
                hrow = (p64 * NR64 + Int64(il)) * Int64(H_) + Int64(2 * hp)
                hm2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(gptr(mHm, hrow, Float32, 8), cute.make_layout(2)), hm2
                )
                for hz in cutlass.range_constexpr(2):
                    if hm2[hz] != Float32(0.0):
                        rbase = prec0 + Int64(hz) * prec_hs + roff
                        r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mPrec, rbase, Float32, 8), cute.make_layout(2)),
                            r2,
                        )
                        fw[4 * hz] = r2[0]
                        fw[4 * hz + 1] = r2[1]
                        fw[4 * hz + 3] = ld(mPrec, kv_hp + rbase + Int64(3))
            iw = cute.make_rmem_tensor(cute.make_layout(8), Int32)
            iw.store(fw.load().bitcast(Int32))
            iw[2] = il
            iw[6] = il
            nbt = t1 - tb0
            if nbt > 32:
                nbt = Int32(32)
            cute.arch.sync_warp()
            cute.autovec_copy(
                iw, cute.make_tensor(s_kr.iterator + (wi * 32 + lane) * 8, cute.make_layout(8))
            )
            cute.arch.sync_warp()
            for q4 in cutlass.range(0, nbt, KVB, unroll=1):
                q16 = cute.make_rmem_tensor(cute.make_layout((4, 2, KVB)), Float32)
                go16 = cute.make_rmem_tensor(cute.make_layout((4, 2, KVB)), Float32)
                cfk = cute.make_rmem_tensor(cute.make_layout(KVB), Float32)
                cfv = cute.make_rmem_tensor(cute.make_layout(KVB), Float32)
                q16.fill(0.0)
                go16.fill(0.0)
                cfk.fill(0.0)
                cfv.fill(0.0)
                for u in cutlass.range_constexpr(KVB):
                    kc = q4 + u
                    if kc < nbt:
                        ir = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                s_kr.iterator + (wi * 32 + kc) * 8 + 4 * hs, cute.make_layout(4)
                            ),
                            ir,
                        )
                        fr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        fr.store(ir.load().bitcast(Float32))
                        ic = ir[2]
                        pij = fr[0]
                        ds = fr[1]
                        if pij != Float32(0.0) or ds != Float32(0.0):
                            qjB = qB + Int64(ic) * Int64(sqn4)
                            gojB = goB + Int64(ic) * Int64(sgon4)
                            for sg in cutlass.range_constexpr(2):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            Float32,
                                            qjB + Int64(256 * sg),
                                            mQ.memspace,
                                            assumed_align=16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    q16[None, sg, u],
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            Float32,
                                            gojB + Int64(256 * sg),
                                            mGo.memspace,
                                            assumed_align=16,
                                        ),
                                        cute.make_layout(4),
                                    ),
                                    go16[None, sg, u],
                                )
                            cfk[u] = scale * ds * fr[3]
                            cfv[u] = pij
                for u in cutlass.range_constexpr(KVB):
                    sds = cfk[u]
                    pij = cfv[u]
                    for sg in cutlass.range_constexpr(2):
                        for c2 in cutlass.range_constexpr(2):
                            c = 2 * c2
                            ak = cute.arch.fma_packed_f32x2(
                                (sds, sds),
                                (q16[c, sg, u], q16[c + 1, sg, u]),
                                (acck[c, sg], acck[c + 1, sg]),
                            )
                            av = cute.arch.fma_packed_f32x2(
                                (pij, pij),
                                (go16[c, sg, u], go16[c + 1, sg, u]),
                                (accv[c, sg], accv[c + 1, sg]),
                            )
                            acck[c, sg] = ak[0]
                            acck[c + 1, sg] = ak[1]
                            accv[c, sg] = av[0]
                            accv[c + 1, sg] = av[1]
        dkoff = p64 * Int64(sdk_p) + h64 * Int64(sdk_h) + Int64(j) * Int64(sdk_n) + Int64(4 * l16)
        dvoff = p64 * Int64(sdv_p) + h64 * Int64(sdv_h) + Int64(j) * Int64(sdv_n) + Int64(4 * l16)
        ost = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            Float32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
        )
        for sg in cutlass.range_constexpr(2):
            cute.copy(
                ost,
                acck[None, sg],
                cute.make_tensor(
                    gptr(mDk, dkoff + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                ),
            )
            cute.copy(
                ost,
                accv[None, sg],
                cute.make_tensor(
                    gptr(mDv, dvoff + Int64(64 * sg), Float32, 16), cute.make_layout(4)
                ),
            )


@cute.jit
def sparse_kv_col_sp(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mPrec: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    s_kr: cute.Tensor,
    s_red: cute.Tensor,
    wi: Int32,
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    j: Int32,
    p: Int32,
    h: Int32,
    lane: Int32,
    ksub: Int32,
    NR: Int32,
    NW: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool],
    KVB: cutlass.Constexpr[int],
    KSP: cutlass.Constexpr[int],
):
    inc = j < N
    p64, N64, h64 = (Int64(p), Int64(N), Int64(h))
    NR64 = Int64(NR) if cutlass.const_expr(RECT) else N64
    KM = Int64(min(NW * 32, C_))
    KMi = Int32(min(NW * 32, C_))
    cb = p64 * (N64 + Int64(1)) + Int64(j)
    t0 = Int32(0)
    t1 = Int32(0)
    if inc:
        t0 = ld(mToff, cb)
        t1 = ld(mToff, cb + Int64(1))
    lb = p64 * NR64 * KM
    acck = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    accv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    acck.fill(0.0)
    accv.fill(0.0)
    qbh = p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(4 * lane)
    gobh = p64 * Int64(sgo_p) + h64 * Int64(sgo_h) + Int64(4 * lane)
    pbh = (p64 * Int64(HL_) + h64) * NR64
    kv_hp = cm_plane_halves(mHm, NW)[0]
    for tb0 in cutlass.range(t0, t1, 32):
        tl = tb0 + lane
        il = Int32(0)
        pl = Float32(0.0)
        dl = Float32(0.0)
        cl = Float32(0.0)
        if tl < t1:
            ent = ld(mTlist, lb + Int64(tl))
            il = ent // KMi
            kk = ent - il * KMi
            if ld(mHm, (p64 * NR64 + Int64(il)) * Int64(H_) + h64) != Float32(0.0):
                r2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mPrec, ((pbh + Int64(il)) * KM + Int64(kk)) * Int64(4), Float32, 8),
                        cute.make_layout(2),
                    ),
                    r2,
                )
                pl = r2[0]
                dl = r2[1]
                cl = ld(mPrec, kv_hp + ((pbh + Int64(il)) * KM + Int64(kk)) * Int64(4) + Int64(3))
        nbt = t1 - tb0
        if nbt > 32:
            nbt = Int32(32)
        fw = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        fw[0] = pl
        fw[1] = dl
        fw[2] = Float32(0.0)
        fw[3] = cl
        iw = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        iw.store(fw.load().bitcast(Int32))
        iw[2] = il
        cute.arch.sync_warp()
        cute.autovec_copy(
            iw, cute.make_tensor(s_kr.iterator + (wi * 32 + lane) * 4, cute.make_layout(4))
        )
        cute.arch.sync_warp()
        for q4 in cutlass.range(KVB * ksub, nbt, KVB * KSP, unroll=1):
            q16 = cute.make_rmem_tensor(cute.make_layout((4, KVB)), Float32)
            go16 = cute.make_rmem_tensor(cute.make_layout((4, KVB)), Float32)
            cfk = cute.make_rmem_tensor(cute.make_layout(KVB), Float32)
            cfv = cute.make_rmem_tensor(cute.make_layout(KVB), Float32)
            q16.fill(0.0)
            go16.fill(0.0)
            cfk.fill(0.0)
            cfv.fill(0.0)
            for u in cutlass.range_constexpr(KVB):
                kc = q4 + u
                if kc < nbt:
                    ir = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    cute.autovec_copy(
                        cute.make_tensor(s_kr.iterator + (wi * 32 + kc) * 4, cute.make_layout(4)),
                        ir,
                    )
                    fr = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    fr.store(ir.load().bitcast(Float32))
                    ic = ir[2]
                    pij = fr[0]
                    ds = fr[1]
                    if pij != Float32(0.0) or ds != Float32(0.0):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mQ, qbh + Int64(ic) * Int64(sq_n), Float32, 16),
                                cute.make_layout(4),
                            ),
                            q16[None, u],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mGo, gobh + Int64(ic) * Int64(sgo_n), Float32, 16),
                                cute.make_layout(4),
                            ),
                            go16[None, u],
                        )
                        cfk[u] = scale * ds * fr[3]
                        cfv[u] = pij
            for u in cutlass.range_constexpr(KVB):
                sds = cfk[u]
                pij = cfv[u]
                for c2 in cutlass.range_constexpr(2):
                    c = 2 * c2
                    ak = cute.arch.fma_packed_f32x2(
                        (sds, sds), (q16[c, u], q16[c + 1, u]), (acck[c], acck[c + 1])
                    )
                    av = cute.arch.fma_packed_f32x2(
                        (pij, pij), (go16[c, u], go16[c + 1, u]), (accv[c], accv[c + 1])
                    )
                    acck[c] = ak[0]
                    acck[c + 1] = ak[1]
                    accv[c] = av[0]
                    accv[c + 1] = av[1]
    rbase = wi * 256
    for c in cutlass.range_constexpr(4):
        s_red[rbase + 8 * lane + c] = acck[c]
        s_red[rbase + 8 * lane + 4 + c] = accv[c]
    cute.arch.barrier()
    gbase = (wi - ksub) * 256
    for c in cutlass.range_constexpr(4):
        acck[c] = s_red[gbase + 8 * lane + c]
        accv[c] = s_red[gbase + 8 * lane + 4 + c]
    for s in cutlass.range_constexpr(KSP - 1):
        ob = gbase + (s + 1) * 256
        for c in cutlass.range_constexpr(4):
            acck[c] = acck[c] + s_red[ob + 8 * lane + c]
            accv[c] = accv[c] + s_red[ob + 8 * lane + 4 + c]
    if inc and ksub == 0:
        dkoff = p64 * Int64(sdk_p) + h64 * Int64(sdk_h) + Int64(j) * Int64(sdk_n) + Int64(4 * lane)
        dvoff = p64 * Int64(sdv_p) + h64 * Int64(sdv_h) + Int64(j) * Int64(sdv_n) + Int64(4 * lane)
        ost = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            Float32,
            num_bits_per_copy=128,
            store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
        )
        cute.copy(ost, acck, cute.make_tensor(gptr(mDk, dkoff, Float32, 16), cute.make_layout(4)))
        cute.copy(ost, accv, cute.make_tensor(gptr(mDv, dvoff, Float32, 16), cute.make_layout(4)))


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
    mDpar64: cute.Tensor,
    mDpar: cute.Tensor,
    N: Int32,
    scale: Float32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    NW: cutlass.Constexpr[int],
    NR: Int32,
    RECT: cutlass.Constexpr[bool],
    EARLY: cutlass.Constexpr[bool] = False,
    LATE: cutlass.Constexpr[bool] = False,
    PREZ: cutlass.Constexpr[bool] = False,
    KVB: cutlass.Constexpr[int] = 1,
    ZOV: cutlass.Constexpr[bool] = False,
    ZH0: cutlass.Constexpr[int] = 0,
    ZNH: cutlass.Constexpr[int] = 0,
    NOCAST: cutlass.Constexpr[bool] = False,
    ZF: cutlass.Constexpr[int] = 0,
    KVNW: cutlass.Constexpr[bool] = False,
    KSP: cutlass.Constexpr[int] = 1,
    KNT: cutlass.Constexpr[int] = SP_NT,
    KV2H: cutlass.Constexpr[bool] = False,
    RBMAJ: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(not LATE and not KVNW):
        cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(EARLY or KVNW):
        cute.arch.griddepcontrol_launch_dependents()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    if cutlass.const_expr(RBMAJ):
        h, p, jb = cute.arch.block_idx()
        _, _, gx = cute.arch.grid_dim()
    else:
        jb, p, h = cute.arch.block_idx()
        gx, _, _ = cute.arch.grid_dim()
    smem = cutlass.utils.SmemAllocator()
    s_kr = smem.allocate_tensor(
        Int32,
        cute.make_layout((8 if cutlass.const_expr(KV2H) else 4) * 32 * (KNT // 32)),
        byte_alignment=16,
    )
    s_red = None
    if cutlass.const_expr(KSP > 1):
        s_red = smem.allocate_tensor(
            Float32, cute.make_layout(256 * (KNT // 32)), byte_alignment=16
        )
    if cutlass.const_expr(LATE):
        gx = gx - 1
        if jb == gx:
            if cutlass.const_expr(NOCAST):
                if p == 0 and h == 0:
                    cute.arch.griddepcontrol_wait()
            else:
                cute.arch.griddepcontrol_wait()
                if h == 0 and wi == 0 and lane < 6:
                    off = Int64(p) * Int64(6) + Int64(lane)
                    st(mDpar, off, Float32(ld(mDpar64, off)))
    if cutlass.const_expr(KSP > 1):
        j = jb * (KNT // 32 // KSP) + wi // KSP
        if cutlass.const_expr(LATE):
            if jb == gx:
                j = N
        sparse_kv_col_sp(
            mQ,
            mGo,
            mHm,
            mToff,
            mTlist,
            mPrec,
            mDk,
            mDv,
            s_kr,
            s_red,
            wi,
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
            j,
            p,
            h,
            lane,
            wi % KSP,
            NR if cutlass.const_expr(RECT) else N,
            NW,
            RECT,
            KVB,
            KSP,
        )
    else:
        j = jb * (KNT // 32) + wi
        if cutlass.const_expr(LATE):
            if jb == gx:
                j = N
        jstep = gx * (KNT // 32)
        while j < N:
            if cutlass.const_expr(KV2H):
                sparse_kv_col2(
                    mQ,
                    mGo,
                    mHm,
                    mToff,
                    mTlist,
                    mPrec,
                    mDk,
                    mDv,
                    s_kr,
                    wi,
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
                    j,
                    p,
                    h,
                    lane,
                    NR if cutlass.const_expr(RECT) else N,
                    NW,
                    RECT,
                    KVB,
                )
            else:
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
                    s_kr,
                    wi,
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
                    j,
                    p,
                    h,
                    lane,
                    NR if cutlass.const_expr(RECT) else N,
                    NW,
                    False,
                    RECT,
                    PREZ,
                    KVB,
                )
            j = j + jstep


@cute.kernel
def k_list_bwd_kv_tail(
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
    mDpar64: cute.Tensor,
    mDnbr: cute.Tensor,
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mToff: cute.Tensor,
    mTlist: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    N: Int32,
    NLB: Int32,
    GXKV: Int32,
    scale: Float32,
    list_cutoff: Float32,
    cubic: Float32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    NW: cutlass.Constexpr[int],
    LBS: cutlass.Constexpr[int],
    KVB: cutlass.Constexpr[int],
    KV2H: cutlass.Constexpr[bool],
):
    """Late small-call tail: independent row-owned list backward and column-owned KV work in one 128-thread grid."""
    bx, p, _ = cute.arch.block_idx()
    nkv = GXKV * (HL_ // 2 if cutlass.const_expr(KV2H) else HL_)
    if bx < NLB:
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
            mDpar64,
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
            True,
            False,
            LBS,
            N,
            Int32(0),
            False,
            LB_SRING,
            True,
            4,
        )
    elif bx < NLB + nkv:
        lane = cute.arch.lane_idx()
        wi = cute.arch.warp_idx()
        kvb = bx - NLB
        h = kvb // GXKV
        jb = kvb - h * GXKV
        smem = cutlass.utils.SmemAllocator()
        s_kr = smem.allocate_tensor(
            Int32,
            cute.make_layout((8 if cutlass.const_expr(KV2H) else 4) * 32 * (SP_NT // 32)),
            byte_alignment=16,
        )
        j = jb * (SP_NT // 32) + wi
        jstep = GXKV * (SP_NT // 32)
        while j < N:
            if cutlass.const_expr(KV2H):
                sparse_kv_col2(
                    mQ,
                    mGo,
                    mHm,
                    mToff,
                    mTlist,
                    mPrec,
                    mDk,
                    mDv,
                    s_kr,
                    wi,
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
                    j,
                    p,
                    h,
                    lane,
                    N,
                    NW,
                    False,
                    KVB,
                )
            else:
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
                    s_kr,
                    wi,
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
                    j,
                    p,
                    h,
                    lane,
                    N,
                    NW,
                    False,
                    False,
                    False,
                    KVB,
                )
            j = j + jstep
    elif p == 0:
        cute.arch.griddepcontrol_wait()


@cute.kernel
def k_pre(
    mGo: cute.Tensor,
    mO: cute.Tensor,
    mHm: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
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
    mDpar64: cute.Tensor,
    nzw: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    NSB: Int32,
    NPB: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    list_cutoff: Float32,
    NW: cutlass.Constexpr[int],
    ZERO_GEOM: cutlass.Constexpr[bool],
    SPLIT: cutlass.Constexpr[bool] = True,
    ZERO_TC: cutlass.Constexpr[bool] = False,
    LIST_ONLY: cutlass.Constexpr[bool] = False,
    RECT: cutlass.Constexpr[bool] = False,
    WANT_PARAMS: cutlass.Constexpr[bool] = True,
    PDL_EARLY: cutlass.Constexpr[bool] = False,
    mDkZ: cute.Tensor = None,
    mDvZ: cute.Tensor = None,
    NZB: Int32 = 0,
    sdk_p: Int32 = 0,
    sdk_h: Int32 = 0,
    sdk_n: Int32 = 0,
    sdv_p: Int32 = 0,
    sdv_h: Int32 = 0,
    sdv_n: Int32 = 0,
    ZDK: cutlass.Constexpr[bool] = False,
    FSCAN: cutlass.Constexpr[bool] = False,
    PFS: cutlass.Constexpr[bool] = True,
    NO_DQZ: cutlass.Constexpr[bool] = False,
    PRE_LAST_WAIT: cutlass.Constexpr[bool] = False,
    mDposA: cute.Tensor = None,
    mDnbrA: cute.Tensor = None,
    P1ACC: cutlass.Constexpr[bool] = False,
):
    bxr, p, _ = cute.arch.block_idx()
    gxp, gp, _ = cute.arch.grid_dim()
    if cutlass.const_expr(HL_ >= 8):
        lid = p * gxp + bxr
        bxr = lid // gp
        p = lid - bxr * gp
    bx = bxr
    if cutlass.const_expr(PRE_PREP_FIRST):
        if bxr < NPB:
            bx = bxr + NSB
        elif bxr < NPB + NSB:
            bx = bxr - NPB
    if cutlass.const_expr(PDL_EARLY):
        cute.arch.griddepcontrol_launch_dependents()
    ntile = cute.ceil_div(N, TILE)
    if bx < NSB:
        if cutlass.const_expr(not P1ACC):
            tza, _, _ = cute.arch.thread_idx()
            NRk = NR if cutlass.const_expr(RECT) else N
            rv = C_ * 3 // 4
            nq = (NRk - bx * 4) * rv
            nq = 4 * rv if nq > 4 * rv else nq
            zb0 = (Int64(p) * Int64(NRk) + Int64(bx * 4)) * Int64(C_ * 3)
            for za_it in cutlass.range_constexpr((4 * rv + NTHR - 1) // NTHR):
                za = za_it * NTHR + tza
                if za < nq:
                    zb = zb0 + Int64(za) * Int64(4)
                    a4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mDnbrA, zb, Float32, 16), cute.make_layout(4)), a4
                    )
                    cute.autovec_copy(
                        a4, cute.make_tensor(gptr(mDnbr, zb, Float32, 16), cute.make_layout(4))
                    )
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
                iz = bx * 4 + tz if tz < 4 else N
                if tz < 4 and iz < N or (tz == 4 and bx == 0):
                    st(mTcnt, Int64(p) * (Int64(N) + Int64(1)) + Int64(iz), Int32(0))
                    if cutlass.const_expr(FSCAN):
                        _, npk_z, _ = cute.arch.grid_dim()
                        st(
                            mTcnt,
                            (Int64(npk_z) + Int64(p)) * (Int64(N) + Int64(1)) + Int64(iz),
                            Int32(0),
                        )
        if cutlass.const_expr(ZERO_GEOM and (not RECT)):
            tz_, _, _ = cute.arch.thread_idx()
            if tz_ < 12:
                iz = bx * 4 + tz_ // 3
                dc = tz_ - tz_ // 3 * 3
                if iz < N:
                    st(
                        mDposw,
                        (Int64(p) * Int64(N) + Int64(iz)) * Int64(3) + Int64(dc),
                        ld(mDposA, (Int64(p) * Int64(N) + Int64(iz)) * Int64(3) + Int64(dc)),
                    )
        dense_delta_zero_body(
            mGo,
            mO,
            mHm,
            mDelta,
            mDq,
            Int64(sgo_p),
            Int64(sgo_n),
            Int64(sgo_h),
            sdq_p,
            sdq_h,
            sdq_n,
            NR if cutlass.const_expr(RECT) else N,
            bx,
            p,
            NO_DQZ,
        )
        tzd, _, _ = cute.arch.thread_idx()
        if bx == 0 and tzd < 6:
            st(mDpar64, Int64(p) * Int64(6) + Int64(tzd), Float32(0.0))
    elif bx < NSB + NPB:
        (prep_body_pf if PREP_PF and PFS else prep_body)(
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
            WANT_PARAMS,
            LIST_ONLY,
        )
        if cutlass.const_expr(ZERO_GEOM and False):
            tidx, _, _ = cute.arch.thread_idx()
            rb0 = (bx - NSB) * 8
            z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            z4.fill(0.0)
            rv = C_ * 3 // 4
            for z in cutlass.range(tidx, 8 * rv, NTHR):
                rr = z // rv
                q = z - rr * rv
                if rb0 + rr < N:
                    off = (Int64(p) * Int64(N) + Int64(rb0 + rr)) * Int64(C_ * 3) + Int64(q * 4)
                    cute.autovec_copy(
                        z4, cute.make_tensor(gptr(mDnbr, off, Float32, 16), cute.make_layout(4))
                    )
    elif cutlass.const_expr(ZDK) and bx >= gxp - NZB:
        tz, _, _ = cute.arch.thread_idx()
        zb = bx - (gxp - NZB)
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        pz = Int64(p)
        for it in cutlass.range_constexpr(ZF_CPB * 2 * (H_ - HL_) * (DH_ // 4) // NTHR):
            idx = it * NTHR + tz
            c4 = idx % (DH_ // 4)
            r = idx // (DH_ // 4)
            hh = r % (H_ - HL_)
            r2 = r // (H_ - HL_)
            col = zb * ZF_CPB + r2 // 2
            if col < N:
                if r2 % 2 == 0:
                    cute.autovec_copy(
                        z4,
                        cute.make_tensor(
                            gptr(
                                mDkZ,
                                pz * Int64(sdk_p)
                                + Int64(HL_ + hh) * Int64(sdk_h)
                                + Int64(col) * Int64(sdk_n)
                                + Int64(4 * c4),
                                Float32,
                                16,
                            ),
                            cute.make_layout(4),
                        ),
                    )
                else:
                    cute.autovec_copy(
                        z4,
                        cute.make_tensor(
                            gptr(
                                mDvZ,
                                pz * Int64(sdv_p)
                                + Int64(HL_ + hh) * Int64(sdv_h)
                                + Int64(col) * Int64(sdv_n)
                                + Int64(4 * c4),
                                Float32,
                                16,
                            ),
                            cute.make_layout(4),
                        ),
                    )
    elif cutlass.const_expr(RECT):
        tz, _, _ = cute.arch.thread_idx()
        gxz, gyz, _ = cute.arch.grid_dim()
        nzc = gxz - NSB - NPB - NZB
        nstep = Int64(gyz) * Int64(nzc) * Int64(NTHR)
        t0 = (Int64(p) * Int64(nzc) + Int64(bx - NSB - NPB)) * Int64(NTHR) + Int64(tz)
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        P64z = Int64(gyz)
        N64z = Int64(N)
        nDp = P64z * N64z * Int64(3)
        nDp4 = nDp // Int64(4)
        itp = Int32((nDp4 - t0 + nstep - Int64(1)) // nstep)
        for it in cutlass.range(itp):
            t = t0 + Int64(it) * nstep
            a4p = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for c in cutlass.range_constexpr(4):
                a4p[c] = ld(mDposA, t * Int64(4) + Int64(c))
            for c in cutlass.range_constexpr(4):
                st(mDposw, t * Int64(4) + Int64(c), a4p[c])
        if t0 < nDp - nDp4 * Int64(4):
            st(mDposw, nDp4 * Int64(4) + t0, ld(mDposA, nDp4 * Int64(4) + t0))
        nTc = P64z * (N64z + Int64(1))
        itc = Int32((nTc - t0 + nstep - Int64(1)) // nstep)
        for it in cutlass.range(itc):
            st(mTcnt, t0 + Int64(it) * nstep, Int32(0))
    else:
        dblk = bx - NSB - NPB
        dense_body(
            mPos,
            mAmask,
            mSid,
            mPar,
            mHm,
            mDg,
            N,
            min(NW * 32, C_),
            dblk // ntile,
            dblk % ntile,
            p,
            SPLIT,
        )
    if cutlass.const_expr(PRE_LAST_WAIT):
        cute.arch.griddepcontrol_wait()


@cute.jit
def dq_cast_body(
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mHm: cute.Tensor,
    N: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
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
    N: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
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
    N: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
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
        dst = p64 * Int64(sdq_p) + Int64(h) * Int64(sdq_h) + Int64(n) * Int64(sdq_n) + Int64(c8)
        cute.autovec_copy(f8, cute.make_tensor(gptr(mDq, dst, Float32, 16), cute.make_layout(8)))


ZF_NT = 256
ZF_CPB = 8
ZOV = True
ZOV_ZFRAC = 40
ZOV_ZFRAC_NARROW = 0
ZOV_COLS_PER_ROW = 32
ZL2_HINT = 0x12F0000000000000
if not ((ZF_CPB * 2 * H_ * (DH_ // 4)) % ZF_NT == 0):
    raise AssertionError()


@cute.jit
def cut_taper(d, c, dl):
    rdl = Float32(1.0) / dl
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    return (t, tp)


@cute.jit
def cut_cap_l2(x2):
    a2 = Float32(_CM_KNEE * 1.4426950408889634)
    w2 = Float32(_CM_W * 1.4426950408889634)
    ax = cute.arch.fmax(x2, -x2)
    big = ax > a2
    e = cute.math.exp2(a2 - ax, approx=True, ftz=True)
    r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
    y = a2 + w2 * ((Float32(1.0) - e) * r)
    ys = y if x2 >= Float32(0.0) else -y
    c = ys if big else x2
    g = Float32(4.0) * e * (r * r) if big else Float32(1.0)
    return (c, g)


@cute.jit
def cm_satp(ws, y):
    ay = cute.arch.fmax(y, -y)
    tt = cute.arch.fmin(
        cute.arch.fmax((ay - Float32(_GC_A)) * Float32(1.0 / _GC_W), Float32(0.0)), Float32(1.0)
    )
    f = Float32(1.0) if ws > Float32(0.0) else Float32(1.0) - tt * tt
    return f


def cm_plane_halves(mHm, NW):
    rows = Int64(cute.size(mHm)) // Int64(H_)
    return (rows * Int64(HL_) * Int64(min(NW * 32, C_)) * Int64(4), rows * Int64(HL_) * Int64(C_))


QKV_NT = 128
QKV2 = True
QKV_KEEP = 96
QKV_KEEP_HS = 2 * QKV_KEEP + 16
QKV_KEEP_WS = 2 * QKV_KEEP_HS
LB_W2 = True
KV_SREC = True
KV2 = True
GATE_V2 = GATE_IPS == 1 and HL_ % 2 == 0 and (HL_ // 2 <= 8)
GV_KP = HL_ // 2
if not (HL_ <= 32):
    raise AssertionError("compact_dual: dense-relative rowbits fit one Int32 warp ballot")
if not (2 * min(HL_, 16) <= 32):
    raise AssertionError("compact_dual: k_gate maps each z tile to at most 16 list heads")
if not (HL_ % 2 == 0):
    raise AssertionError("compact_dual: list_bwd_body lane parity hsel owns heads 2 k + hsel")
if not (HL_ * NB_ % 128 == 0):
    raise AssertionError("compact_dual: k_gate zeroes a dgk row in 128-float warp chunks")
if not (H_ % 8 == 0 and (HL_ + 7) // 8 * 8 <= H_):
    raise AssertionError("compact_dual: stream_body warp-per-head loads (8 warps)")
if not (H_ - HL_ == HL_):
    raise AssertionError(
        "compact_dual: dposw planes are indexed by dense head h - HL_ but sized HL_ (1:1)"
    )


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
    mDpos: cute.Tensor,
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
    mDpar64: cute.Tensor,
    mDnbrA: cute.Tensor,
    mDposA: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    scale: Float32,
    list_cutoff: Float32,
    cubic: Float32,
    n_sm: Int32,
    nzw: Int32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sgq_p: Int32,
    sgq_n: Int32,
    sgq_h: Int32,
    sgk_p: Int32,
    sgk_n: Int32,
    sgk_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    stream: cuda.CUstream,
    NW: cutlass.Constexpr[int],
    which: cutlass.Constexpr[int] = -1,
    dbg: cutlass.Constexpr[int] = 0,
    attn_grid: cutlass.Constexpr[int] = 0,
    want_geom: cutlass.Constexpr[bool] = True,
    want_params: cutlass.Constexpr[bool] = True,
    list_only: cutlass.Constexpr[bool] = False,
    sparse: cutlass.Constexpr[bool] = False,
    lb_occ4: cutlass.Constexpr[bool] = False,
    rsplit: cutlass.Constexpr[int] = 1,
    gsplit: cutlass.Constexpr[int] = 1,
    rect: cutlass.Constexpr[bool] = False,
    lb_nowait: cutlass.Constexpr[bool] = False,
    part: cutlass.Constexpr[int] = 0,
    pre_pdl: cutlass.Constexpr[bool] = False,
    prez: cutlass.Constexpr[bool] = False,
    lbw: cutlass.Constexpr[int] = 4,
    lbw_mb: cutlass.Constexpr[int] = 1,
    qtiny: cutlass.Constexpr[bool] = False,
    zov: cutlass.Constexpr[bool] = False,
    zdk: cutlass.Constexpr[bool] = False,
    zfrac: cutlass.Constexpr[int] = 0,
    qwide: cutlass.Constexpr[bool] = False,
    fscan: cutlass.Constexpr[bool] = False,
    pfs: cutlass.Constexpr[bool] = True,
    qsp: cutlass.Constexpr[int] = 1,
    qspnt: cutlass.Constexpr[int] = SP_NT,
    qspmb: cutlass.Constexpr[int] = 0,
    ksp: cutlass.Constexpr[int] = 1,
    lbf: cutlass.Constexpr[bool] = False,
    qbig: cutlass.Constexpr[bool] = False,
    zpre: cutlass.Constexpr[bool] = False,
    pre_last: cutlass.Constexpr[bool] = False,
    qnt2: cutlass.Constexpr[int] = 0,
    knt2: cutlass.Constexpr[int] = 0,
    kcarve: cutlass.Constexpr[int] = KV_CARVEOUT,
    kv2h: cutlass.Constexpr[bool] = False,
    tail_fuse: cutlass.Constexpr[bool] = False,
    lbh: cutlass.Constexpr[int] = 1,
    p1acc: cutlass.Constexpr[bool] = False,
    sring_reuse: cutlass.Constexpr[bool] = False,
    premb: cutlass.Constexpr[int] = 0,
    rbmaj: cutlass.Constexpr[bool] = False,
    gate_pack_major: cutlass.Constexpr[bool] = False,
):
    KNTc = SP_BIG if cutlass.const_expr(qbig) else SP_NT
    KMINB = SP_BIG_MINB if cutlass.const_expr(qbig) else SP_MINB
    KNTk = KNTc
    KVBc = 4 if cutlass.const_expr(qtiny) else (KVB_BIG if cutlass.const_expr(qbig) else KVB_DEF)
    LBF5 = part == 5 and lbf
    KV2 = kv2h and not prez and not zov and not qtiny
    KVZ = HL_ // 2 if cutlass.const_expr(KV2) else HL_
    SP = NW > NWT or sparse
    LB_NOWAIT = lb_nowait and SP and list_only
    TAIL_FUSE = (
        tail_fuse
        and LBF5
        and LB_NOWAIT
        and want_geom
        and (not want_params)
        and (not rect)
        and (not prez)
        and lbw == 4
        and KNTk == SP_NT
    )
    TAIL_KV2 = KV2 or (TAIL_FUSE and p1acc and kv2h and HL_ == 8)
    TAIL_KVZ = HL_ // 2 if cutlass.const_expr(TAIL_KV2) else HL_
    TAIL_KVB = KVB_DEF if cutlass.const_expr(TAIL_KV2 and not KV2 and qtiny) else KVBc
    FUSE_TRANSPOSE = SP and (NW <= NWT or list_only)
    FUSE_TFILL = SP and (NW <= 129 or list_only)
    NRk = NR if cutlass.const_expr(rect) else N
    ntile = cute.ceil_div(N, TILE)
    nrb = cute.ceil_div(NRk, 8)
    _ngb = cute.ceil_div(N, 4)
    lb_rows = TILE
    lb_tiles = cute.ceil_div(NRk, lb_rows)
    lb_threads = 32 * lbw if cutlass.const_expr(want_geom) else NTHR
    lb_minblocks = (
        LBH_MINB
        if cutlass.const_expr(lbh > 1)
        else lbw_mb
        if cutlass.const_expr(lbw >= 8)
        else 4
        if cutlass.const_expr(
            want_geom
            and (
                NW > NWT
                and (_VH_LB_OCC4_RING if HL_ >= LB_RING_LARGE_HL else _VH_LB_OCC4_R3)
                or (lb_occ4 and _VH_LB_OCC4)
            )
        )
        else 3
    )
    GSPL = gsplit if cutlass.const_expr(GATE_W == 1) else 1
    LBSPL = (
        min(rsplit, lbw)
        if cutlass.const_expr(want_geom and (NW <= NWT or HL_ >= LB_RING_LARGE_HL))
        else 1
    )
    UQ_LIST = SP and list_only and (NW >= UQ_MIN_NW)
    PAR_TSCAN = list_only and NW >= TS_PAR_NW
    GATE_CSC = UQ_LIST and GSPL == 1
    FSCAN = (
        fscan
        and SP
        and FUSE_TFILL
        and (FUSE_TRANSPOSE or GATE_CSC)
        and (not PAR_TSCAN)
        and (not rect)
        and (not zov)
    )
    assert part != 6 or (FSCAN and LB_NOWAIT), (  # noqa: S101
        "part 6 needs the fused scan and the no-wait kv / list_bwd variants"
    )  # noqa: S101
    _nDn = Int64(P) * Int64(N) * Int64(C_ * 3)
    _nDp = Int64(P) * Int64(N) * Int64(3)
    NSB = cute.ceil_div(NRk, 4)
    gx_pre = NSB + nrb + (ntile * ntile if cutlass.const_expr(not SP) else 0)
    if cutlass.const_expr(rect):
        gx_pre = gx_pre + cute.ceil_div(N, 32)
    nzb = cute.ceil_div(N, ZF_CPB) if cutlass.const_expr(zdk) else Int32(0)
    gx_pre = gx_pre + nzb
    if cutlass.const_expr(part != 2 and part != 3 and part != 4 and part != 5 and part != 6):
        k_pre(
            mGo,
            mO,
            mHm,
            mDelta,
            mDqw,
            mDq,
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
            mDpar64,
            nzw,
            N,
            NR,
            row0,
            NSB,
            nrb,
            sgo_p,
            sgo_n,
            sgo_h,
            sdq_p,
            sdq_h,
            sdq_n,
            list_cutoff,
            NW,
            True,
            want_geom,
            SP,
            list_only,
            rect,
            want_params,
            pre_pdl,
            mDk,
            mDv,
            nzb,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            zdk,
            FSCAN,
            pfs,
            zpre and not rect,
            pre_last,
            mDposA,
            mDnbrA,
            p1acc,
        ).launch(
            grid=(gx_pre, P, 1),
            block=(NTHR, 1, 1),
            stream=stream,
            use_pdl=(part != 2 and part != 3 and prez and (not zov or zfrac > 0)) or pre_last,
            preferred_smem_carveout=PRE_CARVEOUT if cutlass.const_expr(pfs) else None,
            **{"min_blocks_per_mp": PRE_MINB}
            if cutlass.const_expr(_MINBLK and (not SP))
            else {"min_blocks_per_mp": premb}
            if cutlass.const_expr(_MINBLK and premb > 0)
            else {},
        )
    _tiled_mma_sdp = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (4, 2, 1), permutation_mnk=(64, 32, 16)
    )
    _gmem_copy = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        ),
        cute.make_ordered_layout((NTHR // 8, 8), order=(1, 0)),
        cute.make_layout((1, 8)),
    )
    ORDF = not SP and (not list_only)
    attn_x_o = ntile
    if cutlass.const_expr(attn_grid == 2):
        attn_x_o = 1
    _n_units_o = Int32(H_) * P * attn_x_o
    if cutlass.const_expr((which < 0 or which >= 1) and part != 1 and part != 3 and part != 5):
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
            (part == 2 or part == 6) and not zov,
            (part == 4 or part == 14)
            and not (FSCAN and qtiny and not qwide)
            and not (GTRIG_OFF_HL4 and HL_ <= 4 and not qwide and not rect),
            part == 6,
            mDnbrA,
            mDq,
            mDk,
            mDv,
            sdq_p,
            sdq_h,
            sdq_n,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            zpre and not rect,
            p1acc,
        ).launch(
            grid=(
                cute.ceil_div(NRk, GATE_W) * GSPL + (1 if cutlass.const_expr(ORDF) else 0),
                P,
                (HL_ + 15) // 16,
            ),
            block=(32 * GATE_W, 1, 1),
            stream=stream,
            use_pdl=True,
            **{"min_blocks_per_mp": (GATE_MINB_DIRECT if GATE_DIRECT else GATE_MINB)}
            if _MINBLK
            else {},
        )
        if cutlass.const_expr(PAR_TSCAN):
            k_tscan_a(mTcnt, mTsum, N).launch(
                grid=(cute.ceil_div(N + 1, TS_CH), P, 1),
                block=(NTHR, 1, 1),
                stream=stream,
                use_pdl=True,
            )
            k_tscan_b(mTcnt, mToff, mTsum, N).launch(
                grid=(cute.ceil_div(N + 1, TS_CH), P, 1),
                block=(NTHR, 1, 1),
                stream=stream,
                use_pdl=True,
            )
        elif cutlass.const_expr(not FSCAN):
            k_tscan(mTcnt, mToff, N, part == 4 or part == 14).launch(
                grid=(P, 1, 1), block=(NTHR, 1, 1), stream=stream, use_pdl=True
            )
    _tiled_mma_dkv = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (2, 4, 1), permutation_mnk=(32, 64, 16)
    )
    _tiled_mma_dq = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (2, 4, 1), permutation_mnk=(32, 64, 16)
    )
    _tiled_mma_kv = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.MN,
        OperandMajorMode.MN,
        Float32,
        tcgen05.CtaGroup.ONE,
        (DH_, TILE),
    )
    _tiled_mma_q = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.MN,
        OperandMajorMode.K,
        Float32,
        tcgen05.CtaGroup.ONE,
        (DH_, TILE),
    )
    if cutlass.const_expr((which < 0 or which >= 3) and part != 1 and part != 3 and part != 5):
        _attn_x = ntile
        if cutlass.const_expr(attn_grid == 2):
            _attn_x = 1
        if cutlass.const_expr(qsp > 1):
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
                4 if cutlass.const_expr(qtiny) else QKV_UNROLL,
                mDk,
                mDv,
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                False,
                0,
                0,
                0,
                part == 4 or part == 14,
                qspnt,
                FSCAN,
                mToff,
                part == 6,
                part == 6,
                qsp,
            ).launch(
                grid=(cute.ceil_div(NRk, qspnt // 32 // qsp), P, HL_),
                block=(qspnt, 1, 1),
                stream=stream,
                use_pdl=True,
                **({"min_blocks_per_mp": qspmb} if qspmb > 0 else {}),
            )
        else:
            Q2Hc = QKV_2H and not ((qtiny and not qwide and QKV1H_TINY) or gate_pack_major)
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
                4 if cutlass.const_expr(qtiny) else QKV_UNROLL,
                mDk,
                mDv,
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                False,
                0,
                0,
                0,
                part == 4 or part == 14,
                QNT_TINY if cutlass.const_expr(qwide) else KNTc,
                FSCAN,
                mToff,
                part == 6,
                part == 6,
                1,
                Q2Hc,
                rbmaj,
            ).launch(
                grid=(
                    (
                        HL_ // 2 if cutlass.const_expr(Q2Hc) else HL_,
                        P,
                        cute.ceil_div(NRk, (QNT_TINY if cutlass.const_expr(qwide) else KNTc) // 32),
                    )
                    if cutlass.const_expr(rbmaj)
                    else (
                        cute.ceil_div(NRk, (QNT_TINY if cutlass.const_expr(qwide) else KNTc) // 32),
                        P,
                        HL_ // 2 if cutlass.const_expr(Q2Hc) else HL_,
                    )
                ),
                block=(QNT_TINY if cutlass.const_expr(qwide) else KNTc, 1, 1),
                stream=stream,
                use_pdl=True,
                **{"min_blocks_per_mp": (max(1, QKV2_MINB * SP_NT // KNTc) if QKV_2H else KMINB)}
                if _MINBLK and KMINB > 0 and not qtiny
                else {"min_blocks_per_mp": 1}
                if qwide
                else {},
            )
        gx_kv = cute.ceil_div(N, KNTk // 32)
        gx_kv = Int32(KV_GRID_CAP) if gx_kv > KV_GRID_CAP else gx_kv
        if cutlass.const_expr(LB_NOWAIT and part != 4 and part != 14 and part != 6):
            k_sparse_list_kv(
                mQ,
                mGo,
                mHm,
                mToff,
                mTlist,
                mPrec,
                mDk,
                mDv,
                mDpar64,
                mDpar,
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
                False,
                prez,
                KVBc,
                False,
                0,
                0,
                False,
                0,
                False,
                1,
                KNTk,
                KV2,
            ).launch(grid=(gx_kv, P, KVZ), block=(KNTk, 1, 1), stream=stream, use_pdl=True)
    if cutlass.const_expr((part == 5 or part == 6) and LB_NOWAIT and not LBF5):
        gx_kv5 = cute.ceil_div(N, KNTk // 32)
        gx_kv5 = Int32(KV_GRID_CAP) if gx_kv5 > KV_GRID_CAP else gx_kv5
        if cutlass.const_expr(ksp > 1 and not prez):
            k_sparse_list_kv(
                mQ,
                mGo,
                mHm,
                mToff,
                mTlist,
                mPrec,
                mDk,
                mDv,
                mDpar64,
                mDpar,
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
                False,
                False,
                prez,
                4,
                False,
                0,
                0,
                False,
                0,
                True,
                ksp,
            ).launch(
                grid=(cute.ceil_div(N, SP_NT // 32 // ksp), P, HL_),
                block=(SP_NT, 1, 1),
                stream=stream,
                use_pdl=True,
                preferred_smem_carveout=kcarve,
            )
        else:
            k_sparse_list_kv(
                mQ,
                mGo,
                mHm,
                mToff,
                mTlist,
                mPrec,
                mDk,
                mDv,
                mDpar64,
                mDpar,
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
                False,
                False,
                prez,
                KVBc,
                False,
                0,
                0,
                False,
                0,
                True,
                1,
                KNTk,
                KV2,
            ).launch(
                grid=(gx_kv5, P, KVZ),
                block=(KNTk, 1, 1),
                stream=stream,
                use_pdl=True,
                preferred_smem_carveout=kcarve,
            )
    if cutlass.const_expr(
        (which < 0 or which >= 4) and part != 1 and part != 3 and part != 4 and part != 14
    ):
        nlb = cute.ceil_div(NRk * LBSPL, lbw) if cutlass.const_expr(want_geom) else HL_ * lb_tiles
        n_post = 0
        if cutlass.const_expr(TAIL_FUSE):
            gx_kvf = cute.ceil_div(N, SP_NT // 32)
            gx_kvf = Int32(KV_GRID_CAP) if gx_kvf > KV_GRID_CAP else gx_kvf
            k_list_bwd_kv_tail(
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
                mDpar64,
                mDnbr,
                mQ,
                mGo,
                mToff,
                mTlist,
                mDk,
                mDv,
                N,
                nlb,
                gx_kvf,
                scale,
                list_cutoff,
                cubic,
                sgq_p,
                sgq_n,
                sgq_h,
                sgk_p,
                sgk_n,
                sgk_h,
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
                LBSPL,
                TAIL_KVB,
                TAIL_KV2,
            ).launch(
                grid=(nlb + gx_kvf * TAIL_KVZ + 1, P, 1),
                block=(SP_NT, 1, 1),
                stream=stream,
                use_pdl=True,
                **{"min_blocks_per_mp": lb_minblocks} if _MINBLK else {},
            )
        else:
            k_list_bwd(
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
                mDqw,
                mDq,
                mDnbr,
                mDg,
                mPos,
                mDpos,
                mDpar64,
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
                LB_NOWAIT,
                lbw,
                lbh,
                DNBR_ATOMIC_ACC and lbh == 1 and not p1acc,
                sring_reuse,
            ).launch(
                grid=(
                    nlb
                    + (
                        cute.ceil_div((HL_ if cutlass.const_expr(list_only) else H_) * N, DQ_ROWS)
                        if cutlass.const_expr(NW > RUN_NW and (not (SP and list_only)))
                        else 0
                    )
                    + n_post,
                    P,
                    lbh,
                ),
                block=(lb_threads, 1, 1),
                stream=stream,
                use_pdl=True,
                **{"min_blocks_per_mp": lb_minblocks} if _MINBLK else {},
            )
    if cutlass.const_expr(LBF5 and LB_NOWAIT and not TAIL_FUSE):
        gx_kvf = cute.ceil_div(N, KNTk // 32)
        gx_kvf = Int32(KV_GRID_CAP) if gx_kvf > KV_GRID_CAP else gx_kvf
        k_sparse_list_kv(
            mQ,
            mGo,
            mHm,
            mToff,
            mTlist,
            mPrec,
            mDk,
            mDv,
            mDpar64,
            mDpar,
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
            False,
            True,
            prez,
            KVBc,
            False,
            0,
            0,
            True,
            0,
            False,
            1,
            KNTk,
            KV2,
            rbmaj,
        ).launch(
            grid=(KVZ, P, gx_kvf + 1) if cutlass.const_expr(rbmaj) else (gx_kvf + 1, P, KVZ),
            block=(KNTk, 1, 1),
            stream=stream,
            use_pdl=True,
            preferred_smem_carveout=kcarve,
        )
    if cutlass.const_expr(
        (which < 0 or which >= 3)
        and part != 1
        and part != 3
        and part != 4
        and part != 5
        and part != 14
        and (not LB_NOWAIT)
    ):
        gx_kv = cute.ceil_div(N, KNTk // 32)
        gx_kv = Int32(KV_GRID_CAP) if gx_kv > KV_GRID_CAP else gx_kv
        k_sparse_list_kv(
            mQ,
            mGo,
            mHm,
            mToff,
            mTlist,
            mPrec,
            mDk,
            mDv,
            mDpar64,
            mDpar,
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
            False,
            True,
            prez,
            KVBc,
            False,
            0,
            0,
            False,
            0,
            False,
            1,
            KNTk,
            KV2,
        ).launch(grid=(gx_kv + 1, P, KVZ), block=(KNTk, 1, 1), stream=stream, use_pdl=True)


def _vh_al(n, a=16):
    return (n + a - 1) // a * a


_VH_LB_RING = _vh_al(2 * (HL_ // 2) * 32 * 4 * 4 * 4, 128)
_VH_SMEM_DENSE_HDR = _vh_al(2 * 4) + _vh_al(8 * 4) + 2 * _vh_al((2 + (TILE - 1) * 4 + 1) * 4)
_VH_SMEM_LB_GEO = (
    _vh_al(640 * 4 * 4)
    + _vh_al(20 * HL_ * 4 * 4)
    + _vh_al(3 * 4 * 4)
    + _vh_al((NB_ + 31 * SC_RS2 + 3 * SC_RS2 * 32) * 4)
    + _vh_al(ST_RS * 32 * 4 * 4)
    + (_VH_LB_RING if HL_ == 16 else 0)
)
_VH_SMEM_LB_R3 = (
    _vh_al(640 * 4 * 4)
    + _vh_al(20 * HL_ * 4 * 4)
    + _vh_al(3 * 4 * 4)
    + _vh_al((NB_ + 31 * SC_RS + 3 * SC_RS * 32) * 4)
)
_VH_SMEM_LB_PH = _vh_al(640 * 8 * 4) + _vh_al(NCHAN * 8 * 8 * 4) + _vh_al(3 * 8 * 4)
_VH_SMEM_BYTES = {
    "k_pre": 2 * _vh_al(NWT * 8 * 4) + 2 * _vh_al(min(NWT * 32, C_) * 8 * 4) + _VH_SMEM_DENSE_HDR,
    "k_gate": _vh_al(640 * GATE_W * 4, 128)
    + (0 if GZ_ALIAS else _vh_al(GZ_S * GATE_W * 4, 128))
    + _vh_al(640 * GATE_W * 4)
    + 2 * _vh_al(32 * GATE_W * 4)
    + _vh_al((33 * HL_ * GATE_W - 1) * 4)
    + _vh_al(32 * GATE_W * 4)
    + (_vh_al(32 * GATE_IPS * GATE_W * 4) if GATE_IPS > 1 and GATE_GROUPS else 0)
    + (0 if GATE_DIRECT else _vh_al(GATE_ST * HL_ * 64 * GATE_W * 4, 128)),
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
_VH_SMEM_LB_RING = _VH_SMEM_LB_GEO + _VH_SMEM_DENSE_HDR + (0 if LB_SRING else _VH_LB_RING)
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
    Float32,
]
_DTS[-1] = Float32
_DTS.append(Float32)
_DTS.append(Float32)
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
        "dpos_acc",
        "dpos_out",
    )
)
_SCALAR_ARGS = frozenset((3, 4, 5, 8, 9, 10, 11, 12, 14, 16, 22, 23, 24, 63))


def _fake(dtype, align=16):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


_NW_BUCKET = True


def _nw_key(nw):
    nw = int(nw)
    sat = max(256, (C_ + 31) // 32)
    if not _NW_BUCKET or nw <= sat:
        return nw
    step = max(16, (1 << (nw.bit_length() - 1)) // 16)
    return -(-nw // step) * step


def _get_compiled(
    nw,
    which=-1,
    dbg=0,
    attn_grid=0,
    want_geom=True,
    want_params=True,
    list_only=False,
    sparse=False,
    lb_occ4=False,
    rsplit=1,
    gsplit=1,
    rect=False,
    lb_nowait=False,
    part=0,
    pre_pdl=False,
    prez=False,
    lbw=4,
    lbw_mb=1,
    qtiny=False,
    zov=False,
    zdk=False,
    zfrac=0,
    qwide=False,
    fscan=False,
    pfs=True,
    qsp=1,
    qspnt=SP_NT,
    qspmb=0,
    ksp=1,
    lbf=False,
    qbig=False,
    zpre=False,
    pre_last=False,
    qnt2=0,
    knt2=0,
    kcarve=KV_CARVEOUT,
    kv2h=False,
    tail_fuse=False,
    lbh=1,
    p1acc=False,
    sring_reuse=False,
    premb=0,
    rbmaj=False,
    gate_pack_major=False,
):
    key = (
        int(lbh),
        nw,
        which,
        dbg,
        int(attn_grid),
        bool(want_geom),
        bool(want_params),
        bool(list_only),
        bool(sparse),
        bool(lb_occ4),
        int(rsplit),
        int(gsplit),
        bool(rect),
        bool(lb_nowait),
        int(part),
        bool(pre_pdl),
        bool(prez),
        int(lbw),
        int(lbw_mb),
        bool(qtiny),
        bool(zov),
        bool(zdk),
        int(zfrac),
        bool(qwide),
        bool(fscan),
        bool(pfs),
        int(qsp),
        int(qspnt),
        int(qspmb),
        int(ksp),
        bool(lbf),
        bool(qbig),
        bool(zpre),
        bool(pre_last),
        int(qnt2),
        int(knt2),
        int(kcarve),
        bool(kv2h),
        bool(tail_fuse),
        bool(p1acc),
        bool(sring_reuse),
        int(premb),
        bool(rbmaj),
        bool(gate_pack_major),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, 4 if i in _SCALAR_ARGS else 16) for i, d in enumerate(_DTS)]
        fn = cute.compile(
            host,
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            Float32(1.0),
            Float32(6.0),
            Float32(1.0 / 36.0),
            Int32(148),
            Int32(0),
            *[Int32(8)] * _NSTRIDES,
            make_fake_stream(),
            nw,
            which,
            dbg,
            attn_grid,
            bool(want_geom),
            bool(want_params),
            bool(list_only),
            bool(sparse),
            bool(lb_occ4),
            int(rsplit),
            int(gsplit),
            bool(rect),
            bool(lb_nowait),
            int(part),
            bool(pre_pdl),
            bool(prez),
            int(lbw),
            int(lbw_mb),
            bool(qtiny),
            bool(zov),
            bool(zdk),
            int(zfrac),
            bool(qwide),
            bool(fscan),
            bool(pfs),
            int(qsp),
            int(qspnt),
            int(qspmb),
            int(ksp),
            bool(lbf),
            bool(qbig),
            bool(zpre),
            bool(pre_last),
            int(qnt2),
            int(knt2),
            int(kcarve),
            bool(kv2h),
            bool(tail_fuse),
            int(lbh),
            bool(p1acc),
            bool(sring_reuse),
            int(premb),
            bool(rbmaj),
            bool(gate_pack_major),
            options="--enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


_MAX_FLAT_EXTENT = (1 << 31) - 1
_MAX_ROW_STRIDE = ((1 << 31) - 1 - DH_) // TILE


def _extent64(name, *dims):
    extent = 1
    for dim in dims:
        dim = int(dim)
        if dim < 0 or (dim and extent > ((1 << 63) - 1) // dim):
            raise ValueError(f"{name} workspace extent overflows int64")
        extent *= dim
    return extent


def _flat_view(t):
    return t.as_strided((min(t.numel(), _MAX_FLAT_EXTENT),), (1,))


def _workspace(P, N, dev, sparse=False, NR=None):
    NR = N if NR is None else int(NR)
    nt = (N + TILE - 1) // TILE
    nw = _nw_key((N + 31) // 32)
    km = nw * 32
    pair_cap = min(km, C_)
    nw_cap = min(nw, NWT)
    nt_cap = nt
    i32, f32, f64 = (torch.int32, torch.float32, torch.float64)
    prof = bool(_PROF_DBG or _PROF_LIST)
    lo_unused = bool(sparse) and (not prof)
    lo_nobm = lo_unused and nw > NWT
    uq = sparse and nw >= UQ_MIN_NW
    csc = nw > NWT or sparse
    nrb = (NR + 31) // 32
    ncb = (N + 31) // 32
    E = _extent64
    spec = (
        ("bm", 16 if lo_nobm else E("bm", P, NR, nw_cap), i32),
        ("pre", 16 if lo_nobm else E("pre", P, NR, nw_cap), i32),
        ("rowbits", E("rowbits", P, NR), i32),
        ("tt", 16 if lo_unused else E("tt", P, km + 1, TT_W), i32),
        ("ttn", E("ttn", P), i32),
        ("iwe", E("iwe", P, NR, C_, 4), f32),
        ("delta", E("delta", P, H_, NR), f32),
        ("nin", E("nin", P, NR), i32),
        ("npair", E("npair", P, NR), i32),
        ("iwi", E("iwi", P, NR, C_, 4), i32),
        ("iwg", E("iwg", P, NR, C_, 4), f32),
        ("pst", E("pst", P, NR, pair_cap + 1), i32),
        ("pcol", E("pcol", P, NR, pair_cap), i32),
        ("poff", 16 if lo_nobm else E("poff", P, NR, nt_cap + 1), i32),
        ("prec", E("prec", 2, P, HL_, NR, pair_cap, 4), f32),
        ("wst", E("wst", 2, P, HL_, NR, C_), f32),
        ("dqw", E("dqw", P, H_, N, DH_) if nw > RUN_NW and (not sparse) or prof else 16, f32),
        ("dkw", 16, f32),
        ("dvw", 16, f32),
        ("tcnt", E("tcnt", 2 if N + 1 <= FS_MAX else 1, P, N + 1) if csc else 16, i32),
        ("toff", E("toff", P, N + 1) if csc else 16, i32),
        ("tlist", E("tlist", P, NR, pair_cap) if csc else 16, i32),
        ("dg", E("dg", P, N, pair_cap, 4) if nw <= NWT and (not sparse) else 16, f32),
        ("dnbrw", 16, f32),
        ("dposw", 16 if lo_unused else E("dposw", P, HL_, N, 4), f32),
        ("uload", 16 if lo_unused else E("uload", H_ * nt, P), i32),
        ("uorder", 16 if lo_unused else E("uorder", H_ * nt, P), i32),
        ("ucnt", 16, i32),
        ("umeta", E("umeta", P, nrb, 32) if uq else 16, i32),
        ("ucol", E("ucol", P, nrb, UQ_UCAP) if uq else 16, i32),
        ("uent", E("uent", P, nrb, UQ_ECAP) if uq else 16, i32),
        ("ufull", E("ufull", P, ncb, UQ_ECAP) if uq else 16, i32),
        ("kmeta", E("kmeta", P, ncb, 32) if uq else 16, i32),
        ("kcol", E("kcol", P, ncb, UQ_UCAP) if uq else 16, i32),
        ("kent", E("kent", P, ncb, UQ_ECAP) if uq else 16, i32),
        (
            "tsum",
            E("tsum", P, (N + TS_CH) // TS_CH) if uq or (sparse and nw >= TS_PAR_NW) else 16,
            i32,
        ),
        ("dpar64", E("dpar64", P, 8), f64),
        ("dposp", E("dposp", P, N, 3), f32),
    )
    offs = []
    tot = 0
    for name, n, dt in spec:
        nb = int(n) * (8 if dt is f64 else 4)
        offs.append(tot)
        tot += (nb + 1024 + 255) // 256 * 256
    buf = torch.empty(tot // 8, dtype=f64, device=dev)
    base = {i32: buf.view(i32), f32: buf.view(f32), f64: buf}
    out = {}
    for (name, n, dt), off in zip(spec, offs):
        es = 8 if dt is f64 else 4
        out[name] = base[dt].as_strided((min(int(n), _MAX_FLAT_EXTENT),), (1,), off // es)
    return out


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
    if any(s_ % 4 != 0 or s_ < 0 for s_ in st[:-1]):
        raise ValueError(
            f"{name}: strides must be non-negative multiples of 4 elements (16-byte fp32 rows)"
        )
    if t.shape[row_dim] > 1 and st[row_dim] > _MAX_ROW_STRIDE:
        raise ValueError(f"{name}: row stride exceeds the 32-bit in-tile offset range")
    if any((s_ > _MAX_FLAT_EXTENT for sz, s_ in zip(t.shape[:-1], st[:-1]) if sz > 1)):
        raise ValueError(f"{name}: stride exceeds the Int32 stride-parameter range")
    if t.data_ptr() & 15:
        raise ValueError(f"{name} must be 16-byte aligned")
    span = 1 + sum(((sz - 1) * s_ for sz, s_ in zip(t.shape, st))) if t.numel() else 1
    sts = tuple(
        (0 if sz == 1 and s_ > _MAX_FLAT_EXTENT else s_ for sz, s_ in zip(t.shape[:-1], st[:-1]))
    )
    return (t.as_strided((min(span, _MAX_FLAT_EXTENT),), (1,)), sts)


_NSM = {}


def _num_sms(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _NSM.get(key)
    if n is None:
        n = int(torch.cuda.get_device_properties(key).multi_processor_count)
        _NSM[key] = n
    return n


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
    part=0,
    ws=None,
    prez=False,
    zdk=False,
    lbf=False,
    dnbr_acc=None,
    zpre=False,
    pre_last=False,
    dpos_acc=None,
):
    P, H, NR, Dh = q.shape
    N = int(k.shape[2])
    r0 = int(row0)
    rect = NR != N or r0 != 0
    if ws is not None and "_args" in ws:
        args, nsm = ws["_args"], ws["_nsm"]
    else:
        if (
            H != H_
            or Dh != DH_
            or gq.shape[2] != HL_
            or (gq.shape[3] != NB_)
            or (nbr_dist.shape[2] != C_)
            or (dD.shape[3] != CD_)
        ):
            raise ValueError("fixed-axis shape mismatch")
        if P == 0:
            return
        if N < 1:
            raise ValueError("N must be positive")
        nw = (N + 31) // 32
        if int(head_mask.numel()) != int(P) * int(NR) * H_:
            raise ValueError(
                f"head_mask must be (P, NR, H) = ({P}, {NR}, {H_}) for the smooth cutoff, got {tuple(head_mask.shape)}"
            )
        if rect:
            if not list_only:
                raise ValueError(
                    f"rectangular rows (row0 {r0}, NR {NR}, N {N}) are only supported by run_list_only"
                )
            if NR < 1 or r0 < 0 or r0 + NR > N:
                raise ValueError(f"row range [{r0}, {r0 + NR}) outside the columns [0, {N})")
            if k.shape[0] != P or k.shape[1] != H or amask.shape[-1] != N:
                raise ValueError(
                    "rectangular shape mismatch (k must be (P, H, N, DH), amask (P, N))"
                )
        f32 = torch.float32
        fq, (sq_p, sq_h, sq_n) = _strided("q", q, f32, 2)
        fk, (sk_p, sk_h, sk_n) = _strided("k", k, f32, 2)
        fv, (sv_p, sv_h, sv_n) = _strided("v", v, f32, 2)
        fgo, (sgo_p, sgo_n, sgo_h) = _strided("go", go, f32, 1)
        fgq, (sgq_p, sgq_n, sgq_h) = _strided("gq", gq, f32, 1)
        fgk, (sgk_p, sgk_n, sgk_h) = _strided("gk", gk, f32, 1)
        fdq, (sdq_p, sdq_h, sdq_n) = _strided("dq", dq, f32, 2)
        fdk, (sdk_p, sdk_h, sdk_n) = _strided("dk", dk, f32, 2)
        fdv, (sdv_p, sdv_h, sdv_n) = _strided("dv", dv, f32, 2)
        if ws is None:
            ws = _workspace(P, N, q.device, bool(list_only), NR)
        nzw = 0
        if zero_ws is not None and list_only:
            if (
                zero_ws.dtype != torch.int32
                or not zero_ws.is_contiguous()
                or zero_ws.numel() > _MAX_FLAT_EXTENT
            ):
                raise ValueError("zero_ws must be a contiguous int32 buffer")
            ws["ucnt"] = _flat_view(zero_ws)
            nzw = int(zero_ws.numel())
        stream = cuda.CUstream(int(torch.cuda.current_stream(q.device).cuda_stream))
        c = _contig
        nsm = _num_sms(q.device)
        if DPOS_DIRECT:
            ws["dposp"] = c("dpos_out", dpos)
        cpos, cam, csid, cpar, chm, co32, clse, cdpos = (
            c("pos", pos),
            c("amask", amask),
            c("sid", sid),
            c("params", params),
            c("head_mask", head_mask),
            c("o32", o32),
            c("lse", lse),
            ws["dposp"],
        )
        args = (
            fq,
            fk,
            fv,
            c("nbr_disp", nbr_disp),
            c("nbr_dist", nbr_dist),
            c("nbr_col", nbr_col),
            fgq,
            fgk,
            cpos,
            cam,
            csid,
            cpar,
            chm,
            co32,
            clse,
            fgo,
            c("dD", dD),
            fdq,
            fdk,
            fdv,
            c("dgq", dgq),
            c("dgk", dgk),
            c("dparams", dparams),
            c("d_nbr_disp", d_nbr_disp),
            cdpos,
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
            c("dparams", dparams),
            c("d_nbr_disp_acc", dnbr_acc),
            c("dpos_acc", dpos_acc),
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
            stream,
        )
        ws["_views"] = {
            "q": (fq, (sq_p, sq_h, sq_n)),
            "k": (fk, (sk_p, sk_h, sk_n)),
            "v": (fv, (sv_p, sv_h, sv_n)),
            "go": (fgo, (sgo_p, sgo_n, sgo_h)),
            "dq": (fdq, (sdq_p, sdq_h, sdq_n)),
            "dk": (fdk, (sdk_p, sdk_h, sdk_n)),
            "dv": (fdv, (sdv_p, sdv_h, sdv_n)),
            "pos": cpos,
            "amask": cam,
            "sid": csid,
            "params": cpar,
            "head_mask": chm,
            "o32": co32,
            "lse": clse,
            "dpos": cdpos,
            "stream": stream,
        }
        ws["_args"], ws["_nsm"] = (args, nsm)
        ws["_fscan"] = (
            (not rect) and N + 1 <= FS_MAX and (FSCAN_ALL or (FSCAN_MULTI and int(P) > 1))
        )
    nw = (N + 31) // 32
    min_units_per_sm = 2
    attn_grid = 2 if P >= 16 and N <= NWT * 32 and (H_ * P >= min_units_per_sm * nsm) else 0
    rows = NR if rect else N
    rsplit = _row_split(P * rows)
    lbspl = min(rsplit, 4) if bool(want_geom) and (nw <= NWT or HL_ >= LB_RING_LARGE_HL) else 1
    nlb_all = ((rows * lbspl + 3) // 4 + 1) * int(P)
    occ4_gain = 3 * nsm < nlb_all <= 4 * nsm
    lbw = 8 if bool(want_geom) and nw <= NWT and rsplit >= 8 and int(P) * rows <= nsm else 4
    lbw_mb = 1
    qtiny = -(-rows // 4) * int(P) * HL_ <= 8 * nsm
    qwide = qtiny and (
        -(-rows // (QNT_TINY // 32)) * int(P) * HL_ <= nsm
        or (
            int(P) > 1
            and C_ <= QWIDE_CMAX
            and -(-rows // (QNT_TINY // 32)) * int(P) * (HL_ // 2 if QKV_2H else HL_) <= nsm
        )
    )
    qsp, qspnt, qspmb = _qkv_split(int(P), rows, nsm, bool(qtiny), bool(prez), int(part))
    lb_occ4 = (HL_ <= 8 or occ4_gain) and HL_ <= LB_OCC4_HL and P >= 1 and (rows <= NWT * 32)
    lbh = 1
    if int(P) > 1 and lbw == 4:
        lb_occ4, lb_rsplit, lb_nctas = lb_plan(int(P), rows, nsm, bool(want_geom), nw)
        lbh = lb_heads(int(P), rows, nsm, bool(want_geom), nw, lb_rsplit)
        if (
            LBH_SWAP
            and (C_ <= LBH_CMAX or (C_ <= LBH_CMAX_SHORT and rows <= LBH_SHORT_ROWS))
            and lbh == 1
            and lb_rsplit == 2
            and bool(want_geom)
            and nw <= NWT
            and HL_ >= LBH_HL_MIN
            and LB_HPL % 2 == 0
            and not lb_occ4
        ):
            lb_rsplit, lbh = 1, 2
    else:
        lb_rsplit = rsplit
        lb_nctas = 0
    tail_common = (
        N <= 256
        and not rect
        and int(want_geom) != 0
        and int(want_params) == 0
        and int(part) == 5
        and bool(lbf)
        and lb_rsplit == 2
        and int(P) > 1
    )
    tail_hl8 = HL_ == 8 and 128 < C_ <= 160 and not lb_occ4 and lb_nctas <= 3 * nsm
    tail_hl4 = HL_ == 4 and C_ <= 96 and lb_occ4 and lb_nctas <= 4 * nsm
    tail_fuse = tail_common and (tail_hl8 or tail_hl4)
    p1_lbs = min(lb_rsplit, lbw)
    p1_mixed_ctas = (
        (rows * p1_lbs + lbw - 1) // lbw
        + (N + SP_NT // 32 - 1) // (SP_NT // 32) * (HL_ // 2 if KV_2H else HL_)
        + 1
    )
    tail_p1_hl8 = (
        N <= 256
        and not rect
        and int(want_geom) != 0
        and int(want_params) == 0
        and int(part) == 5
        and bool(lbf)
        and int(P) == 1
        and HL_ == 8
        and 128 <= C_ <= 160
        and lbw == 4
        and lb_occ4
        and p1_mixed_ctas <= 4 * nsm
    )
    guard_lbs = min(lb_rsplit, 4)
    guard_nlb = (rows * guard_lbs + 3) // 4
    guard_kvz = HL_ // 2 if KV_2H and not qtiny else HL_
    guard_mixed = int(P) * (guard_nlb + -(-N // 4) * guard_kvz + 1)
    guard_tail = (
        HL_ == 4
        and N <= 256
        and not rect
        and int(want_geom) != 0
        and int(want_params) == 0
        and int(part) == 5
        and bool(lbf)
        and int(P) == 1
        and guard_mixed <= (4 if lb_occ4 else 3) * nsm
    )
    tail_fuse = tail_fuse or tail_p1_hl8 or guard_tail
    if (
        P1_LBH_HL8
        and (tail_p1_hl8 or guard_tail)
        and int(P) == 1
        and lbw == 4
        and lbh == 1
        and bool(want_geom)
        and nw <= NWT
        and not rect
        and 2 * ((rows * min(lb_rsplit, 4) + 3) // 4) <= (4 if lb_occ4 else 3) * nsm * P1_LBH_WAVES
    ):
        tail_fuse = False
        lbh = 2
    if guard_tail:
        lbw = 4
    hl8_chain = (C_ + lb_rsplit - 1) // lb_rsplit
    if (
        LBH_SWAP
        and not tail_fuse
        and HL_ == 8
        and lbh == 1
        and lb_rsplit == 2
        and hl8_chain < LB_FIT_CHAIN
        and int(P) > 1
        and lbw == 4
        and bool(want_geom)
        and nw <= NWT
        and not rect
        and LB_HPL % 2 == 0
        and not lb_occ4
    ):
        lb_rsplit, lbh = 1, 2
    if (
        _RX_PERIODIC
        and int(P) == 1
        and HL_ == 12
        and C_ == 160
        and bool(want_geom)
        and not rect
        and nw <= NWT
        and lbw == 4
        and lb_rsplit == 2
    ):
        lb_rsplit, lbh, lb_occ4 = 1, 2, False
    _get_compiled(
        _nw_key(nw),
        which=4,
        attn_grid=attn_grid,
        want_geom=bool(want_geom),
        want_params=bool(want_params),
        list_only=bool(list_only),
        sparse=bool(list_only),
        lb_occ4=lb_occ4,
        rsplit=lb_rsplit,
        gsplit=(
            _gate_split_waves(int(P), rows, nsm, _gate_split(P, rsplit, rows))
            if (GATE_WAVE_FIT and int(P) > 1 and HL_ >= GATE_WAVE_HL_MIN and not rect)
            else _gate_split(P, rsplit, rows)
        ),
        rect=rect,
        lb_nowait=bool(list_only)
        and (not rect)
        and (
            (P == 1 and (part != 2 or int(P) * rows < LBF_ROWS))
            or part == 4
            or part == 5
            or part == 6
            or part == 14
        )
        and (nw < UQ_MIN_NW),
        part=part,
        pre_pdl=(part == 1 or part == 14),
        prez=bool(prez),
        lbw=lbw,
        lbw_mb=lbw_mb,
        qtiny=bool(qtiny),
        zov=bool(prez) and ZOV,
        zdk=bool(zdk) and (part == 1 or part == 14),
        zfrac=ZOV_ZFRAC_NARROW if N <= ZOV_COLS_PER_ROW * NR else ZOV_ZFRAC,
        qwide=bool(qwide),
        fscan=ws["_fscan"],
        pfs=int(P) * rows <= PFS_ROWS,
        qsp=qsp,
        qspnt=qspnt,
        qspmb=qspmb,
        ksp=_kv_split(int(P), N, nsm, bool(qtiny), bool(prez), bool(rect)),
        lbf=bool(lbf) and part == 5,
        qbig=int(P) == 1 and rows >= SP_BIG_ROWS and not qtiny and bool(prez),
        zpre=bool(zpre) and part in (1, 4, 14),
        pre_last=bool(pre_last) and part in (1, 14),
        qnt2=0,
        knt2=0,
        kcarve=(
            KV_CARVEOUT2
            if (int(P) == 1 and rows >= KNT2_ROWS and not qtiny and not prez and not rect)
            else KV_CARVEOUT
        ),
        kv2h=KV_2H and not (int(P) > 1),
        tail_fuse=tail_fuse,
        lbh=lbh if part in (0, 2, 5, 6) else 1,
        p1acc=int(P) == 1,
        sring_reuse=(int(P) == 6 and C_ == 160),
        premb=_pre_minb(
            int(P), int(N), rows, bool(rect), bool(zdk) and (part == 1 or part == 14), nsm
        )
        if part in (0, 1, 14)
        else 0,
        rbmaj=RBMAJ_MULTI
        and int(P) * HL_ >= 60
        and 128 < C_ <= 160
        and not bool(prez)
        and not rect
        and not bool(qtiny)
        and qsp == 1
        and (N + 3) // 4 < 65535,
        gate_pack_major=bool(
            QKV1H_WIDE
            and qwide
            and C_ > QKV1H_WIDE_CMIN
            and -(-rows // (QNT_TINY // 32)) * int(P) * HL_ <= nsm
        ),
    )(*args)
    return ws


LB_FIT_CHAIN = 64
LB_SPILL_WAVES = 1.5
LB_FIT4_HL4 = True
LB_FIT_WAVE = True
LB_OCC4_MULTI_HL = 4


def lb_plan(P, rows, nsm, want_geom, nw):
    """List-backward launch plan for a multi-pack square call."""
    rsplit = _row_split(P * rows)
    occ4 = HL_ <= LB_OCC4_MULTI_HL and HL_ <= LB_OCC4_HL and rows <= NWT * 32
    lbs = rsplit
    if HL_ <= 4 and 96 < C_ <= 128 and P * rows <= 512:
        lbs = min(lbs, 2)
        occ4 = False
    if C_ <= 96 or C_ > 128:
        lbs = min(lbs, 2)
    if C_ > 128 and HL_ >= 12 and ((rows * min(lbs, 4) + 3) // 4 + 1) * P > 6 * nsm:
        lbs = 1
    if LB_FIT_WAVE:
        cap = (4 if occ4 else 3) * nsm
        while (
            lbs > 1
            and ((rows * min(lbs, 4) + 3) // 4 + 1) * P > cap
            and C_ // (min(lbs, 4) // 2) <= LB_FIT_CHAIN
        ):
            lbs //= 2
    if (
        LB_SPILL_WAVES is not None
        and C_ > 128
        and lbs == 2
        and ((rows * 2 + 3) // 4 + 1) * P > LB_SPILL_WAVES * (4 if occ4 else 3) * nsm
    ):
        lbs = 1
    geo = bool(want_geom) and (nw <= NWT or HL_ >= LB_RING_LARGE_HL)
    nlb = (((rows * min(lbs, 4) + 3) // 4 + 1) if geo else HL_ * ((rows + 127) // 128)) * P
    if HL_ <= 4 and rows <= 128 and C_ > 128 and nlb <= 4 * nsm:
        occ4 = False
    return occ4, lbs, nlb


LBH_SPLIT = 2
LBH_MINB = 3
LBH_HL_MIN = 12
LBH_CMAX = 128
LBH_CMAX_SHORT = 192
LBH_SHORT_ROWS = 128
LBH_WAVES = 1.5
P1_LBH_WAVES = 1.25
P1_LBH_HL8 = True
LBH_SWAP = True
LBH_PF = 3


def lb_heads(P, rows, nsm, want_geom, nw, lbs):
    """Choose a head-group split for small multi-pack list-backward grids."""
    if (
        not want_geom
        or C_ > LBH_CMAX
        or nw > NWT
        or lbs != 1
        or HL_ < LBH_HL_MIN
        or LBH_SPLIT < 2
        or LB_HPL % LBH_SPLIT != 0
    ):
        return 1
    if ((rows + 3) // 4 + 1) * P * LBH_SPLIT > LBH_WAVES * LBH_MINB * nsm:
        return 1
    return LBH_SPLIT


QSP_MAX = 4
QSP_NT = 512
QSP_CFG = ((512, 1), (256, 2), (256, 3))
QWIDE_CMAX = 128


def _qkv_split(packs, rows, nsm, qtiny, prez, part):
    if not qtiny or prez or QSP_MAX < 2:
        return (1, SP_NT, 0)
    cfg = QSP_CFG if C_ > 96 and part != 6 else QSP_CFG[:1] if part == 6 else ()
    nfree = nsm - ((-(-rows // 64)) * HL_ + 1 if part == 6 else 0)
    qsp = QSP_MAX
    while qsp >= 2:
        for nt, mb in cfg:
            if -(-rows * qsp // (nt // 32)) * packs * HL_ <= mb * nfree:
                return (qsp, nt, mb)
        qsp //= 2
    return (1, SP_NT, 0)


KSP_MAX = 4
KSP_MIN_N = 64
KSP_CTAS = 8


def _kv_split(packs, N, nsm, qtiny, prez, rect):
    if (
        not qtiny
        or prez
        or rect
        or (C_ <= 96 and packs != 1)
        or KSP_MAX < 2
        or N < KSP_MIN_N
        or -(-N // 4) > KV_GRID_CAP
    ):
        return 1
    ksp = KSP_MAX
    while ksp >= 2:
        if -(-N * ksp // 4) * packs * HL_ <= KSP_CTAS * nsm:
            return ksp
        ksp //= 2
    return 1


def _gate_split_waves(packs, rows, nsm, g0):
    slots = (GATE_MINB_DIRECT if GATE_DIRECT else GATE_MINB) * nsm
    n0 = packs * rows * g0
    if GATE_FILL8 and HL_ < 12 and n0 < slots and HL_ >= 8:
        g = g0
        while g < GATE_FILL_GMAX and packs * rows * (g + 1) <= slots:
            g += 1
        return g
    k = n0 // slots
    if HL_ >= 12 and GATE_P4_G > 0 and 1.6 * slots < n0 <= 1.8 * slots:
        return GATE_P4_G
    if HL_ >= 8 and k >= 1 and k * slots < n0 <= (k + GATE_WAVE_SPILL - 1.0) * slots:
        for g in range(g0 - 1, 0, -1):
            if packs * rows * g <= k * slots and 2 * g >= g0:
                return g
    return g0


GATE_WAVE_FIT = True
GATE_WAVE_SPILL = 2.0
GATE_WAVE_HL_MIN = 8
GATE_FILL_GMAX = 6
GATE_FILL8 = False
GATE_P4_G = 6


def _gate_split(packs, rsplit, rows):
    if packs > 1:
        if HL_ <= 4:
            return min(rsplit, 2)
        if rsplit == 2:
            return 4
        return min(rsplit, 8)
    if packs == 1 and C_ <= 96 and rows <= 128:
        return min(rsplit, 16 if HL_ >= 8 else 8)
    if packs == 1 and C_ <= 96 and rows > GATE_SPLIT3_ROWS:
        return 3
    if packs == 1 and HL_ >= 12 and C_ > 96 and rsplit == 8:
        return 9
    return rsplit


PRE_MINB_SP = 4


def _pre_minb(P, N, rows, rect, zdk, nsm):
    if P != 6:
        return 0
    gx = (
        -(-rows // 4)
        + -(-rows // 8)
        + (-(-N // 32) if rect else 0)
        + (-(-N // ZF_CPB) if zdk else 0)
    )
    if PRE_MINB_SP <= 0 or P * gx <= 3 * nsm or P * gx > PRE_MINB_SP * nsm:
        return 0
    return PRE_MINB_SP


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
def run_list_part(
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
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    row0=0,
    part=1,
    ws=None,
    prez=False,
    zdk=False,
    lbf=False,
    dnbr_acc=None,
    zpre=False,
    pre_last=False,
    dpos_acc=None,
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
        None,
        part,
        ws,
        prez,
        zdk,
        lbf,
        dnbr_acc,
        zpre=zpre,
        pre_last=pre_last,
        dpos_acc=dpos_acc,
    )


DPF_NT = 256
DPOS_DIRECT = True


_FIN = []


FIN_MAXB = 32
FIN_ITERS = 24
_FIN2 = {}
