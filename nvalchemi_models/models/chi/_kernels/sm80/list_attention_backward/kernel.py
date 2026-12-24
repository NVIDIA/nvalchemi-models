# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64

_Stride = Int64
_PHASE16 = bool(globals().get("_PHASE16", False))
_GATE_BOUND = int(globals().get("_GATE_BOUND", 0))
_ATTN_THREADS = int(globals().get("_ATTN_THREADS", 128))
if _ATTN_THREADS not in (128, 256):
    raise ValueError("attention thread count must be 128 or 256")
import functools as _vh_functools  # noqa: E402
import hashlib as _vh_hashlib  # noqa: E402
import importlib.util as _vh_ilu  # noqa: E402
import os as _vh_os  # noqa: E402
import sys as _vh_sys  # noqa: E402
import threading as _vh_threading  # noqa: E402

from cutlass.cute.nvgpu import cpasync, warp  # noqa: E402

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
    name = (
        f"_varhead_{stem}_{tag}_h{H}_hl{HL}_p{int(_PHASE16)}_g{int(_GATE_BOUND)}_t{_ATTN_THREADS}"
    )
    with _VH_LOCK:
        mod = _vh_sys.modules.get(name)
        if mod is None:
            spec = _vh_ilu.spec_from_file_location(name, path)
            mod = _vh_ilu.module_from_spec(spec)
            mod._VARHEAD_GEOMETRY = (H, HL)
            mod._PHASE16 = _PHASE16
            mod._GATE_BOUND = _GATE_BOUND
            mod._ATTN_THREADS = _ATTN_THREADS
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
    y = x
    if ax > Float32(_GC_A):
        e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K), approx=True, ftz=True)
        ys = Float32(_GC_A) + Float32(_GC_W) * (
            (Float32(1.0) - e) * cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
        )
        y = ys if x >= Float32(0.0) else -ys
    return y


@cute.jit
def gate_soft_both(x):
    ax = cute.arch.fmax(x, -x)
    y = x
    g = Float32(1.0)
    if ax > Float32(_GC_A):
        e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K), approx=True, ftz=True)
        r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
        ys = Float32(_GC_A) + Float32(_GC_W) * ((Float32(1.0) - e) * r)
        y = ys if x >= Float32(0.0) else -ys
        g = Float32(4.0) * e * (r * r)
    return y, g


@cute.jit
def gate_soft_grad(x):
    ax = cute.arch.fmax(x, -x)
    g = Float32(1.0)
    if ax > Float32(_GC_A):
        e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K), approx=True, ftz=True)
        ep = Float32(1.0) + e
        g = Float32(4.0) * e / (ep * ep)
    return g


@cute.jit
def gate_soft_grad2(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K), approx=True, ftz=True)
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
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
TILE = 32
NTHR = _ATTN_THREADS
SWW = 4 * ((HL_ + 8 + 3) // 4)
RT = 16
if not (RT == 16):
    raise AssertionError("lrun_words: 4 lanes x 4 run words per row")
NEG = -1e30
CV_W = 4 * ((HL_ + 3) // 4)


def _vh_bit64(b):
    return 1 << b


if not (SWW >= HL_ + 8 and SWW % 4 == 0 and HL_ % 4 == 0):
    raise AssertionError(
        "varhead: SWW must hold s_L[0..HL_-1] + x_L + t(d_L) + d + disp, 16-byte rows"
    )
if not (HL_ <= CV_W):
    raise AssertionError("varhead: lbwd coefficient row cv / s_c holds at most CV_W list heads")
if not (H_ <= 64):
    raise AssertionError("varhead: the head bitmap holds at most 64 heads")


@cute.jit
def head_bits(mHm: cute.Tensor, row):
    lane = cute.arch.lane_idx()
    h0 = Float32(0.0)
    if lane < H_:
        h0 = ld(mHm, row * Int64(H_) + Int64(lane))
    bits = Int64(cute.arch.vote_ballot_sync(h0 != Float32(0.0))) & Int64(4294967295)
    if cutlass.const_expr(H_ > 32):
        h1 = Float32(0.0)
        if lane + 32 < H_:
            h1 = ld(mHm, row * Int64(H_) + Int64(lane + 32))
        hi = Int64(cute.arch.vote_ballot_sync(h1 != Float32(0.0))) & Int64(4294967295)
        bits = bits | (hi << 32)
    return bits


@cute.jit
def warp_sum(x):
    for d in cutlass.range_constexpr(5):
        x = x + cute.arch.shuffle_sync_bfly(x, 1 << d)
    return x


@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + off_elems * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def env_full(d: Float32, c: Float32, a: Float32, b: Float32):
    x = d / c
    inside = x < Float32(1.0)
    xs = x if inside else Float32(0.5)
    xpos = xs > Float32(0.0)
    l2x = cute.math.log2(xs if xpos else Float32(1.0), approx=True, ftz=True)
    t = cute.math.exp2(a * l2x, approx=True, ftz=True) if xpos else Float32(0.0)
    inner = Float32(1.0) - t
    ipos = inner > Float32(0.0)
    l2i = cute.math.log2(inner if ipos else Float32(1.0), approx=True, ftz=True)
    env = cute.math.exp2(b * l2i, approx=True, ftz=True) if ipos else Float32(0.0)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True, ftz=True) if ipos else Float32(0.0)
    dpos = d > Float32(0.0)
    ddv = -b * ipm1 * a * t / (d if dpos else Float32(1.0))
    dc = b * ipm1 * a * t / c
    da = -b * ipm1 * t * (l2x * Float32(LN2))
    db = env * (l2i * Float32(LN2))
    z = Float32(0.0)
    return (
        env if inside else z,
        ddv if inside and dpos else z,
        dc if inside else z,
        da if inside else z,
        db if inside else z,
    )


@cute.jit
def log2_pos_normal_reduced(x: Float32):
    ix = x.bitcast(Int32)
    mb = (ix & Int32(0x007FFFFF)) | Int32(0x3F800000)
    fold = Int32(mb > Int32(0x3FB504F3))
    ex = Float32((ix >> 23) - Int32(127) + fold)
    mb = mb - (fold << 23)
    m = mb.bitcast(Float32)
    return ex + cute.math.log2(m, approx=True, ftz=True)


@cute.jit
def env_d2(d2: Float32, rc: Float32, l2rc: Float32, a: Float32, b: Float32):
    d2z = d2 > Float32(1e-12)
    inside = d2 * (rc * rc) < Float32(1.0)
    l2x = Float32(0.5) * log2_pos_normal_reduced(d2 if d2z else Float32(1.0)) + l2rc
    t = cute.math.exp2(a * l2x, approx=True, ftz=True) if d2z else Float32(0.0)
    inner = Float32(1.0) - t
    ipos = inner > Float32(0.0)
    l2i = cute.math.log2(inner if ipos else Float32(1.0), approx=True, ftz=True)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True, ftz=True) if ipos else Float32(0.0)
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
def real_sh_grad(x: Float32, y: Float32, z: Float32):
    o = Float32(0.0)
    one = Float32(1.0)
    x2 = x * x
    y2 = y * y
    z2 = z * z
    return (
        (o, o, o),
        (one, o, o),
        (o, one, o),
        (o, o, one),
        (y, x, o),
        (o, z, y),
        (Float32(-2.0) * x, Float32(-2.0) * y, Float32(4.0) * z),
        (z, o, x),
        (Float32(2.0) * x, Float32(-2.0) * y, o),
        (Float32(6.0) * x * y, Float32(3.0) * x2 - Float32(3.0) * y2, o),
        (y * z, x * z, x * y),
        (Float32(-2.0) * x * y, Float32(4.0) * z2 - x2 - Float32(3.0) * y2, Float32(8.0) * y * z),
        (
            Float32(-6.0) * x * z,
            Float32(-6.0) * y * z,
            Float32(6.0) * z2 - Float32(3.0) * x2 - Float32(3.0) * y2,
        ),
        (Float32(4.0) * z2 - Float32(3.0) * x2 - y2, Float32(-2.0) * x * y, Float32(8.0) * x * z),
        (Float32(2.0) * x * z, Float32(-2.0) * y * z, x2 - y2),
        (Float32(3.0) * x2 - Float32(3.0) * y2, Float32(-6.0) * x * y, o),
    )


@cute.jit
def monomials(x: Float32, y: Float32, z: Float32, cb: Float32):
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
        x * x * x * cb,
        y * y * y * cb,
        z * z * z * cb,
        x * x * y * cb,
        x * x * z * cb,
        y * y * x * cb,
        y * y * z * cb,
        z * z * x * cb,
        z * z * y * cb,
        x * y * z * cb,
    )


@cute.jit
def mono_grad(dt: cute.Tensor, x: Float32, y: Float32, z: Float32, cb: Float32):
    gx = dt[0] + Float32(2.0) * dt[3] * x + dt[6] * y + dt[7] * z
    gy = dt[1] + Float32(2.0) * dt[4] * y + dt[6] * x + dt[8] * z
    gz = dt[2] + Float32(2.0) * dt[5] * z + dt[7] * x + dt[8] * y
    cx = (
        Float32(3.0) * dt[9] * x * x
        + Float32(2.0) * dt[12] * x * y
        + Float32(2.0) * dt[13] * x * z
        + dt[14] * y * y
        + dt[16] * z * z
        + dt[18] * y * z
    )
    cy = (
        Float32(3.0) * dt[10] * y * y
        + dt[12] * x * x
        + Float32(2.0) * dt[14] * x * y
        + Float32(2.0) * dt[15] * y * z
        + dt[17] * z * z
        + dt[18] * x * z
    )
    cz = (
        Float32(3.0) * dt[11] * z * z
        + dt[13] * x * x
        + dt[15] * y * y
        + Float32(2.0) * dt[16] * x * z
        + Float32(2.0) * dt[17] * y * z
        + dt[18] * x * y
    )
    return (gx + cb * cx, gy + cb * cy, gz + cb * cz)


@cute.jit
def cut_taper(d, c, dl):
    return cut_taper_r(d, c, Float32(1.0) / dl)


@cute.jit
def cut_taper_r(d, c, rdl):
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
def cm_dense_pair(s: Float32, d2: Float32, scale: Float32, c1: Float32, rdl: Float32):
    rd = cute.math.rsqrt(d2 + Float32(1e-30), approx=True, ftz=True)
    t, tp = cut_taper_r(d2 * rd, c1, rdl)
    cx, cxd = cut_cap(s * scale)
    tpc = tp * cx
    return (t * cx, t * cxd, tpc * rd, tpc)


@cute.jit
def cut_cap_nb(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K), approx=True, ftz=True)
    r = cute.math.rcp(Float32(1.0) + e, approx=True, ftz=True)
    y = Float32(_CM_KNEE) + Float32(_CM_W) * ((Float32(1.0) - e) * r)
    ys = y if x >= Float32(0.0) else -y
    gk = Float32(4.0) * e * (r * r)
    big = ax > Float32(_CM_KNEE)
    return (ys if big else x, gk if big else Float32(1.0))


@cute.jit
def cm_dense_pair_nb(s: Float32, d2: Float32, scale: Float32, c1: Float32, rdl: Float32):
    rd = cute.math.rsqrt(d2 + Float32(1e-30), approx=True, ftz=True)
    t, tp = cut_taper_r(d2 * rd, c1, rdl)
    cx, cxd = cut_cap_nb(s * scale)
    tpc = tp * cx
    return (t * cx, t * cxd, tpc * rd, tpc)


@cute.kernel
def k_prep(
    mHm: cute.Tensor,
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mBm: cute.Tensor,
    mThb: cute.Tensor,
    mDgk: cute.Tensor,
    mDgq: cute.Tensor,
    mDpos: cute.Tensor,
    mDpar: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    QS: cutlass.Constexpr[int],
    P: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    T: Int32,
    NWT: Int32,
    nA: Int32,
    nB: Int32,
    nC: Int32,
    W: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    N64 = Int64(N)
    NR64 = Int64(NR)
    if bx < nA:
        u = bx * (NTHR // 32) + wi
        if u < P * T:
            p = u // T
            t = u - p * T
            bits = Int64(0)
            for rr in cutlass.range_constexpr(TILE // 32):
                i = t * TILE + rr * 32 + lane
                if i < NR:
                    rb = (Int64(p) * NR64 + Int64(i)) * Int64(H_)
                    hv = cute.make_rmem_tensor(cute.make_layout(H_), Float32)
                    for q4 in cutlass.range_constexpr(H_ // 4):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mHm, rb + Int64(4 * q4), Float32, 16), cute.make_layout(4)
                            ),
                            cute.make_tensor(hv.iterator + 4 * q4, cute.make_layout(4)),
                        )
                    for h in cutlass.range_constexpr(H_):
                        bits = bits | (Int64(_vh_bit64(h)) if hv[h] != Float32(0.0) else Int64(0))
            for o in cutlass.range_constexpr(5):
                bits = bits | cute.arch.shuffle_sync_bfly(bits, 1 << o)
            if lane == 0:
                st(mThb, Int64(u), bits)
                st(mBm, Int64(2) * Int64(u), Int32(2147483647))
                st(mBm, Int64(2) * Int64(u) + Int64(1), Int32(-1))
    else:
        g = (bx - nA) * NTHR + tidx
        gs = nC * NTHR
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        NX64 = N64 - NR64
        RW = Int64(HL_ * NB_ // 4)
        q = Int64(g)
        while q < Int64(P) * NX64 * RW:
            pc = q // RW
            pp = pc // NX64
            cx = pc - pp * NX64
            cc = cx if cx < Int64(row0) else cx + NR64
            cute.autovec_copy(
                z4,
                cute.make_tensor(
                    gptr(mDgk, ((pp * N64 + cc) * RW + (q - pc * RW)) * Int64(4), Float32, 16),
                    cute.make_layout(4),
                ),
            )
            q = q + Int64(gs)
        q = Int64(g)
        while q < Int64(P) * NX64 * Int64(3):
            pc = q // Int64(3)
            pp = pc // NX64
            cx = pc - pp * NX64
            cc = cx if cx < Int64(row0) else cx + NR64
            st(mDpos, (pp * N64 + cc) * Int64(3) + (q - pc * Int64(3)), Float32(0.0))
            q = q + Int64(gs)
        q = Int64(g)
        while q < Int64(P) * Int64(6):
            st(mDpar, q, Float32(0.0))
            q = q + Int64(gs)
        if QS > 1:
            RK = Int64(DH_ // 4)
            q = Int64(g)
            while q < Int64(P) * Int64(H_) * NX64 * RK:
                pc = q // RK
                ph_ = pc // NX64
                cx = pc - ph_ * NX64
                cc = cx if cx < Int64(row0) else cx + NR64
                wo = ((ph_ * N64 + cc) * RK + (q - pc * RK)) * Int64(4)
                cute.autovec_copy(
                    z4, cute.make_tensor(gptr(mDkw, wo, Float32, 16), cute.make_layout(4))
                )
                cute.autovec_copy(
                    z4, cute.make_tensor(gptr(mDvw, wo, Float32, 16), cute.make_layout(4))
                )
                q = q + Int64(gs)


GW = 2
GW_H = 4
ATTN_QS_SMALL = 2
ATTN_QS = 3
LB_BS_SMALL = 16
LB_NBP_MAX = 8
GH = HL_ // 2
GATE_MINB = {6: 4 if _GATE_BOUND == 2 else 3, 4: 4, 2: 8}.get(GH, 1)
GATE_MINB2 = 2 if (GH == 6 and _GATE_BOUND == 3) else max(1, 18 // (2 * GH))
LBWD_MINB = 3
if not (2 * GH == HL_ and 4 * GH == H_):
    raise AssertionError("varhead: gate warps cover the list heads in pairs and all heads in fours")
if not (32 * GH <= 1024):
    raise AssertionError("varhead: gate CTA size")


@cute.jit
def treduce32(vals, lane):
    cur = vals
    for st_ in cutlass.range_constexpr(5):
        off = 16 >> st_
        half = len(cur) // 2
        up = lane & off != 0
        nxt = []
        for ii in cutlass.range_constexpr(half):
            keep = cur[ii + half] if up else cur[ii]
            send = cur[ii] if up else cur[ii + half]
            nxt.append(keep + cute.arch.shuffle_sync_bfly(send, off))
        cur = nxt
    return cur[0]


SG_W = 20


@cute.jit
def treduce_g(vals, lane, nbits: cutlass.Constexpr[int]):
    cur = vals
    for st_ in cutlass.range_constexpr(nbits):
        off = (1 << (nbits - 1)) >> st_
        half = len(cur) // 2
        up = lane & off != 0
        nxt = []
        for ii in cutlass.range_constexpr(half):
            keep = cur[ii + half] if up else cur[ii]
            send = cur[ii] if up else cur[ii + half]
            nxt.append(keep + cute.arch.shuffle_sync_bfly(send, off))
        cur = nxt
    return cur[0]


@cute.kernel
def k_gate(
    mDnd: cute.Tensor,
    mDndAcc: cute.Tensor,
    mK: cute.Tensor,
    mQ: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mO: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mDD: cute.Tensor,
    mBm: cute.Tensor,
    mThb: cute.Tensor,
    mDpar: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mNpair: cute.Tensor,
    mNin: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mSw: cute.Tensor,
    mRecA: cute.Tensor,
    mRecL: cute.Tensor,
    mPst: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpos: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mSlotK: cute.Tensor,
    QS: cutlass.Constexpr[int],
    GSPLIT: cutlass.Constexpr[int],
    N: Int32,
    P: Int32,
    NR: Int32,
    row0: Int32,
    T: Int32,
    NWT: Int32,
    KCAP: Int32,
    C: Int32,
    scale: Float32,
    lc: Float32,
    cb: Float32,
    sq_p: _Stride,
    sq_h: _Stride,
    sq_n: _Stride,
    sk_p: _Stride,
    sk_h: _Stride,
    sk_n: _Stride,
    sgo_p: _Stride,
    sgo_n: _Stride,
    sgo_h: _Stride,
    sgq_p: _Stride,
    sgq_n: _Stride,
    sgq_h: _Stride,
    sgk_p: _Stride,
    sgk_n: _Stride,
    sgk_h: _Stride,
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    tidx, _, _ = cute.arch.thread_idx()
    i, p, _ = cute.arch.block_idx()
    GW2 = GSPLIT * GH
    smem = cutlass.utils.SmemAllocator()
    s_dd = smem.allocate_tensor(Float32, cute.make_layout(HL_ * 20), byte_alignment=16)
    s_rkt = smem.allocate_tensor(Int32, cute.make_layout(RT), byte_alignment=16)
    s_rk0 = smem.allocate_tensor(Int32, cute.make_layout(RT), byte_alignment=16)
    s_geo = smem.allocate_tensor(
        Float32, cute.make_layout((SG_W, 32, GW2), stride=(1, SG_W, SG_W * 32)), byte_alignment=16
    )
    s_j = smem.allocate_tensor(
        Int32, cute.make_layout((32, GW2), stride=(1, 32)), byte_alignment=16
    )
    s_jr = smem.allocate_tensor(
        Int32, cute.make_layout((32, GW2), stride=(1, 32)), byte_alignment=16
    )
    s_x = smem.allocate_tensor(
        Float32, cute.make_layout((2, 32, GW2), stride=(1, 2, 64)), byte_alignment=16
    )
    s_dgo = smem.allocate_tensor(Float32, cute.make_layout(H_), byte_alignment=16)
    s_dl = smem.allocate_tensor(Float64, cute.make_layout(GSPLIT * HL_), byte_alignment=16)
    s_np = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_nin = smem.allocate_tensor(Int32, cute.make_layout(GW2), byte_alignment=16)
    s_li = smem.allocate_tensor(
        Int32, cute.make_layout((32, GW2), stride=(1, 32)), byte_alignment=16
    )
    s_cnt = smem.allocate_tensor(Int32, cute.make_layout(GW2), byte_alignment=16)
    GCAP = 32 * GW2
    s_sw = smem.allocate_tensor(Float32, cute.make_layout(GCAP * SWW), byte_alignment=16)
    s_pst = smem.allocate_tensor(Int32, cute.make_layout(GCAP + 4), byte_alignment=16)
    s_pcol = smem.allocate_tensor(Int32, cute.make_layout(GCAP), byte_alignment=16)
    s_q = smem.allocate_tensor(
        BFloat16, cute.make_layout((256, GW2), stride=(1, 256)), byte_alignment=16
    )
    c0 = Float32(ld(mPar, Int64(0)))
    a0 = Float32(ld(mPar, Int64(1)))
    b0 = Float32(ld(mPar, Int64(2)))
    m = Float32(ld(mPar, Int64(3)))
    cm_dl = Float32(ld(mPar, Int64(8)))
    cm_rdl = Float32(1.0) / cm_dl
    cm_rh = Int64(P) * Int64(HL_) * Int64(NR) * Int64(KCAP) * Int64(4)
    cm_cx = cm_rh + Int64(P) * Int64(NR) * Int64(KCAP) * Int64(2)
    far = Float32(2.0) * lc
    shw = Float32(lc) * Float32(0.25)
    rsig = Float32(2.0) / shw
    p64 = Int64(p)
    NR64 = Int64(NR)
    N64 = Int64(N)
    KC64 = Int64(KCAP)
    _rsh = lane >> 3
    _a0l = 2 * (lane & 7)
    hp = wi % GH
    half = wi // GH
    hA = 2 * hp
    row = p64 * NR64 + Int64(i)
    rowc = p64 * N64 + Int64(row0 + i)
    hm0 = Float32(0.0)
    if lane < H_:
        hm0 = ld(mHm, row * Int64(H_) + Int64(lane))
    hm1 = Float32(0.0)
    if cutlass.const_expr(H_ > 32):
        if lane + 32 < H_:
            hm1 = ld(mHm, row * Int64(H_) + Int64(lane + 32))
    dv0 = Float32(2.0) * lc
    if 32 * wi < C:
        dv0 = ld(mDist, row * Int64(C) + Int64(32 * wi + lane))
    am = ld(mAmask, rowc)
    sd = ld(mSid, rowc)
    dnb = row * Int64(C) * Int64(3)
    dnf0 = 4 * tidx
    dn0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    if dnf0 < 3 * C:
        cute.autovec_copy(
            cute.make_tensor(gptr(mDndAcc, dnb + Int64(dnf0), Float32, 16), cute.make_layout(4)),
            dn0,
        )
    GOH = 4 // GSPLIT
    gbs = []
    obs = []
    for hh in cutlass.range_constexpr(GOH):
        h = 4 * hp + GOH * half + hh
        gb4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
        ob4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(
                    mGo,
                    p64 * Int64(sgo_p)
                    + Int64(i) * Int64(sgo_n)
                    + Int64(h) * Int64(sgo_h)
                    + Int64(4 * lane),
                    BFloat16,
                    8,
                ),
                cute.make_layout(4),
            ),
            gb4,
        )
        ooff = (row * Int64(H_) + Int64(h)) * Int64(DH_) + Int64(4 * lane)
        cute.autovec_copy(cute.make_tensor(gptr(mO, ooff, Float32, 16), cute.make_layout(4)), ob4)
        gbs.append(gb4)
        obs.append(ob4)
    gq8s = []
    for hh in cutlass.range_constexpr(2):
        gq8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(
                    mGq,
                    p64 * Int64(sgq_p)
                    + Int64(i) * Int64(sgq_n)
                    + Int64(hA + hh) * Int64(sgq_h)
                    + Int64(8 * (lane & 7)),
                    BFloat16,
                    16,
                ),
                cute.make_layout(8),
            ),
            gq8,
        )
        gq8s.append(gq8)
    ddv = []
    for t0 in cutlass.range_constexpr(0, 40, 32):
        e = t0 + lane
        v = Float32(0.0)
        if e < 40:
            hh = e // 20
            cc = e - hh * 20
            if cc < NCHAN:
                v = ld(mDD, (row * Int64(HL_) + Int64(hA + hh)) * Int64(CD_) + Int64(cc))
        ddv.append(v)
    qpre = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    cute.autovec_copy(
        cute.make_tensor(
            gptr(
                mQ,
                p64 * Int64(sq_p)
                + Int64(hA + (lane >> 4)) * Int64(sq_h)
                + Int64(i) * Int64(sq_n)
                + Int64(8 * (lane & 15)),
                BFloat16,
                16,
            ),
            cute.make_layout(8),
        ),
        qpre,
    )
    lse2a = ld(mLse, (p64 * Int64(H_) + Int64(hA)) * NR64 + Int64(i))
    lse2b = ld(mLse, (p64 * Int64(H_) + Int64(hA + 1)) * NR64 + Int64(i))
    zr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    zr4.fill(0.0)
    if tidx < 32 * GH:
        cute.autovec_copy(
            zr4,
            cute.make_tensor(
                gptr(mDgq, row * Int64(HL_ * NB_) + Int64(4 * tidx), Float32, 16),
                cute.make_layout(4),
            ),
        )
        cute.autovec_copy(
            zr4,
            cute.make_tensor(
                gptr(mDgk, rowc * Int64(HL_ * NB_) + Int64(4 * tidx), Float32, 16),
                cute.make_layout(4),
            ),
        )
    if tidx < 3:
        st(mDpos, rowc * Int64(3) + Int64(tidx), Float32(0.0))
    cute.autovec_copy(
        qpre,
        cute.make_tensor(gptr(s_q, Int64(wi * 256 + 8 * lane), BFloat16, 16), cute.make_layout(8)),
    )
    hbits = Int64(cute.arch.vote_ballot_sync(hm0 != Float32(0.0))) & Int64(4294967295)
    if cutlass.const_expr(H_ > 32):
        hbits = hbits | (
            (Int64(cute.arch.vote_ballot_sync(hm1 != Float32(0.0))) & Int64(4294967295)) << 32
        )
    rvalid = am != 0 and sd >= 0
    if not rvalid:
        hbits = Int64(0)
    if tidx == 0:
        st(mThb, row, hbits)
    lbits = Int32(hbits & Int64((1 << HL_) - 1))
    if i == 0:
        if tidx < 6:
            st(mDpar, p64 * Int64(6) + Int64(tidx), Float32(0.0))
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    z4.fill(0.0)
    for hh in cutlass.range_constexpr(GOH):
        h = 4 * hp + GOH * half + hh
        gb4 = gbs[hh]
        ob4 = obs[hh]
        dv_ = (
            Float64(gb4[0]) * Float64(ob4[0])
            + Float64(gb4[1]) * Float64(ob4[1])
            + (Float64(gb4[2]) * Float64(ob4[2]) + Float64(gb4[3]) * Float64(ob4[3]))
        )
        dv_ = warp_sum(dv_)
        if lane == 0:
            s_dgo[h] = Float32(dv_)
        if hbits >> h & 1 != 0:
            qoff = ((p64 * Int64(H_) + Int64(h)) * NR64 + Int64(i)) * Int64(DH_) + Int64(4 * lane)
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDqw, qoff, Float32, 16), cute.make_layout(4))
            )
    gqv = []
    for hh in cutlass.range_constexpr(2):
        for e in cutlass.range_constexpr(8):
            gqv.append(Float32(gq8s[hh][e]))  # noqa: PERF401
    for t0 in cutlass.range_constexpr(0, 40, 32):
        e = t0 + lane
        if e < 40 and half == 0:
            hh = e // 20
            s_dd[hA * 20 + e] = ddv[t0 // 32] if lbits >> hA + hh & 1 != 0 else Float32(0.0)
    base = row * Int64(C)
    pstb = row * (Int64(KCAP) + Int64(1))
    fdead = C
    if lbits != 0:
        done = Int32(0)
        L0 = 32 * wi
        while L0 < C and done == 0:
            dv = dv0
            if L0 != 32 * wi:
                dv = ld(mDist, base + Int64(L0 + lane))
            bal = cute.arch.vote_ballot_sync(dv < far)
            inv_b = ~bal
            low = inv_b & -inv_b
            cnt = cute.arch.popc(low - 1)
            if cnt < 32:
                fdead = L0 + cnt
                done = Int32(1)
            L0 = L0 + 32 * GW2
    if lane == 0:
        s_nin[wi] = fdead
    if tidx == 0:
        s_np[1] = Int32(-1)
        s_np[2] = Int32(2147483647)
    cute.arch.barrier()
    if dnf0 < 3 * C:
        cute.autovec_copy(
            dn0, cute.make_tensor(gptr(mDnd, dnb + Int64(dnf0), Float32, 16), cute.make_layout(4))
        )
    nin = Int32(0)
    if lbits != 0:
        nin = C
        for w in cutlass.range_constexpr(GW2):
            nin = cutlass.min(nin, s_nin[w])
    lmask_lt = ~(Int32(-1) << lane)
    _qt = i // TILE
    kbase = Int32(0)
    rbase = Int32(0)
    prevc = Int32(-1)
    klast = Int32(-1)
    ktw = Int32(0)
    cx_off = Int64(P) * NR64 * Int64(C)
    r3_off = cx_off + cx_off + Int64(P) * NR64
    cbase = Int32(0)
    for c0b in cutlass.range(0, nin, 32 * GW2):
        lv = c0b + 32 * wi + lane
        j = Int32(-1)
        xv = Float32(NEG)
        cm_tv = Float32(0.0)
        g20f = cute.make_rmem_tensor(cute.make_layout(SG_W), Float32)
        g20f.fill(0.0)
        inw = Int32(0)
        rxs = Float32(0.0)
        rys = Float32(0.0)
        rzs = Float32(0.0)
        ds = Float32(0.0)
        if lv < nin:
            off = base + Int64(lv)
            j = ld(mCol, off)
            d = Float32(ld(mDist, off))
            rx = Float32(ld(mDisp, off * Int64(3)))
            ry = Float32(ld(mDisp, off * Int64(3) + Int64(1)))
            rz = Float32(ld(mDisp, off * Int64(3) + Int64(2)))
            rxs = rx
            rys = ry
            rzs = rz
            d64 = Float64(d)
            if d > Float32(0.0):
                d64 = cute.math.sqrt(
                    Float64(rx) * Float64(rx)
                    + Float64(ry) * Float64(ry)
                    + Float64(rz) * Float64(rz)
                )
            ds = Float32(d64)
            env, _ed, _ec, _ea, _eb = env_full(ds, c0, a0, b0)
            if env > Float32(0.0):
                xv = m * (Float32(1.0) - env)
                cm_tv = cut_taper_r(ds, c0, cm_rdl)[0]
            lb_inside = ds / c0 < Float32(1.0)
            if env > Float32(0.0) or lb_inside:
                inw = Int32(1)
                invd = cute.math.rcp(
                    ds if ds > Float32(1e-06) else Float32(1e-06), approx=True, ftz=True
                )
                Y = real_sh(-rx * invd, -ry * invd, -rz * invd)
                for a in cutlass.range_constexpr(16):
                    g20f[a] = Y[a]
                for r in cutlass.range_constexpr(4):
                    z = (ds - shw * Float32(0.5 + r)) * rsig
                    g20f[16 + r] = cute.math.exp2(
                        Float32(-0.5 * LOG2E) * z * z, approx=True, ftz=True
                    )
        balw = cute.arch.vote_ballot_sync(inw != 0)
        cpos = cute.arch.popc(balw & lmask_lt)
        s_j[lane, wi] = Int32(0)
        s_jr[lane, wi] = j
        if lane == 0:
            s_cnt[wi] = cute.arch.popc(balw)
        cute.arch.sync_warp()
        if inw != 0:
            cute.autovec_copy(
                g20f,
                cute.make_tensor(
                    gptr(s_geo, Int64((wi * 32 + cpos) * SG_W), Float32, 16), cute.make_layout(SG_W)
                ),
            )
            s_j[cpos, wi] = j
            s_li[cpos, wi] = lv
        if lane >= cute.arch.popc(balw):
            g20f.fill(0.0)
            cute.autovec_copy(
                g20f,
                cute.make_tensor(
                    gptr(s_geo, Int64((wi * 32 + lane) * SG_W), Float32, 16), cute.make_layout(SG_W)
                ),
            )
        cute.arch.barrier()
        woff = Int32(0)
        ctot = Int32(0)
        for w in cutlass.range_constexpr(GW2):
            cw = s_cnt[w]
            woff = woff + (cw if w < wi else Int32(0))
            ctot = ctot + cw
        if lane < s_cnt[wi]:
            st(mSlotK, cx_off + base + Int64(cbase + woff + lane), s_li[lane, wi])
        if inw != 0:
            cgo = base + Int64(cbase + woff + cpos)
            w8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            w8[0] = xv
            w8[1] = cm_tv
            w8[2] = ds
            w8[3] = Float32(0.0)
            w8[4] = rxs
            w8[5] = rys
            w8[6] = rzs
            w8[7] = Float32(0.0)
            cute.autovec_copy(
                w8,
                cute.make_tensor(
                    gptr(mSw, cgo * Int64(SWW) + Int64(HL_), Float32, 16), cute.make_layout(8)
                ),
            )
            st(mSlotK, r3_off + cgo, j)
            csl = cbase + woff + cpos
            if csl < GCAP:
                cute.autovec_copy(
                    w8,
                    cute.make_tensor(
                        gptr(s_sw, Int64(csl * SWW + HL_), Float32, 16), cute.make_layout(8)
                    ),
                )
        cbase = cbase + ctot
        for bb in cutlass.range(GW2):
            l0 = c0b + 32 * bb
            if l0 < nin:
                nb = nin - l0
                if nb > 32:
                    nb = Int32(32)
                nbw = s_cnt[bb]
                cwb = cbase - ctot
                for ww in cutlass.range_constexpr(GW2):
                    cwb = cwb + (s_cnt[ww] if ww < bb else Int32(0))
                for sb in cutlass.range_constexpr(2):
                    tb = 16 * sb
                    if tb < nbw and (bb % GSPLIT) == half:
                        pg = lane >> 3
                        pc = lane & 7
                        g8s = []
                        for t in cutlass.range_constexpr(8):
                            gkh = (
                                p64 * Int64(sgk_p)
                                + Int64(hA + (t & 1)) * Int64(sgk_h)
                                + Int64(8 * pc)
                            )
                            g8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(
                                        mGk,
                                        gkh + Int64(s_j[tb + 4 * pg + (t >> 1), bb]) * Int64(sgk_n),
                                        BFloat16,
                                        16,
                                    ),
                                    cute.make_layout(8),
                                ),
                                g8,
                            )
                            g8s.append(g8)
                        vals = []
                        for u in cutlass.range_constexpr(4):
                            t = tb + 4 * pg + u
                            shv = s_geo[16 + (pc >> 1), t, bb]
                            ph = []
                            for e in cutlass.range_constexpr(8):
                                ph.append(shv * s_geo[8 * (pc & 1) + e, t, bb])  # noqa: PERF401
                            for hh in cutlass.range_constexpr(2):
                                g8 = g8s[2 * u + hh]
                                acc = (gqv[8 * hh] * Float32(g8[0])) * ph[0]
                                for e in cutlass.range_constexpr(1, 8):
                                    acc = acc + (gqv[8 * hh + e] * Float32(g8[e])) * ph[e]
                                vals.append(acc)
                        sres = treduce_g(vals, lane, 3)
                        cp_ = tb + 4 * pg + (pc >> 1)
                        if cp_ < nbw:
                            st(
                                mSw,
                                (base + Int64(cwb + cp_)) * Int64(SWW) + Int64(hA + (pc & 1)),
                                sres,
                            )
                            if cwb + cp_ < GCAP:
                                s_sw[(cwb + cp_) * SWW + hA + (pc & 1)] = sres
                if wi == 0:
                    lw = cwb + lane
                    jw = s_j[lane, bb]
                    jp = cute.arch.shuffle_sync_up(jw, 1)
                    if lane == 0:
                        jp = prevc
                    start = lane < nbw and jw != jp
                    smask = cute.arch.vote_ballot_sync(start)
                    if start:
                        k = kbase + cute.arch.popc(smask & lmask_lt)
                        st(mPst, pstb + Int64(k), lw)
                        st(mPcol, row * KC64 + Int64(k), jw)
                        if k < GCAP:
                            s_pst[k] = lw
                            s_pcol[k] = jw
                    if lane < nbw:
                        st(
                            mSlotK,
                            base + Int64(lw),
                            kbase + cute.arch.popc(smask & ~(Int32(-2) << lane)) - 1,
                        )
                    ktl = jw // TILE
                    ktp = jp // TILE
                    if lw == 0 and lane < nbw:
                        s_np[2] = ktl
                    runst = start and (ktl != ktp or jp < 0)
                    rmask = cute.arch.vote_ballot_sync(runst)
                    rem = rmask
                    while rem != 0:
                        kv = cute.arch.shuffle_sync(ktl, cute.arch.popc((rem & -rem) - 1))
                        if lane == ((kv >> 5) & 31):
                            ktw = ktw | (Int32(1) << (kv & 31))
                        rem = rem & (rem - 1)
                    if runst:
                        ridx = rbase + cute.arch.popc(rmask & lmask_lt)
                        if ridx < RT:
                            s_rkt[ridx] = ktl
                            s_rk0[ridx] = kbase + cute.arch.popc(smask & lmask_lt)
                    rbase = rbase + cute.arch.popc(rmask)
                    kbase = kbase + cute.arch.popc(smask)
                    jlast = cute.arch.shuffle_sync(jw, cutlass.max(nbw - 1, Int32(0)))
                    if nbw > 0:
                        prevc = jlast
                        klast = jlast // TILE
        cute.arch.barrier()
    if wi == 0:
        cute.arch.sync_warp()
        st(mBm, Int64(2) * Int64(P) * NR64 + row * Int64(32) + Int64(lane), ktw)
        if lane == 0:
            st(mBm, row * Int64(2), s_np[2])
            st(mBm, row * Int64(2) + Int64(1), klast)
            st(mPst, pstb + Int64(kbase), cbase)
            if kbase <= GCAP:
                s_pst[kbase] = cbase
            s_np[0] = kbase
            st(mNpair, row, kbase)
            st(mNin, row, nin)
            st(mSlotK, cx_off + cx_off + row, cbase)
            st(mNrun, row, rbase)
        cute.arch.sync_warp()
        if lane < RT:
            rec = Int32(0)
            if lane < rbase and (rbase <= RT):
                rk0_ = s_rk0[lane]
                rk1_ = kbase
                if lane + 1 < rbase:
                    rk1_ = s_rk0[lane + 1]
                rec = s_rkt[lane] << 16 | rk0_ << 6 | rk1_ - rk0_ - 1
            st(mRun, row * Int64(RT) + Int64(lane), rec)
    if lbits == 0:
        if lane == 0 and wi == 0:
            s_np[0] = Int32(0)
    cute.arch.barrier()
    npair = s_np[0]
    gsm = cbase <= GCAP
    dl0 = Float64(0.0)
    dl1 = Float64(0.0)
    liveA = lbits >> hA & 1 != 0
    liveB = lbits >> hA + 1 & 1 != 0
    qfs = []
    for hh in cutlass.range_constexpr(2):
        q8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(s_q, Int64(wi * 256 + hh * 128 + 8 * (lane & 15)), BFloat16, 16),
                cute.make_layout(8),
            ),
            q8,
        )
        for e in cutlass.range_constexpr(8):
            qfs.append(Float32(q8[e]))  # noqa: PERF401
    for k0 in cutlass.range(32 * half, npair, 32 * GSPLIT):
        k = k0 + lane
        nbp = npair - k0
        if nbp > 32:
            nbp = Int32(32)
        j = Int32(0)
        lnd0 = Float64(0.0)
        lnd1 = Float64(0.0)
        er0 = Float64(0.0)
        er1 = Float64(0.0)
        den0 = Float64(0.0)
        den1 = Float64(0.0)
        cm_T = Float32(-1.0)
        cm_T64 = Float32(0.0)
        cm_nt = Float32(0.0)
        aref0 = Float64(0.0)
        aref1 = Float64(0.0)
        if k < npair:
            ls = Int32(0)
            le = Int32(0)
            if gsm:
                ls = s_pst[k]
                le = s_pst[k + 1]
                j = s_pcol[k]
            else:
                ls = ld(mPst, pstb + Int64(k))
                le = ld(mPst, pstb + Int64(k) + Int64(1))
                j = ld(mPcol, row * KC64 + Int64(k))
            erA0 = Float64(0.0)
            erA1 = Float64(0.0)
            have = Int32(0)
            for cl in cutlass.range(ls, le):
                off = base + Int64(cl)
                s2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                g8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                if gsm:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_sw, Int64(cl * SWW + hA), Float32, 8), cute.make_layout(2)
                        ),
                        s2,
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_sw, Int64(cl * SWW + HL_), Float32, 16), cute.make_layout(8)
                        ),
                        g8,
                    )
                else:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mSw, off * Int64(SWW) + Int64(hA), Float32, 8), cute.make_layout(2)
                        ),
                        s2,
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mSw, off * Int64(SWW) + Int64(HL_), Float32, 16),
                            cute.make_layout(8),
                        ),
                        g8,
                    )
                xl = g8[0]
                cm_tl = g8[1]
                rx = g8[4]
                ry = g8[5]
                rz = g8[6]
                if xl > Float32(-1e29):
                    f = monomials(-rx, -ry, -rz, Float32(cb))
                    ax0 = Float64(xl) + Float64(cm_tl) * Float64(gate_soft(s2[0]))
                    ax1 = Float64(xl) + Float64(cm_tl) * Float64(gate_soft(s2[1]))
                    if have == 0:
                        aref0 = ax0
                        aref1 = ax1
                        have = Int32(1)
                    dx0 = Float32(ax0 - aref0)
                    dx1 = Float32(ax1 - aref1)
                    w0 = Float64(1.0)
                    w1 = Float64(1.0)
                    if not (dx0 == Float32(0.0)):
                        w0 = Float64(cute.math.exp2(dx0 * Float32(LOG2E), approx=True, ftz=True))
                    if not (dx1 == Float32(0.0)):
                        w1 = Float64(cute.math.exp2(dx1 * Float32(LOG2E), approx=True, ftz=True))
                    den0 = den0 + w0
                    den1 = den1 + w1
                    cm_tc = Float32(cm_tl)
                    if cm_tc > cm_T:
                        cm_T = cm_tc
                        cm_T64 = cm_tl
                        cm_nt = Float32(1.0)
                    elif cm_tc == cm_T:
                        cm_T64 = cm_T64 + cm_tl
                        cm_nt = cm_nt + Float32(1.0)
                    e0 = Float32(0.0)
                    e1 = Float32(0.0)
                    for c in cutlass.range_constexpr(NCHAN):
                        e0 = e0 + s_dd[hA * 20 + c] * f[c]
                        e1 = e1 + s_dd[(hA + 1) * 20 + c] * f[c]
                    erA0 = erA0 + w0 * Float64(e0)
                    erA1 = erA1 + w1 * Float64(e1)
            cm_T64 = cm_T64 / Float32(cm_nt) if cm_nt > Float32(0.0) else Float32(0.0)
            if den0 > Float64(0.0):
                if den0 == Float64(1.0):
                    lnd0 = aref0 + Float64(0.0)
                    er0 = erA0
                else:
                    lnd0 = aref0 + Float64(
                        cute.math.log2(Float32(den0), approx=True, ftz=True) * Float32(LN2)
                    )
                    er0 = erA0 / den0
            if den1 > Float64(0.0):
                if den1 == Float64(1.0):
                    lnd1 = aref1 + Float64(0.0)
                    er1 = erA1
                else:
                    lnd1 = aref1 + Float64(
                        cute.math.log2(Float32(den1), approx=True, ftz=True) * Float32(LN2)
                    )
                    er1 = erA1 / den1
        for sb in cutlass.range_constexpr(2):
            tb = 16 * sb
            if tb < nbp:
                qg = lane >> 4
                qc = lane & 15
                k8s = []
                for u in cutlass.range_constexpr(8):
                    jt = cute.arch.shuffle_sync(j, tb + 8 * qg + u)
                    for hh in cutlass.range_constexpr(2):
                        khb = p64 * Int64(sk_p) + Int64(hA + hh) * Int64(sk_h) + Int64(8 * qc)
                        k8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mK, khb + Int64(jt) * Int64(sk_n), BFloat16, 16),
                                cute.make_layout(8),
                            ),
                            k8,
                        )
                        k8s.append(k8)
                vals = []
                for u in cutlass.range_constexpr(8):
                    for hh in cutlass.range_constexpr(2):
                        k8 = k8s[2 * u + hh]
                        vals.append(
                            (
                                (qfs[8 * hh] * Float32(k8[0]) + qfs[8 * hh + 1] * Float32(k8[1]))
                                + (
                                    qfs[8 * hh + 2] * Float32(k8[2])
                                    + qfs[8 * hh + 3] * Float32(k8[3])
                                )
                            )
                            + (
                                (
                                    qfs[8 * hh + 4] * Float32(k8[4])
                                    + qfs[8 * hh + 5] * Float32(k8[5])
                                )
                                + (
                                    qfs[8 * hh + 6] * Float32(k8[6])
                                    + qfs[8 * hh + 7] * Float32(k8[7])
                                )
                            )
                        )
                qres = treduce_g(vals, lane, 4)
                s_x[qc & 1, tb + 8 * qg + (qc >> 1), wi] = Float32(qres)
        cute.arch.sync_warp()
        if k < npair:
            lndl = [lnd0, lnd1]
            erl = [er0, er1]
            okl = [den0 > Float64(0.0) and liveA, den1 > Float64(0.0) and liveB]
            lsl = [lse2a, lse2b]
            dll = [Float64(0.0), Float64(0.0)]
            if hp == 0:
                meta = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                meta[0] = cm_T
                meta[1] = cm_nt
                moff = cm_rh + (row * KC64 + Int64(k)) * Int64(2)
                cute.autovec_copy(
                    meta, cute.make_tensor(gptr(mRecA, moff, Float32, 8), cute.make_layout(2))
                )
            for hh in cutlass.range_constexpr(2):
                h = hA + hh
                rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rec.fill(0.0)
                cx_rec = Float32(0.0)
                lndw = Float64(0.0)
                pv = Float64(0.0)
                if okl[hh]:
                    cx, cxd = cut_cap_nb(s_x[hh, lane, wi] * scale)
                    lnf = lndl[hh] if lndl[hh] > Float64(m) else Float64(m)
                    pv = Float64(
                        cute.math.exp2(
                            Float32((Float64(cm_T64) * Float64(cx) + lnf) - Float64(lsl[hh]))
                            * Float32(LOG2E),
                            approx=True,
                            ftz=True,
                        )
                    )
                    rec[0] = Float32(pv)
                    rec[1] = Float32(erl[hh])
                    rec[2] = Float32(cm_T64 * Float32(cxd))
                    cx_rec = cx
                    lndw = lndl[hh]
                rec[3] = Float32(lndw)
                dll[hh] = pv * erl[hh]
                roff = ((p64 * Int64(HL_) + Int64(h)) * NR64 + Int64(i)) * KC64 + Int64(k)
                cute.autovec_copy(
                    rec,
                    cute.make_tensor(
                        gptr(mRecA, roff * Int64(4), Float32, 16), cute.make_layout(4)
                    ),
                )
                st(mRecA, cm_cx + roff, cx_rec)
            dl0 = dl0 + dll[0]
            dl1 = dl1 + dll[1]
        cute.arch.sync_warp()
    dl0 = warp_sum(dl0)
    dl1 = warp_sum(dl1)
    if lane == 0:
        s_dl[half * HL_ + hA] = dl0
        s_dl[half * HL_ + hA + 1] = dl1
    cute.arch.barrier()
    if tidx < H_:
        dlt = Float64(0.0)
        if tidx < HL_:
            dlt = s_dl[tidx]
            if cutlass.const_expr(GSPLIT > 1):
                dlt = dlt + s_dl[HL_ + tidx]
        dtot = s_dgo[tidx] + (Float32(dlt) if tidx < HL_ else Float32(0.0))
        if hbits >> tidx & 1 == 0:
            dtot = Float32(0.0)
        st(mDelta, (p64 * Int64(H_) + Int64(tidx)) * NR64 + Int64(i), dtot)
    NX64 = N64 - NR64
    if NX64 > Int64(0):
        zx4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        zx4.fill(0.0)
        gsz = NR64 * Int64(32 * GW2)
        RW = Int64(HL_ * NB_ // 4)
        q = Int64(i) * Int64(32 * GW2) + Int64(tidx)
        while q < NX64 * RW:
            cx = q // RW
            cc = cx if cx < Int64(row0) else cx + NR64
            cute.autovec_copy(
                zx4,
                cute.make_tensor(
                    gptr(mDgk, ((p64 * N64 + cc) * RW + (q - cx * RW)) * Int64(4), Float32, 16),
                    cute.make_layout(4),
                ),
            )
            q = q + gsz
        q = Int64(i) * Int64(32 * GW2) + Int64(tidx)
        while q < NX64 * Int64(3):
            cx = q // Int64(3)
            cc = cx if cx < Int64(row0) else cx + NR64
            st(mDpos, (p64 * N64 + cc) * Int64(3) + (q - cx * Int64(3)), Float32(0.0))
            q = q + gsz
    for f4 in cutlass.range(4 * tidx + 4 * 32 * GW2, 3 * C, 4 * 32 * GW2):
        cute.autovec_copy(
            cute.make_tensor(gptr(mDndAcc, dnb + Int64(f4), Float32, 16), cute.make_layout(4)),
            cute.make_tensor(gptr(mDnd, dnb + Int64(f4), Float32, 16), cute.make_layout(4)),
        )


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
def gemm_ss2(
    tiled_mma: cute.TiledMma,
    acc1: cute.Tensor,
    tCrA1: cute.Tensor,
    tCrB1: cute.Tensor,
    tCsA1: cute.Tensor,
    tCsB1: cute.Tensor,
    acc2: cute.Tensor,
    tCrA2: cute.Tensor,
    tCrB2: cute.Tensor,
    tCsA2: cute.Tensor,
    tCsB2: cute.Tensor,
    cpyA: cute.TiledCopy,
    cpyB: cute.TiledCopy,
):
    tCrA1_v = cpyA.retile(tCrA1)
    tCrB1_v = cpyB.retile(tCrB1)
    tCrA2_v = cpyA.retile(tCrA2)
    tCrB2_v = cpyB.retile(tCrB2)
    cute.copy(cpyA, tCsA1[None, None, 0], tCrA1_v[None, None, 0])
    cute.copy(cpyB, tCsB1[None, None, 0], tCrB1_v[None, None, 0])
    cute.copy(cpyA, tCsA2[None, None, 0], tCrA2_v[None, None, 0])
    cute.copy(cpyB, tCsB2[None, None, 0], tCrB2_v[None, None, 0])
    nk = cute.size(tCsA1.shape[2])
    for k in cutlass.range_constexpr(nk):
        if cutlass.const_expr(k < nk - 1):
            cute.copy(cpyA, tCsA1[None, None, k + 1], tCrA1_v[None, None, k + 1])
            cute.copy(cpyB, tCsB1[None, None, k + 1], tCrB1_v[None, None, k + 1])
            cute.copy(cpyA, tCsA2[None, None, k + 1], tCrA2_v[None, None, k + 1])
            cute.copy(cpyB, tCsB2[None, None, k + 1], tCrB2_v[None, None, k + 1])
        cute.gemm(tiled_mma, acc1, tCrA1[None, None, k], tCrB1[None, None, k], acc1)
        cute.gemm(tiled_mma, acc2, tCrA2[None, None, k], tCrB2[None, None, k], acc2)


@cute.jit
def gemm_ss_multi(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCsAs,
    tCsB: cute.Tensor,
    cpyA: cute.TiledCopy,
    cpyB: cute.TiledCopy,
):
    tCrA_v = cpyA.retile(tCrA)
    tCrB_v = cpyB.retile(tCrB)
    nk = cute.size(tCsB.shape[2])
    nt = len(tCsAs)
    ops = [(k, t) for k in range(nk) for t in range(nt)]
    cute.copy(cpyA, tCsAs[0][None, None, 0], tCrA_v[None, None, 0])
    cute.copy(cpyB, tCsB[None, None, 0], tCrB_v[None, None, 0])
    for i in cutlass.range_constexpr(len(ops)):
        k = ops[i][0]
        if cutlass.const_expr(i + 1 < len(ops)):
            k2 = ops[i + 1][0]
            t2 = ops[i + 1][1]
            cute.copy(cpyA, tCsAs[t2][None, None, k2], tCrA_v[None, None, (i + 1) % 2])
            if cutlass.const_expr(t2 == 0):
                cute.copy(cpyB, tCsB[None, None, k2], tCrB_v[None, None, k2 % 2])
        cute.gemm(tiled_mma, acc, tCrA[None, None, i % 2], tCrB[None, None, k % 2], acc)


def smem_atom():
    return cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_ordered_layout((8, 64), order=(1, 0))
    )


def tview(t):
    shape = (t.shape[1], t.shape[0], *t.shape[2:])
    order = (1, 0, *range(2, cute.rank(t)))
    return cute.composition(t, cute.make_ordered_layout(shape, order=order))


@cute.jit
def load_tile_async(
    gmem_copy: cute.TiledCopy,
    gthr,
    mX: cute.Tensor,
    xb,
    rs: Int64,
    nrows: Int32,
    tXsX: cute.Tensor,
    tXcX: cute.Tensor,
):
    gX = cute.make_tensor(
        gptr(mX, xb, BFloat16, 16),
        cute.make_layout((TILE, DH_), stride=(cute.assume(rs, divby=8), 1)),
    )
    tXgX = gthr.partition_S(gX)
    if nrows == Int32(TILE):
        cute.copy(gmem_copy, tXgX, tXsX)
    else:
        for mm in cutlass.range_constexpr(cute.size(tXsX.shape[1])):
            if tXcX[0, mm, 0][0] < nrows:
                cute.copy(gmem_copy, tXgX[None, mm, None], tXsX[None, mm, None])
            else:
                tXsX[None, mm, None].fill(0.0)


@cute.jit
def pair_bounds(mPcol: cute.Tensor, pb, npair: Int32, c0: Int32):
    lo = Int32(0)
    hi = npair
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if ld(mPcol, pb + Int64(mid)) < c0:
            lo = mid + 1
        else:
            hi = mid
    first = lo
    hi = npair
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if ld(mPcol, pb + Int64(mid)) < c0 + TILE:
            lo = mid + 1
        else:
            hi = mid
    return first, lo


@cute.jit
def row_raw(
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mPos: cute.Tensor,
    p64,
    N64,
    N: Int32,
    NR: Int32,
    row0: Int32,
    h64,
    hb,
    r0: Int32,
    tidx: Int32,
    is_list,
):
    rr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    rr.fill(0.0)
    ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    ri.fill(0)
    NR64 = Int64(NR)
    i = r0 + tidx
    if tidx < TILE and i < NR:
        row = p64 * NR64 + Int64(i)
        rowc = p64 * N64 + Int64(row0 + i)
        rr[0] = ld(mHm, row * Int64(H_) + h64)
        rr[1] = ld(mLse, hb + Int64(i))
        rr[2] = ld(mDelta, hb + Int64(i))
        if not is_list:
            rr[3] = ld(mPos, rowc * Int64(3))
            rr[4] = ld(mPos, rowc * Int64(3) + Int64(1))
            rr[5] = ld(mPos, rowc * Int64(3) + Int64(2))
        ri[0] = ld(mAmask, rowc)
        ri[1] = ld(mSid, rowc)
    return (rr, ri)


@cute.jit
def run_raw(
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mNpair: cute.Tensor,
    p64,
    N64,
    N: Int32,
    r0: Int32,
    tidx: Int32,
    is_list,
):
    re = cute.make_rmem_tensor(cute.make_layout(RT), Int32)
    re.fill(0)
    rn = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    rn.fill(0)
    ib = r0 + (tidx >> 2)
    if is_list and ib < N:
        rowb = p64 * N64 + Int64(ib)
        rn[0] = ld(mNrun, rowb)
        rn[1] = ld(mNpair, rowb)
        for q in cutlass.range_constexpr(RT // 4):
            cute.autovec_copy(
                cute.make_tensor(
                    gptr(mRun, rowb * Int64(RT) + Int64(4 * q), Int32, 16), cute.make_layout(4)
                ),
                cute.make_tensor(re.iterator + 4 * q, cute.make_layout(4)),
            )
    return (re, rn)


@cute.jit
def lrun_words(
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    p64,
    NR64,
    r0: Int32,
    NR: Int32,
    tidx: Int32,
    is_list,
):
    rw = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rw.fill(0)
    rn = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    rn.fill(0)
    ib = r0 + (tidx >> 2)
    if is_list and ib < NR and (True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE):
        rowb = p64 * NR64 + Int64(ib)
        rn[0] = ld(mNrun, rowb)
        rn[1] = ld(mNpair, rowb)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(mRun, rowb * Int64(RT) + Int64(4 * (tidx & 3)), Int32, 16), cute.make_layout(4)
            ),
            rw,
        )
    return rw, rn


@cute.jit
def lrun_pcol(
    mPcol: cute.Tensor,
    rw: cute.Tensor,
    rn: cute.Tensor,
    pc: cute.Tensor,
    p64,
    NR64,
    KC64,
    N: Int32,
    NR: Int32,
    r0: Int32,
    kt: Int32,
    c0: Int32,
    tidx: Int32,
):
    sub = tidx & 3
    ib = r0 + (tidx >> 2)
    nrn = rn[0]
    np = rn[1]
    enc = Int32(0)
    for w in cutlass.range_constexpr(4):
        wv = rw[w]
        if 4 * sub + w < nrn and (wv >> 16) == kt:
            enc = (((wv >> 6) & 1023) << 7) | ((wv & 63) + 1)
    enc = cutlass.max(enc, cute.arch.shuffle_sync_bfly(enc, 1))
    enc = cutlass.max(enc, cute.arch.shuffle_sync_bfly(enc, 2))
    rk0 = enc >> 7
    rk1 = rk0 + (enc & 127)
    pc.fill(-1)
    if ib < NR and (True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE):
        rowb = p64 * NR64 + Int64(ib)
        if not (nrn <= RT and np < 1024 and N < 32768 * TILE):
            rk0, rk1 = pair_bounds(mPcol, rowb * KC64, np, c0)
        for u in cutlass.range_constexpr(TILE // 4):
            kk = rk0 + sub + 4 * u
            if kk < rk1:
                pc[u] = ld(mPcol, rowb * KC64 + Int64(kk))
    return rk0


@cute.jit
def tile_flags(
    mRhb: cute.Tensor,
    mRkm: cute.Tensor,
    s_tf: cute.Tensor,
    p64,
    NR64,
    T: Int32,
    win: Int32,
    h,
    kt: Int32,
    is_list,
    QS: cutlass.Constexpr[int],
    qs: Int32,
    tidx: Int32,
    lane: Int32,
    wi: Int32,
    ktm_off,
):
    nt = T - win * NTHR
    if nt > NTHR:
        nt = Int32(NTHR)
    kwo = Int64((kt >> 5) & 31)
    for g in cutlass.range(0, nt, TF_U * (NTHR // TILE)):
        oks = []
        for u in cutlass.range_constexpr(TF_U):
            tl = g + u * (NTHR // TILE) + tidx // TILE
            qt = win * NTHR + tl
            r = Int64(qt) * Int64(TILE) + Int64(tidx % TILE)
            hb = Int64(0)
            kmn = Int32(0)
            kmx = Int32(-1)
            kwd = Int32(0)
            if tl < nt and r < NR64 and qt % QS == qs:
                rb = p64 * NR64 + r
                hb = ld(mRhb, rb)
                if is_list:
                    kmn = ld(mRkm, rb * Int64(2))
                    kmx = ld(mRkm, rb * Int64(2) + Int64(1))
                    kwd = ld(mRkm, ktm_off + rb * Int64(32) + kwo)
            ok = Int32(0)
            if hb >> h & 1 != 0:
                if is_list:
                    if kt >= kmn and kt <= kmx and ((kwd >> (kt & 31)) & 1) != 0:
                        ok = Int32(1)
                else:
                    ok = Int32(1)
            oks.append(ok)
        for u in cutlass.range_constexpr(TF_U):
            bal = cute.arch.vote_ballot_sync(oks[u] != 0)
            tlw = g + u * (NTHR // TILE)
            if lane == 0 and tlw < nt:
                s_tf[(TILE // 32) * tlw + wi] = bal


@cute.jit
def tile_flag(s_tf: cute.Tensor, t: Int32):
    f = Int32(0)
    for w in cutlass.range_constexpr(TILE // 32):
        f = f | s_tf[(TILE // 32) * t + w]
    return f


@cute.jit
def warp_fmin(x):
    for d in cutlass.range_constexpr(5):
        x = cute.arch.fmin(x, cute.arch.shuffle_sync_bfly(x, 1 << d))
    return x


@cute.jit
def warp_fmax(x):
    for d in cutlass.range_constexpr(5):
        x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, 1 << d))
    return x


@cute.jit
def dense_sample_flags(
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    s_tf: cute.Tensor,
    p64,
    N64,
    NR64,
    N: Int32,
    row0: Int32,
    T: Int32,
    win: Int32,
    c0: Int32,
    lane: Int32,
    wi: Int32,
    rcc: Float32,
):
    cid = Int32(-2)
    kx = Float32(0.0)
    ky = Float32(0.0)
    kz = Float32(0.0)
    j = c0 + lane
    if j < N:
        cb = p64 * N64 + Int64(j)
        if ld(mAmask, cb) != 0:
            cid = ld(mSid, cb)
            kx = ld(mPos, cb * Int64(3))
            ky = ld(mPos, cb * Int64(3) + Int64(1))
            kz = ld(mPos, cb * Int64(3) + Int64(2))
    valid_cols = cute.arch.vote_ballot_sync(cid >= 0)
    BIGF = Float32(3.0e38)
    kv = cid >= 0
    klx = warp_fmin(kx if kv else BIGF)
    kly = warp_fmin(ky if kv else BIGF)
    klz = warp_fmin(kz if kv else BIGF)
    khx = warp_fmax(kx if kv else -BIGF)
    khy = warp_fmax(ky if kv else -BIGF)
    khz = warp_fmax(kz if kv else -BIGF)
    nt = T - win * NTHR
    if nt > NTHR:
        nt = Int32(NTHR)
    for g in cutlass.range(0, nt, NTHR // TILE):
        tl = g + wi
        mask = Int32(0)
        if tl < nt:
            mask = s_tf[tl]
        if mask != 0:
            r = Int64(win * NTHR + tl) * Int64(TILE) + Int64(lane)
            rid = Int32(-1)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            rl = r < NR64 and (mask >> lane & 1) != 0
            if rl:
                rcb = p64 * N64 + Int64(row0) + r
                rid = ld(mSid, rcb)
                rx = ld(mPos, rcb * Int64(3))
                ry = ld(mPos, rcb * Int64(3) + Int64(1))
                rz = ld(mPos, rcb * Int64(3) + Int64(2))
            gx = cute.arch.fmax(cute.arch.fmax(rx - khx, klx - rx), Float32(0.0))
            gy = cute.arch.fmax(cute.arch.fmax(ry - khy, kly - ry), Float32(0.0))
            gz = cute.arch.fmax(cute.arch.fmax(rz - khz, klz - rz), Float32(0.0))
            row_near = rl and (gx * gx + gy * gy + gz * gz) * rcc < Float32(1.0001)
            remaining = valid_cols
            hit_rows = Int32(0)
            steps = Int32(0)
            while remaining != 0 and steps < 32:
                low = remaining & -remaining
                leader = cute.arch.popc(low - 1)
                sample = cute.arch.shuffle_sync(cid, leader)
                matches = cute.arch.vote_ballot_sync(row_near and rid >= 0 and rid == sample)
                hit_rows = hit_rows | matches
                same_cols = cute.arch.vote_ballot_sync(cid == sample)
                remaining = remaining & ~same_cols
                steps = steps + 1
            cute.arch.sync_warp()
            if lane == 0:
                s_tf[tl] = mask & hit_rows


PIDX_RS = TILE + 1
TF_U = 4
if not (NTHR % DH_ == 0):
    raise AssertionError("k_attn deposits: threads cover complete channel rows")
if not (TILE == 32):
    raise AssertionError("k_attn deposits: one ballot holds the live bits of a query tile")
DEP_G = 8
DQ_RS = DH_
EPI_ROWS = 16 if _PHASE16 else TILE
ATTN_MINB = 3 if _PHASE16 else (2 if NTHR == 256 else 1)


@cute.jit
def prefix_row(
    s_masks: cute.Tensor,
    s_prefix: cute.Tensor,
    rank: Int32,
    nt: Int32,
    total: Int32,
    win: Int32,
    NR: Int32,
):
    row = Int32(NR)
    if rank < total:
        lo = Int32(0)
        hi = nt - 1
        for d in cutlass.range_constexpr(7):
            if lo < hi:
                mid = (lo + hi) // 2
                if s_prefix[mid] <= rank:
                    lo = mid + 1
                else:
                    hi = mid
        bits = s_masks[lo]
        k = rank - (s_prefix[lo] - cute.arch.popc(bits))
        bit = Int32(0)
        for d in cutlass.range_constexpr(5):
            step = 16 >> d
            lower = cute.arch.popc(bits & Int32((1 << step) - 1))
            if k >= lower:
                bit = bit + step
                k = k - lower
                bits = bits >> step
        row = (win * NTHR + lo) * TILE + bit
    return row


@cute.jit
def compact_row(
    s_items: cute.Tensor, qbase: Int32, r0: Int32, r: Int32, packed: Int32, nrpack: Int32, NR: Int32
):
    i = r0 + r
    if packed != 0:
        i = Int32(NR)
        if qbase + r < nrpack:
            i = s_items[qbase + r]
    return i


@cute.jit
def load_tile_async_packed(
    gmem_copy: cute.TiledCopy,
    gthr,
    mX: cute.Tensor,
    xb,
    rs: Int64,
    nrows: Int32,
    tXsX: cute.Tensor,
    tXcX: cute.Tensor,
    s_items: cute.Tensor,
    qbase: Int32,
    r0: Int32,
    packed: Int32,
    nrpack: Int32,
    NR: Int32,
):
    if packed == 0:
        load_tile_async(gmem_copy, gthr, mX, xb + Int64(r0) * rs, rs, nrows, tXsX, tXcX)
    else:
        for mm in cutlass.range_constexpr(cute.size(tXsX.shape[1])):
            logical_r = Int32(tXcX[0, mm, 0][0])
            real_r = compact_row(s_items, qbase, r0, logical_r, packed, nrpack, NR)
            if real_r < NR:
                gx = cute.make_tensor(
                    gptr(mX, xb + Int64(real_r - logical_r) * rs, BFloat16, 16),
                    cute.make_layout((TILE, DH_), stride=(cute.assume(rs, divby=8), 1)),
                )
                tx = gthr.partition_S(gx)
                cute.copy(gmem_copy, tx[None, mm, None], tXsX[None, mm, None])
            else:
                tXsX[None, mm, None].fill(0.0)


@cute.jit
def row_raw_packed(
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mPos: cute.Tensor,
    p64,
    N64,
    N: Int32,
    NR: Int32,
    row0: Int32,
    h64,
    hb,
    r0: Int32,
    tidx: Int32,
    is_list,
    s_items: cute.Tensor,
    qbase: Int32,
    packed: Int32,
    nrpack: Int32,
):
    rr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    rr.fill(0.0)
    ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    ri.fill(0)
    NR64 = Int64(NR)
    i = compact_row(s_items, qbase, r0, tidx, packed, nrpack, NR)
    if tidx < TILE and i < NR:
        row = p64 * NR64 + Int64(i)
        rowc = p64 * N64 + Int64(row0 + i)
        rr[0] = ld(mHm, row * Int64(H_) + h64)
        rr[1] = ld(mLse, hb + Int64(i))
        rr[2] = ld(mDelta, hb + Int64(i))
        if not is_list:
            rr[3] = ld(mPos, rowc * Int64(3))
            rr[4] = ld(mPos, rowc * Int64(3) + Int64(1))
            rr[5] = ld(mPos, rowc * Int64(3) + Int64(2))
        ri[0] = ld(mAmask, rowc)
        ri[1] = ld(mSid, rowc)
    return (rr, ri)


@cute.jit
def lrun_words_packed(
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    p64,
    NR64,
    r0: Int32,
    NR: Int32,
    tidx: Int32,
    is_list,
    s_items: cute.Tensor,
    qbase: Int32,
    packed: Int32,
    nrpack: Int32,
):
    rw = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rw.fill(0)
    rn = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    rn.fill(0)
    ib = compact_row(s_items, qbase, r0, tidx >> 2, packed, nrpack, NR)
    if is_list and ib < NR:
        rowb = p64 * NR64 + Int64(ib)
        rn[0] = ld(mNrun, rowb)
        rn[1] = ld(mNpair, rowb)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(mRun, rowb * Int64(RT) + Int64(4 * (tidx & 3)), Int32, 16), cute.make_layout(4)
            ),
            rw,
        )
    return rw, rn


@cute.jit
def lrun_pcol_packed(
    mPcol: cute.Tensor,
    rw: cute.Tensor,
    rn: cute.Tensor,
    pc: cute.Tensor,
    p64,
    NR64,
    KC64,
    N: Int32,
    NR: Int32,
    r0: Int32,
    kt: Int32,
    c0: Int32,
    tidx: Int32,
    s_items: cute.Tensor,
    qbase: Int32,
    packed: Int32,
    nrpack: Int32,
):
    sub = tidx & 3
    ib = compact_row(s_items, qbase, r0, tidx >> 2, packed, nrpack, NR)
    nrn = rn[0]
    np = rn[1]
    enc = Int32(0)
    for w in cutlass.range_constexpr(4):
        wv = rw[w]
        if 4 * sub + w < nrn and (wv >> 16) == kt:
            enc = (((wv >> 6) & 1023) << 7) | ((wv & 63) + 1)
    enc = cutlass.max(enc, cute.arch.shuffle_sync_bfly(enc, 1))
    enc = cutlass.max(enc, cute.arch.shuffle_sync_bfly(enc, 2))
    rk0 = enc >> 7
    rk1 = rk0 + (enc & 127)
    pc.fill(-1)
    if ib < NR:
        rowb = p64 * NR64 + Int64(ib)
        if not (nrn <= RT and np < 1024 and N < 32768 * TILE):
            rk0, rk1 = pair_bounds(mPcol, rowb * KC64, np, c0)
        for u in cutlass.range_constexpr(TILE // 4):
            kk = rk0 + sub + 4 * u
            if kk < rk1:
                pc[u] = ld(mPcol, rowb * KC64 + Int64(kk))
    return rk0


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
    mPos: cute.Tensor,
    mPar: cute.Tensor,
    mBm: cute.Tensor,
    mThb: cute.Tensor,
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mRecA: cute.Tensor,
    mDqw: cute.Tensor,
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    QS: cutlass.Constexpr[int],
    PACK_ROWS: cutlass.Constexpr[int],
    N: Int32,
    NR: Int32,
    row0: Int32,
    W: Int32,
    T: Int32,
    NWT: Int32,
    KCAP: Int32,
    scale: Float32,
    want_geom: cutlass.Constexpr[int],
    want_params: cutlass.Constexpr[int],
    sq_p: _Stride,
    sq_h: _Stride,
    sq_n: _Stride,
    sk_p: _Stride,
    sk_h: _Stride,
    sk_n: _Stride,
    sv_p: _Stride,
    sv_h: _Stride,
    sv_n: _Stride,
    sgo_p: _Stride,
    sgo_n: _Stride,
    sgo_h: _Stride,
    sdk_p: _Stride,
    sdk_h: _Stride,
    sdk_n: _Stride,
    sdv_p: _Stride,
    sdv_h: _Stride,
    sdv_n: _Stride,
    tiled_mma_sdp: cute.TiledMma,
    tiled_mma_dkv: cute.TiledMma,
    tiled_mma_dq: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
):
    tidx, _, _ = cute.arch.thread_idx()
    kx, blk_y, blk_z = cute.arch.block_idx()
    _, _, npk = cute.arch.grid_dim()
    li = Int32(blk_z) * Int32(H_) + Int32(blk_y)
    NDH = H_ - HL_
    h = Int32(0)
    p = Int32(0)
    if li < Int32(npk) * Int32(NDH):
        p = li // NDH
        h = HL_ + (li - p * NDH)
    else:
        lj = li - Int32(npk) * Int32(NDH)
        p = lj // HL_
        h = lj - p * HL_
    kt = kx // QS
    qs = kx - kt * QS
    lane = cute.arch.lane_idx()
    N64 = Int64(N)
    NR64 = Int64(NR)
    p64 = Int64(p)
    h64 = Int64(h)
    KC64 = Int64(KCAP)
    is_list = h < HL_
    _grp = Int32(1)
    if is_list:
        _grp = Int32(0)
    sQK_layout = cute.tile_to_shape(smem_atom(), (TILE, DH_), (0, 1))
    sQK1_layout = cute.tile_to_shape(smem_atom(), (TILE, DH_, 1), (0, 1, 2))
    sPS_layout = cute.tile_to_shape(
        cute.make_composed_layout(
            cute.make_swizzle(2, 3, 3), 0, cute.make_ordered_layout((8, 32), order=(1, 0))
        ),
        (TILE, TILE),
        (0, 1),
    )
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(BFloat16, sQK_layout, byte_alignment=1024)
    sV = smem.allocate_tensor(BFloat16, sQK_layout, byte_alignment=1024)
    sQ = smem.allocate_tensor(BFloat16, sQK1_layout, byte_alignment=1024)
    sdO = smem.allocate_tensor(BFloat16, sQK1_layout, byte_alignment=1024)
    s_ps = smem.allocate_tensor(
        BFloat16, cute.make_layout(max(6 * TILE * TILE, 2 * EPI_ROWS * DQ_RS)), byte_alignment=1024
    )
    sP = cute.make_tensor(s_ps.iterator, sPS_layout)
    sdS = cute.make_tensor(s_ps.iterator + TILE * TILE, sPS_layout)
    sPlo = cute.make_tensor(s_ps.iterator + 2 * TILE * TILE, sPS_layout)
    sPtail = cute.make_tensor(s_ps.iterator + 3 * TILE * TILE, sPS_layout)
    sdSlo = cute.make_tensor(s_ps.iterator + 4 * TILE * TILE, sPS_layout)
    sdStail = cute.make_tensor(s_ps.iterator + 5 * TILE * TILE, sPS_layout)
    s_tile = smem.allocate_tensor(
        Float32, cute.make_layout((TILE, TILE), stride=(PIDX_RS, 1)), byte_alignment=16
    )
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(TILE), byte_alignment=16)
    s_del = smem.allocate_tensor(Float32, cute.make_layout(TILE), byte_alignment=16)
    s_live = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_hit = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_rsid = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_csid = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_rpos = smem.allocate_tensor(
        Float32, cute.make_layout((TILE, 4), stride=(4, 1)), byte_alignment=16
    )
    s_cpos = smem.allocate_tensor(
        Float32, cute.make_layout((TILE, 4), stride=(4, 1)), byte_alignment=16
    )
    s_red = smem.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
    s_items = smem.allocate_tensor(Int32, cute.make_layout(NTHR + 4), byte_alignment=16)
    s_wcnt = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    if cutlass.const_expr(PACK_ROWS):
        s_tf = cute.make_tensor(
            gptr(s_rpos, Int64(0), Int32, 16), cute.make_layout(NTHR * (TILE // 32))
        )
    else:
        s_tf = cute.make_tensor(s_items.iterator, cute.make_layout(NTHR * (TILE // 32)))
    s_dq = cute.make_tensor(
        gptr(s_ps, Int64(0), Float32, 16), cute.make_layout((EPI_ROWS, DH_), stride=(DQ_RS, 1))
    )
    c1 = ld(mPar, Int64(4))
    a1 = ld(mPar, Int64(5))
    b1 = ld(mPar, Int64(6))
    m1 = ld(mPar, Int64(7))
    cm_dl = ld(mPar, Int64(8))
    c0 = kt * TILE
    clen = N - c0
    if clen > TILE:
        clen = Int32(TILE)
    sQt = tview(sQ)
    sKt = tview(sK)
    sdOt = tview(sdO)
    sPt = tview(sP)
    sdSt = tview(sdS)
    sPlot = tview(sPlo)
    sPtailt = tview(sPtail)
    sdSlot = tview(sdSlo)
    sdStailt = tview(sdStail)
    thr_sdp = tiled_mma_sdp.get_slice(tidx)
    thr_dkv = tiled_mma_dkv.get_slice(tidx)
    thr_dq = tiled_mma_dq.get_slice(tidx)
    acc_dK = cute.make_rmem_tensor(thr_dkv.partition_shape_C((TILE, DH_)), Float32)
    acc_dV = cute.make_rmem_tensor(thr_dkv.partition_shape_C((TILE, DH_)), Float32)
    acc_dK.fill(0.0)
    acc_dV.fill(0.0)
    tSrQ = thr_sdp.make_fragment_A(thr_sdp.partition_A(sQ[None, None, 0]))
    tSrK = thr_sdp.make_fragment_B(thr_sdp.partition_B(sK))
    tdPrdO = thr_sdp.make_fragment_A(thr_sdp.partition_A(sdO[None, None, 0]))
    tdPrV = thr_sdp.make_fragment_B(thr_sdp.partition_B(sV))
    tdVrP = thr_dkv.make_fragment_A(thr_dkv.partition_A(sPt))
    tdVrdO = thr_dkv.make_fragment_B(thr_dkv.partition_B(sdOt[None, None, 0]))
    tdKrdS = thr_dkv.make_fragment_A(thr_dkv.partition_A(sdSt))
    tdKrQ = thr_dkv.make_fragment_B(thr_dkv.partition_B(sQt[None, None, 0]))
    tdQrdS = thr_dq.make_fragment_A(thr_dq.partition_A(sdS))
    tdQrK = thr_dq.make_fragment_B(thr_dq.partition_B(sKt))
    ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
    ldmT = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
    cp_QdO = cute.make_tiled_copy_A(ldm, tiled_mma_sdp).get_slice(tidx)
    cp_KV = cute.make_tiled_copy_B(ldm, tiled_mma_sdp).get_slice(tidx)
    cp_PdSt = cute.make_tiled_copy_A(ldmT, tiled_mma_dkv).get_slice(tidx)
    cp_QdOt = cute.make_tiled_copy_B(ldmT, tiled_mma_dkv).get_slice(tidx)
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
    tdVsPt = cp_PdSt.partition_S(sPt)
    tdKsdSt = cp_PdSt.partition_S(sdSt)
    tdVsPlot = cp_PdSt.partition_S(sPlot)
    tdVsPtailt = cp_PdSt.partition_S(sPtailt)
    tdKsdSlot = cp_PdSt.partition_S(sdSlot)
    tdKsdStailt = cp_PdSt.partition_S(sdStailt)
    tdVsdOt = cp_QdOt.partition_S(sdOt)
    tdKsQt = cp_QdOt.partition_S(sQt)
    tdQsdS = cp_dS.partition_S(sdS)
    tdQsdSlo = cp_dS.partition_S(sdSlo)
    tdQsdStail = cp_dS.partition_S(sdStail)
    tdQsKt = cp_Kt.partition_S(sKt)
    tPsP = r2s.partition_D(sP)
    tdSsdS = r2s.partition_D(sdS)
    tPsPlo = r2s.partition_D(sPlo)
    tPsPtail = r2s.partition_D(sPtail)
    tdSsdSlo = r2s.partition_D(sdSlo)
    tdSsdStail = r2s.partition_D(sdStail)
    cS = cute.make_identity_tensor((TILE, TILE))
    tScS = thr_sdp.partition_C(cS)
    cKV = cute.make_identity_tensor((TILE, DH_))
    tdKcdK = thr_dkv.partition_C(cKV)
    tdQcdQ = thr_dq.partition_C(cKV)
    gthr = gmem_copy.get_slice(tidx)
    tQcQ = gthr.partition_S(cKV)
    tQsQ = gthr.partition_D(sQ)
    tKsK = gthr.partition_D(sK)
    tVsV = gthr.partition_D(sV)
    tdOsdO = gthr.partition_D(sdO)
    qb = p64 * Int64(sq_p) + h64 * Int64(sq_h)
    kb = p64 * Int64(sk_p) + h64 * Int64(sk_h)
    vb = p64 * Int64(sv_p) + h64 * Int64(sv_h)
    gob = p64 * Int64(sgo_p) + h64 * Int64(sgo_h)
    dkb = p64 * Int64(sdk_p) + h64 * Int64(sdk_h)
    dvb = p64 * Int64(sdv_p) + h64 * Int64(sdv_h)
    hb = (p64 * Int64(H_) + h64) * NR64
    hbk = (p64 * Int64(H_) + h64) * N64
    hbl = (p64 * Int64(HL_) + h64) * NR64
    wi0 = cute.arch.warp_idx()
    nwin = cute.ceil_div(T, NTHR)
    empty_dense = Int32(0)
    if not is_list:
        tr_all = cute.ceil_div(NR, 128)
        rp_end = ld(mRowptr, p64 * Int64(tr_all + 1) + Int64(tr_all))
        if rp_end == 0:
            empty_dense = Int32(1)
            nwin = Int32(0)
    ktm_off = Int64(2) * Int64(npk) * NR64
    if empty_dense != 0:
        s_tf[tidx] = Int32(0)
    else:
        tile_flags(
            mThb,
            mBm,
            s_tf,
            p64,
            NR64,
            T,
            Int32(0),
            h,
            kt,
            is_list,
            QS,
            qs,
            tidx,
            lane,
            wi0,
            ktm_off,
        )
    cute.arch.barrier()
    fl0 = Int32(0)
    if tidx < T:
        fl0 = tile_flag(s_tf, tidx)
    balw0 = cute.arch.vote_ballot_sync(fl0 != 0)
    if lane == 0:
        s_wcnt[wi0] = balw0
    cute.arch.barrier()
    anyc = Int32(0)
    if nwin > 1:
        anyc = Int32(1)
    for w in cutlass.range_constexpr(NTHR // 32):
        anyc = anyc | s_wcnt[w]
    cute.arch.barrier()
    if anyc != 0:
        load_tile_async(
            gmem_copy, gthr, mK, kb + Int64(c0) * Int64(sk_n), Int64(sk_n), clen, tKsK, tQcQ
        )
        load_tile_async(
            gmem_copy, gthr, mV, vb + Int64(c0) * Int64(sv_n), Int64(sv_n), clen, tVsV, tQcQ
        )
    cute.arch.cp_async_commit_group()
    if not is_list and anyc != 0 and tidx < TILE:
        j = c0 + tidx
        csd = Int32(-2)
        px = Float32(0.0)
        py = Float32(0.0)
        pz = Float32(0.0)
        if j < N:
            rowc = p64 * N64 + Int64(j)
            if ld(mAmask, rowc) != 0:
                csd = ld(mSid, rowc)
                if csd < 0:
                    csd = Int32(-2)
            px = ld(mPos, rowc * Int64(3))
            py = ld(mPos, rowc * Int64(3) + Int64(1))
            pz = ld(mPos, rowc * Int64(3) + Int64(2))
        s_csid[tidx] = csd
        s_cpos[tidx, 0] = px
        s_cpos[tidx, 1] = py
        s_cpos[tidx, 2] = pz
    if tidx < 4:
        s_red[tidx] = Float32(0.0)
    for e in cutlass.range_constexpr(TILE * TILE // NTHR):
        t_ = tidx + e * NTHR
        s_tile[t_ // TILE, t_ % TILE] = Float32(-1.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    dpc = Float32(0.0)
    dpt = Float32(0.0)
    rc1 = Float32(1.0) / c1
    l2rc1 = cute.math.log2(rc1, approx=False)
    cm_rdl = Float32(1.0) / cm_dl
    kmab = m1 * b1 * a1
    cdx = Float32(0.0)
    cdy = Float32(0.0)
    cdz = Float32(0.0)
    _rk0 = Int32(0)
    _rk1 = Int32(0)
    _tbb = p64 * Int64(T)
    wi = cute.arch.warp_idx()
    lmask_lt = ~(Int32(-1) << lane)
    c_rr, c_ri = row_raw(
        mHm,
        mAmask,
        mSid,
        mLse,
        mDelta,
        mPos,
        p64,
        N64,
        N,
        NR,
        row0,
        h64,
        hb,
        T * TILE,
        tidx,
        is_list,
    )
    buf = Int32(0)
    qt_cur = Int32(0)
    pcv = cute.make_rmem_tensor(cute.make_layout(TILE // 4), Int32)
    pcv.fill(-1)
    pck = Int32(0)
    packed_list = Int32(0)
    if cutlass.const_expr(PACK_ROWS):
        if is_list:
            packed_list = Int32(1)
    if packed_list != 0:
        for win in cutlass.range(nwin):
            if win > 0:
                tile_flags(
                    mThb, mBm, s_tf, p64, NR64, T, win, h, kt, True, QS, qs, tidx, lane, wi, ktm_off
                )
                cute.arch.barrier()
            nt = T - win * NTHR
            if nt > NTHR:
                nt = Int32(NTHR)
            mask = Int32(0)
            if tidx < nt:
                mask = s_tf[tidx]
            count = cute.arch.popc(mask)
            inc = count
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(inc, 1 << d)
                if lane >= 1 << d:
                    inc = inc + up
            active = cute.arch.vote_ballot_sync(mask != 0)
            if lane == 31:
                s_wcnt[wi] = inc
            if lane == 0:
                s_hit[wi] = cute.arch.popc(active)
            cute.arch.barrier()
            woff = Int32(0)
            toff = Int32(0)
            nrpack = Int32(0)
            ntile = Int32(0)
            for w in cutlass.range_constexpr(NTHR // 32):
                cw = s_wcnt[w]
                ct = s_hit[w]
                woff = woff + (cw if w < wi else Int32(0))
                toff = toff + (ct if w < wi else Int32(0))
                nrpack = nrpack + cw
                ntile = ntile + ct
            packed = Int32(1) if cute.ceil_div(nrpack, TILE) < ntile else Int32(0)
            nit = ntile
            if packed != 0:
                nit = cute.ceil_div(nrpack, TILE)
                s_items[tidx] = inc + woff
            else:
                if mask != 0:
                    s_items[toff + cute.arch.popc(active & lmask_lt)] = win * NTHR + tidx
                if tidx == 0:
                    s_items[ntile] = T
            cute.arch.barrier()
            if tidx < TILE:
                first_id = Int32(NR)
                if packed != 0:
                    first_id = prefix_row(s_tf, s_items, tidx, nt, nrpack, win, NR)
                elif nit > 0:
                    first_id = s_items[0] * TILE + tidx
                s_csid[tidx] = first_id
            cute.arch.barrier()
            if nit > 0:
                r0f = Int32(0) if packed != 0 else s_items[0] * TILE
                f_rr, f_ri = row_raw_packed(
                    mHm,
                    mAmask,
                    mSid,
                    mLse,
                    mDelta,
                    mPos,
                    p64,
                    N64,
                    N,
                    NR,
                    row0,
                    h64,
                    hb,
                    r0f,
                    tidx,
                    True,
                    s_csid,
                    Int32(0),
                    packed,
                    Int32(TILE),
                )
                for q in cutlass.range_constexpr(8):
                    c_rr[q] = f_rr[q]
                for q in cutlass.range_constexpr(2):
                    c_ri[q] = f_ri[q]
                rlf = NR - r0f
                if rlf > TILE:
                    rlf = Int32(TILE)
                load_tile_async_packed(
                    gmem_copy,
                    gthr,
                    mQ,
                    qb,
                    Int64(sq_n),
                    rlf,
                    tQsQ[None, None, None, 0],
                    tQcQ,
                    s_csid,
                    Int32(0),
                    r0f,
                    packed,
                    Int32(TILE),
                    NR,
                )
                load_tile_async_packed(
                    gmem_copy,
                    gthr,
                    mGo,
                    gob,
                    Int64(sgo_n),
                    rlf,
                    tdOsdO[None, None, None, 0],
                    tQcQ,
                    s_csid,
                    Int32(0),
                    r0f,
                    packed,
                    Int32(TILE),
                    NR,
                )
                frw, frn = lrun_words_packed(
                    mNpair,
                    mNrun,
                    mRun,
                    p64,
                    NR64,
                    r0f,
                    NR,
                    tidx,
                    True,
                    s_csid,
                    Int32(0),
                    packed,
                    Int32(TILE),
                )
                pck = lrun_pcol_packed(
                    mPcol,
                    frw,
                    frn,
                    pcv,
                    p64,
                    NR64,
                    KC64,
                    N,
                    NR,
                    r0f,
                    kt,
                    c0,
                    tidx,
                    s_csid,
                    Int32(0),
                    packed,
                    Int32(TILE),
                )
            cute.arch.cp_async_commit_group()
            for it in cutlass.range(nit):
                r0 = Int32(0) if packed != 0 else s_items[it] * TILE
                rlen = NR - r0
                if rlen > TILE:
                    rlen = Int32(TILE)
                qt_nxt = Int32(0) if packed != 0 else s_items[it + 1]
                if it + 1 >= nit:
                    qt_nxt = T
                current_id = Int32(NR)
                if tidx < TILE:
                    current_id = s_csid[tidx]
                cute.arch.barrier()
                if tidx < TILE:
                    s_rsid[tidx] = current_id
                    lv = Int32(0)
                    if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and (c_ri[1] >= 0):
                        lv = Int32(1)
                    s_live[tidx] = lv
                    s_lse[tidx] = c_rr[1]
                    s_del[tidx] = c_rr[2]
                    if not True:
                        s_rsid[tidx] = c_ri[1] if lv != 0 else Int32(-1)
                        s_rpos[tidx, 0] = c_rr[3]
                        s_rpos[tidx, 1] = c_rr[4]
                        s_rpos[tidx, 2] = c_rr[5]
                if True and (True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE):
                    rr = tidx >> 2
                    sub = tidx & 3
                    hit = Int32(0)
                    for u in cutlass.range_constexpr(TILE // 4):
                        cj = pcv[u]
                        if cj >= c0 and cj < c0 + TILE:
                            s_tile[rr, cj - c0] = Float32(pck + sub + 4 * u)
                            hit = Int32(1)
                    hit = hit | cute.arch.shuffle_sync_bfly(hit, 1)
                    hit = hit | cute.arch.shuffle_sync_bfly(hit, 2)
                    if sub == 0:
                        s_hit[rr] = hit
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                acc_S = cute.make_rmem_tensor(thr_sdp.partition_shape_C((TILE, TILE)), Float32)
                acc_S.fill(0.0)
                acc_dP = cute.make_rmem_tensor(thr_sdp.partition_shape_C((TILE, TILE)), Float32)
                acc_dP.fill(0.0)
                nel = cute.size(acc_S)
                if True:
                    recs = cute.make_rmem_tensor(cute.make_layout((2, nel)), Float32)
                    recs.fill(0.0)
                    fqs = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                    fqs.fill(0.0)
                    offs = []
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        idxf = s_tile[r, c]
                        roff = (
                            hbl
                            + Int64(
                                compact_row(s_rsid, Int32(0), r0, Int32(r), packed, Int32(TILE), NR)
                            )
                        ) * KC64 + Int64(Int32(idxf))
                        offs.append(roff if idxf >= Float32(0.0) else Int64(-1))
                        if idxf >= Float32(0.0):
                            s_tile[r, c] = Float32(-1.0)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mRecA, roff * Int64(4), Float32, 8), cute.make_layout(2)
                                ),
                                recs[None, e],
                            )
                            fqs[e] = ld(mRecA, roff * Int64(4) + Int64(2))
                    gemm_ss(
                        tiled_mma_sdp,
                        acc_dP,
                        tdPrdO,
                        tdPrV,
                        tdPsdO[None, None, None, buf],
                        tdPsV,
                        cp_QdO,
                        cp_KV,
                    )
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        pv = recs[0, e]
                        dsv = pv * (acc_dP[e] + recs[1, e] - s_del[r])
                        acc_S[e] = pv
                        acc_dP[e] = dsv * fqs[e]
                        if offs[e] >= Int64(0):
                            st(mRecA, offs[e] * Int64(4) + Int64(2), dsv)
                else:
                    gemm_ss2(
                        tiled_mma_sdp,
                        acc_S,
                        tSrQ,
                        tSrK,
                        tSsQ[None, None, None, buf],
                        tSsK,
                        acc_dP,
                        tdPrdO,
                        tdPrV,
                        tdPsdO[None, None, None, buf],
                        tdPsV,
                        cp_QdO,
                        cp_KV,
                    )
                    kcvs = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                    kcvs.fill(0.0)
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        ok = s_live[r] != 0 and s_rsid[r] == s_csid[c]
                        pv = Float32(0.0)
                        dsv = Float32(0.0)
                        kcv = Float32(0.0)
                        dx = s_rpos[r, 0] - s_cpos[c, 0]
                        dy = s_rpos[r, 1] - s_cpos[c, 1]
                        dz = s_rpos[r, 2] - s_cpos[c, 2]
                        lse_r = s_lse[r]
                        del_r = s_del[r]
                        if ok:
                            d2 = dx * dx + dy * dy + dz * dz
                            if d2 * (rc1 * rc1) < Float32(1.0):
                                env, tim, l2x, l2i = env_d2(d2, rc1, l2rc1, a1, b1)
                                czl, cfq, cgd, cpt = cm_dense_pair_nb(
                                    acc_S[e], d2, scale, c1, cm_rdl
                                )
                                pvx = cute.math.exp2(
                                    ((czl + m1 * (Float32(1.0) - env)) - lse_r) * Float32(LOG2E),
                                    approx=True,
                                    ftz=True,
                                )
                                pv = pvx if env > Float32(0.0) else Float32(0.0)
                                dsz = pv * (acc_dP[e] - del_r)
                                if want_params != 0:
                                    dpa = dpa + dsz * tim
                                    dpb = dpb + dsz * (tim * l2x)
                                    dpc = dpc + dsz * (env * l2i)
                                    dpt = dpt + dsz * cpt
                                if want_geom != 0:
                                    if dsz != Float32(0.0) and d2 > Float32(1e-12):
                                        kcv = dsz * (
                                            kmab * tim * cute.math.rcp(d2, approx=True, ftz=True)
                                            + cgd
                                        )
                                dsv = dsz * cfq
                        acc_S[e] = pv
                        acc_dP[e] = dsv
                        kcvs[e] = kcv
                    if want_geom != 0:
                        for e in cutlass.range_constexpr(nel):
                            s_tile[tScS[e][0], tScS[e][1]] = kcvs[e]
                rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rP.store(acc_S.load().to(BFloat16))
                rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdS.store(acc_dP.load().to(BFloat16))
                rPlo = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPlo.store((acc_S.load() - rP.load().to(Float32)).to(BFloat16))
                rPtail = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPtail.store(
                    ((acc_S.load() - rP.load().to(Float32)) - rPlo.load().to(Float32)).to(BFloat16)
                )
                rdSlo = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdSlo.store((acc_dP.load() - rdS.load().to(Float32)).to(BFloat16))
                rdStail = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdStail.store(
                    ((acc_dP.load() - rdS.load().to(Float32)) - rdSlo.load().to(Float32)).to(
                        BFloat16
                    )
                )
                cute.copy(r2s, r2s.retile(rP), tPsP)
                cute.copy(r2s, r2s.retile(rdS), tdSsdS)
                cute.copy(r2s, r2s.retile(rPlo), tPsPlo)
                cute.copy(r2s, r2s.retile(rPtail), tPsPtail)
                cute.copy(r2s, r2s.retile(rdSlo), tdSsdSlo)
                cute.copy(r2s, r2s.retile(rdStail), tdSsdStail)
                if tidx < TILE:
                    next_id = qt_nxt * TILE + tidx
                    if packed != 0:
                        next_id = prefix_row(
                            s_tf, s_items, (it + 1) * TILE + tidx, nt, nrpack, win, NR
                        )
                    s_csid[tidx] = next_id
                cute.arch.barrier()
                n_rr, n_ri = row_raw_packed(
                    mHm,
                    mAmask,
                    mSid,
                    mLse,
                    mDelta,
                    mPos,
                    p64,
                    N64,
                    N,
                    NR,
                    row0,
                    h64,
                    hb,
                    qt_nxt * TILE,
                    tidx,
                    True,
                    s_csid,
                    Int32(0),
                    packed,
                    Int32(TILE),
                )
                nrw, nrn_ = lrun_words_packed(
                    mNpair,
                    mNrun,
                    mRun,
                    p64,
                    NR64,
                    qt_nxt * TILE,
                    NR,
                    tidx,
                    True,
                    s_csid,
                    Int32(0),
                    packed,
                    Int32(TILE),
                )
                gemm_ss_multi(
                    tiled_mma_dkv,
                    acc_dV,
                    tdVrP,
                    tdVrdO,
                    [tdVsPt, tdVsPlot, tdVsPtailt],
                    tdVsdOt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                gemm_ss_multi(
                    tiled_mma_dkv,
                    acc_dK,
                    tdKrdS,
                    tdKrQ,
                    [tdKsdSt, tdKsdSlot, tdKsdStailt],
                    tdKsQt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                cute.arch.barrier()
                if it + 1 < nit:
                    r0n = qt_nxt * TILE
                    rln = NR - r0n
                    if rln > TILE:
                        rln = Int32(TILE)
                    load_tile_async_packed(
                        gmem_copy,
                        gthr,
                        mQ,
                        qb,
                        Int64(sq_n),
                        rln,
                        tQsQ[None, None, None, 0],
                        tQcQ,
                        s_csid,
                        Int32(0),
                        r0n,
                        packed,
                        Int32(TILE),
                        NR,
                    )
                    load_tile_async_packed(
                        gmem_copy,
                        gthr,
                        mGo,
                        gob,
                        Int64(sgo_n),
                        rln,
                        tdOsdO[None, None, None, 0],
                        tQcQ,
                        s_csid,
                        Int32(0),
                        r0n,
                        packed,
                        Int32(TILE),
                        NR,
                    )
                cute.arch.cp_async_commit_group()
                if True:
                    pck = lrun_pcol_packed(
                        mPcol,
                        nrw,
                        nrn_,
                        pcv,
                        p64,
                        NR64,
                        KC64,
                        N,
                        NR,
                        qt_nxt * TILE,
                        kt,
                        c0,
                        tidx,
                        s_csid,
                        Int32(0),
                        packed,
                        Int32(TILE),
                    )
                acc_dQ = cute.make_rmem_tensor(thr_dq.partition_shape_C((TILE, DH_)), Float32)
                acc_dQ.fill(0.0)
                gemm_ss_multi(
                    tiled_mma_dq,
                    acc_dQ,
                    tdQrdS,
                    tdQrK,
                    [tdQsdS, tdQsdSlo, tdQsdStail],
                    tdQsKt,
                    cp_dS,
                    cp_Kt,
                )
                if not True and want_geom != 0:
                    if tidx < 2 * TILE:
                        rw = tidx & TILE - 1
                        ch = (tidx // TILE) * (TILE // 2)
                        sx = Float32(0.0)
                        sy = Float32(0.0)
                        sz = Float32(0.0)
                        prx = s_rpos[rw, 0]
                        pry = s_rpos[rw, 1]
                        prz = s_rpos[rw, 2]
                        for cc in cutlass.range_constexpr(TILE // 2):
                            kc_ = s_tile[rw, ch + cc]
                            sx = sx + kc_ * (prx - s_cpos[ch + cc, 0])
                            sy = sy + kc_ * (pry - s_cpos[ch + cc, 1])
                            sz = sz + kc_ * (prz - s_cpos[ch + cc, 2])
                        if s_live[rw] != 0:
                            pb3 = (p64 * N64 + Int64(row0 + r0 + rw)) * Int64(3)
                            cute.arch.atomic_add(mDpos.iterator + pb3, sx)
                            cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(1)), sy)
                            cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(2)), sz)
                    elif True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE:
                        cc2 = tidx & TILE - 1
                        rh = ((tidx - 2 * TILE) // TILE) * (TILE // 2)
                        pcx = s_cpos[cc2, 0]
                        pcy = s_cpos[cc2, 1]
                        pcz = s_cpos[cc2, 2]
                        for rr4 in cutlass.range_constexpr(TILE // 2):
                            kc_ = s_tile[rh + rr4, cc2]
                            cdx = cdx + kc_ * (pcx - s_rpos[rh + rr4, 0])
                            cdy = cdy + kc_ * (pcy - s_rpos[rh + rr4, 1])
                            cdz = cdz + kc_ * (pcz - s_rpos[rh + rr4, 2])
                odd = lane & 1 != 0
                for phase in cutlass.range_constexpr(TILE // EPI_ROWS):
                    pr0 = Int32(phase * EPI_ROWS)
                    cute.arch.barrier()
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
                        if r >= pr0 and r < pr0 + EPI_ROWS:
                            sr = r - pr0
                            cute.autovec_copy(
                                v4,
                                cute.make_tensor(
                                    gptr(
                                        s_dq,
                                        Int64(
                                            sr * DQ_RS
                                            + (
                                                ((dcol >> 2) ^ (((r & 1) << 1) | ((r & 8) >> 1)))
                                                << 2
                                            )
                                        ),
                                        Float32,
                                        16,
                                    ),
                                    cute.make_layout(4),
                                ),
                            )
                    cute.arch.barrier()
                    dok = s_live[lane] != 0
                    if True:
                        dok = dok and s_hit[lane] != 0
                    lmask = cute.arch.vote_ballot_sync(dok)
                    dqg = mDqw.iterator + Int64(tidx)
                    pfull = Int32(0)
                    if cutlass.const_expr(EPI_ROWS == 32):
                        pfull = Int32(1) if lmask == Int32(-1) else Int32(0)
                    else:
                        pfull = (
                            Int32(1)
                            if ((lmask >> (phase * EPI_ROWS)) & Int32((1 << EPI_ROWS) - 1))
                            == Int32((1 << EPI_ROWS) - 1)
                            else Int32(0)
                        )
                    for e0 in cutlass.range_constexpr(0, EPI_ROWS * DH_ // NTHR, DEP_G):
                        vqs = []
                        for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                            ixq = e * NTHR + tidx
                            rq_ = ixq // DH_
                            cq_ = ixq - rq_ * DH_
                            rr_ = pr0 + rq_
                            vqs.append(
                                s_dq[
                                    rq_,
                                    (
                                        (((cq_ >> 2) ^ (((rr_ & 1) << 1) | ((rr_ & 8) >> 1))) << 2)
                                        | (cq_ & 3)
                                    ),
                                ]
                            )
                        if pfull != 0:
                            for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                cute.arch.atomic_add(
                                    dqg
                                    + (
                                        hb
                                        + Int64(
                                            compact_row(
                                                s_rsid,
                                                Int32(0),
                                                r0,
                                                pr0 + e,
                                                packed,
                                                Int32(TILE),
                                                NR,
                                            )
                                        )
                                    )
                                    * Int64(DH_),
                                    vqs[e - e0],
                                )
                        else:
                            for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                if (
                                    lmask >> (phase * EPI_ROWS + e * (NTHR // DH_) + tidx // DH_)
                                ) & 1 != 0:
                                    cute.arch.atomic_add(
                                        dqg
                                        + (
                                            hb
                                            + Int64(
                                                compact_row(
                                                    s_rsid,
                                                    Int32(0),
                                                    r0,
                                                    pr0 + e,
                                                    packed,
                                                    Int32(TILE),
                                                    NR,
                                                )
                                            )
                                        )
                                        * Int64(DH_),
                                        vqs[e - e0],
                                    )
                qt_cur = qt_nxt
                for q in cutlass.range_constexpr(8):
                    c_rr[q] = n_rr[q]
                for q in cutlass.range_constexpr(2):
                    c_ri[q] = n_ri[q]
    else:
        if cutlass.const_expr(PACK_ROWS):
            for win in cutlass.range(nwin):
                if win > 0:
                    tile_flags(
                        mThb,
                        mBm,
                        s_tf,
                        p64,
                        NR64,
                        T,
                        win,
                        h,
                        kt,
                        False,
                        QS,
                        qs,
                        tidx,
                        lane,
                        wi,
                        ktm_off,
                    )
                    cute.arch.barrier()
                if not False and anyc != 0:
                    dense_sample_flags(
                        mAmask,
                        mSid,
                        mPos,
                        s_tf,
                        p64,
                        N64,
                        NR64,
                        N,
                        row0,
                        T,
                        win,
                        c0,
                        lane,
                        wi,
                        rc1 * rc1,
                    )
                    cute.arch.barrier()
                qtw = win * NTHR + tidx
                fl = Int32(0)
                if qtw < T:
                    if tile_flag(s_tf, tidx) != 0:
                        if False:
                            fl = Int32(1)
                        else:
                            tr = cute.ceil_div(NR, 128)
                            cb = p64 * Int64(tr + 1) + Int64(qtw // (128 // TILE))
                            e0 = ld(mRowptr, cb)
                            e1 = ld(mRowptr, cb + Int64(1))
                            for ce in cutlass.range(e0, e1, unroll=4):
                                if ld(mCols, p64 * Int64(W) + Int64(ce)) == kt // (128 // TILE):
                                    fl = Int32(1)
                balw = cute.arch.vote_ballot_sync(fl != 0)
                if lane == 0:
                    s_wcnt[wi] = cute.arch.popc(balw)
                cute.arch.barrier()
                woff = Int32(0)
                tot = Int32(0)
                for w in cutlass.range_constexpr(NTHR // 32):
                    cw = s_wcnt[w]
                    woff = woff + (cw if w < wi else Int32(0))
                    tot = tot + cw
                if fl != 0:
                    s_items[woff + cute.arch.popc(balw & lmask_lt)] = qtw
                if tidx == 0:
                    s_items[tot] = T
                cute.arch.barrier()
                nit = tot
                if nit > 0:
                    qt0 = s_items[0]
                    f_rr, f_ri = row_raw(
                        mHm,
                        mAmask,
                        mSid,
                        mLse,
                        mDelta,
                        mPos,
                        p64,
                        N64,
                        N,
                        NR,
                        row0,
                        h64,
                        hb,
                        qt0 * TILE,
                        tidx,
                        False,
                    )
                    for q in cutlass.range_constexpr(8):
                        c_rr[q] = f_rr[q]
                    for q in cutlass.range_constexpr(2):
                        c_ri[q] = f_ri[q]
                    r0f = qt0 * TILE
                    rlf = NR - r0f
                    if rlf > TILE:
                        rlf = Int32(TILE)
                    load_tile_async(
                        gmem_copy,
                        gthr,
                        mQ,
                        qb + Int64(r0f) * Int64(sq_n),
                        Int64(sq_n),
                        rlf,
                        tQsQ[None, None, None, 0],
                        tQcQ,
                    )
                    load_tile_async(
                        gmem_copy,
                        gthr,
                        mGo,
                        gob + Int64(r0f) * Int64(sgo_n),
                        Int64(sgo_n),
                        rlf,
                        tdOsdO[None, None, None, 0],
                        tQcQ,
                    )
                    if False:
                        frw, frn = lrun_words(mNpair, mNrun, mRun, p64, NR64, r0f, NR, tidx, False)
                        pck = lrun_pcol(
                            mPcol, frw, frn, pcv, p64, NR64, KC64, N, NR, r0f, kt, c0, tidx
                        )
                cute.arch.cp_async_commit_group()
                for it in cutlass.range(nit):
                    qt_cur = s_items[it]
                    if qt_cur < T:
                        r0 = qt_cur * TILE
                        rlen = NR - r0
                        if rlen > TILE:
                            rlen = Int32(TILE)
                        qt_nxt = s_items[it + 1]
                        cute.arch.barrier()
                        if tidx < TILE:
                            lv = Int32(0)
                            if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and (c_ri[1] >= 0):
                                lv = Int32(1)
                            s_live[tidx] = lv
                            s_lse[tidx] = c_rr[1]
                            s_del[tidx] = c_rr[2]
                            if not False:
                                s_rsid[tidx] = c_ri[1] if lv != 0 else Int32(-1)
                                s_rpos[tidx, 0] = c_rr[3]
                                s_rpos[tidx, 1] = c_rr[4]
                                s_rpos[tidx, 2] = c_rr[5]
                        if False and (
                            True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE
                        ):
                            rr = tidx >> 2
                            sub = tidx & 3
                            hit = Int32(0)
                            for u in cutlass.range_constexpr(TILE // 4):
                                cj = pcv[u]
                                if cj >= c0 and cj < c0 + TILE:
                                    s_tile[rr, cj - c0] = Float32(pck + sub + 4 * u)
                                    hit = Int32(1)
                            hit = hit | cute.arch.shuffle_sync_bfly(hit, 1)
                            hit = hit | cute.arch.shuffle_sync_bfly(hit, 2)
                            if sub == 0:
                                s_hit[rr] = hit
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier()
                        acc_S = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TILE, TILE)), Float32
                        )
                        acc_S.fill(0.0)
                        acc_dP = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TILE, TILE)), Float32
                        )
                        acc_dP.fill(0.0)
                        nel = cute.size(acc_S)
                        if False:
                            recs = cute.make_rmem_tensor(cute.make_layout((2, nel)), Float32)
                            recs.fill(0.0)
                            fqs = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                            fqs.fill(0.0)
                            offs = []
                            for e in cutlass.range_constexpr(nel):
                                r = tScS[e][0]
                                c = tScS[e][1]
                                idxf = s_tile[r, c]
                                roff = (hbl + Int64(r0 + r)) * KC64 + Int64(Int32(idxf))
                                offs.append(roff if idxf >= Float32(0.0) else Int64(-1))
                                if idxf >= Float32(0.0):
                                    s_tile[r, c] = Float32(-1.0)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(mRecA, roff * Int64(4), Float32, 8),
                                            cute.make_layout(2),
                                        ),
                                        recs[None, e],
                                    )
                                    fqs[e] = ld(mRecA, roff * Int64(4) + Int64(2))
                            gemm_ss(
                                tiled_mma_sdp,
                                acc_dP,
                                tdPrdO,
                                tdPrV,
                                tdPsdO[None, None, None, buf],
                                tdPsV,
                                cp_QdO,
                                cp_KV,
                            )
                            for e in cutlass.range_constexpr(nel):
                                r = tScS[e][0]
                                c = tScS[e][1]
                                pv = recs[0, e]
                                dsv = pv * (acc_dP[e] + recs[1, e] - s_del[r])
                                acc_S[e] = pv
                                acc_dP[e] = dsv * fqs[e]
                                if offs[e] >= Int64(0):
                                    st(mRecA, offs[e] * Int64(4) + Int64(2), dsv)
                        else:
                            gemm_ss2(
                                tiled_mma_sdp,
                                acc_S,
                                tSrQ,
                                tSrK,
                                tSsQ[None, None, None, buf],
                                tSsK,
                                acc_dP,
                                tdPrdO,
                                tdPrV,
                                tdPsdO[None, None, None, buf],
                                tdPsV,
                                cp_QdO,
                                cp_KV,
                            )
                            kcvs = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                            kcvs.fill(0.0)
                            for e in cutlass.range_constexpr(nel):
                                r = tScS[e][0]
                                c = tScS[e][1]
                                ok = s_live[r] != 0 and s_rsid[r] == s_csid[c]
                                pv = Float32(0.0)
                                dsv = Float32(0.0)
                                kcv = Float32(0.0)
                                dx = s_rpos[r, 0] - s_cpos[c, 0]
                                dy = s_rpos[r, 1] - s_cpos[c, 1]
                                dz = s_rpos[r, 2] - s_cpos[c, 2]
                                lse_r = s_lse[r]
                                del_r = s_del[r]
                                if ok:
                                    d2 = dx * dx + dy * dy + dz * dz
                                    if d2 * (rc1 * rc1) < Float32(1.0):
                                        env, tim, l2x, l2i = env_d2(d2, rc1, l2rc1, a1, b1)
                                        czl, cfq, cgd, cpt = cm_dense_pair_nb(
                                            acc_S[e], d2, scale, c1, cm_rdl
                                        )
                                        pvx = cute.math.exp2(
                                            ((czl + m1 * (Float32(1.0) - env)) - lse_r)
                                            * Float32(LOG2E),
                                            approx=True,
                                            ftz=True,
                                        )
                                        pv = pvx if env > Float32(0.0) else Float32(0.0)
                                        dsz = pv * (acc_dP[e] - del_r)
                                        if want_params != 0:
                                            dpa = dpa + dsz * tim
                                            dpb = dpb + dsz * (tim * l2x)
                                            dpc = dpc + dsz * (env * l2i)
                                            dpt = dpt + dsz * cpt
                                        if want_geom != 0:
                                            if dsz != Float32(0.0) and d2 > Float32(1e-12):
                                                kcv = dsz * (
                                                    kmab
                                                    * tim
                                                    * cute.math.rcp(d2, approx=True, ftz=True)
                                                    + cgd
                                                )
                                        dsv = dsz * cfq
                                acc_S[e] = pv
                                acc_dP[e] = dsv
                                kcvs[e] = kcv
                            if want_geom != 0:
                                for e in cutlass.range_constexpr(nel):
                                    s_tile[tScS[e][0], tScS[e][1]] = kcvs[e]
                        rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
                        rP.store(acc_S.load().to(BFloat16))
                        rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                        rdS.store(acc_dP.load().to(BFloat16))
                        rPlo = cute.make_rmem_tensor_like(acc_S, BFloat16)
                        rPlo.store((acc_S.load() - rP.load().to(Float32)).to(BFloat16))
                        rPtail = cute.make_rmem_tensor_like(acc_S, BFloat16)
                        rPtail.store(
                            ((acc_S.load() - rP.load().to(Float32)) - rPlo.load().to(Float32)).to(
                                BFloat16
                            )
                        )
                        rdSlo = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                        rdSlo.store((acc_dP.load() - rdS.load().to(Float32)).to(BFloat16))
                        rdStail = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                        rdStail.store(
                            (
                                (acc_dP.load() - rdS.load().to(Float32)) - rdSlo.load().to(Float32)
                            ).to(BFloat16)
                        )
                        cute.copy(r2s, r2s.retile(rP), tPsP)
                        cute.copy(r2s, r2s.retile(rdS), tdSsdS)
                        cute.copy(r2s, r2s.retile(rPlo), tPsPlo)
                        cute.copy(r2s, r2s.retile(rPtail), tPsPtail)
                        cute.copy(r2s, r2s.retile(rdSlo), tdSsdSlo)
                        cute.copy(r2s, r2s.retile(rdStail), tdSsdStail)
                        cute.arch.barrier()
                        n_rr, n_ri = row_raw(
                            mHm,
                            mAmask,
                            mSid,
                            mLse,
                            mDelta,
                            mPos,
                            p64,
                            N64,
                            N,
                            NR,
                            row0,
                            h64,
                            hb,
                            qt_nxt * TILE,
                            tidx,
                            False,
                        )
                        nrw, nrn_ = lrun_words(
                            mNpair, mNrun, mRun, p64, NR64, qt_nxt * TILE, NR, tidx, False
                        )
                        gemm_ss_multi(
                            tiled_mma_dkv,
                            acc_dV,
                            tdVrP,
                            tdVrdO,
                            [tdVsPt, tdVsPlot, tdVsPtailt],
                            tdVsdOt[None, None, None, buf],
                            cp_PdSt,
                            cp_QdOt,
                        )
                        gemm_ss_multi(
                            tiled_mma_dkv,
                            acc_dK,
                            tdKrdS,
                            tdKrQ,
                            [tdKsdSt, tdKsdSlot, tdKsdStailt],
                            tdKsQt[None, None, None, buf],
                            cp_PdSt,
                            cp_QdOt,
                        )
                        cute.arch.barrier()
                        if qt_nxt < T:
                            r0n = qt_nxt * TILE
                            rln = NR - r0n
                            if rln > TILE:
                                rln = Int32(TILE)
                            load_tile_async(
                                gmem_copy,
                                gthr,
                                mQ,
                                qb + Int64(r0n) * Int64(sq_n),
                                Int64(sq_n),
                                rln,
                                tQsQ[None, None, None, 0],
                                tQcQ,
                            )
                            load_tile_async(
                                gmem_copy,
                                gthr,
                                mGo,
                                gob + Int64(r0n) * Int64(sgo_n),
                                Int64(sgo_n),
                                rln,
                                tdOsdO[None, None, None, 0],
                                tQcQ,
                            )
                        cute.arch.cp_async_commit_group()
                        if False:
                            pck = lrun_pcol(
                                mPcol,
                                nrw,
                                nrn_,
                                pcv,
                                p64,
                                NR64,
                                KC64,
                                N,
                                NR,
                                qt_nxt * TILE,
                                kt,
                                c0,
                                tidx,
                            )
                        acc_dQ = cute.make_rmem_tensor(
                            thr_dq.partition_shape_C((TILE, DH_)), Float32
                        )
                        acc_dQ.fill(0.0)
                        gemm_ss_multi(
                            tiled_mma_dq,
                            acc_dQ,
                            tdQrdS,
                            tdQrK,
                            [tdQsdS, tdQsdSlo, tdQsdStail],
                            tdQsKt,
                            cp_dS,
                            cp_Kt,
                        )
                        if not False and want_geom != 0:
                            if tidx < 2 * TILE:
                                rw = tidx & TILE - 1
                                ch = (tidx // TILE) * (TILE // 2)
                                sx = Float32(0.0)
                                sy = Float32(0.0)
                                sz = Float32(0.0)
                                prx = s_rpos[rw, 0]
                                pry = s_rpos[rw, 1]
                                prz = s_rpos[rw, 2]
                                for cc in cutlass.range_constexpr(TILE // 2):
                                    kc_ = s_tile[rw, ch + cc]
                                    sx = sx + kc_ * (prx - s_cpos[ch + cc, 0])
                                    sy = sy + kc_ * (pry - s_cpos[ch + cc, 1])
                                    sz = sz + kc_ * (prz - s_cpos[ch + cc, 2])
                                if s_live[rw] != 0:
                                    pb3 = (p64 * N64 + Int64(row0 + r0 + rw)) * Int64(3)
                                    cute.arch.atomic_add(mDpos.iterator + pb3, sx)
                                    cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(1)), sy)
                                    cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(2)), sz)
                            elif True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE:
                                cc2 = tidx & TILE - 1
                                rh = ((tidx - 2 * TILE) // TILE) * (TILE // 2)
                                pcx = s_cpos[cc2, 0]
                                pcy = s_cpos[cc2, 1]
                                pcz = s_cpos[cc2, 2]
                                for rr4 in cutlass.range_constexpr(TILE // 2):
                                    kc_ = s_tile[rh + rr4, cc2]
                                    cdx = cdx + kc_ * (pcx - s_rpos[rh + rr4, 0])
                                    cdy = cdy + kc_ * (pcy - s_rpos[rh + rr4, 1])
                                    cdz = cdz + kc_ * (pcz - s_rpos[rh + rr4, 2])
                        odd = lane & 1 != 0
                        for phase in cutlass.range_constexpr(TILE // EPI_ROWS):
                            pr0 = Int32(phase * EPI_ROWS)
                            cute.arch.barrier()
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
                                r = (
                                    Int32(tdQcdQ[4 * m4 + 2][0])
                                    if odd
                                    else Int32(tdQcdQ[4 * m4][0])
                                )
                                dcol = (
                                    Int32(tdQcdQ[4 * m4 + 2][1]) - 2
                                    if odd
                                    else Int32(tdQcdQ[4 * m4][1])
                                )
                                if r >= pr0 and r < pr0 + EPI_ROWS:
                                    sr = r - pr0
                                    cute.autovec_copy(
                                        v4,
                                        cute.make_tensor(
                                            gptr(
                                                s_dq,
                                                Int64(
                                                    sr * DQ_RS
                                                    + (
                                                        (
                                                            (dcol >> 2)
                                                            ^ (((r & 1) << 1) | ((r & 8) >> 1))
                                                        )
                                                        << 2
                                                    )
                                                ),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                    )
                            cute.arch.barrier()
                            dok = s_live[lane] != 0
                            if False:
                                dok = dok and s_hit[lane] != 0
                            lmask = cute.arch.vote_ballot_sync(dok)
                            dqg = mDqw.iterator + (
                                (hb + Int64(r0 + pr0)) * Int64(DH_) + Int64(tidx)
                            )
                            pfull = Int32(0)
                            if cutlass.const_expr(EPI_ROWS == 32):
                                pfull = Int32(1) if lmask == Int32(-1) else Int32(0)
                            else:
                                pfull = (
                                    Int32(1)
                                    if ((lmask >> (phase * EPI_ROWS)) & Int32((1 << EPI_ROWS) - 1))
                                    == Int32((1 << EPI_ROWS) - 1)
                                    else Int32(0)
                                )
                            for e0 in cutlass.range_constexpr(0, EPI_ROWS * DH_ // NTHR, DEP_G):
                                vqs = []
                                for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                    ixq = e * NTHR + tidx
                                    rq_ = ixq // DH_
                                    cq_ = ixq - rq_ * DH_
                                    rr_ = pr0 + rq_
                                    vqs.append(
                                        s_dq[
                                            rq_,
                                            (
                                                (
                                                    (
                                                        (cq_ >> 2)
                                                        ^ (((rr_ & 1) << 1) | ((rr_ & 8) >> 1))
                                                    )
                                                    << 2
                                                )
                                                | (cq_ & 3)
                                            ),
                                        ]
                                    )
                                if pfull != 0:
                                    for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                        cute.arch.atomic_add(dqg + Int64(e * NTHR), vqs[e - e0])
                                else:
                                    for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                        if (
                                            lmask
                                            >> (phase * EPI_ROWS + e * (NTHR // DH_) + tidx // DH_)
                                        ) & 1 != 0:
                                            cute.arch.atomic_add(dqg + Int64(e * NTHR), vqs[e - e0])
                        qt_cur = qt_nxt
                        for q in cutlass.range_constexpr(8):
                            c_rr[q] = n_rr[q]
                        for q in cutlass.range_constexpr(2):
                            c_ri[q] = n_ri[q]
        else:
            for win in cutlass.range(nwin):
                if win > 0:
                    tile_flags(
                        mThb,
                        mBm,
                        s_tf,
                        p64,
                        NR64,
                        T,
                        win,
                        h,
                        kt,
                        is_list,
                        QS,
                        qs,
                        tidx,
                        lane,
                        wi,
                        ktm_off,
                    )
                    cute.arch.barrier()
                if not is_list and anyc != 0:
                    dense_sample_flags(
                        mAmask,
                        mSid,
                        mPos,
                        s_tf,
                        p64,
                        N64,
                        NR64,
                        N,
                        row0,
                        T,
                        win,
                        c0,
                        lane,
                        wi,
                        rc1 * rc1,
                    )
                    cute.arch.barrier()
                qtw = win * NTHR + tidx
                fl = Int32(0)
                if qtw < T:
                    if tile_flag(s_tf, tidx) != 0:
                        if is_list:
                            fl = Int32(1)
                        else:
                            tr = cute.ceil_div(NR, 128)
                            cb = p64 * Int64(tr + 1) + Int64(qtw // (128 // TILE))
                            e0 = ld(mRowptr, cb)
                            e1 = ld(mRowptr, cb + Int64(1))
                            for ce in cutlass.range(e0, e1, unroll=4):
                                if ld(mCols, p64 * Int64(W) + Int64(ce)) == kt // (128 // TILE):
                                    fl = Int32(1)
                balw = cute.arch.vote_ballot_sync(fl != 0)
                if lane == 0:
                    s_wcnt[wi] = cute.arch.popc(balw)
                cute.arch.barrier()
                woff = Int32(0)
                tot = Int32(0)
                for w in cutlass.range_constexpr(NTHR // 32):
                    cw = s_wcnt[w]
                    woff = woff + (cw if w < wi else Int32(0))
                    tot = tot + cw
                if fl != 0:
                    s_items[woff + cute.arch.popc(balw & lmask_lt)] = qtw
                if tidx == 0:
                    s_items[tot] = T
                cute.arch.barrier()
                nit = tot
                if nit > 0:
                    qt0 = s_items[0]
                    f_rr, f_ri = row_raw(
                        mHm,
                        mAmask,
                        mSid,
                        mLse,
                        mDelta,
                        mPos,
                        p64,
                        N64,
                        N,
                        NR,
                        row0,
                        h64,
                        hb,
                        qt0 * TILE,
                        tidx,
                        is_list,
                    )
                    for q in cutlass.range_constexpr(8):
                        c_rr[q] = f_rr[q]
                    for q in cutlass.range_constexpr(2):
                        c_ri[q] = f_ri[q]
                    r0f = qt0 * TILE
                    rlf = NR - r0f
                    if rlf > TILE:
                        rlf = Int32(TILE)
                    load_tile_async(
                        gmem_copy,
                        gthr,
                        mQ,
                        qb + Int64(r0f) * Int64(sq_n),
                        Int64(sq_n),
                        rlf,
                        tQsQ[None, None, None, 0],
                        tQcQ,
                    )
                    load_tile_async(
                        gmem_copy,
                        gthr,
                        mGo,
                        gob + Int64(r0f) * Int64(sgo_n),
                        Int64(sgo_n),
                        rlf,
                        tdOsdO[None, None, None, 0],
                        tQcQ,
                    )
                    if is_list:
                        frw, frn = lrun_words(
                            mNpair, mNrun, mRun, p64, NR64, r0f, NR, tidx, is_list
                        )
                        pck = lrun_pcol(
                            mPcol, frw, frn, pcv, p64, NR64, KC64, N, NR, r0f, kt, c0, tidx
                        )
                cute.arch.cp_async_commit_group()
                for it in cutlass.range(nit):
                    qt_cur = s_items[it]
                    if qt_cur < T:
                        r0 = qt_cur * TILE
                        rlen = NR - r0
                        if rlen > TILE:
                            rlen = Int32(TILE)
                        qt_nxt = s_items[it + 1]
                        cute.arch.barrier()
                        if tidx < TILE:
                            lv = Int32(0)
                            if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and (c_ri[1] >= 0):
                                lv = Int32(1)
                            s_live[tidx] = lv
                            s_lse[tidx] = c_rr[1]
                            s_del[tidx] = c_rr[2]
                            if not is_list:
                                s_rsid[tidx] = c_ri[1] if lv != 0 else Int32(-1)
                                s_rpos[tidx, 0] = c_rr[3]
                                s_rpos[tidx, 1] = c_rr[4]
                                s_rpos[tidx, 2] = c_rr[5]
                        if is_list and (
                            True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE
                        ):
                            rr = tidx >> 2
                            sub = tidx & 3
                            hit = Int32(0)
                            for u in cutlass.range_constexpr(TILE // 4):
                                cj = pcv[u]
                                if cj >= c0 and cj < c0 + TILE:
                                    s_tile[rr, cj - c0] = Float32(pck + sub + 4 * u)
                                    hit = Int32(1)
                            hit = hit | cute.arch.shuffle_sync_bfly(hit, 1)
                            hit = hit | cute.arch.shuffle_sync_bfly(hit, 2)
                            if sub == 0:
                                s_hit[rr] = hit
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.barrier()
                        acc_S = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TILE, TILE)), Float32
                        )
                        acc_S.fill(0.0)
                        acc_dP = cute.make_rmem_tensor(
                            thr_sdp.partition_shape_C((TILE, TILE)), Float32
                        )
                        acc_dP.fill(0.0)
                        nel = cute.size(acc_S)
                        if is_list:
                            recs = cute.make_rmem_tensor(cute.make_layout((2, nel)), Float32)
                            recs.fill(0.0)
                            fqs = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                            fqs.fill(0.0)
                            offs = []
                            for e in cutlass.range_constexpr(nel):
                                r = tScS[e][0]
                                c = tScS[e][1]
                                idxf = s_tile[r, c]
                                roff = (hbl + Int64(r0 + r)) * KC64 + Int64(Int32(idxf))
                                offs.append(roff if idxf >= Float32(0.0) else Int64(-1))
                                if idxf >= Float32(0.0):
                                    s_tile[r, c] = Float32(-1.0)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(mRecA, roff * Int64(4), Float32, 8),
                                            cute.make_layout(2),
                                        ),
                                        recs[None, e],
                                    )
                                    fqs[e] = ld(mRecA, roff * Int64(4) + Int64(2))
                            gemm_ss(
                                tiled_mma_sdp,
                                acc_dP,
                                tdPrdO,
                                tdPrV,
                                tdPsdO[None, None, None, buf],
                                tdPsV,
                                cp_QdO,
                                cp_KV,
                            )
                            for e in cutlass.range_constexpr(nel):
                                r = tScS[e][0]
                                c = tScS[e][1]
                                pv = recs[0, e]
                                dsv = pv * (acc_dP[e] + recs[1, e] - s_del[r])
                                acc_S[e] = pv
                                acc_dP[e] = dsv * fqs[e]
                                if offs[e] >= Int64(0):
                                    st(mRecA, offs[e] * Int64(4) + Int64(2), dsv)
                        else:
                            gemm_ss2(
                                tiled_mma_sdp,
                                acc_S,
                                tSrQ,
                                tSrK,
                                tSsQ[None, None, None, buf],
                                tSsK,
                                acc_dP,
                                tdPrdO,
                                tdPrV,
                                tdPsdO[None, None, None, buf],
                                tdPsV,
                                cp_QdO,
                                cp_KV,
                            )
                            kcvs = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
                            kcvs.fill(0.0)
                            for e in cutlass.range_constexpr(nel):
                                r = tScS[e][0]
                                c = tScS[e][1]
                                ok = s_live[r] != 0 and s_rsid[r] == s_csid[c]
                                pv = Float32(0.0)
                                dsv = Float32(0.0)
                                kcv = Float32(0.0)
                                dx = s_rpos[r, 0] - s_cpos[c, 0]
                                dy = s_rpos[r, 1] - s_cpos[c, 1]
                                dz = s_rpos[r, 2] - s_cpos[c, 2]
                                lse_r = s_lse[r]
                                del_r = s_del[r]
                                if ok:
                                    d2 = dx * dx + dy * dy + dz * dz
                                    if d2 * (rc1 * rc1) < Float32(1.0):
                                        env, tim, l2x, l2i = env_d2(d2, rc1, l2rc1, a1, b1)
                                        czl, cfq, cgd, cpt = cm_dense_pair_nb(
                                            acc_S[e], d2, scale, c1, cm_rdl
                                        )
                                        pvx = cute.math.exp2(
                                            ((czl + m1 * (Float32(1.0) - env)) - lse_r)
                                            * Float32(LOG2E),
                                            approx=True,
                                            ftz=True,
                                        )
                                        pv = pvx if env > Float32(0.0) else Float32(0.0)
                                        dsz = pv * (acc_dP[e] - del_r)
                                        if want_params != 0:
                                            dpa = dpa + dsz * tim
                                            dpb = dpb + dsz * (tim * l2x)
                                            dpc = dpc + dsz * (env * l2i)
                                            dpt = dpt + dsz * cpt
                                        if want_geom != 0:
                                            if dsz != Float32(0.0) and d2 > Float32(1e-12):
                                                kcv = dsz * (
                                                    kmab
                                                    * tim
                                                    * cute.math.rcp(d2, approx=True, ftz=True)
                                                    + cgd
                                                )
                                        dsv = dsz * cfq
                                acc_S[e] = pv
                                acc_dP[e] = dsv
                                kcvs[e] = kcv
                            if want_geom != 0:
                                for e in cutlass.range_constexpr(nel):
                                    s_tile[tScS[e][0], tScS[e][1]] = kcvs[e]
                        rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
                        rP.store(acc_S.load().to(BFloat16))
                        rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                        rdS.store(acc_dP.load().to(BFloat16))
                        rPlo = cute.make_rmem_tensor_like(acc_S, BFloat16)
                        rPlo.store((acc_S.load() - rP.load().to(Float32)).to(BFloat16))
                        rPtail = cute.make_rmem_tensor_like(acc_S, BFloat16)
                        rPtail.store(
                            ((acc_S.load() - rP.load().to(Float32)) - rPlo.load().to(Float32)).to(
                                BFloat16
                            )
                        )
                        rdSlo = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                        rdSlo.store((acc_dP.load() - rdS.load().to(Float32)).to(BFloat16))
                        rdStail = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                        rdStail.store(
                            (
                                (acc_dP.load() - rdS.load().to(Float32)) - rdSlo.load().to(Float32)
                            ).to(BFloat16)
                        )
                        cute.copy(r2s, r2s.retile(rP), tPsP)
                        cute.copy(r2s, r2s.retile(rdS), tdSsdS)
                        cute.copy(r2s, r2s.retile(rPlo), tPsPlo)
                        cute.copy(r2s, r2s.retile(rPtail), tPsPtail)
                        cute.copy(r2s, r2s.retile(rdSlo), tdSsdSlo)
                        cute.copy(r2s, r2s.retile(rdStail), tdSsdStail)
                        cute.arch.barrier()
                        n_rr, n_ri = row_raw(
                            mHm,
                            mAmask,
                            mSid,
                            mLse,
                            mDelta,
                            mPos,
                            p64,
                            N64,
                            N,
                            NR,
                            row0,
                            h64,
                            hb,
                            qt_nxt * TILE,
                            tidx,
                            is_list,
                        )
                        nrw, nrn_ = lrun_words(
                            mNpair, mNrun, mRun, p64, NR64, qt_nxt * TILE, NR, tidx, is_list
                        )
                        gemm_ss_multi(
                            tiled_mma_dkv,
                            acc_dV,
                            tdVrP,
                            tdVrdO,
                            [tdVsPt, tdVsPlot, tdVsPtailt],
                            tdVsdOt[None, None, None, buf],
                            cp_PdSt,
                            cp_QdOt,
                        )
                        gemm_ss_multi(
                            tiled_mma_dkv,
                            acc_dK,
                            tdKrdS,
                            tdKrQ,
                            [tdKsdSt, tdKsdSlot, tdKsdStailt],
                            tdKsQt[None, None, None, buf],
                            cp_PdSt,
                            cp_QdOt,
                        )
                        cute.arch.barrier()
                        if qt_nxt < T:
                            r0n = qt_nxt * TILE
                            rln = NR - r0n
                            if rln > TILE:
                                rln = Int32(TILE)
                            load_tile_async(
                                gmem_copy,
                                gthr,
                                mQ,
                                qb + Int64(r0n) * Int64(sq_n),
                                Int64(sq_n),
                                rln,
                                tQsQ[None, None, None, 0],
                                tQcQ,
                            )
                            load_tile_async(
                                gmem_copy,
                                gthr,
                                mGo,
                                gob + Int64(r0n) * Int64(sgo_n),
                                Int64(sgo_n),
                                rln,
                                tdOsdO[None, None, None, 0],
                                tQcQ,
                            )
                        cute.arch.cp_async_commit_group()
                        if is_list:
                            pck = lrun_pcol(
                                mPcol,
                                nrw,
                                nrn_,
                                pcv,
                                p64,
                                NR64,
                                KC64,
                                N,
                                NR,
                                qt_nxt * TILE,
                                kt,
                                c0,
                                tidx,
                            )
                        acc_dQ = cute.make_rmem_tensor(
                            thr_dq.partition_shape_C((TILE, DH_)), Float32
                        )
                        acc_dQ.fill(0.0)
                        gemm_ss_multi(
                            tiled_mma_dq,
                            acc_dQ,
                            tdQrdS,
                            tdQrK,
                            [tdQsdS, tdQsdSlo, tdQsdStail],
                            tdQsKt,
                            cp_dS,
                            cp_Kt,
                        )
                        if not is_list and want_geom != 0:
                            if tidx < 2 * TILE:
                                rw = tidx & TILE - 1
                                ch = (tidx // TILE) * (TILE // 2)
                                sx = Float32(0.0)
                                sy = Float32(0.0)
                                sz = Float32(0.0)
                                prx = s_rpos[rw, 0]
                                pry = s_rpos[rw, 1]
                                prz = s_rpos[rw, 2]
                                for cc in cutlass.range_constexpr(TILE // 2):
                                    kc_ = s_tile[rw, ch + cc]
                                    sx = sx + kc_ * (prx - s_cpos[ch + cc, 0])
                                    sy = sy + kc_ * (pry - s_cpos[ch + cc, 1])
                                    sz = sz + kc_ * (prz - s_cpos[ch + cc, 2])
                                if s_live[rw] != 0:
                                    pb3 = (p64 * N64 + Int64(row0 + r0 + rw)) * Int64(3)
                                    cute.arch.atomic_add(mDpos.iterator + pb3, sx)
                                    cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(1)), sy)
                                    cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(2)), sz)
                            elif True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE:
                                cc2 = tidx & TILE - 1
                                rh = ((tidx - 2 * TILE) // TILE) * (TILE // 2)
                                pcx = s_cpos[cc2, 0]
                                pcy = s_cpos[cc2, 1]
                                pcz = s_cpos[cc2, 2]
                                for rr4 in cutlass.range_constexpr(TILE // 2):
                                    kc_ = s_tile[rh + rr4, cc2]
                                    cdx = cdx + kc_ * (pcx - s_rpos[rh + rr4, 0])
                                    cdy = cdy + kc_ * (pcy - s_rpos[rh + rr4, 1])
                                    cdz = cdz + kc_ * (pcz - s_rpos[rh + rr4, 2])
                        odd = lane & 1 != 0
                        for phase in cutlass.range_constexpr(TILE // EPI_ROWS):
                            pr0 = Int32(phase * EPI_ROWS)
                            cute.arch.barrier()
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
                                r = (
                                    Int32(tdQcdQ[4 * m4 + 2][0])
                                    if odd
                                    else Int32(tdQcdQ[4 * m4][0])
                                )
                                dcol = (
                                    Int32(tdQcdQ[4 * m4 + 2][1]) - 2
                                    if odd
                                    else Int32(tdQcdQ[4 * m4][1])
                                )
                                if r >= pr0 and r < pr0 + EPI_ROWS:
                                    sr = r - pr0
                                    cute.autovec_copy(
                                        v4,
                                        cute.make_tensor(
                                            gptr(
                                                s_dq,
                                                Int64(
                                                    sr * DQ_RS
                                                    + (
                                                        (
                                                            (dcol >> 2)
                                                            ^ (((r & 1) << 1) | ((r & 8) >> 1))
                                                        )
                                                        << 2
                                                    )
                                                ),
                                                Float32,
                                                16,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                    )
                            cute.arch.barrier()
                            dok = s_live[lane] != 0
                            if is_list:
                                dok = dok and s_hit[lane] != 0
                            lmask = cute.arch.vote_ballot_sync(dok)
                            dqg = mDqw.iterator + (
                                (hb + Int64(r0 + pr0)) * Int64(DH_) + Int64(tidx)
                            )
                            pfull = Int32(0)
                            if cutlass.const_expr(EPI_ROWS == 32):
                                pfull = Int32(1) if lmask == Int32(-1) else Int32(0)
                            else:
                                pfull = (
                                    Int32(1)
                                    if ((lmask >> (phase * EPI_ROWS)) & Int32((1 << EPI_ROWS) - 1))
                                    == Int32((1 << EPI_ROWS) - 1)
                                    else Int32(0)
                                )
                            for e0 in cutlass.range_constexpr(0, EPI_ROWS * DH_ // NTHR, DEP_G):
                                vqs = []
                                for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                    ixq = e * NTHR + tidx
                                    rq_ = ixq // DH_
                                    cq_ = ixq - rq_ * DH_
                                    rr_ = pr0 + rq_
                                    vqs.append(
                                        s_dq[
                                            rq_,
                                            (
                                                (
                                                    (
                                                        (cq_ >> 2)
                                                        ^ (((rr_ & 1) << 1) | ((rr_ & 8) >> 1))
                                                    )
                                                    << 2
                                                )
                                                | (cq_ & 3)
                                            ),
                                        ]
                                    )
                                if pfull != 0:
                                    for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                        cute.arch.atomic_add(dqg + Int64(e * NTHR), vqs[e - e0])
                                else:
                                    for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                                        if (
                                            lmask
                                            >> (phase * EPI_ROWS + e * (NTHR // DH_) + tidx // DH_)
                                        ) & 1 != 0:
                                            cute.arch.atomic_add(dqg + Int64(e * NTHR), vqs[e - e0])
                        qt_cur = qt_nxt
                        for q in cutlass.range_constexpr(8):
                            c_rr[q] = n_rr[q]
                        for q in cutlass.range_constexpr(2):
                            c_ri[q] = n_ri[q]
    if QS > 1:
        odd2 = lane & 1 != 0
        for tsel in cutlass.range_constexpr(2):
            accx = acc_dK if tsel == 0 else acc_dV
            mW = mDkw if tsel == 0 else mDvw
            for phase in cutlass.range_constexpr(TILE // EPI_ROWS):
                pr0 = Int32(phase * EPI_ROWS)
                cute.arch.barrier()
                for m4 in cutlass.range_constexpr(cute.size(accx) // 4):
                    x0 = accx[4 * m4] * scale if tsel == 0 else accx[4 * m4]
                    x1 = accx[4 * m4 + 1] * scale if tsel == 0 else accx[4 * m4 + 1]
                    x2 = accx[4 * m4 + 2] * scale if tsel == 0 else accx[4 * m4 + 2]
                    x3 = accx[4 * m4 + 3] * scale if tsel == 0 else accx[4 * m4 + 3]
                    s0 = x0 if odd2 else x2
                    s1 = x1 if odd2 else x3
                    g0 = cute.arch.shuffle_sync_bfly(s0, 1)
                    g1 = cute.arch.shuffle_sync_bfly(s1, 1)
                    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    v4[0] = g0 if odd2 else x0
                    v4[1] = g1 if odd2 else x1
                    v4[2] = x2 if odd2 else g0
                    v4[3] = x3 if odd2 else g1
                    r = Int32(tdKcdK[4 * m4 + 2][0]) if odd2 else Int32(tdKcdK[4 * m4][0])
                    dcol = Int32(tdKcdK[4 * m4 + 2][1]) - 2 if odd2 else Int32(tdKcdK[4 * m4][1])
                    if r >= pr0 and r < pr0 + EPI_ROWS:
                        sr = r - pr0
                        cute.autovec_copy(
                            v4,
                            cute.make_tensor(
                                gptr(
                                    s_dq,
                                    Int64(
                                        sr * DQ_RS
                                        + (((dcol >> 2) ^ (((r & 1) << 1) | ((r & 8) >> 1))) << 2)
                                    ),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                        )
                cute.arch.barrier()
                wg = mW.iterator + (
                    (Int64(qs) * Int64(npk) * Int64(H_) * N64 + hbk + Int64(c0 + pr0)) * Int64(DH_)
                    + Int64(tidx)
                )
                for e0 in cutlass.range_constexpr(0, EPI_ROWS * DH_ // NTHR, DEP_G):
                    wvs = []
                    for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                        ixq = e * NTHR + tidx
                        rq_ = ixq // DH_
                        cq_ = ixq - rq_ * DH_
                        rr_ = pr0 + rq_
                        wvs.append(
                            s_dq[
                                rq_,
                                (
                                    (((cq_ >> 2) ^ (((rr_ & 1) << 1) | ((rr_ & 8) >> 1))) << 2)
                                    | (cq_ & 3)
                                ),
                            ]
                        )
                    for e in cutlass.range_constexpr(e0, e0 + DEP_G):
                        if pr0 + e * (NTHR // DH_) + tidx // DH_ < clen:
                            (wg + Int64(e * NTHR)).store(wvs[e - e0])
    else:
        for phase in cutlass.range_constexpr(TILE // EPI_ROWS):
            pr0 = Int32(phase * EPI_ROWS)
            cute.arch.barrier()
            for e2 in cutlass.range_constexpr(cute.size(acc_dK) // 2):
                c = Int32(tdKcdK[2 * e2][0])
                dcol = Int32(tdKcdK[2 * e2][1])
                if c >= pr0 and c < pr0 + EPI_ROWS:
                    vk = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    vv = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    vk[0] = acc_dK[2 * e2] * scale
                    vk[1] = acc_dK[2 * e2 + 1] * scale
                    vv[0] = acc_dV[2 * e2]
                    vv[1] = acc_dV[2 * e2 + 1]
                    bk2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                    bv2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                    bk2.store(vk.load().to(BFloat16))
                    bv2.store(vv.load().to(BFloat16))
                    cr = c - pr0
                    so = Int64(cr * DH_ + ((((dcol >> 3) ^ (c & 7)) << 3) | (dcol & 7)))
                    cute.autovec_copy(
                        bk2, cute.make_tensor(gptr(s_dq, so, BFloat16, 4), cute.make_layout(2))
                    )
                    cute.autovec_copy(
                        bv2,
                        cute.make_tensor(
                            gptr(s_dq, so + Int64(EPI_ROWS * DH_), BFloat16, 4), cute.make_layout(2)
                        ),
                    )
            cute.arch.barrier()
            for u in cutlass.range_constexpr(EPI_ROWS * DH_ // 8 // NTHR):
                ck = u * NTHR + tidx
                cr = ck // (DH_ // 8)
                kc = ck - cr * (DH_ // 8)
                c = pr0 + cr
                if c < clen:
                    so = Int64(cr * DH_ + ((kc ^ (c & 7)) << 3))
                    t8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(s_dq, so, BFloat16, 16), cute.make_layout(8)), t8
                    )
                    cute.autovec_copy(
                        t8,
                        cute.make_tensor(
                            gptr(
                                mDk,
                                dkb + Int64(c0 + c) * Int64(sdk_n) + Int64(8 * kc),
                                BFloat16,
                                16,
                            ),
                            cute.make_layout(8),
                        ),
                    )
                    v8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_dq, so + Int64(EPI_ROWS * DH_), BFloat16, 16),
                            cute.make_layout(8),
                        ),
                        v8,
                    )
                    cute.autovec_copy(
                        v8,
                        cute.make_tensor(
                            gptr(
                                mDv,
                                dvb + Int64(c0 + c) * Int64(sdv_n) + Int64(8 * kc),
                                BFloat16,
                                16,
                            ),
                            cute.make_layout(8),
                        ),
                    )
    cute.arch.cp_async_wait_group(0)
    if not is_list:
        if want_params != 0:
            dpa = warp_sum(dpa)
            dpb = warp_sum(dpb)
            dpc = warp_sum(dpc)
            dpt = warp_sum(dpt)
            if lane == 0:
                cute.arch.atomic_add(s_red.iterator, dpa)
                cute.arch.atomic_add(s_red.iterator + 1, dpb)
                cute.arch.atomic_add(s_red.iterator + 2, dpc)
                cute.arch.atomic_add(s_red.iterator + 3, dpt)
    cute.arch.barrier()
    if not is_list:
        if want_params != 0:
            if tidx == 0:
                cute.arch.atomic_add(
                    mDpar.iterator + (p64 * Int64(6) + Int64(3)),
                    s_red[0] * (-kmab * rc1) - s_red[3],
                )
            if tidx == 1:
                cute.arch.atomic_add(
                    mDpar.iterator + (p64 * Int64(6) + Int64(4)),
                    s_red[1] * (m1 * b1 * Float32(LN2)),
                )
            if tidx == 2:
                cute.arch.atomic_add(
                    mDpar.iterator + (p64 * Int64(6) + Int64(5)), s_red[2] * (-m1 * Float32(LN2))
                )
        if want_geom != 0:
            if tidx >= 2 * TILE and (
                True if cutlass.const_expr(NTHR == 4 * TILE) else tidx < 4 * TILE
            ):
                cc3 = tidx & TILE - 1
                if cc3 < clen and (
                    cdx != Float32(0.0) or cdy != Float32(0.0) or cdz != Float32(0.0)
                ):
                    pb4 = (p64 * N64 + Int64(c0 + cc3)) * Int64(3)
                    cute.arch.atomic_add(mDpos.iterator + pb4, cdx)
                    cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(1)), cdy)
                    cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(2)), cdz)


LG_W = 44
LG_P = 76
CV_P = CV_W + (4 if CV_W % 8 == 0 else 0)
_VH_SMEM_BYTES = {
    "k_prep": 0,
    "k_gate": 2 * 32 * GH * (SWW + 2) * 4
    + 16
    + HL_ * 20 * 4
    + 2 * RT * 4
    + SG_W * 32 * GH * 4
    + 3 * 32 * GH * 4
    + 2 * 32 * GH * 4
    + (H_ + HL_) * 4
    + 4 * 4
    + 2 * GH * 4,
    "k_attn": 2 * TILE * DH_ * 2
    + 2 * TILE * DH_ * 2
    + max(6 * TILE * TILE * 2, EPI_ROWS * DQ_RS * 4)
    + (((TILE - 1) * PIDX_RS + TILE) * 4 + 15) // 16 * 16
    + 6 * TILE * 4
    + 2 * TILE * 4 * 4
    + 4 * 4
    + (NTHR + 4) * 4
    + NTHR // 32 * 4
    + NTHR * (TILE // 32) * 4,
    "k_lbwd": HL_ * 20 * GW * 4
    + HL_ * NB_ * GW * 4
    + HL_ * NB_ * GW * 2
    + NB_ * 16 * GW * 2
    + CV_W * 32 * GW * 4
    + LG_W * 32 * GW * 4
    + 4 * 32 * GW * 4
    + 32 * GW * 4
    + 4 * GW * 4,
}
_VH_SMEM_LIMIT = 166912
if not (all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values())):
    raise AssertionError(f"varhead: static smem over budget {_VH_SMEM_BYTES}")


@cute.jit
def lb_geo_reduce_lc(
    s_g: cute.Tensor, gt0: cute.Tensor, gt1: cute.Tensor, tb: cutlass.Constexpr[int], wi, lane
):
    r0 = lane >> 4
    aa = lane & 15
    shift = (aa >> 1) * 6
    ix0 = Int32((Int64(133665073932255) >> shift) & Int64(63))
    iy0 = Int32((Int64(151328093638687) >> shift) & Int64(63))
    iz0 = Int32((Int64(37044617869279) >> shift) & Int64(63))
    ix1 = Int32((Int64(94307080861632) >> shift) & Int64(63))
    iy1 = Int32((Int64(142274373367775) >> shift) & Int64(63))
    iz1 = Int32((Int64(138358596837407) >> shift) & Int64(63))
    odd = aa & 1 != 0
    ix = ix1 if odd else ix0
    iy = iy1 if odd else iy0
    iz = iz1 if odd else iz0
    va_ = []
    vb_ = []
    css = []
    for tt in cutlass.range_constexpr(16):
        t = tb + tt
        g0 = gt0[tt]
        g1 = gt1[tt]
        cd = g0 * s_g[40 + r0, t, wi] + g1 * s_g[42 + r0, t, wi]
        cs = g0 * s_g[36 + r0, t, wi] + g1 * s_g[38 + r0, t, wi]
        css.append(cs)
        va_.append(cd * s_g[aa, t, wi])
        vb_.append(cs * s_g[iy, t, wi])
    for tt in cutlass.range_constexpr(16):
        t = tb + tt
        va_.append(css[tt] * s_g[ix, t, wi])
        vb_.append(css[tt] * s_g[iz, t, wi])
    return treduce32(va_, lane), treduce32(vb_, lane)


@cute.kernel
def k_lbwd(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mThb: cute.Tensor,
    mDD: cute.Tensor,
    mNin: cute.Tensor,
    mSw: cute.Tensor,
    mRecA: cute.Tensor,
    mRecL: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpar: cute.Tensor,
    mDnd: cute.Tensor,
    mDndAcc: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    QS: cutlass.Constexpr[int],
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    mSlotK: cute.Tensor,
    N: Int32,
    P: Int32,
    NR: Int32,
    row0: Int32,
    KCAP: Int32,
    C: Int32,
    lc: Float32,
    cb: Float32,
    want_geom: cutlass.Constexpr[int],
    want_params: cutlass.Constexpr[int],
    NRB: Int32,
    sgq_p: _Stride,
    sgq_n: _Stride,
    sgq_h: _Stride,
    sgk_p: _Stride,
    sgk_n: _Stride,
    sgk_h: _Stride,
    sdq_p: _Stride,
    sdq_h: _Stride,
    sdq_n: _Stride,
    sdk_p: _Stride,
    sdk_h: _Stride,
    sdk_n: _Stride,
    sdv_p: _Stride,
    sdv_h: _Stride,
    sdv_n: _Stride,
    NBP: Int32,
    BS: cutlass.Constexpr[int],
    HS: cutlass.Constexpr[int],
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    tidx, _, _ = cute.arch.thread_idx()
    bx, p, _ = cute.arch.block_idx()
    p64 = Int64(p)
    N64 = Int64(N)
    NR64 = Int64(NR)
    KC64 = Int64(KCAP)
    HGW = HL_ // HS
    HGW4 = 4 * ((HGW + 3) // 4)
    smem = cutlass.utils.SmemAllocator()
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((HGW * 20, GW), stride=(1, HGW * 20)), byte_alignment=16
    )
    s_gq = smem.allocate_tensor(
        BFloat16, cute.make_layout((HGW * NB_, GW), stride=(1, HGW * NB_)), byte_alignment=16
    )
    s_gk = smem.allocate_tensor(
        BFloat16, cute.make_layout((NB_, 16, GW), stride=(1, NB_, NB_ * 16)), byte_alignment=16
    )
    s_dgq = smem.allocate_tensor(
        Float32, cute.make_layout((HGW * NB_, GW), stride=(1, HGW * NB_)), byte_alignment=16
    )
    s_c = smem.allocate_tensor(
        Float32, cute.make_layout((HGW4, BS, GW), stride=(1, HGW4, HGW4 * BS)), byte_alignment=16
    )
    s_g = smem.allocate_tensor(
        Float32, cute.make_layout((LG_W, BS, GW), stride=(1, LG_W, LG_W * BS)), byte_alignment=16
    )
    s_j = smem.allocate_tensor(Int32, cute.make_layout((BS, GW), stride=(1, BS)), byte_alignment=16)
    s_dp = smem.allocate_tensor(
        Float32, cute.make_layout((4, GW), stride=(1, 4)), byte_alignment=16
    )
    s_hm = smem.allocate_tensor(
        Int32, cute.make_layout((HGW4, GW), stride=(1, HGW4)), byte_alignment=16
    )
    if bx < NRB * NBP * HS:
        rbk = bx % NRB
        bp = (bx // NRB) % NBP
        h_lo = Int32(0)
        if cutlass.const_expr(HS > 1):
            h_lo = (bx // (NRB * NBP)) * HGW
        h_hi = h_lo + HGW
        c0 = ld(mPar, Int64(0))
        a0 = ld(mPar, Int64(1))
        b0 = ld(mPar, Int64(2))
        m = ld(mPar, Int64(3))
        cm_dl = ld(mPar, Int64(8))
        cm_rdl = Float32(1.0) / cm_dl
        cm_rh = Int64(P) * Int64(HL_) * Int64(NR) * Int64(KCAP) * Int64(4)
        cm_cx = cm_rh + Int64(P) * Int64(NR) * Int64(KCAP) * Int64(2)
        shw = lc * Float32(0.25)
        rsig = Float32(2.0) / shw
        dpa = Float32(0.0)
        dpb = Float32(0.0)
        dpc = Float32(0.0)
        dpt = Float32(0.0)
        _rsh = lane >> 3
        _a0l = 2 * (lane & 7)
        rshp = lane >> 4
        a0p = lane & 15
        i = rbk * GW + wi
        if i < NR:
            row = p64 * NR64 + Int64(i)
            lbits = Int32(ld(mThb, row))
            lbo = lbits
            if cutlass.const_expr(HS > 1):
                lbo = lbits & (((Int32(1) << HGW) - 1) << h_lo)
            for t in cutlass.range_constexpr(0, HGW * 5, 32):
                e = t + lane
                if e < HGW * 5:
                    lh = e // 5
                    hh = lh if cutlass.const_expr(HS == 1) else h_lo + lh
                    c4 = e - lh * 5
                    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    v4.fill(0.0)
                    if lbo >> hh & 1 != 0:
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(
                                    mDD,
                                    (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(4 * c4),
                                    Float32,
                                    16,
                                ),
                                cute.make_layout(4),
                            ),
                            v4,
                        )
                        if c4 == 4:
                            v4[3] = Float32(0.0)
                    cute.autovec_copy(
                        v4,
                        cute.make_tensor(
                            gptr(s_dd, Int64(wi * HGW * 20 + lh * 20 + 4 * c4), Float32, 16),
                            cute.make_layout(4),
                        ),
                    )
            for lh in cutlass.range_constexpr(HGW):
                h = lh if cutlass.const_expr(HS == 1) else h_lo + lh
                g2 = cute.make_rmem_tensor(cute.make_layout(2), BFloat16)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mGq,
                            p64 * Int64(sgq_p)
                            + Int64(i) * Int64(sgq_n)
                            + Int64(h) * Int64(sgq_h)
                            + Int64(2 * lane),
                            BFloat16,
                            4,
                        ),
                        cute.make_layout(2),
                    ),
                    g2,
                )
                s_gq[lh * NB_ + 2 * lane, wi] = g2[0]
                s_gq[lh * NB_ + 2 * lane + 1, wi] = g2[1]
                s_dgq[lh * NB_ + 2 * lane, wi] = Float32(0.0)
                s_dgq[lh * NB_ + 2 * lane + 1, wi] = Float32(0.0)
            cx_off = Int64(P) * NR64 * Int64(C)
            r3_off = cx_off + cx_off + Int64(P) * NR64
            nin = ld(mSlotK, cx_off + cx_off + row)
            if lbits == 0:
                nin = Int32(0)
            cute.arch.sync_warp()
            base = row * Int64(C)
            for l0 in cutlass.range(BS * bp, nin, BS * NBP):
                lc_ = l0 + lane
                nb = nin - l0
                if nb > BS:
                    nb = Int32(BS)
                inb = lane < BS and lc_ < nin
                j = Int32(-1)
                d = Float32(0.0)
                rx = Float32(0.0)
                ry = Float32(0.0)
                rz = Float32(0.0)
                k = Int32(0)
                lv = Int32(0)
                xg = Float32(0.0)
                cmg = Float32(0.0)
                if inb:
                    offc = base + Int64(lc_)
                    lv = ld(mSlotK, cx_off + offc)
                    j = ld(mSlotK, r3_off + offc)
                    k = ld(mSlotK, offc)
                    g8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mSw, offc * Int64(SWW) + Int64(HL_), Float32, 16),
                            cute.make_layout(8),
                        ),
                        g8,
                    )
                    xg = g8[0]
                    cmg = g8[1]
                    d = g8[2]
                    rx = g8[4]
                    ry = g8[5]
                    rz = g8[6]
                gx = Float32(0.0)
                gy = Float32(0.0)
                gz = Float32(0.0)
                cv = cute.make_rmem_tensor(cute.make_layout(HGW4), Float32)
                cv.fill(0.0)
                gg = cute.make_rmem_tensor(cute.make_layout(LG_W), Float32)
                gg.fill(0.0)
                invd = cute.math.rcp(
                    d if d > Float32(1e-06) else Float32(1e-06), approx=True, ftz=True
                )
                if inb:
                    off = base + Int64(lv)
                    env, edd, edc, eda, edb = env_full(d, c0, a0, b0)
                    if env > Float32(0.0):
                        svh = []
                        if cutlass.const_expr(HS == 1):
                            sv = cute.make_rmem_tensor(cute.make_layout(HL_), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mSw, (base + Int64(lc_)) * Int64(SWW), Float32, 16),
                                    cute.make_layout(HL_),
                                ),
                                sv,
                            )
                            for lh in cutlass.range_constexpr(HGW):
                                svh.append(sv[lh])  # noqa: PERF401
                        else:
                            for lh in cutlass.range_constexpr(HGW):
                                svh.append(  # noqa: PERF401
                                    ld(mSw, (base + Int64(lc_)) * Int64(SWW) + Int64(h_lo + lh))
                                )  # noqa: PERF401
                        cm_tp = cut_taper_r(d, c0, cm_rdl)[1]
                        recs = []
                        lnds = []
                        cxv = cute.make_rmem_tensor(cute.make_layout(HGW4), Float32)
                        cxv.fill(0.0)
                        for lh in cutlass.range_constexpr(HGW):
                            h = lh if cutlass.const_expr(HS == 1) else h_lo + lh
                            roff = ((p64 * Int64(HL_) + Int64(h)) * NR64 + Int64(i)) * KC64 + Int64(
                                k
                            )
                            rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            rec.fill(0.0)
                            if lbo >> h & 1 != 0:
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(mRecA, roff * Int64(4), Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    rec,
                                )
                                if cm_tp != Float32(0.0):
                                    cxv[lh] = ld(mRecA, cm_cx + roff)
                            recs.append(rec)
                            lnds.append(rec[3])
                        x = xg
                        cm_ti = cmg
                        cm_T = Float32(-1.0)
                        cm_rt = Float32(0.0)
                        if cm_tp != Float32(0.0):
                            cm_r0 = cm_rh + (row * KC64 + Int64(k)) * Int64(2)
                            cm_T = ld(mRecA, cm_r0)
                            cm_rt = cute.math.rcp(ld(mRecA, cm_r0 + Int64(1)), approx=False)
                        cm_ext = Float32(0.0)
                        f = monomials(-rx, -ry, -rz, cb)
                        tsum = Float32(0.0)
                        dt = cute.make_rmem_tensor(cute.make_layout(NCHAN), Float32)
                        dt.fill(0.0)
                        for lh in cutlass.range_constexpr(HGW):
                            h = lh if cutlass.const_expr(HS == 1) else h_lo + lh
                            if lbo >> h & 1 != 0 and (
                                recs[lh][0] != Float32(0.0) or recs[lh][2] != Float32(0.0)
                            ):
                                rec = recs[lh]
                                s = svh[lh]
                                sc, gsg = gate_soft_both(s)
                                pi = cute.math.exp2(
                                    (x + cm_ti * sc - lnds[lh]) * Float32(LOG2E),
                                    approx=True,
                                    ftz=True,
                                )
                                eL = Float32(0.0)
                                for c in cutlass.range_constexpr(NCHAN):
                                    eL = eL + s_dd[lh * 20 + c, wi] * f[c]
                                cm_fl = Float32(0.0) if lnds[lh] < m else Float32(1.0)
                                tl = pi * (rec[2] * cm_fl + rec[0] * (eL - rec[1]))
                                tsum = tsum + tl
                                cv[lh] = tl * cm_ti * gsg
                                cm_ext = cm_ext + tl * sc
                                if cm_ti == cm_T:
                                    cm_ext = cm_ext + rec[2] * cxv[lh] * cm_rt
                                if want_geom != 0:
                                    pp = pi * rec[0]
                                    for c in cutlass.range_constexpr(NCHAN):
                                        dt[c] = dt[c] + pp * s_dd[lh * 20 + c, wi]
                        if want_params != 0:
                            dpa = dpa + tsum * edc
                            dpb = dpb + tsum * eda
                            dpc = dpc + tsum * edb
                            dpt = dpt + cm_tp * cm_ext
                        if want_geom != 0 and d > Float32(0.0):
                            coef = (tsum * -m * edd + cm_tp * cm_ext) * invd
                            mgx, mgy, mgz = mono_grad(dt, -rx, -ry, -rz, cb)
                            gx = coef * rx - mgx
                            gy = coef * ry - mgy
                            gz = coef * rz - mgz
                    ux = -rx * invd
                    uy = -ry * invd
                    uz = -rz * invd
                    Y = real_sh(ux, uy, uz)
                    for a in cutlass.range_constexpr(16):
                        gg[a] = Y[a]
                    if want_geom != 0:
                        G = real_sh_grad(ux, uy, uz)
                        gg[16] = G[6][0]
                        gg[17] = G[6][1]
                        gg[18] = G[6][2]
                        gg[19] = G[8][0]
                        gg[20] = G[9][0]
                        gg[21] = G[9][1]
                        gg[22] = G[11][0]
                        gg[23] = G[11][1]
                        gg[24] = G[11][2]
                        gg[25] = G[12][0]
                        gg[26] = G[12][1]
                        gg[27] = G[12][2]
                        gg[28] = G[13][0]
                        gg[29] = G[13][2]
                        gg[30] = G[14][0]
                        gg[34] = G[14][1]
                        gg[32] = G[15][1]
                        gg[31] = G[0][0]
                    for r in cutlass.range_constexpr(4):
                        z = (d - shw * Float32(0.5 + r)) * rsig
                        shv = cute.math.exp2(Float32(-0.5 * LOG2E) * z * z, approx=True, ftz=True)
                        gg[36 + r] = shv
                        gg[40 + r] = -shv * z * rsig
                if lane < BS:
                    cute.autovec_copy(
                        cv,
                        cute.make_tensor(
                            gptr(s_c, Int64((wi * BS + lane) * HGW4), Float32, 16),
                            cute.make_layout(HGW4),
                        ),
                    )
                    cute.autovec_copy(
                        gg,
                        cute.make_tensor(
                            gptr(s_g, Int64((wi * BS + lane) * LG_W), Float32, 16),
                            cute.make_layout(LG_W),
                        ),
                    )
                    s_j[lane, wi] = j if j >= 0 else Int32(0)
                act0 = Int32(0)
                act1 = Int32(0)
                for lh in cutlass.range_constexpr(HGW):
                    balc = cute.arch.vote_ballot_sync(cv[lh] != Float32(0.0))
                    if lane == 0:
                        s_hm[lh, wi] = balc
                    if balc & Int32(65535) != 0:
                        act0 = act0 | Int32(1 << lh)
                    if balc & Int32(-65536) != 0:
                        act1 = act1 | Int32(1 << lh)
                cute.arch.sync_warp()
                for sb in cutlass.range_constexpr(BS // 16):
                    tb = 16 * sb
                    act = act0
                    if cutlass.const_expr(sb == 1):
                        act = act1
                    if tb < nb:
                        jv = []
                        ph0 = []
                        ph1 = []
                        for tt in cutlass.range_constexpr(16):
                            t = tb + tt
                            jv.append(s_j[t, wi])
                            shv0 = s_g[36 + rshp, t, wi]
                            shv1 = s_g[38 + rshp, t, wi]
                            yv = s_g[a0p, t, wi]
                            ph0.append(shv0 * yv)
                            ph1.append(shv1 * yv)
                        gt0 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        gt1 = cute.make_rmem_tensor(cute.make_layout(16), Float32)
                        gt0.fill(0.0)
                        gt1.fill(0.0)
                        gsl = []
                        for u in cutlass.range_constexpr(4):
                            gsl.append(s_j[tb + 4 * u + (lane >> 3), wi])  # noqa: PERF401
                        gro = cute.make_rmem_tensor(cute.make_layout((8, 4)), BFloat16)
                        gro.fill(0.0)
                        if act & 1 != 0:
                            gkh0 = (
                                p64 * Int64(sgk_p)
                                + Int64(h_lo) * Int64(sgk_h)
                                + Int64(8 * (lane & 7))
                            )
                            for u in cutlass.range_constexpr(4):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(
                                            mGk, gkh0 + Int64(gsl[u]) * Int64(sgk_n), BFloat16, 16
                                        ),
                                        cute.make_layout(8),
                                    ),
                                    gro[None, u],
                                )
                        for h in cutlass.range(h_lo, h_hi):
                            lh = h if cutlass.const_expr(HS == 1) else h - h_lo
                            cute.arch.sync_warp()
                            for u in cutlass.range_constexpr(4):
                                cute.autovec_copy(
                                    gro[None, u],
                                    cute.make_tensor(
                                        gptr(
                                            s_gk,
                                            Int64(
                                                (wi * 16 + 4 * u + (lane >> 3)) * NB_
                                                + 8 * (lane & 7)
                                            ),
                                            BFloat16,
                                            16,
                                        ),
                                        cute.make_layout(8),
                                    ),
                                )
                            cute.arch.sync_warp()
                            if h + 1 < h_hi:
                                if act >> (lh + 1) & 1 != 0:
                                    gkhn = (
                                        p64 * Int64(sgk_p)
                                        + Int64(h + 1) * Int64(sgk_h)
                                        + Int64(8 * (lane & 7))
                                    )
                                    for u in cutlass.range_constexpr(4):
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(
                                                    mGk,
                                                    gkhn + Int64(gsl[u]) * Int64(sgk_n),
                                                    BFloat16,
                                                    16,
                                                ),
                                                cute.make_layout(8),
                                            ),
                                            gro[None, u],
                                        )
                            if act >> lh & 1 != 0:
                                gq0 = Float32(s_gq[lh * NB_ + lane, wi])
                                gq1 = Float32(s_gq[lh * NB_ + lane + 32, wi])
                                dq0 = Float32(0.0)
                                dq1 = Float32(0.0)
                                mk = s_hm[lh, wi] >> tb
                                for q4 in cutlass.range_constexpr(4):
                                    nib = (mk >> (4 * q4)) & 15
                                    if nib != 0:
                                        chs = []
                                        for t4 in cutlass.range_constexpr(4):
                                            chs.append(s_c[lh, tb + 4 * q4 + t4, wi])  # noqa: PERF401
                                        for t4 in cutlass.range_constexpr(4):
                                            tt = 4 * q4 + t4
                                            ch = chs[t4]
                                            gk0 = Float32(s_gk[lane, tt, wi])
                                            gk1 = Float32(s_gk[lane + 32, tt, wi])
                                            dq0 = dq0 + ch * gk0 * ph0[tt]
                                            dq1 = dq1 + ch * gk1 * ph1[tt]
                                            gt0[tt] = gt0[tt] + ch * gq0 * gk0
                                            gt1[tt] = gt1[tt] + ch * gq1 * gk1
                                        if nib == 15:
                                            for t4 in cutlass.range_constexpr(4):
                                                tt = 4 * q4 + t4
                                                ch = chs[t4]
                                                va = cute.make_rmem_tensor(
                                                    cute.make_layout(2), Float32
                                                )
                                                va[0] = ch * gq0 * ph0[tt]
                                                va[1] = ch * gq1 * ph1[tt]
                                                dkb = (p64 * N64 + Int64(jv[tt])) * Int64(
                                                    HL_ * NB_
                                                ) + Int64(h * NB_ + lane)
                                                for av in cutlass.range_constexpr(2):
                                                    cute.arch.atomic_add(
                                                        mDgk.iterator + dkb + Int64(32 * av), va[av]
                                                    )
                                        else:
                                            for t4 in cutlass.range_constexpr(4):
                                                tt = 4 * q4 + t4
                                                ch = chs[t4]
                                                if ch != Float32(0.0):
                                                    va = cute.make_rmem_tensor(
                                                        cute.make_layout(2), Float32
                                                    )
                                                    va[0] = ch * gq0 * ph0[tt]
                                                    va[1] = ch * gq1 * ph1[tt]
                                                    dkb = (p64 * N64 + Int64(jv[tt])) * Int64(
                                                        HL_ * NB_
                                                    ) + Int64(h * NB_ + lane)
                                                    for av in cutlass.range_constexpr(2):
                                                        cute.arch.atomic_add(
                                                            mDgk.iterator + dkb + Int64(32 * av),
                                                            va[av],
                                                        )
                                s_dgq[lh * NB_ + lane, wi] = s_dgq[lh * NB_ + lane, wi] + dq0
                                s_dgq[lh * NB_ + lane + 32, wi] = (
                                    s_dgq[lh * NB_ + lane + 32, wi] + dq1
                                )
                        if want_geom != 0:
                            ra = Float32(0.0)
                            rb_ = Float32(0.0)
                            if act != 0:
                                ra2, rb2 = lb_geo_reduce_lc(s_g, gt0, gt1, tb, wi, lane)
                                ra = ra2
                                rb_ = rb2
                            src = lane & 15
                            mm = cute.arch.shuffle_sync(ra, src)
                            wx = cute.arch.shuffle_sync(ra, src + 16)
                            wy = cute.arch.shuffle_sync(rb_, src)
                            wz = cute.arch.shuffle_sync(rb_, src + 16)
                            own = lane < 16
                            if cutlass.const_expr(sb == 1):
                                own = lane >= 16
                            if own and inb and d > Float32(0.0):
                                ux = -rx * invd
                                uy = -ry * invd
                                uz = -rz * invd
                                uw = ux * wx + uy * wy + uz * wz
                                gx = gx + (mm * rx - (wx - ux * uw)) * invd
                                gy = gy + (mm * ry - (wy - uy * uw)) * invd
                                gz = gz + (mm * rz - (wz - uz * uw)) * invd
                cute.arch.sync_warp()
                if inb:
                    off = base + Int64(lv)
                    do = off * Int64(3)
                    if gx != Float32(0.0):
                        cute.arch.atomic_add(mDnd.iterator + do, gx)
                    if gy != Float32(0.0):
                        cute.arch.atomic_add(mDnd.iterator + (do + Int64(1)), gy)
                    if gz != Float32(0.0):
                        cute.arch.atomic_add(mDnd.iterator + (do + Int64(2)), gz)
                cute.arch.sync_warp()
            cute.arch.sync_warp()
            if lbo != 0 and nin > BS * bp:
                for h in cutlass.range(h_lo, h_hi):
                    lh = h if cutlass.const_expr(HS == 1) else h - h_lo
                    v2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    v2[0] = s_dgq[lh * NB_ + 2 * lane, wi]
                    v2[1] = s_dgq[lh * NB_ + 2 * lane + 1, wi]
                    for av in cutlass.range_constexpr(2):
                        cute.arch.atomic_add(
                            mDgq.iterator
                            + (row * Int64(HL_) + Int64(h)) * Int64(NB_)
                            + Int64(2 * lane + av),
                            v2[av],
                        )
        if want_params != 0:
            dpa = warp_sum(dpa)
            dpb = warp_sum(dpb)
            dpc = warp_sum(dpc)
            dpt = warp_sum(dpt)
            if lane == 0:
                s_dp[0, wi] = dpa
                s_dp[1, wi] = dpb
                s_dp[2, wi] = dpc
                s_dp[3, wi] = dpt
        if want_params != 0:
            cute.arch.barrier()
            if tidx < 3:
                tot = Float32(0.0)
                tott = Float32(0.0)
                for w in cutlass.range_constexpr(GW):
                    tot = tot + s_dp[tidx, w]
                    tott = tott + s_dp[3, w]
                tot = tot * -m
                if tidx == 0:
                    tot = tot - tott
                cute.arch.atomic_add(mDpar.iterator + (p64 * Int64(6) + Int64(tidx)), tot)
    else:
        i = (bx - NRB * NBP * HS) * GW + wi
        if i < N:
            if i < NR:
                row = p64 * NR64 + Int64(i)
                hbits = ld(mThb, row)
                for hg in cutlass.range_constexpr(H_ // 8):
                    vq = cute.make_rmem_tensor(cute.make_layout((4, 8)), Float32)
                    vq.fill(0.0)
                    for hh in cutlass.range_constexpr(8):
                        h = 8 * hg + hh
                        if hbits >> h & 1 != 0:
                            qoff = ((p64 * Int64(H_) + Int64(h)) * NR64 + Int64(i)) * Int64(
                                DH_
                            ) + Int64(4 * lane)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mDqw, qoff, Float32, 16), cute.make_layout(4)
                                ),
                                vq[None, hh],
                            )
                    for hh in cutlass.range_constexpr(8):
                        h = 8 * hg + hh
                        b4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        b4.store(vq[None, hh].load().to(BFloat16))
                        cute.autovec_copy(
                            b4,
                            cute.make_tensor(
                                gptr(
                                    mDq,
                                    p64 * Int64(sdq_p)
                                    + Int64(h) * Int64(sdq_h)
                                    + Int64(i) * Int64(sdq_n)
                                    + Int64(4 * lane),
                                    BFloat16,
                                    8,
                                ),
                                cute.make_layout(4),
                            ),
                        )
            if QS > 1:
                for hg in cutlass.range_constexpr(H_ // 4):
                    kw = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                    vw = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                    for hh in cutlass.range_constexpr(4):
                        h = 4 * hg + hh
                        woff = ((p64 * Int64(H_) + Int64(h)) * N64 + Int64(i)) * Int64(DH_) + Int64(
                            4 * lane
                        )
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mDkw, woff, Float32, 16), cute.make_layout(4)),
                            kw[None, hh],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mDvw, woff, Float32, 16), cute.make_layout(4)),
                            vw[None, hh],
                        )
                    sstride = Int64(P) * Int64(H_) * N64 * Int64(DH_)
                    for qq in cutlass.range_constexpr(1, QS):
                        kx = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                        vx = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
                        for hh in cutlass.range_constexpr(4):
                            h = 4 * hg + hh
                            woff = (
                                ((p64 * Int64(H_) + Int64(h)) * N64 + Int64(i)) * Int64(DH_)
                                + Int64(4 * lane)
                                + Int64(qq) * sstride
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mDkw, woff, Float32, 16), cute.make_layout(4)
                                ),
                                kx[None, hh],
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mDvw, woff, Float32, 16), cute.make_layout(4)
                                ),
                                vx[None, hh],
                            )
                        kw.store(kw.load() + kx.load())
                        vw.store(vw.load() + vx.load())
                    for hh in cutlass.range_constexpr(4):
                        h = 4 * hg + hh
                        bk4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        bv4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        bk4.store(kw[None, hh].load().to(BFloat16))
                        bv4.store(vw[None, hh].load().to(BFloat16))
                        cute.autovec_copy(
                            bk4,
                            cute.make_tensor(
                                gptr(
                                    mDk,
                                    p64 * Int64(sdk_p)
                                    + Int64(h) * Int64(sdk_h)
                                    + Int64(i) * Int64(sdk_n)
                                    + Int64(4 * lane),
                                    BFloat16,
                                    8,
                                ),
                                cute.make_layout(4),
                            ),
                        )
                        cute.autovec_copy(
                            bv4,
                            cute.make_tensor(
                                gptr(
                                    mDv,
                                    p64 * Int64(sdv_p)
                                    + Int64(h) * Int64(sdv_h)
                                    + Int64(i) * Int64(sdv_n)
                                    + Int64(4 * lane),
                                    BFloat16,
                                    8,
                                ),
                                cute.make_layout(4),
                            ),
                        )
            if lane < 3:
                po = (p64 * N64 + Int64(i)) * Int64(3) + Int64(lane)
                pg = ld(mDpos, po)
                st(mDposOut, po, ld(mDposAcc, po) + pg if pg != Float32(0.0) else ld(mDposAcc, po))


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
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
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
    mDnd: cute.Tensor,
    mDndAcc: cute.Tensor,
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    mBm: cute.Tensor,
    mThb: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mNpair: cute.Tensor,
    mNin: cute.Tensor,
    mPcol: cute.Tensor,
    mSw: cute.Tensor,
    mRecA: cute.Tensor,
    mRecL: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPst: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mSlotK: cute.Tensor,
    P: Int32,
    N: Int32,
    NR: Int32,
    row0: Int32,
    KCAP: Int32,
    scale: Float32,
    lc: Float32,
    cb: Float32,
    want_geom: cutlass.Constexpr[int],
    want_params: cutlass.Constexpr[int],
    QS: cutlass.Constexpr[int],
    W: Int32,
    C: Int32,
    NBP: Int32,
    LBS_BS: cutlass.Constexpr[int],
    LHS: cutlass.Constexpr[int],
    GSPLIT: cutlass.Constexpr[int],
    PACK_ROWS: cutlass.Constexpr[int],
    sq_p: _Stride,
    sq_h: _Stride,
    sq_n: _Stride,
    sk_p: _Stride,
    sk_h: _Stride,
    sk_n: _Stride,
    sv_p: _Stride,
    sv_h: _Stride,
    sv_n: _Stride,
    sgo_p: _Stride,
    sgo_n: _Stride,
    sgo_h: _Stride,
    sgq_p: _Stride,
    sgq_n: _Stride,
    sgq_h: _Stride,
    sgk_p: _Stride,
    sgk_n: _Stride,
    sgk_h: _Stride,
    sdq_p: _Stride,
    sdq_h: _Stride,
    sdq_n: _Stride,
    sdk_p: _Stride,
    sdk_h: _Stride,
    sdk_n: _Stride,
    sdv_p: _Stride,
    sdv_h: _Stride,
    sdv_n: _Stride,
    stream: cuda.CUstream,
):
    T = cute.ceil_div(NR, TILE)
    TK = cute.ceil_div(N, TILE)
    NWT = cute.ceil_div(T, 32)
    _T2 = cute.ceil_div(N, 128)
    _nA = cute.ceil_div(P * T, NTHR // 32)
    _nB = Int32(0)
    _nC = cutlass.max(Int32(1), cutlass.min(Int32(1024), P * (N - NR) * (H_ if QS > 1 else 1)))
    ngb = cute.ceil_div(NR, GW)
    ncb = cute.ceil_div(N, GW)
    if cutlass.const_expr(GSPLIT > 1 and GATE_MINB2 > 1):
        k_gate(
            mDnd,
            mDndAcc,
            mK,
            mQ,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mAmask,
            mSid,
            mPar,
            mHm,
            mO,
            mLse,
            mGo,
            mDD,
            mBm,
            mThb,
            mDpar,
            mDelta,
            mDqw,
            mNpair,
            mNin,
            mNrun,
            mRun,
            mPcol,
            mSw,
            mRecA,
            mRecL,
            mPst,
            mDgq,
            mDgk,
            mDpos,
            mDkw,
            mDvw,
            mSlotK,
            QS,
            GSPLIT,
            N,
            P,
            NR,
            row0,
            T,
            NWT,
            KCAP,
            C,
            scale,
            lc,
            cb,
            sq_p,
            sq_h,
            sq_n,
            sk_p,
            sk_h,
            sk_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
        ).launch(
            grid=(NR, P, 1),
            block=(32 * GSPLIT * GH, 1, 1),
            stream=stream,
            min_blocks_per_mp=GATE_MINB2,
        )
    elif cutlass.const_expr(GSPLIT > 1):
        k_gate(
            mDnd,
            mDndAcc,
            mK,
            mQ,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mAmask,
            mSid,
            mPar,
            mHm,
            mO,
            mLse,
            mGo,
            mDD,
            mBm,
            mThb,
            mDpar,
            mDelta,
            mDqw,
            mNpair,
            mNin,
            mNrun,
            mRun,
            mPcol,
            mSw,
            mRecA,
            mRecL,
            mPst,
            mDgq,
            mDgk,
            mDpos,
            mDkw,
            mDvw,
            mSlotK,
            QS,
            GSPLIT,
            N,
            P,
            NR,
            row0,
            T,
            NWT,
            KCAP,
            C,
            scale,
            lc,
            cb,
            sq_p,
            sq_h,
            sq_n,
            sk_p,
            sk_h,
            sk_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
        ).launch(grid=(NR, P, 1), block=(32 * GSPLIT * GH, 1, 1), stream=stream)
    elif cutlass.const_expr(GH == 4 or ((GH == 6 or GH == 2) and _GATE_BOUND)):
        k_gate(
            mDnd,
            mDndAcc,
            mK,
            mQ,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mAmask,
            mSid,
            mPar,
            mHm,
            mO,
            mLse,
            mGo,
            mDD,
            mBm,
            mThb,
            mDpar,
            mDelta,
            mDqw,
            mNpair,
            mNin,
            mNrun,
            mRun,
            mPcol,
            mSw,
            mRecA,
            mRecL,
            mPst,
            mDgq,
            mDgk,
            mDpos,
            mDkw,
            mDvw,
            mSlotK,
            QS,
            GSPLIT,
            N,
            P,
            NR,
            row0,
            T,
            NWT,
            KCAP,
            C,
            scale,
            lc,
            cb,
            sq_p,
            sq_h,
            sq_n,
            sk_p,
            sk_h,
            sk_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
        ).launch(grid=(NR, P, 1), block=(32 * GH, 1, 1), stream=stream, min_blocks_per_mp=GATE_MINB)
    else:
        k_gate(
            mDnd,
            mDndAcc,
            mK,
            mQ,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mAmask,
            mSid,
            mPar,
            mHm,
            mO,
            mLse,
            mGo,
            mDD,
            mBm,
            mThb,
            mDpar,
            mDelta,
            mDqw,
            mNpair,
            mNin,
            mNrun,
            mRun,
            mPcol,
            mSw,
            mRecA,
            mRecL,
            mPst,
            mDgq,
            mDgk,
            mDpos,
            mDkw,
            mDvw,
            mSlotK,
            QS,
            GSPLIT,
            N,
            P,
            NR,
            row0,
            T,
            NWT,
            KCAP,
            C,
            scale,
            lc,
            cb,
            sq_p,
            sq_h,
            sq_n,
            sk_p,
            sk_h,
            sk_n,
            sgo_p,
            sgo_n,
            sgo_h,
            sgq_p,
            sgq_n,
            sgq_h,
            sgk_p,
            sgk_n,
            sgk_h,
        ).launch(grid=(NR, P, 1), block=(32 * GH, 1, 1), stream=stream)
    if cutlass.const_expr(NTHR == 128):
        tiled_mma_sdp = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (2, 2, 1),
            permutation_mnk=(32, 32, 16),
        )
        tiled_mma_dkv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (1, 4, 1),
            permutation_mnk=(16, 64, 16),
        )
        tiled_mma_dq = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (1, 4, 1),
            permutation_mnk=(16, 64, 16),
        )
    else:
        tiled_mma_sdp = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (2, 4, 1),
            permutation_mnk=(32, 32, 16),
        )
        tiled_mma_dkv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (2, 4, 1),
            permutation_mnk=(32, 64, 16),
        )
        tiled_mma_dq = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (2, 4, 1),
            permutation_mnk=(32, 64, 16),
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
        mPos,
        mPar,
        mBm,
        mThb,
        mNpair,
        mNrun,
        mRun,
        mPcol,
        mRecA,
        mDqw,
        mRowptr,
        mCols,
        mDpar,
        mDpos,
        mDk,
        mDv,
        mDkw,
        mDvw,
        QS,
        PACK_ROWS,
        N,
        NR,
        row0,
        W,
        T,
        NWT,
        KCAP,
        scale,
        want_geom,
        want_params,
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
        tiled_mma_sdp,
        tiled_mma_dkv,
        tiled_mma_dq,
        gmem_copy,
    ).launch(grid=(TK * QS, H_, P), block=(NTHR, 1, 1), stream=stream, min_blocks_per_mp=ATTN_MINB)
    k_lbwd(
        mDisp,
        mDist,
        mCol,
        mGq,
        mGk,
        mAmask,
        mSid,
        mPar,
        mThb,
        mDD,
        mNin,
        mSw,
        mRecA,
        mRecL,
        mDgq,
        mDgk,
        mDpar,
        mDnd,
        mDndAcc,
        mDqw,
        mDq,
        mDkw,
        mDvw,
        mDk,
        mDv,
        QS,
        mDpos,
        mDposAcc,
        mDposOut,
        mSlotK,
        N,
        P,
        NR,
        row0,
        KCAP,
        C,
        lc,
        cb,
        want_geom,
        want_params,
        ngb,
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
        NBP,
        LBS_BS,
        LHS,
    ).launch(grid=(NBP * LHS * ngb + ncb, P, 1), block=(32 * GW, 1, 1), stream=stream)


_COMPILED = {}
_NT = 46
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
    Int32,
    Int32,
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
    Float32,
    Float32,
    Float32,
    Int32,
    Int64,
    Float32,
    Float32,
    Int32,
    Int32,
    Int32,
    Float32,
    Float32,
    Float32,
    Int32,
    Int32,
    Int32,
    Float32,
    Float32,
    Int32,
]
_ALIGN16 = frozenset(
    (0, 1, 2, 6, 7, 15, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 31, 32, 33, 37, 38, 43, 44)
)
_NSTRIDES = 27


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _get_compiled(bs=1, wg=1, wp=1, qs=1, lbs_bs=32, gsplit=1, pack_rows=1):
    key = (bs, wg, wp, qs, lbs_bs, gsplit, pack_rows)
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, 16 if i in _ALIGN16 else 4) for i, d in enumerate(_DTS)]
        fn = cute.compile(
            host,
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            Float32(1.0),
            Float32(6.0),
            Float32(1.0),
            int(wg),
            int(wp),
            int(qs),
            Int32(4),
            Int32(32),
            Int32(1),
            int(lbs_bs),
            int(bs),
            int(gsplit),
            int(pack_rows),
            *[_Stride(8)] * _NSTRIDES,
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


_MAX_FLAT_EXTENT = (1 << 31) - 1
_SMS = {}


def _sm_count(dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SMS.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _SMS[idx] = n
    return n


def _flat_view(t):
    return t.as_strided((min(t.numel(), _MAX_FLAT_EXTENT),), (1,))


def _contig(name, t):
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return _flat_view(t)


def _strided(name, t, dtype):
    if t.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    st_ = t.stride()
    if st_[-1] != 1:
        raise ValueError(f"{name}: the last dim must be unit-stride")
    if any(s_ % 8 != 0 or s_ < 0 for s_ in st_[:-1]):
        raise ValueError(f"{name}: strides must be non-negative multiples of 8 elements")
    if t.data_ptr() & 15:
        raise ValueError(f"{name} must be 16-byte aligned")
    span = 1 + sum(((sz - 1) * s_ for sz, s_ in zip(t.shape, st_))) if t.numel() else 1
    return (t.as_strided((min(span, _MAX_FLAT_EXTENT),), (1,)), st_[:-1])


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
    row0=0,
    qs_force=0,
):
    P, H, NR, Dh = q.shape
    N = k.shape[2]
    row0 = int(row0)
    if NR < 1 or row0 < 0 or row0 + NR > N or row0 % 128:
        raise ValueError("row slice must lie within columns, with row0 a multiple of 128")
    if H != H_ or Dh != DH_ or gq.shape[2] != HL_ or (gq.shape[3] != NB_) or (dD.shape[3] != CD_):
        raise ValueError("fixed-axis shape mismatch")
    if P == 0 or N == 0:
        return
    dev = q.device
    bf = torch.bfloat16
    fq, (sq_p, sq_h, sq_n) = _strided("q", q, bf)
    fk, (sk_p, sk_h, sk_n) = _strided("k", k, bf)
    fv, (sv_p, sv_h, sv_n) = _strided("v", v, bf)
    fgo, (sgo_p, sgo_n, sgo_h) = _strided("go", go, bf)
    fgq, (sgq_p, sgq_n, sgq_h) = _strided("gq", gq, bf)
    fgk, (sgk_p, sgk_n, sgk_h) = _strided("gk", gk, bf)
    fdq, (sdq_p, sdq_h, sdq_n) = _strided("dq", dq, bf)
    fdk, (sdk_p, sdk_h, sdk_n) = _strided("dk", dk, bf)
    fdv, (sdv_p, sdv_h, sdv_n) = _strided("dv", dv, bf)
    T = (NR + TILE - 1) // TILE
    _NWT = (T + 31) // 32
    C = nbr_dist.shape[2]
    if C < 1 or C % 32:
        raise ValueError("slot capacity C must be a positive multiple of 32")
    KCAP = min(C, N)
    i32, f32 = (torch.int32, torch.float32)
    bm = torch.empty(P * 34 * NR, dtype=i32, device=dev)
    thb = torch.empty(P * NR, dtype=torch.int64, device=dev)
    delta = torch.empty(P * H_ * NR, dtype=f32, device=dev)
    dqw = torch.empty(P * H_ * NR * DH_, dtype=f32, device=dev)
    npair = torch.empty(P * NR, dtype=i32, device=dev)
    nin = torch.empty(P * NR, dtype=i32, device=dev)
    pcol = torch.empty(P * NR * KCAP, dtype=i32, device=dev)
    sw = torch.empty(P * NR * C * SWW, dtype=f32, device=dev)
    pst = torch.empty(P * NR * (KCAP + 1), dtype=i32, device=dev)
    slotk = torch.empty(3 * P * NR * C + P * NR, dtype=i32, device=dev)
    reca = torch.empty((5 * HL_ + 2) * P * NR * KCAP, dtype=f32, device=dev)
    recl = torch.empty(4, dtype=f32, device=dev)
    nrun = torch.empty(P * NR, dtype=i32, device=dev)
    runt = torch.empty(P * NR * RT, dtype=i32, device=dev)
    TKh = (N + TILE - 1) // TILE
    units = P * H_ * TKh
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    qs = 1 if units >= 2 * sm_count else min(T, 4, max(1, (2 * sm_count + units // 2) // units))
    if P == 1 and not _PHASE16 and units < 2 * sm_count:
        slots = 2 * sm_count

        def _qcost(s_):
            return ((units * s_ + slots - 1) // slots) * ((T + s_ - 1) // s_)

        for s_ in range(1, min(T, 4) + 1):
            if _qcost(s_) < _qcost(qs):
                qs = s_
    if qs_force > 0:
        qs = max(1, min(T, qs_force))
    wsz = qs * P * H_ * N * DH_ if qs > 1 else 4
    dkw = torch.empty(wsz, dtype=f32, device=dev)
    dvw = torch.empty(wsz, dtype=f32, device=dev)
    if (
        d_nbr_disp.data_ptr() & 15
        or dgq.data_ptr() & 15
        or dgk.data_ptr() & 15
        or o32.data_ptr() & 15
        or dD.data_ptr() & 15
    ):
        raise ValueError("d_nbr_disp / dgq / dgk / o32 / dD must be 16-byte aligned")
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    c = _contig
    fv_ = _flat_view
    lbs_bs = LB_BS_SMALL if P * NR <= 384 else 32
    row_blocks = P * ((NR + GW_H - 1) // GW_H)
    nbp_limit = 8 if row_blocks < 128 else (4 if C > 192 else 2)
    nbp = max(1, min(LB_NBP_MAX, (C + 31) // 32, nbp_limit))
    hs_cap = 4 * _sm_count(dev)
    lhs = 1
    for hs_ in (4, 2):
        if HL_ % hs_ == 0 and row_blocks * nbp * hs_ <= hs_cap:
            lhs = hs_
            break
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
        c("tile_rowptr", tile_rowptr),
        c("tile_cols", tile_cols),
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
        fv_(bm),
        fv_(thb),
        fv_(delta),
        fv_(dqw),
        fv_(npair),
        fv_(nin),
        fv_(pcol),
        fv_(sw),
        fv_(reca),
        fv_(recl),
        fv_(nrun),
        fv_(runt),
        fv_(pst),
        fv_(dkw),
        fv_(dvw),
        fv_(slotk),
        int(P),
        int(N),
        int(NR),
        int(row0),
        int(KCAP),
        float(scale),
        float(list_cutoff),
        float(dv_cubic_scale),
        int(tile_cols.shape[-1]),
        int(C),
        nbp,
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
    split_grid = 4 * P * NR <= 5 * GATE_MINB2 * _sm_count(dev)
    gsplit = 2 if split_grid and (HL_ != 4 or P * NR <= 384) else 1
    pack_rows = int(_PHASE16 and T > qs)
    _get_compiled(lhs, int(want_geom != 0), int(want_params != 0), qs, lbs_bs, gsplit, pack_rows)(
        *args
    )
