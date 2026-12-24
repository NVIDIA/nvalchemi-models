# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib as _vh_hashlib
import importlib.util as _vh_ilu
import os as _vh_os
import sys as _vh_sys
import threading as _vh_threading
from typing import Optional  # noqa: F401

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int16, Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warp, warpgroup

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

DH_ = 128
CSB_ = 8192
CD_ = 24
NB_ = 64
NCHAN = 19
HARD = -10000.0
CLAMP = 10.0
RAD_CLAMP_SOFT_KNEE = 9.0
_GC_A = 9.0
_GC_W = 1.0
_GC_K = -2.0 * 1.4426950408889634 / _GC_W


@cute.jit
def gate_soft(x):
    ax = cute.arch.fmax(x, -x)
    ys = x
    if ax > Float32(_GC_A):
        e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
        y = Float32(_GC_A) + Float32(_GC_W) * ((Float32(1.0) - e) / (Float32(1.0) + e))
        ys = y if x >= Float32(0.0) else -y
    return ys


@cute.jit
def gate_soft_grad(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
    ep = Float32(1.0) + e
    g = Float32(4.0) * e / (ep * ep)
    return Float32(1.0) if ax <= Float32(_GC_A) else g


@cute.jit
def gate_soft_pair(x):
    ax = cute.arch.fmax(x, -x)
    ys = x
    g = Float32(1.0)
    if ax > Float32(_GC_A):
        e = cute.math.exp2((ax - Float32(_GC_A)) * Float32(_GC_K))
        ep = Float32(1.0) + e
        r = cute.math.rcp(ep)
        y = Float32(_GC_A) + Float32(_GC_W) * ((Float32(1.0) - e) * r)
        ys = y if x >= Float32(0.0) else -y
        g = Float32(4.0) * e * (r * r)
    return (ys, g)


@cute.jit
def gate_soft_grad2(x):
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
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
TILE = 64
P1_TILE_M = 64
P1_QUERY_SUBTILES = TILE // P1_TILE_M
P1_TILE_N = 32
P1_KEY_GROUP_MAX = 32
DENSE_TILE_M = 64
DENSE_QUERY_M = P1_TILE_M
DENSE_QUERY_SUBTILES = DENSE_TILE_M // DENSE_QUERY_M
DENSE_TILE_N = P1_TILE_N
DENSE_PIDX_RS = DENSE_TILE_N + 1
DENSE_QUERY_PARTS = 4
DENSE_AABB_MIN_QUERY_TILES = 4
P1_PIDX_RS = P1_TILE_N + 1
NTHR = 256
SWW = 4 * ((HL_ + 1 + 3) // 4)
RT = 16
NEG = -1e30
CV_W = 16
CV_S = 20


def _vh_bit32(b):
    return 1 << b if b < 31 else -(1 << 31)


if not (SWW >= HL_ + 4 and SWW % 4 == 0):
    raise AssertionError(
        "varhead: SWW must hold s_L[0..HL_-1] + x_L + raw slot + pair index + env derivative, 16-byte rows"
    )
if not (HL_ <= CV_W):
    raise AssertionError("varhead: lbwd coefficient row cv / s_c holds at most CV_W list heads")
if not (H_ <= 32):
    raise AssertionError(
        "varhead: head-mask ballots (lane = head) and the Int32 tile head bitmap need H <= 32"
    )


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
def cutoff_recip(mPar: cute.Tensor):
    delta = Float32(_CM_DELTA_CONST)
    if cute.size(mPar) > CM_DELTA_IDX:
        delta = ld(mPar, Int64(CM_DELTA_IDX))
    return Float32(1.0) / delta


@cute.jit
def env_full(d: Float32, c: Float32, a: Float32, b: Float32):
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
def env_d2(d2: Float32, rc: Float32, l2rc: Float32, a: Float32, b: Float32):
    d2z = d2 > Float32(1e-12)
    inside = d2 * (rc * rc) < Float32(1.0)
    d2s = d2 if d2z else Float32(1.0)
    l2d = cute.math.log2(d2s, approx=True) + Float32(1e-6)
    l2x = Float32(0.5) * l2d + l2rc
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
def cut_taper(d, c, rdl):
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
    t, tp = cut_taper(d2 * rd, c1, rdl)
    cx, cxd = cut_cap(s * scale)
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
    P: Int32,
    N: cutlass.Constexpr[int],
    NR: cutlass.Constexpr[int],
    QT: cutlass.Constexpr[int],
    KT: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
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
        u = bx * 8 + wi
        if u < P * QT:
            p = u // QT
            t = u - p * QT
            bits = Int32(0)
            for rr in cutlass.range_constexpr(2):
                i = t * TILE + rr * 32 + lane
                if i < NR:
                    rb = (Int64(p) * NR64 + Int64(i)) * Int64(H_)
                    for h in cutlass.range_constexpr(H_):
                        if ld(mHm, rb + Int64(h)) != Float32(0.0):
                            bits = bits | Int32(_vh_bit32(h))
            for o in cutlass.range_constexpr(5):
                bits = bits | cute.arch.shuffle_sync_bfly(bits, 1 << o)
            if lane == 0:
                st(mThb, Int64(u), bits)
    elif bx < nA + nB:
        u = (bx - nA) * NTHR + tidx
        TR = (NR + 127) // 128
        if u < P * KT * NWT:
            p = u // (KT * NWT)
            rem = u - p * (KT * NWT)
            kt = rem // NWT
            w = rem - kt * NWT
            p64 = Int64(p)
            bkey = kt >> 1
            word = Int32(0)
            for a in cutlass.range(TR):
                e0 = ld(mRowptr, p64 * Int64(TR + 1) + Int64(a))
                e1 = ld(mRowptr, p64 * Int64(TR + 1) + Int64(a + 1))
                for e in cutlass.range(e0, e1):
                    b = ld(mCols, p64 * Int64(W) + Int64(e))
                    if b == bkey:
                        for qq in cutlass.range_constexpr(2):
                            qt = 2 * a + qq
                            if qt < QT and qt >> 5 == w:
                                word = word | Int32(1) << (qt & 31)
            st(
                mBm,
                ((p64 * Int64(2) + Int64(1)) * Int64(KT) + Int64(kt)) * Int64(NWT) + Int64(w),
                word,
            )
            st(mBm, (p64 * Int64(2) * Int64(KT) + Int64(kt)) * Int64(NWT) + Int64(w), Int32(0))
    else:
        g = (bx - nA - nB) * NTHR + tidx
        gs = nC * NTHR
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        nz4 = Int64(P) * N64 * Int64(HL_ * NB_ // 4)
        q = Int64(g)
        while q < nz4:
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDgk, q * Int64(4), Float32, 16), cute.make_layout(4))
            )
            q = q + Int64(gs)
        nzq4 = Int64(P) * NR64 * Int64(HL_ * NB_ // 4)
        q1 = Int64(g)
        while q1 < nzq4:
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDgq, q1 * Int64(4), Float32, 16), cute.make_layout(4))
            )
            q1 = q1 + Int64(gs)
        q2 = Int64(g)
        npz = Int64(P) * N64 * Int64(3)
        while q2 < npz:
            st(mDpos, q2, Float32(0.0))
            q2 = q2 + Int64(gs)
        nkv4 = Int64(P) * N64 * Int64(H_ * DH_ // 4)
        q3 = Int64(g)
        while q3 < nkv4:
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDkw, q3 * Int64(4), Float32, 16), cute.make_layout(4))
            )
            cute.autovec_copy(
                z4, cute.make_tensor(gptr(mDvw, q3 * Int64(4), Float32, 16), cute.make_layout(4))
            )
            q3 = q3 + Int64(gs)
        if g < P * 6:
            st(mDpar, Int64(g), Float32(0.0))


GW = 4
ATTN_QS_SMALL = 2
ATTN_QS = 3
LB_BS_SMALL = 12
LB_BS_LATENCY = 8
LB_BS_WIDE = 32
LB_WIDE_MIN_CAP = 256
LB_NBP = 4
ATTN_MMA_SINGLE = True
SCAT_PF = TILE // 8
LB_NBP_SMALL = 4
LB_NBP_BS8 = 16
LB_NBP_SINGLE = 8
LB_NBP_FULL = 1
LB_SMALL_ROWS = 128
LB_DBUF = HL_ == 12
CVG = 8
GH = HL_ // 2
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


@cute.jit
def treduce16(vals, lane):
    cur = vals
    for st_ in cutlass.range_constexpr(4):
        off = 8 >> st_
        half = len(cur) // 2
        up = lane & off != 0
        nxt = []
        for ii in cutlass.range_constexpr(half):
            keep = cur[ii + half] if up else cur[ii]
            send = cur[ii] if up else cur[ii + half]
            nxt.append(keep + cute.arch.shuffle_sync_bfly(send, off))
        cur = nxt
    return cur[0]


@cute.jit
def treduce8(vals, lane):
    cur = vals
    for st_ in cutlass.range_constexpr(3):
        off = 4 >> st_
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
GWS = 2
NWG = GH * GWS
GT = 32 * NWG
SCAP = min(192, CSB_)
GATE_GWS2_HL = 4
GATE_FUSE_INIT = True
GATE_MINB = 3
GATE_MINB_WIDE = 3
GATE_WIDE_THREADS = 192
GATE_INIT_LAST = HL_ <= 4
SR = HL_ + 5
if not (2 * NWG == H_ and GT % 64 == 0 and SR % 2 == 1):
    raise AssertionError()


@cute.kernel
def k_gate(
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
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mNpair: cute.Tensor,
    mNin: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mSw: cute.Tensor,
    mRecA: cute.Tensor,
    mDnd: cute.Tensor,
    mDndAcc: cute.Tensor,
    mSlotK: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mDpos: cute.Tensor,
    mDpar: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mThb: cute.Tensor,
    W: Int32,
    N: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
    KCAP: Int32,
    CS: Int32,
    NC: cutlass.Constexpr[int],
    R0: Int32,
    scale: Float32,
    lc: Float32,
    cb: Float32,
    sq_p: cutlass.Constexpr[int],
    sq_h: cutlass.Constexpr[int],
    sq_n: Int32,
    sk_p: cutlass.Constexpr[int],
    sk_h: cutlass.Constexpr[int],
    sk_n: Int32,
    sgo_p: cutlass.Constexpr[int],
    sgo_n: Int32,
    sgo_h: cutlass.Constexpr[int],
    sgq_p: cutlass.Constexpr[int],
    sgq_n: Int32,
    sgq_h: cutlass.Constexpr[int],
    sgk_p: cutlass.Constexpr[int],
    sgk_n: Int32,
    sgk_h: cutlass.Constexpr[int],
    fuse_init: cutlass.Constexpr[bool],
    gws: cutlass.Constexpr[int],
    single_pack: cutlass.Constexpr[bool],
    hsplit: cutlass.Constexpr[bool] = False,
    trim_single: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(not single_pack):
        cute.arch.griddepcontrol_launch_dependents()
    NWG_ = GH * gws
    GT_ = 32 * NWG_
    GHC = GH // 2 if hsplit else GH
    GWE = 2 * gws if hsplit else gws
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    tidx, _, _ = cute.arch.thread_idx()
    gate_bx, p, _ = cute.arch.block_idx()
    i = gate_bx >> 1 if (hsplit or not fuse_init) else gate_bx
    hs = gate_bx & 1 if hsplit else 0
    own0 = hs == 0
    p64 = Int64(p)
    N64 = Int64(N)
    row = p64 * N64 + Int64(i)
    if cutlass.const_expr(not GATE_INIT_LAST or single_pack) and (
        (hsplit and gate_bx & 1 == 0) or (not hsplit and (fuse_init or gate_bx & 1 != 0))
    ):
        if i % TILE == 0 and wi == 0:
            head_qt = i // TILE
            head_bits = Int32(0)
            for head_rr in cutlass.range_constexpr(2):
                head_ir = i + head_rr * 32 + lane
                if head_ir < N:
                    head_rb = (p64 * N64 + Int64(head_ir)) * Int64(H_)
                    for head_h in cutlass.range_constexpr(H_):
                        if ld(mHm, head_rb + Int64(head_h)) != Float32(0.0):
                            head_bits = head_bits | Int32(_vh_bit32(head_h))
            for head_o in cutlass.range_constexpr(5):
                head_bits = head_bits | cute.arch.shuffle_sync_bfly(head_bits, 1 << head_o)
            if lane == 0:
                st(mThb, p64 * Int64((N + TILE - 1) // TILE) + Int64(head_qt), head_bits)
        init_zero4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        init_zero4.fill(0.0)
        init_nd = row * Int64(3 * CS)
        for init_e in cutlass.range(4 * tidx, 3 * CS, 4 * GT_):
            init_a4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            cute.autovec_copy(
                cute.make_tensor(
                    gptr(mDndAcc, init_nd + Int64(init_e), Float32, 16), cute.make_layout(4)
                ),
                init_a4,
            )
            cute.autovec_copy(
                init_a4,
                cute.make_tensor(
                    gptr(mDnd, init_nd + Int64(init_e), Float32, 16), cute.make_layout(4)
                ),
            )
        for init_e in cutlass.range_constexpr((HL_ * NB_ + GT_ * 4 - 1) // (GT_ * 4)):
            init_z = (tidx + init_e * GT_) * 4
            if init_z < HL_ * NB_:
                cute.autovec_copy(
                    init_zero4,
                    cute.make_tensor(
                        gptr(mDgq, row * Int64(HL_ * NB_) + Int64(init_z), Float32, 16),
                        cute.make_layout(4),
                    ),
                )
        init_dense = ld(mRowptr, p64 * Int64((N + 127) // 128 + 1) + Int64((N + 127) // 128)) != ld(
            mRowptr, p64 * Int64((N + 127) // 128 + 1)
        )
        for init_ci in cutlass.range(i, NC, N):
            init_col = p64 * Int64(NC) + Int64(init_ci)
            for init_e in cutlass.range_constexpr((HL_ * NB_ + GT_ * 4 - 1) // (GT_ * 4)):
                init_z = (tidx + init_e * GT_) * 4
                if init_z < HL_ * NB_:
                    cute.autovec_copy(
                        init_zero4,
                        cute.make_tensor(
                            gptr(mDgk, init_col * Int64(HL_ * NB_) + Int64(init_z), Float32, 16),
                            cute.make_layout(4),
                        ),
                    )
            if (single_pack and N > P1_TILE_M) or (not single_pack and N > TILE):
                for init_e in cutlass.range_constexpr((H_ * DH_ + GT_ * 4 - 1) // (GT_ * 4)):
                    init_z = (tidx + init_e * GT_) * 4
                    if init_z < H_ * DH_ and (init_z < HL_ * DH_ or init_dense):
                        init_h = init_z // DH_
                        init_d = init_z % DH_
                        init_off = (
                            (p64 * Int64(H_) + Int64(init_h)) * Int64(NC) + Int64(init_ci)
                        ) * Int64(DH_) + Int64(init_d)
                        cute.autovec_copy(
                            init_zero4,
                            cute.make_tensor(
                                gptr(mDkw, init_off, Float32, 16), cute.make_layout(4)
                            ),
                        )
                        cute.autovec_copy(
                            init_zero4,
                            cute.make_tensor(
                                gptr(mDvw, init_off, Float32, 16), cute.make_layout(4)
                            ),
                        )
            if tidx < 3:
                st(mDpos, init_col * Int64(3) + Int64(tidx), Float32(0.0))
        if i == 0 and tidx < 6:
            st(mDpar, p64 * Int64(6) + Int64(tidx), Float32(0.0))
        init_ub = i * (GT_) + tidx
        init_step = N * (GT_)
        init_TR = (N + 127) // 128
        init_QT = (N + TILE - 1) // TILE
        while init_ub < T * NWT:
            init_kt = init_ub // NWT
            init_w = init_ub - init_kt * NWT
            init_key = init_kt >> 1
            init_word = Int32(0)
            for init_a in cutlass.range(16 * init_w, cutlass.min(init_TR, 16 * (init_w + 1))):
                init_e0 = ld(mRowptr, p64 * Int64(init_TR + 1) + Int64(init_a))
                init_e1 = ld(mRowptr, p64 * Int64(init_TR + 1) + Int64(init_a + 1))
                for init_e in cutlass.range(init_e0, init_e1):
                    if ld(mCols, p64 * Int64(W) + Int64(init_e)) == init_key:
                        for init_q in cutlass.range_constexpr(2):
                            init_qt = 2 * init_a + init_q
                            if init_qt < init_QT and init_qt >> 5 == init_w:
                                init_word = init_word | Int32(1) << (init_qt & 31)
            st(
                mBm,
                ((p64 * Int64(2) + Int64(1)) * Int64(T) + Int64(init_kt)) * Int64(NWT)
                + Int64(init_w),
                init_word,
            )
            if cutlass.const_expr(single_pack and (N + TILE - 1) // TILE > 4):
                st(
                    mBm,
                    (p64 * Int64(2) * Int64(T) + Int64(init_kt)) * Int64(NWT) + Int64(init_w),
                    Int32(0),
                )
            init_ub = init_ub + init_step
    if hsplit or fuse_init or gate_bx & 1 == 0:
        smem = cutlass.utils.SmemAllocator()
        s_dd = smem.allocate_tensor(Float32, cute.make_layout(HL_ * 20), byte_alignment=16)
        s_pst = smem.allocate_tensor(Int32, cute.make_layout(CSB_ + 4), byte_alignment=16)
        s_rkt = smem.allocate_tensor(Int32, cute.make_layout(RT), byte_alignment=16)
        s_rk0 = smem.allocate_tensor(Int32, cute.make_layout(RT), byte_alignment=16)
        s_rec = smem.allocate_tensor(Float32, cute.make_layout(SR * SCAP), byte_alignment=16)
        s_jall = smem.allocate_tensor(Int32, cute.make_layout(SCAP), byte_alignment=16)
        s_geo = smem.allocate_tensor(Float32, cute.make_layout(SG_W * GT_), byte_alignment=16)
        s_jc = smem.allocate_tensor(Int32, cute.make_layout(GT_), byte_alignment=16)
        s_dgo = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
        s_dl = smem.allocate_tensor(Float32, cute.make_layout(128), byte_alignment=16)
        s_wc = smem.allocate_tensor(Int32, cute.make_layout(4 * NWG_), byte_alignment=16)
        c0 = ld(mPar, Int64(0))
        a0 = ld(mPar, Int64(1))
        b0 = ld(mPar, Int64(2))
        m = ld(mPar, Int64(3))
        cm_rdl = cutoff_recip(mPar)
        cm_rh = Int64(cute.size(mNpair)) * Int64(KCAP) * Int64(4 * HL_)
        cm_th = Int64(cute.size(mNpair)) * Int64(KCAP) * Int64(5 * HL_)
        far = Float32(2.0) * lc
        shw = lc * Float32(0.25)
        rsig = Float32(2.0) / shw
        p64 = Int64(p)
        N64 = Int64(N)
        KC64 = Int64(KCAP)
        e8 = lane & 7
        g4 = lane >> 3
        hp = hs * GHC + wi % GHC
        sh = wi // GHC
        hA = 2 * hp
        own = g4 + 4 * (e8 & 3)
        hmine = hA + (e8 >> 2)
        row = p64 * N64 + Int64(i)
        base = row * Int64(CS)
        hmv = Float32(0.0)
        if lane < H_:
            hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
        crow = p64 * Int64(NC) + Int64(R0 + i)
        am = ld(mAmask, crow)
        sd = ld(mSid, crow)
        rvalid = am != 0 and sd >= 0
        if not rvalid:
            hbits = Int32(0)
        lbits = hbits & Int32((1 << HL_) - 1)
        TRIM_ = (not single_pack or trim_single) and 32 * GH * gws >= GATE_WIDE_THREADS
        gqbs = []
        gq8 = []
        q16s = []
        for hh in cutlass.range_constexpr(2):
            gqb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            gqb.fill(0.0)
            q16 = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
            q16.fill(0.0)
            if single_pack or lbits != 0:
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mGq,
                            p64 * Int64(sgq_p)
                            + Int64(i) * Int64(sgq_n)
                            + Int64(hA + hh) * Int64(sgq_h)
                            + Int64(8 * e8),
                            BFloat16,
                            16,
                        ),
                        cute.make_layout(8),
                    ),
                    gqb,
                )
                if cutlass.const_expr(not TRIM_):
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(
                                mQ,
                                p64 * Int64(sq_p)
                                + Int64(hA + hh) * Int64(sq_h)
                                + Int64(i) * Int64(sq_n)
                                + Int64(16 * e8),
                                BFloat16,
                                16,
                            ),
                            cute.make_layout(16),
                        ),
                        q16,
                    )
            gqbs.append(gqb)
            if cutlass.const_expr(not TRIM_):
                for c in cutlass.range_constexpr(8):
                    gq8.append(Float32(gqb[c]))  # noqa: PERF401
                q16s.append(q16)
        lse_m = Float32(0.0)
        if single_pack or lbits != 0:
            lse_m = ld(mLse, (p64 * Int64(H_) + Int64(hmine)) * N64 + Int64(i))
        gbs = []
        obs = []
        for hh in cutlass.range_constexpr(H_ // NWG_):
            gb4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            ob4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gb4.fill(0.0)
            ob4.fill(0.0)
            gbs.append(gb4)
            obs.append(ob4)
        if single_pack or hbits != 0:
            for hh in cutlass.range_constexpr(H_ // NWG_):
                h = (H_ // NWG_) * wi + hh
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
                    gbs[hh],
                )
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(
                            mO,
                            (row * Int64(H_) + Int64(h)) * Int64(DH_) + Int64(4 * lane),
                            Float32,
                            16,
                        ),
                        cute.make_layout(4),
                    ),
                    obs[hh],
                )
        ddvs = []
        for t0 in cutlass.range_constexpr(0, HL_ * 20, GT_):
            e = t0 + tidx
            v = Float32(0.0)
            if e < HL_ * 20:
                hh = e // 20
                cc = e - hh * 20
                if cutlass.const_expr(single_pack):
                    v = ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(cc))
                    if not (cc < NCHAN and lbits >> hh & 1 != 0):
                        v = Float32(0.0)
                else:
                    if cc < NCHAN and lbits >> hh & 1 != 0:
                        v = ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(cc))
            ddvs.append(v)
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        if single_pack or hbits != 0:
            for hh in cutlass.range_constexpr(H_ // NWG_):
                h = (H_ // NWG_) * wi + hh
                gb4 = gbs[hh]
                ob4 = obs[hh]
                dv_ = (
                    Float32(gb4[0]) * ob4[0]
                    + Float32(gb4[1]) * ob4[1]
                    + (Float32(gb4[2]) * ob4[2] + Float32(gb4[3]) * ob4[3])
                )
                dv_ = cute.arch.warp_reduction_sum(dv_)
                if lane == 0:
                    s_dgo[h] = dv_
                if (single_pack and NC > min(P1_TILE_N, DENSE_TILE_N)) or (
                    not single_pack and NC > TILE
                ):
                    if hbits >> h & 1 != 0 and own0:
                        qoff = ((p64 * Int64(H_) + Int64(h)) * N64 + Int64(i)) * Int64(DH_) + Int64(
                            4 * lane
                        )
                        cute.autovec_copy(
                            z4, cute.make_tensor(gptr(mDqw, qoff, Float32, 16), cute.make_layout(4))
                        )
        for t0 in cutlass.range_constexpr(0, HL_ * 20, GT_):
            e = t0 + tidx
            if e < HL_ * 20:
                s_dd[e] = ddvs[t0 // GT_]
        nin = Int32(CS) if lbits != 0 else Int32(0)
        lmask_le = ~(Int32(-2) << lane)
        lmask_lt = ~(Int32(-1) << lane)
        kbase = Int32(0)
        rbase = Int32(0)
        cbase = Int32(0)
        prevc = Int32(-1)
        l0 = Int32(0)
        while l0 < nin:
            lv = l0 + tidx
            raw_live = lv < CS
            j = Int32(-1)
            g20 = cute.make_rmem_tensor(cute.make_layout(SG_W), Float32)
            g20.fill(0.0)
            xv = Float32(NEG)
            cm_tv = Float32(0.0)
            edd = Float32(0.0)
            rx = Float32(0.0)
            ry = Float32(0.0)
            rz = Float32(0.0)
            inw = Int32(0)
            d = Float32(0.0)
            if raw_live:
                d = ld(mDist, base + Int64(lv))
                raw_live = d < far
            if raw_live:
                off = base + Int64(lv)
                env, edd, _ec, _ea, _eb = env_full(d, c0, a0, b0)
                if env > Float32(0.0):
                    inw = Int32(1)
                    j = ld(mCol, off)
                    rx = ld(mDisp, off * Int64(3))
                    ry = ld(mDisp, off * Int64(3) + Int64(1))
                    rz = ld(mDisp, off * Int64(3) + Int64(2))
                    xv = m * (Float32(1.0) - env)
                    cm_tv = cut_taper(d, c0, cm_rdl)[0]
                    invd = cute.math.rcp(
                        d if d > Float32(1e-06) else Float32(1e-06), approx=True, ftz=True
                    )
                    Y = real_sh(-rx * invd, -ry * invd, -rz * invd)
                    for a in cutlass.range_constexpr(16):
                        g20[a] = Y[a]
                    for r in cutlass.range_constexpr(4):
                        z = (d - shw * Float32(0.5 + r)) * rsig
                        g20[16 + r] = cute.math.exp2(
                            Float32(-0.5 * LOG2E) * z * z, approx=True, ftz=True
                        )
            cbal = cute.arch.vote_ballot_sync(inw != 0)
            raw_bal = cute.arch.vote_ballot_sync(raw_live)
            last_lane = Int32(31) - Int32(cute.arch.clz(cbal)) if cbal != 0 else Int32(0)
            last_j = cute.arch.shuffle_sync(j, last_lane)
            prev_bal = cbal & lmask_lt
            prev_lane = Int32(31) - Int32(cute.arch.clz(prev_bal)) if prev_bal != 0 else Int32(0)
            prev_lane_j = cute.arch.shuffle_sync(j, prev_lane)
            if lane == 0:
                s_wc[2 * NWG_ + wi] = cute.arch.popc(cbal) | (cute.arch.popc(raw_bal) << 6)
                s_wc[3 * NWG_ + wi] = last_j
            cute.arch.barrier()
            cpre = cbase
            ctot = Int32(0)
            rawtot = Int32(0)
            prev_warp_j = prevc
            for w in cutlass.range_constexpr(NWG_):
                counts = s_wc[2 * NWG_ + w]
                cw = counts & Int32(63)
                rawtot = rawtot + (counts >> 6)
                if w < wi:
                    cpre = cpre + cw
                    if cw != 0:
                        prev_warp_j = s_wc[3 * NWG_ + w]
                ctot = ctot + cw
            if rawtot < GT_:
                nin = l0 + rawtot
            cpos = cpre + cute.arch.popc(cbal & lmask_lt)
            clocal = cpos - cbase
            jp = prev_lane_j if prev_bal != 0 else prev_warp_j
            start = inw != 0 and j != jp
            runst = start and ((j >> 6) != (jp >> 6) or jp < 0)
            sbal = cute.arch.vote_ballot_sync(start)
            rbal = cute.arch.vote_ballot_sync(runst)
            if lane == 0:
                s_wc[wi] = cute.arch.popc(sbal)
                s_wc[NWG_ + wi] = cute.arch.popc(rbal)
            if inw != 0:
                coff = base + Int64(cpos)
                if hsplit and not own0:
                    st(mSlotK, coff, Int16(lv))
                if own0:
                    st(mSw, coff * Int64(SWW) + Int64(HL_), xv)
                    st(mSw, coff * Int64(SWW) + Int64(HL_ + 1), Float32(lv))
                    st(mSw, coff * Int64(SWW) + Int64(HL_ + 3), edd)
                if cpos < SCAP:
                    rb = cpos * SR
                    s_rec[rb + HL_] = xv
                    s_rec[rb + HL_ + 1] = cm_tv
                    s_rec[rb + HL_ + 2] = rx
                    s_rec[rb + HL_ + 3] = ry
                    s_rec[rb + HL_ + 4] = rz
                    s_jall[cpos] = j
                cute.autovec_copy(
                    g20,
                    cute.make_tensor(
                        gptr(s_geo, Int64(clocal * SG_W), Float32, 16), cute.make_layout(SG_W)
                    ),
                )
                s_jc[clocal] = j
            if tidx >= ctot:
                g20.fill(0.0)
                cute.autovec_copy(
                    g20,
                    cute.make_tensor(
                        gptr(s_geo, Int64(tidx * SG_W), Float32, 16), cute.make_layout(SG_W)
                    ),
                )
                s_jc[tidx] = Int32(0)
            cute.arch.barrier()
            kpre = kbase
            rpre = rbase
            ktot = Int32(0)
            rtot = Int32(0)
            for w in cutlass.range_constexpr(NWG_):
                cw = s_wc[w]
                rw = s_wc[NWG_ + w]
                if w < wi:
                    kpre = kpre + cw
                    rpre = rpre + rw
                ktot = ktot + cw
                rtot = rtot + rw
            if inw != 0:
                pidx = kpre + cute.arch.popc(sbal & lmask_le) - 1
                if own0:
                    st(mSw, (base + Int64(cpos)) * Int64(SWW) + Int64(HL_ + 2), Float32(pidx))
                if start:
                    s_pst[pidx] = cpos
                if runst:
                    ridx = rpre + cute.arch.popc(rbal & lmask_lt)
                    if ridx < RT:
                        s_rkt[ridx] = j >> 6
                        s_rk0[ridx] = pidx
            kbase = kbase + ktot
            rbase = rbase + rtot
            for blk in cutlass.range(sh, (ctot + 15) >> 4, GWE):
                tb = blk * 16
                g8s = []
                for mv in cutlass.range_constexpr(8):
                    t = tb + g4 + 4 * (mv & 3)
                    g8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    gko = (
                        p64 * Int64(sgk_p)
                        + Int64(hA + (mv >> 2)) * Int64(sgk_h)
                        + Int64(s_jc[t]) * Int64(sgk_n)
                        + Int64(8 * e8)
                    )
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mGk, gko, BFloat16, 16), cute.make_layout(8)), g8
                    )
                    g8s.append(g8)
                vals = []
                for mm in cutlass.range_constexpr(4):
                    t = tb + g4 + 4 * mm
                    y8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_geo, Int64(t * SG_W + 8 * (e8 & 1)), Float32, 16),
                            cute.make_layout(8),
                        ),
                        y8,
                    )
                    shv = s_geo[t * SG_W + 16 + (e8 >> 1)]
                    for hh in cutlass.range_constexpr(2):
                        g8 = g8s[4 * hh + mm]
                        acc0 = Float32(0.0)
                        acc1 = Float32(0.0)
                        for c in cutlass.range_constexpr(0, 8, 2):
                            if cutlass.const_expr(TRIM_):
                                acc0 = acc0 + Float32(gqbs[hh][c]) * Float32(g8[c]) * y8[c]
                                acc1 = (
                                    acc1 + Float32(gqbs[hh][c + 1]) * Float32(g8[c + 1]) * y8[c + 1]
                                )
                            else:
                                acc0 = acc0 + gq8[8 * hh + c] * Float32(g8[c]) * y8[c]
                                acc1 = acc1 + gq8[8 * hh + c + 1] * Float32(g8[c + 1]) * y8[c + 1]
                        vals.append((acc0 + acc1) * shv)
                sres = treduce8([vals[2 * (mv & 3) + (mv >> 2)] for mv in range(8)], lane)
                sl = tb + own
                if sl < ctot:
                    slot = cbase + sl
                    st(mSw, (base + Int64(slot)) * Int64(SWW) + Int64(hmine), sres)
                    if slot < SCAP:
                        s_rec[slot * SR + hmine] = sres
            if ctot > 0:
                prevc = s_jc[ctot - 1]
            cbase = cbase + ctot
            l0 = l0 + GT_
            cute.arch.barrier()
        npair = kbase
        if tidx == 0:
            s_pst[npair] = cbase
            if own0:
                st(mNpair, row, npair)
                st(mNin, row, cbase)
                st(mNrun, row, rbase if npair < 1024 else Int32(RT + 1))
        if tidx < RT:
            rrec = Int32(0)
            if tidx < rbase and rbase <= RT and npair < 1024:
                rk0_ = s_rk0[tidx]
                rk1_ = npair
                if tidx + 1 < rbase:
                    rk1_ = s_rk0[tidx + 1]
                rrec = s_rkt[tidx] << 16 | rk0_ << 6 | rk1_ - rk0_ - 1
            if own0:
                st(mRun, row * Int64(RT) + Int64(tidx), rrec)
        cute.arch.barrier()
        if cutlass.const_expr(TRIM_):
            for hh in cutlass.range_constexpr(2):
                q16 = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
                q16.fill(0.0)
                if lbits != 0:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(
                                mQ,
                                p64 * Int64(sq_p)
                                + Int64(hA + hh) * Int64(sq_h)
                                + Int64(i) * Int64(sq_n)
                                + Int64(16 * e8),
                                BFloat16,
                                16,
                            ),
                            cute.make_layout(16),
                        ),
                        q16,
                    )
                q16s.append(q16)
        live_m = lbits >> hmine & 1 != 0
        dl0 = Float32(0.0)
        dl1 = Float32(0.0)
        for blk in cutlass.range(sh, (npair + 15) >> 4, GWE):
            kk = blk * 16 + own
            inp = kk < npair
            j = Int32(0)
            lnd = Float32(0.0)
            er = Float32(0.0)
            den = Float32(0.0)
            cm_T = Float32(-1.0)
            cm_nt = Float32(0.0)
            if inp:
                ls = s_pst[kk]
                le = s_pst[kk + 1]
                if ls < SCAP:
                    j = s_jall[ls]
                else:
                    raw_ls = Int32(0)
                    if hsplit and not own0:
                        raw_ls = Int32(ld(mSlotK, base + Int64(ls)))
                    else:
                        raw_ls = Int32(ld(mSw, (base + Int64(ls)) * Int64(SWW) + Int64(HL_ + 1)))
                    j = ld(mCol, base + Int64(raw_ls))
                if cutlass.const_expr(not TRIM_):
                    dd19 = cute.make_rmem_tensor(cute.make_layout(20), Float32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(s_dd, Int64(hmine * 20), Float32, 16), cute.make_layout(20)
                        ),
                        dd19,
                    )
                num_e = Float32(0.0)
                for lv in cutlass.range(ls, le):
                    sv = Float32(0.0)
                    xl = Float32(NEG)
                    cm_tl = Float32(0.0)
                    rx = Float32(0.0)
                    ry = Float32(0.0)
                    rz = Float32(0.0)
                    if lv < SCAP:
                        rb = lv * SR
                        sv = s_rec[rb + hmine]
                        xl = s_rec[rb + HL_]
                        cm_tl = s_rec[rb + HL_ + 1]
                        rx = s_rec[rb + HL_ + 2]
                        ry = s_rec[rb + HL_ + 3]
                        rz = s_rec[rb + HL_ + 4]
                    else:
                        coff = base + Int64(lv)
                        raw_l = Int32(0)
                        if hsplit and not own0:
                            raw_l = Int32(ld(mSlotK, coff))
                        else:
                            raw_l = Int32(ld(mSw, coff * Int64(SWW) + Int64(HL_ + 1)))
                        off = base + Int64(raw_l)
                        sv = ld(mSw, coff * Int64(SWW) + Int64(hmine))
                        d = ld(mDist, off)
                        if hsplit and not own0:
                            env, _ed, _ec, _ea, _eb = env_full(d, c0, a0, b0)
                            if env > Float32(0.0):
                                xl = m * (Float32(1.0) - env)
                                cm_tl = cut_taper(d, c0, cm_rdl)[0]
                        else:
                            xl = ld(mSw, coff * Int64(SWW) + Int64(HL_))
                            cm_tl = cut_taper(d, c0, cm_rdl)[0]
                        rx = ld(mDisp, off * Int64(3))
                        ry = ld(mDisp, off * Int64(3) + Int64(1))
                        rz = ld(mDisp, off * Int64(3) + Int64(2))
                    if xl > Float32(-1e29):
                        f = monomials(-rx, -ry, -rz, cb)
                        sc = gate_soft(sv)
                        wv = cute.math.exp2(
                            (xl + cm_tl * sc) * Float32(LOG2E), approx=True, ftz=True
                        )
                        den = den + wv
                        if cm_tl > cm_T:
                            cm_T = cm_tl
                            cm_nt = Float32(1.0)
                        elif cm_tl == cm_T:
                            cm_nt = cm_nt + Float32(1.0)
                        eLv = Float32(0.0)
                        for c in cutlass.range_constexpr(NCHAN):
                            if cutlass.const_expr(TRIM_):
                                eLv = eLv + s_dd[hmine * 20 + c] * f[c]
                            else:
                                eLv = eLv + dd19[c] * f[c]
                        num_e = num_e + wv * eLv
                if den > Float32(0.0):
                    lnd = cute.math.log2(den, approx=True, ftz=True) * Float32(LN2)
                    er = num_e * cute.math.rcp(den, approx=True, ftz=True)
            jts = []
            for mm in cutlass.range_constexpr(4):
                jts.append(cute.arch.shuffle_sync(j, 8 * g4 + mm))  # noqa: PERF401
            k16s = []
            for mv in cutlass.range_constexpr(8):
                k16 = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
                ko = (
                    p64 * Int64(sk_p)
                    + Int64(hA + (mv >> 2)) * Int64(sk_h)
                    + Int64(jts[mv & 3]) * Int64(sk_n)
                    + Int64(16 * e8)
                )
                cute.autovec_copy(
                    cute.make_tensor(gptr(mK, ko, BFloat16, 16), cute.make_layout(16)), k16
                )
                k16s.append(k16)
            vals = []
            for mv in cutlass.range_constexpr(8):
                k16 = k16s[mv]
                q16 = q16s[mv >> 2]
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                for c in cutlass.range_constexpr(0, 16, 2):
                    acc0 = acc0 + Float32(q16[c]) * Float32(k16[c])
                    acc1 = acc1 + Float32(q16[c + 1]) * Float32(k16[c + 1])
                vals.append(acc0 + acc1)
            qres = treduce8(vals, lane)
            if inp:
                rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                rec.fill(0.0)
                rec_cx = Float32(0.0)
                lndw = Float32(0.0)
                pv = Float32(0.0)
                if den > Float32(0.0) and live_m:
                    cx, cxd = cut_cap(qres * scale)
                    lnf = cute.arch.fmax(lnd, m)
                    pv = cute.math.exp2(
                        ((cm_T * cx + lnf) - lse_m) * Float32(LOG2E), approx=True, ftz=True
                    )
                    rec[0] = pv
                    rec[1] = er
                    rec[2] = cm_T * cxd
                    rec_cx = cx
                    lndw = lnd
                rec[3] = lndw
                if blk & 1 == 0:
                    dl0 = dl0 + pv * rec[1]
                else:
                    dl1 = dl1 + pv * rec[1]
                roff = ((p64 * Int64(HL_) + Int64(hmine)) * N64 + Int64(i)) * KC64 + Int64(kk)
                cute.autovec_copy(
                    rec,
                    cute.make_tensor(
                        gptr(mRecA, roff * Int64(4), Float32, 16), cute.make_layout(4)
                    ),
                )
                st(mRecA, cm_rh + roff, rec_cx)
                if hA == 0 and e8 < 4:
                    rec_to = cm_th + (row * KC64 + Int64(kk)) * Int64(2)
                    st(mRecA, rec_to, cm_T)
                    st(mRecA, rec_to + Int64(1), cute.math.rcp(cm_nt, approx=True))
                    st(mPcol, row * KC64 + Int64(kk), j)
        for o in cutlass.range_constexpr(4):
            dl0 = dl0 + cute.arch.shuffle_sync_bfly(dl0, (1, 2, 8, 16)[o])
            dl1 = dl1 + cute.arch.shuffle_sync_bfly(dl1, (1, 2, 8, 16)[o])
        if lane & 27 == 0:
            if cutlass.const_expr(GWE == 1):
                s_dl[hmine] = dl0
                s_dl[32 + hmine] = dl1
            elif cutlass.const_expr(GWE == 2):
                if sh == 0:
                    s_dl[hmine] = dl0
                else:
                    s_dl[32 + hmine] = dl1
            else:
                s_dl[32 * sh + hmine] = dl0 if sh & 1 == 0 else dl1
        cute.arch.barrier()
        if tidx < H_:
            d_own = True
            if cutlass.const_expr(hsplit):
                d_own = ((tidx >> 1) // GHC == hs) if tidx < HL_ else own0
            if d_own:
                dtot = s_dgo[tidx]
                if tidx < HL_:
                    if cutlass.const_expr(GWE <= 2):
                        dtot = dtot + s_dl[tidx]
                        dtot = dtot + s_dl[32 + tidx]
                    else:
                        dtot = dtot + (s_dl[tidx] + s_dl[64 + tidx])
                        dtot = dtot + (s_dl[32 + tidx] + s_dl[96 + tidx])
                if hbits >> tidx & 1 == 0:
                    dtot = Float32(0.0)
                st(mDelta, (p64 * Int64(H_) + Int64(tidx)) * N64 + Int64(i), dtot)
    if cutlass.const_expr(GATE_INIT_LAST and not single_pack):
        if (hsplit and gate_bx & 1 == 0) or (not hsplit and (fuse_init or gate_bx & 1 != 0)):
            if i % TILE == 0 and wi == 0:
                head_qt = i // TILE
                head_bits = Int32(0)
                for head_rr in cutlass.range_constexpr(2):
                    head_ir = i + head_rr * 32 + lane
                    if head_ir < N:
                        head_rb = (p64 * N64 + Int64(head_ir)) * Int64(H_)
                        for head_h in cutlass.range_constexpr(H_):
                            if ld(mHm, head_rb + Int64(head_h)) != Float32(0.0):
                                head_bits = head_bits | Int32(_vh_bit32(head_h))
                for head_o in cutlass.range_constexpr(5):
                    head_bits = head_bits | cute.arch.shuffle_sync_bfly(head_bits, 1 << head_o)
                if lane == 0:
                    st(mThb, p64 * Int64((N + TILE - 1) // TILE) + Int64(head_qt), head_bits)
            init_zero4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            init_zero4.fill(0.0)
            init_nd = row * Int64(3 * CS)
            for init_e in cutlass.range(4 * tidx, 3 * CS, 4 * GT_):
                init_a4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(mDndAcc, init_nd + Int64(init_e), Float32, 16), cute.make_layout(4)
                    ),
                    init_a4,
                )
                cute.autovec_copy(
                    init_a4,
                    cute.make_tensor(
                        gptr(mDnd, init_nd + Int64(init_e), Float32, 16), cute.make_layout(4)
                    ),
                )
            for init_e in cutlass.range_constexpr((HL_ * NB_ + GT_ * 4 - 1) // (GT_ * 4)):
                init_z = (tidx + init_e * GT_) * 4
                if init_z < HL_ * NB_:
                    cute.autovec_copy(
                        init_zero4,
                        cute.make_tensor(
                            gptr(mDgq, row * Int64(HL_ * NB_) + Int64(init_z), Float32, 16),
                            cute.make_layout(4),
                        ),
                    )
            init_dense = ld(
                mRowptr, p64 * Int64((N + 127) // 128 + 1) + Int64((N + 127) // 128)
            ) != ld(mRowptr, p64 * Int64((N + 127) // 128 + 1))
            for init_ci in cutlass.range(i, NC, N):
                init_col = p64 * Int64(NC) + Int64(init_ci)
                for init_e in cutlass.range_constexpr((HL_ * NB_ + GT_ * 4 - 1) // (GT_ * 4)):
                    init_z = (tidx + init_e * GT_) * 4
                    if init_z < HL_ * NB_:
                        cute.autovec_copy(
                            init_zero4,
                            cute.make_tensor(
                                gptr(
                                    mDgk, init_col * Int64(HL_ * NB_) + Int64(init_z), Float32, 16
                                ),
                                cute.make_layout(4),
                            ),
                        )
                if (single_pack and N > P1_TILE_M) or (not single_pack and N > TILE):
                    for init_e in cutlass.range_constexpr((H_ * DH_ + GT_ * 4 - 1) // (GT_ * 4)):
                        init_z = (tidx + init_e * GT_) * 4
                        if init_z < H_ * DH_ and (init_z < HL_ * DH_ or init_dense):
                            init_h = init_z // DH_
                            init_d = init_z % DH_
                            init_off = (
                                (p64 * Int64(H_) + Int64(init_h)) * Int64(NC) + Int64(init_ci)
                            ) * Int64(DH_) + Int64(init_d)
                            cute.autovec_copy(
                                init_zero4,
                                cute.make_tensor(
                                    gptr(mDkw, init_off, Float32, 16), cute.make_layout(4)
                                ),
                            )
                            cute.autovec_copy(
                                init_zero4,
                                cute.make_tensor(
                                    gptr(mDvw, init_off, Float32, 16), cute.make_layout(4)
                                ),
                            )
                if tidx < 3:
                    st(mDpos, init_col * Int64(3) + Int64(tidx), Float32(0.0))
            if i == 0 and tidx < 6:
                st(mDpar, p64 * Int64(6) + Int64(tidx), Float32(0.0))
            init_ub = i * GT_ + tidx
            init_step = N * GT_
            init_TR = (N + 127) // 128
            init_QT = (N + TILE - 1) // TILE
            while init_ub < T * NWT:
                init_kt = init_ub // NWT
                init_w = init_ub - init_kt * NWT
                init_key = init_kt >> 1
                init_word = Int32(0)
                for init_a in cutlass.range(16 * init_w, cutlass.min(init_TR, 16 * (init_w + 1))):
                    init_e0 = ld(mRowptr, p64 * Int64(init_TR + 1) + Int64(init_a))
                    init_e1 = ld(mRowptr, p64 * Int64(init_TR + 1) + Int64(init_a + 1))
                    for init_e in cutlass.range(init_e0, init_e1):
                        if ld(mCols, p64 * Int64(W) + Int64(init_e)) == init_key:
                            for init_q in cutlass.range_constexpr(2):
                                init_qt = 2 * init_a + init_q
                                if init_qt < init_QT and init_qt >> 5 == init_w:
                                    init_word = init_word | Int32(1) << (init_qt & 31)
                st(
                    mBm,
                    ((p64 * Int64(2) + Int64(1)) * Int64(T) + Int64(init_kt)) * Int64(NWT)
                    + Int64(init_w),
                    init_word,
                )
                if cutlass.const_expr(single_pack and (N + TILE - 1) // TILE > 4):
                    st(
                        mBm,
                        (p64 * Int64(2) * Int64(T) + Int64(init_kt)) * Int64(NWT) + Int64(init_w),
                        Int32(0),
                    )
                init_ub = init_ub + init_step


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


@cute.jit
def load_gather_tile_async(
    gmem_copy: cute.TiledCopy,
    gthr,
    mX: cute.Tensor,
    xb,
    rs: Int32,
    nrows: Int32,
    cols: cute.Tensor,
    colbase: Int64,
    tXsX: cute.Tensor,
    tXcX: cute.Tensor,
):
    for mm in cutlass.range_constexpr(cute.size(tXsX.shape[1])):
        cr = Int32(tXcX[0, mm, 0][0])
        if cr < nrows:
            cj = ld(cols, colbase + Int64(cr))
            gX = cute.make_tensor(
                gptr(mX, xb + Int64(cj) * Int64(rs), BFloat16, 16),
                cute.make_layout((TILE, DH_), stride=(0, 1)),
            )
            tXgX = gthr.partition_S(gX)
            cute.copy(gmem_copy, tXgX[None, mm, None], tXsX[None, mm, None])
        else:
            tXsX[None, mm, None].fill(0.0)


@cute.jit
def pair_column_bound(mPcol: cute.Tensor, pb, lo: Int32, hi: Int32, column: Int32):
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if ld(mPcol, pb + Int64(mid)) < column:
            lo = mid + 1
        else:
            hi = mid
    return lo


@cute.jit
def sparse_next_window(s_min: cute.Tensor, next_col: Int32, tidx: Int32):
    lane = cute.arch.lane_idx()
    for o in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(next_col, 1 << o)
        next_col = next_col if next_col < other else other
    if lane == 0:
        s_min[tidx // 32] = next_col
    cute.arch.barrier()
    if tidx < 32:
        v = s_min[tidx] if tidx < NTHR // 32 else Int32(2147483647)
        for o in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(v, 1 << o)
            v = v if v < other else other
        if tidx == 0:
            s_min[NTHR // 32] = v
    cute.arch.barrier()
    return s_min[NTHR // 32]


@cute.kernel
def k_sparsemap(
    mNpair: cute.Tensor,
    mPcol: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mQbox: cute.Tensor,
    NR: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    KCAP: Int32,
    R0: Int32,
    DO_BOX: cutlass.Constexpr[bool],
):
    cute.arch.griddepcontrol_wait()
    qs, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    if cutlass.const_expr(DO_BOX):
        if tidx < 32:
            blo = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            bhi = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            blo.fill(Float32.inf)
            bhi.fill(-Float32.inf)
            for bsub in cutlass.range_constexpr((P1_TILE_M + 31) // 32):
                bi = qs * P1_TILE_M + bsub * 32 + lane
                if bsub * 32 + lane < P1_TILE_M and bi < NR:
                    bcrow = Int64(R0 + bi)
                    if ld(mAmask, bcrow) != 0 and ld(mSid, bcrow) >= 0:
                        for ba in cutlass.range_constexpr(3):
                            bv = ld(mPos, bcrow * Int64(3) + Int64(ba))
                            blo[ba] = cute.arch.fmin(blo[ba], bv)
                            bhi[ba] = cute.arch.fmax(bhi[ba], bv)
            for bo in cutlass.range_constexpr(5):
                for ba in cutlass.range_constexpr(3):
                    blo[ba] = cute.arch.fmin(blo[ba], cute.arch.shuffle_sync_bfly(blo[ba], 1 << bo))
                    bhi[ba] = cute.arch.fmax(bhi[ba], cute.arch.shuffle_sync_bfly(bhi[ba], 1 << bo))
            if lane == 0:
                bo8 = Int64(qs) * Int64(8)
                for ba in cutlass.range_constexpr(3):
                    st(mQbox, bo8 + Int64(ba), blo[ba])
                    st(mQbox, bo8 + Int64(4 + ba), bhi[ba])
    ir = qs * P1_TILE_M + (tidx >> 2)
    row_live = tidx < 4 * P1_TILE_M and ir < NR
    pair_base = Int64(ir) * Int64(KCAP)
    npair = Int32(0)
    next_col = Int32(N)
    if row_live:
        npair = ld(mNpair, Int64(ir))
        if npair > 0:
            next_col = ld(mPcol, pair_base)
    map_capacity = cutlass.min(Int32(N), Int32(P1_TILE_M) * KCAP)
    map_base = Int64(NR) * Int64(RT) + Int64(qs) * Int64(map_capacity)
    smem = cutlass.utils.SmemAllocator()
    s_bits = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    s_off = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    s_min = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32 + 2), byte_alignment=16)
    cursor = Int32(0)
    total = Int32(0)
    next_col = sparse_next_window(s_min, next_col, tidx)
    while next_col < N:
        window_lo = next_col // 1024 * 1024
        if tidx < 32:
            s_bits[tidx] = Int32(0)
        cute.arch.barrier()
        pair_end = cursor
        if row_live:
            pair_end = pair_column_bound(mPcol, pair_base, cursor, npair, window_lo + 1024)
            for kk in cutlass.range(cursor + (tidx & 3), pair_end, 4, unroll=4):
                cj = ld(mPcol, pair_base + Int64(kk)) - window_lo
                cute.arch.atomic_or(s_bits.iterator + (cj >> 5), Int32(1) << (cj & 31))
        cute.arch.barrier()
        if tidx < 32:
            bits = s_bits[tidx]
            count = Int32(cute.arch.popc(bits))
            prefix = count
            for o in cutlass.range_constexpr(5):
                step = 1 << o
                previous = cute.arch.shuffle_sync_up(prefix, step)
                if lane >= step:
                    prefix = prefix + previous
            exclusive = prefix - count
            s_off[tidx] = exclusive
            window_count = cute.arch.shuffle_sync(prefix, 31)
            if tidx == 0:
                s_min[NTHR // 32 + 1] = window_count
            while bits != 0:
                bit = Int32(31) - Int32(cute.arch.clz(bits))
                rank = exclusive + Int32(cute.arch.popc(bits)) - 1
                st(mRun, map_base + Int64(total + rank), window_lo + tidx * 32 + bit)
                bits = bits & ~(Int32(1) << bit)
        cute.arch.barrier()
        if row_live:
            for kk in cutlass.range(cursor + (tidx & 3), pair_end, 4, unroll=4):
                cj = ld(mPcol, pair_base + Int64(kk)) - window_lo
                word = cj >> 5
                bit = cj & 31
                rank = (
                    total + s_off[word] + Int32(cute.arch.popc(s_bits[word] & ~(Int32(-1) << bit)))
                )
                st(mPcol, pair_base + Int64(kk), rank)
        total = total + s_min[NTHR // 32 + 1]
        cursor = pair_end
        next_col = Int32(N)
        if row_live and cursor < npair:
            next_col = ld(mPcol, pair_base + Int64(cursor))
        next_col = sparse_next_window(s_min, next_col, tidx)
    if tidx == 0:
        st(mNrun, Int64(qs), total)
    cute.arch.griddepcontrol_launch_dependents()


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
    NC64,
    R0: Int32,
    h64,
    hb,
    r0: Int32,
    tidx: Int32,
    need_pos,
):
    rr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    rr.fill(0.0)
    ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    ri.fill(0)
    i = r0 + tidx
    if tidx < TILE and i < N:
        row = p64 * N64 + Int64(i)
        crow = p64 * NC64 + Int64(R0 + i)
        rr[0] = ld(mHm, row * Int64(H_) + h64)
        rr[1] = ld(mLse, hb + Int64(i))
        rr[2] = ld(mDelta, hb + Int64(i))
        if need_pos:
            rr[3] = ld(mPos, crow * Int64(3))
            rr[4] = ld(mPos, crow * Int64(3) + Int64(1))
            rr[5] = ld(mPos, crow * Int64(3) + Int64(2))
        ri[0] = ld(mAmask, crow)
        ri[1] = ld(mSid, crow)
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
    re = cute.make_rmem_tensor(cute.make_layout(RT // 4), Int32)
    re.fill(0)
    rn = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    rn.fill(0)
    sub = tidx & 3
    ib = r0 + (tidx >> 2)
    if is_list and ib < N:
        rowb = p64 * N64 + Int64(ib)
        rn[0] = ld(mNrun, rowb)
        rn[1] = ld(mNpair, rowb)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(mRun, rowb * Int64(RT) + Int64(4 * sub), Int32, 16), cute.make_layout(4)
            ),
            re,
        )
    return (re, rn)


@cute.jit
def row_raw_p1(
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mPos: cute.Tensor,
    p64,
    N64,
    N: Int32,
    NC64,
    R0: Int32,
    h64,
    hb,
    r0: Int32,
    tidx: Int32,
    need_pos,
):
    rr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    rr.fill(0.0)
    ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    ri.fill(0)
    i = r0 + tidx
    if tidx < P1_TILE_M and i < N:
        row = p64 * N64 + Int64(i)
        crow = p64 * NC64 + Int64(R0 + i)
        rr[0] = ld(mHm, row * Int64(H_) + h64)
        rr[1] = ld(mLse, hb + Int64(i))
        rr[2] = ld(mDelta, hb + Int64(i))
        if need_pos:
            rr[3] = ld(mPos, crow * Int64(3))
            rr[4] = ld(mPos, crow * Int64(3) + Int64(1))
            rr[5] = ld(mPos, crow * Int64(3) + Int64(2))
        ri[0] = ld(mAmask, crow)
        ri[1] = ld(mSid, crow)
    return (rr, ri)


@cute.jit
def run_raw_p1(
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
    re = cute.make_rmem_tensor(cute.make_layout(RT // 4), Int32)
    re.fill(0)
    rn = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    rn.fill(0)
    sub = tidx & 3
    ib = r0 + (tidx >> 2)
    if tidx < 4 * P1_TILE_M and is_list and ib < N:
        rowb = p64 * N64 + Int64(ib)
        rn[0] = ld(mNrun, rowb)
        rn[1] = ld(mNpair, rowb)
        cute.autovec_copy(
            cute.make_tensor(
                gptr(mRun, rowb * Int64(RT) + Int64(4 * sub), Int32, 16), cute.make_layout(4)
            ),
            re,
        )
    return (re, rn)


@cute.jit
def run_bounds(re: cute.Tensor, rn: cute.Tensor, kt: Int32, sub: Int32):
    packed = Int32(0)
    if rn[0] > RT:
        packed = rn[1] << 10
    else:
        for q in cutlass.range_constexpr(RT // 4):
            e = 4 * sub + q
            ent = re[q]
            if e < rn[0] and ent >> 16 == kt:
                r0 = ent >> 6 & Int32(1023)
                r1 = r0 + (ent & Int32(63)) + 1
                packed = (r1 << 10) | r0
    other = cute.arch.shuffle_sync_bfly(packed, 1)
    if other > packed:
        packed = other
    other = cute.arch.shuffle_sync_bfly(packed, 2)
    if other > packed:
        packed = other
    return (packed & Int32(1023), packed >> 10)


PIDX_RS = TILE + 1
_ATTN_ALIAS_BYTES = (((TILE - 1) * PIDX_RS + TILE) * 4 + 15) // 16 * 16


@cute.kernel
def k_listmap(
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mBm: cute.Tensor,
    mRowptr: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mQbox: cute.Tensor,
    NR: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    KCAP: Int32,
    KT: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
    R0: Int32,
    DO_MAP: cutlass.Constexpr[bool],
    DO_BOX: cutlass.Constexpr[bool],
):
    cute.arch.griddepcontrol_wait()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    bx, p, _ = cute.arch.block_idx()
    NMAP = (NR + 7) // 8 if DO_MAP else 0
    ir = bx * 8 + wi
    if cutlass.const_expr(DO_BOX):
        QTB = (NR + DENSE_QUERY_M - 1) // DENSE_QUERY_M
        bq = (bx - NMAP) * 8 + wi
        if bx >= NMAP and bq < QTB:
            blo = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            bhi = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            blo.fill(Float32.inf)
            bhi.fill(-Float32.inf)
            for bsub in cutlass.range_constexpr((DENSE_QUERY_M + 31) // 32):
                bi = bq * DENSE_QUERY_M + bsub * 32 + lane
                if bsub * 32 + lane < DENSE_QUERY_M and bi < NR:
                    bcrow = Int64(p) * Int64(N) + Int64(R0 + bi)
                    if ld(mAmask, bcrow) != 0 and ld(mSid, bcrow) >= 0:
                        for ba in cutlass.range_constexpr(3):
                            bv = ld(mPos, bcrow * Int64(3) + Int64(ba))
                            blo[ba] = cute.arch.fmin(blo[ba], bv)
                            bhi[ba] = cute.arch.fmax(bhi[ba], bv)
            for bo in cutlass.range_constexpr(5):
                for ba in cutlass.range_constexpr(3):
                    blo[ba] = cute.arch.fmin(blo[ba], cute.arch.shuffle_sync_bfly(blo[ba], 1 << bo))
                    bhi[ba] = cute.arch.fmax(bhi[ba], cute.arch.shuffle_sync_bfly(bhi[ba], 1 << bo))
            if lane == 0:
                bo8 = (Int64(p) * Int64(QTB) + Int64(bq)) * Int64(8)
                for ba in cutlass.range_constexpr(3):
                    st(mQbox, bo8 + Int64(ba), blo[ba])
                    st(mQbox, bo8 + Int64(4 + ba), bhi[ba])
    if bx < NMAP and ir < NR:
        row = Int64(p) * Int64(NR) + Int64(ir)
        npair = ld(mNpair, row)
        nrun = ld(mNrun, row)
        qt = ir // TILE
        word = qt >> 5
        bit = Int32(1) << (qt & 31)
        bitmap_base = Int64(p) * Int64(2 * KT * NWT) + Int64(word)
        ptrbase = Int64(p) * Int64((NR + 127) // 128 + 1)
        fine_list = ld(mRowptr, ptrbase + Int64((NR + 127) // 128)) == ld(mRowptr, ptrbase)
        pb = row * Int64(KCAP)
        if nrun <= RT and npair < 1024 and N < 32768 * TILE:
            if lane < nrun:
                ent = ld(mRun, row * Int64(RT) + Int64(lane))
                if fine_list:
                    r0 = ent >> 6 & Int32(1023)
                    r1 = r0 + (ent & Int32(63))
                    first_kt = ld(mPcol, pb + Int64(r0)) // P1_TILE_N
                    last_kt = ld(mPcol, pb + Int64(r1)) // P1_TILE_N
                    cute.arch.atomic_or(
                        mBm.iterator + bitmap_base + Int64(first_kt) * Int64(NWT), bit
                    )
                    if last_kt != first_kt:
                        cute.arch.atomic_or(
                            mBm.iterator + bitmap_base + Int64(last_kt) * Int64(NWT), bit
                        )
                else:
                    kt = ent >> 16
                    cute.arch.atomic_or(mBm.iterator + bitmap_base + Int64(kt) * Int64(NWT), bit)
        else:
            for kk in cutlass.range(lane, npair, 32):
                col = ld(mPcol, pb + Int64(kk))
                key_width = Int32(TILE)
                if fine_list:
                    key_width = Int32(P1_TILE_N)
                kt = col // key_width
                mark = kk == 0
                if kk > 0:
                    mark = ld(mPcol, pb + Int64(kk - 1)) // key_width != kt
                if mark:
                    cute.arch.atomic_or(mBm.iterator + bitmap_base + Int64(kt) * Int64(NWT), bit)


@cute.jit
def stream_pair_bounds(mPcol: cute.Tensor, pb, npair: Int32, c0: Int32):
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
        if ld(mPcol, pb + Int64(mid)) < c0 + P1_TILE_N:
            lo = mid + 1
        else:
            hi = mid
    return first, lo


@cute.jit
def row_raw_dense(
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mLse: cute.Tensor,
    mDelta: cute.Tensor,
    mPos: cute.Tensor,
    p64,
    N64,
    N: Int32,
    NC64,
    R0: Int32,
    h64,
    hb,
    r0: Int32,
    tidx: Int32,
    need_pos,
):
    rr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    rr.fill(0.0)
    ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    ri.fill(0)
    i = r0 + tidx
    if tidx < DENSE_QUERY_M and i < N:
        row = p64 * N64 + Int64(i)
        crow = p64 * NC64 + Int64(R0 + i)
        rr[0] = ld(mHm, row * Int64(H_) + h64)
        rr[1] = ld(mLse, hb + Int64(i))
        rr[2] = ld(mDelta, hb + Int64(i))
        if need_pos:
            rr[3] = ld(mPos, crow * Int64(3))
            rr[4] = ld(mPos, crow * Int64(3) + Int64(1))
            rr[5] = ld(mPos, crow * Int64(3) + Int64(2))
        ri[0] = ld(mAmask, crow)
        ri[1] = ld(mSid, crow)
    return (rr, ri)


@cute.jit
def attn_mma_list_body(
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
    mRowptr: cute.Tensor,
    mThb: cute.Tensor,
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mRecA: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    QS: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
    KCAP: Int32,
    NR: cutlass.Constexpr[int],
    R0: Int32,
    KT: cutlass.Constexpr[int],
    scale: Float32,
    want_geom: cutlass.Constexpr[bool],
    want_params: cutlass.Constexpr[bool],
    sq_p: cutlass.Constexpr[int],
    sq_h: cutlass.Constexpr[int],
    sq_n: Int32,
    sk_p: cutlass.Constexpr[int],
    sk_h: cutlass.Constexpr[int],
    sk_n: Int32,
    sv_p: cutlass.Constexpr[int],
    sv_h: cutlass.Constexpr[int],
    sv_n: Int32,
    sgo_p: cutlass.Constexpr[int],
    sgo_n: Int32,
    sgo_h: cutlass.Constexpr[int],
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
    tiled_mma_sdp: cute.TiledMma,
    tiled_mma_dkv: cute.TiledMma,
    tiled_mma_dq: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    CTA_KX: Int32,
    CTA_H: Int32,
    CTA_P: Int32,
    KB: cutlass.Constexpr[int] = 1,
    LIST_PARTS: cutlass.Constexpr[int] = 1,
):
    tidx, _, _ = cute.arch.thread_idx()
    kx, h, p = CTA_KX, CTA_H, CTA_P
    DQ_KT = KT
    KT = (N + P1_TILE_N - 1) // P1_TILE_N
    NKB = (KT + KB - 1) // KB
    qs = kx // NKB
    kbk = kx - qs * NKB
    if cutlass.const_expr(KB > 1 and QS > 1):
        qs = kx % QS
        kbk = kx // QS
    lane = cute.arch.lane_idx()
    N64 = Int64(N)
    NR64 = Int64(NR)
    p64 = Int64(p)
    h64 = Int64(h)
    KC64 = Int64(KCAP)
    is_list = True
    grp = Int32(1)
    if is_list:
        grp = Int32(0)
    sQK_layout = cute.tile_to_shape(smem_atom(), (P1_TILE_N, DH_), (0, 1))
    sQK1_layout = cute.tile_to_shape(smem_atom(), (P1_TILE_M, DH_, 1), (0, 1, 2))
    sPS_atom = cute.make_composed_layout(
        cute.make_swizzle(2, 3, 3), 0, cute.make_ordered_layout((8, 32), order=(1, 0))
    )
    sPS_layout = cute.tile_to_shape(sPS_atom, (P1_TILE_M, P1_TILE_N), (0, 1))
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(BFloat16, sQK_layout, byte_alignment=1024)
    sV = smem.allocate_tensor(BFloat16, sQK_layout, byte_alignment=1024)
    sQ = smem.allocate_tensor(BFloat16, sQK1_layout, byte_alignment=1024)
    sdO = smem.allocate_tensor(BFloat16, sQK1_layout, byte_alignment=1024)
    sP = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    sdS = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    sPm = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    sdSm = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    sPl = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    sdSl = smem.allocate_tensor(BFloat16, sPS_layout, byte_alignment=1024)
    s_tile = smem.allocate_tensor(
        Float32, cute.make_layout((P1_TILE_M, P1_TILE_N), stride=(P1_PIDX_RS, 1)), byte_alignment=16
    )
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(P1_TILE_M), byte_alignment=16)
    s_del = smem.allocate_tensor(Float32, cute.make_layout(P1_TILE_M), byte_alignment=16)
    s_live = smem.allocate_tensor(Int32, cute.make_layout(P1_TILE_M), byte_alignment=16)
    s_rsid = smem.allocate_tensor(Int32, cute.make_layout(P1_TILE_M), byte_alignment=16)
    s_csid = smem.allocate_tensor(Int32, cute.make_layout(P1_TILE_N), byte_alignment=16)
    s_rpos = smem.allocate_tensor(
        Float32, cute.make_layout((P1_TILE_M, 4), stride=(4, 1)), byte_alignment=16
    )
    s_cpos = smem.allocate_tensor(
        Float32, cute.make_layout((P1_TILE_N, 4), stride=(4, 1)), byte_alignment=16
    )
    if cutlass.const_expr(T > 4):
        s_kbox = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
    s_red = smem.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
    s_wcnt = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_klist = smem.allocate_tensor(Int32, cute.make_layout(P1_KEY_GROUP_MAX + 4), byte_alignment=16)
    c1 = Float32(1.0)
    a1 = Float32(0.0)
    b1 = Float32(0.0)
    m1 = Float32(0.0)
    cm_rdl = Float32(0.0)
    if not is_list:
        c1 = ld(mPar, Int64(4))
        a1 = ld(mPar, Int64(5))
        b1 = ld(mPar, Int64(6))
        m1 = ld(mPar, Int64(7))
        cm_rdl = cutoff_recip(mPar)
    sQt = tview(sQ)
    sKt = tview(sK)
    sdOt = tview(sdO)
    sPt = tview(sP)
    sdSt = tview(sdS)
    sPmt = tview(sPm)
    sdSmt = tview(sdSm)
    sPlt = tview(sPl)
    sdSlt = tview(sdSl)
    thr_sdp = tiled_mma_sdp.get_slice(tidx)
    thr_dkv = tiled_mma_dkv.get_slice(tidx)
    thr_dq = tiled_mma_dq.get_slice(tidx)
    acc_dK = cute.make_rmem_tensor(thr_dkv.partition_shape_C((P1_TILE_N, DH_)), Float32)
    acc_dV = cute.make_rmem_tensor(thr_dkv.partition_shape_C((P1_TILE_N, DH_)), Float32)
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
    tdVsdOt = cp_QdOt.partition_S(sdOt)
    tdKsQt = cp_QdOt.partition_S(sQt)
    tdQsdS = cp_dS.partition_S(sdS)
    tdVsPmt = cp_PdSt.partition_S(sPmt)
    tdKsdSmt = cp_PdSt.partition_S(sdSmt)
    tdQsdSm = cp_dS.partition_S(sdSm)
    tdVsPlt = cp_PdSt.partition_S(sPlt)
    tdKsdSlt = cp_PdSt.partition_S(sdSlt)
    tdQsdSl = cp_dS.partition_S(sdSl)
    tdQsKt = cp_Kt.partition_S(sKt)
    tPsP = r2s.partition_D(sP)
    tdSsdS = r2s.partition_D(sdS)
    tPsPm = r2s.partition_D(sPm)
    tdSsdSm = r2s.partition_D(sdSm)
    tPsPl = r2s.partition_D(sPl)
    tdSsdSl = r2s.partition_D(sdSl)
    cS = cute.make_identity_tensor((P1_TILE_M, P1_TILE_N))
    tScS = thr_sdp.partition_C(cS)
    cKV = cute.make_identity_tensor((P1_TILE_N, DH_))
    tdKcdK = thr_dkv.partition_C(cKV)
    cQ = cute.make_identity_tensor((P1_TILE_M, DH_))
    tdQcdQ = thr_dq.partition_C(cQ)
    gthr = gmem_copy.get_slice(tidx)
    tQcQ = gthr.partition_S(cQ)
    tKcK = gthr.partition_S(cKV)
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
    hbc = (p64 * Int64(H_) + h64) * N64
    hbl = (p64 * Int64(HL_) + h64) * NR64
    r0 = qs * P1_TILE_M
    rlen = NR - r0
    if rlen > P1_TILE_M:
        rlen = Int32(P1_TILE_M)
    qt64 = qs // P1_QUERY_SUBTILES
    tbb = p64 * Int64(T)
    live_head = ld(mThb, tbb + Int64(qt64)) >> h & 1 != 0
    run_blk = live_head or QS == 1 or KT == 1
    fine_list = False
    if cutlass.const_expr(T > 4):
        ptrbase = p64 * Int64((NR + 127) // 128 + 1)
        fine_list = ld(mRowptr, ptrbase + Int64((NR + 127) // 128)) == ld(mRowptr, ptrbase)
    f_rr, f_ri = row_raw_p1(
        mHm,
        mAmask,
        mSid,
        mLse,
        mDelta,
        mPos,
        p64,
        NR64,
        NR,
        N64,
        R0,
        h64,
        hb,
        r0,
        tidx,
        not is_list,
    )
    live_re, live_rn = run_raw_p1(mNrun, mRun, mNpair, p64, NR64, NR, r0, tidx, is_list)
    acc_dQb = cute.make_rmem_tensor(thr_dq.partition_shape_C((P1_TILE_M, DH_)), Float32)
    acc_dQb.fill(0.0)
    buf = Int32(0)
    if run_blk:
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
        cute.arch.cp_async_commit_group()
    nkb = Int32(KB) if run_blk else Int32(0)
    group_cursor = Int32(0)
    group_pair_end = Int32(0)
    nkey_cols = Int32(0)
    if cutlass.const_expr(KB > 1 and QS > 1):
        union_count = ld(mNrun, Int64(qs))
        key_lo = Int32(0)
        nkey_cols = union_count if run_blk else Int32(0)
        map_capacity = cutlass.min(Int32(N), Int32(P1_TILE_M) * KCAP)
        map_base = NR64 * Int64(RT) + Int64(qs) * Int64(map_capacity)
        key_ib = r0 + (tidx >> 2)
        if run_blk and tidx < 4 * P1_TILE_M and key_ib < NR:
            group_pair_end = live_rn[1]
        nkb = (nkey_cols + P1_TILE_N - 1) // P1_TILE_N
    elif cutlass.const_expr(KB > 1):
        key_mask = Int32(0)
        if is_list and run_blk:
            if cutlass.const_expr(T > 4):
                if fine_list and tidx < KB:
                    key_kt = kbk * KB + tidx
                    if key_kt < KT:
                        key_bm = p64 * Int64(2 * ((N + TILE - 1) // TILE) * NWT) + Int64(
                            key_kt
                        ) * Int64(NWT)
                        if ld(mBm, key_bm + Int64(qt64 >> 5)) >> (qt64 & 31) & 1 != 0:
                            key_mask = Int32(1) << tidx
            if not fine_list:
                key_ib = r0 + (tidx >> 2)
                if tidx < 4 * P1_TILE_M and key_ib < NR:
                    key_row = (p64 * NR64 + Int64(key_ib)) * KC64
                    key_lo = kbk * KB * P1_TILE_N
                    for key_k in cutlass.range(tidx & 3, live_rn[1], 4, unroll=4):
                        key_cj = ld(mPcol, key_row + Int64(key_k)) - key_lo
                        if key_cj >= 0 and key_cj < KB * P1_TILE_N:
                            key_mask = key_mask | (Int32(1) << (key_cj // P1_TILE_N))
        if not is_list and run_blk and not fine_list and tidx < KB:
            key_kt = kbk * KB + tidx
            if key_kt < KT:
                key_bm = (p64 * Int64(2) + Int64(grp)) * Int64((N + TILE - 1) // TILE) * Int64(
                    NWT
                ) + Int64(key_kt >> 1) * Int64(NWT)
                if ld(mBm, key_bm + Int64(qt64 >> 5)) >> (qt64 & 31) & 1 != 0:
                    key_mask = Int32(1) << tidx
        for key_o in cutlass.range_constexpr(5):
            key_mask = key_mask | cute.arch.shuffle_sync_bfly(key_mask, 1 << key_o)
        if lane == 0:
            s_wcnt[tidx // 32] = key_mask
        cute.arch.barrier()
        key_all = Int32(0)
        for key_w in cutlass.range_constexpr(NTHR // 32):
            key_all = key_all | s_wcnt[key_w]
        if tidx < 32:
            key_flag = Int32(0)
            if tidx < KB:
                key_flag = (key_all >> tidx) & 1
                if QS == 1:
                    key_flag = Int32(1)
            key_ballot = cute.arch.vote_ballot_sync(key_flag != 0)
            if key_flag != 0:
                s_klist[cute.arch.popc(key_ballot & ~(Int32(-1) << tidx))] = tidx
            if tidx == 0:
                s_klist[P1_KEY_GROUP_MAX] = cute.arch.popc(key_ballot)
        cute.arch.barrier()
        nkb = s_klist[P1_KEY_GROUP_MAX] if run_blk else Int32(0)
    kv_pend = Int32(0)
    key_start = Int32(0)
    key_step = LIST_PARTS if KB > 1 and QS > 1 else 1
    if cutlass.const_expr(KB > 1 and QS > 1):
        key_start = kbk
    for kk in cutlass.range(key_start, nkb, key_step):
        kt = kbk * KB + kk
        if cutlass.const_expr(KB > 1 and QS > 1):
            kt = kk
        if cutlass.const_expr(KB > 1 and QS == 1):
            kt = kbk * KB + s_klist[(kk + qs) % nkb]
        if kt < KT:
            if kv_pend != 0:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            c0 = kt * P1_TILE_N
            clen = N - c0
            if clen > P1_TILE_N:
                clen = Int32(P1_TILE_N)
            if cutlass.const_expr(KB > 1 and QS > 1):
                c0 = ld(mRun, map_base + Int64(kk * P1_TILE_N))
                clen = nkey_cols - kk * P1_TILE_N
                if clen > P1_TILE_N:
                    clen = Int32(P1_TILE_N)
            if live_head:
                if cutlass.const_expr(KB > 1 and QS > 1):
                    load_gather_tile_async(
                        gmem_copy,
                        gthr,
                        mK,
                        kb,
                        sk_n,
                        clen,
                        mRun,
                        map_base + Int64(kk * P1_TILE_N),
                        tKsK,
                        tKcK,
                    )
                    load_gather_tile_async(
                        gmem_copy,
                        gthr,
                        mV,
                        vb,
                        sv_n,
                        clen,
                        mRun,
                        map_base + Int64(kk * P1_TILE_N),
                        tVsV,
                        tKcK,
                    )
                else:
                    load_tile_async(
                        gmem_copy, gthr, mK, kb + Int64(c0) * Int64(sk_n), sk_n, clen, tKsK, tKcK
                    )
                    load_tile_async(
                        gmem_copy, gthr, mV, vb + Int64(c0) * Int64(sv_n), sv_n, clen, tVsV, tKcK
                    )
                cute.arch.cp_async_commit_group()
                kv_pend = Int32(1)
            acc_dK.fill(0.0)
            acc_dV.fill(0.0)
            if not is_list and tidx < P1_TILE_N:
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
                if cutlass.const_expr(T > 4):
                    box_lo = cute.make_rmem_tensor(cute.make_layout(3), Float32)
                    box_hi = cute.make_rmem_tensor(cute.make_layout(3), Float32)
                    box_lo.fill(Float32.inf)
                    box_hi.fill(-Float32.inf)
                    if csd >= 0:
                        box_lo[0] = px
                        box_lo[1] = py
                        box_lo[2] = pz
                        box_hi[0] = px
                        box_hi[1] = py
                        box_hi[2] = pz
                    for box_o in cutlass.range_constexpr(5):
                        for box_a in cutlass.range_constexpr(3):
                            box_lo[box_a] = cute.arch.fmin(
                                box_lo[box_a],
                                cute.arch.shuffle_sync_bfly(box_lo[box_a], 1 << box_o),
                            )
                            box_hi[box_a] = cute.arch.fmax(
                                box_hi[box_a],
                                cute.arch.shuffle_sync_bfly(box_hi[box_a], 1 << box_o),
                            )
                    if lane == 0:
                        for box_a in cutlass.range_constexpr(3):
                            s_kbox[box_a] = box_lo[box_a]
                            s_kbox[4 + box_a] = box_hi[box_a]
            if not is_list and tidx < 4:
                s_red[tidx] = Float32(0.0)
            dpa = Float32(0.0)
            dpb = Float32(0.0)
            dpc = Float32(0.0)
            dpt = Float32(0.0)
            rc1 = Float32(1.0)
            l2rc1 = Float32(0.0)
            kmab = Float32(0.0)
            if not is_list:
                rc1 = Float32(1.0) / c1
                l2rc1 = cute.math.log2(rc1, approx=False)
                kmab = m1 * b1 * a1
            cdx = Float32(0.0)
            cdy = Float32(0.0)
            cdz = Float32(0.0)
            rk0 = Int32(0)
            rk1 = Int32(0)
            gate_kt = kt >> 1
            gate_KT = (N + TILE - 1) // TILE
            bmb = (p64 * Int64(2) + Int64(grp)) * Int64(gate_KT) * Int64(NWT) + Int64(
                gate_kt
            ) * Int64(NWT)
            if fine_list and is_list:
                bmb = p64 * Int64(2 * gate_KT * NWT) + Int64(kt) * Int64(NWT)
            live_flag = Int32(0)
            c_rr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            c_ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
            c_rr.store(f_rr.load())
            c_ri.store(f_ri.load())
            rk0 = Int32(0)
            rk1 = Int32(0)
            map_row = tidx >> 2
            if map_row < P1_TILE_M:
                for map_col in cutlass.range_constexpr(P1_TILE_N // 4):
                    s_tile[map_row, (tidx & 3) + 4 * map_col] = Float32(-1.0)
            cute.arch.sync_warp()
            if is_list:
                if cutlass.const_expr(KB > 1 and QS > 1):
                    ir = r0 + (tidx >> 2)
                    if tidx < 4 * P1_TILE_M and ir < NR and live_head:
                        pair_row = (p64 * NR64 + Int64(ir)) * KC64
                        gather_end = key_lo + kk * P1_TILE_N + clen
                        pair_begin = group_cursor
                        if cutlass.const_expr(LIST_PARTS > 1):
                            gather_begin = key_lo + kk * P1_TILE_N
                            pair_begin = pair_column_bound(
                                mPcol, pair_row, group_cursor, group_pair_end, gather_begin
                            )
                        pair_end = pair_column_bound(
                            mPcol, pair_row, pair_begin, group_pair_end, gather_end
                        )
                        for pair_k in cutlass.range(pair_begin + (tidx & 3), pair_end, 4, unroll=4):
                            cj_rank = ld(mPcol, pair_row + Int64(pair_k))
                            local_col = cj_rank - key_lo - kk * P1_TILE_N
                            s_tile[ir - r0, local_col] = Float32(pair_k)
                            live_flag = Int32(1)
                        group_cursor = pair_end
                else:
                    rk0, rk1 = run_bounds(live_re, live_rn, gate_kt, tidx & 3)
                    ir = r0 + (tidx >> 2)
                    if tidx < 4 * P1_TILE_M and ir < NR and live_head:
                        if live_rn[0] > RT or live_rn[1] >= 1024 or N >= 32768 * TILE:
                            rk0, rk1 = stream_pair_bounds(
                                mPcol, (p64 * NR64 + Int64(ir)) * KC64, live_rn[1], c0
                            )
                        for pair_k in cutlass.range(rk0 + (tidx & 3), rk1, 4, unroll=4):
                            cj = ld(mPcol, (p64 * NR64 + Int64(ir)) * KC64 + Int64(pair_k))
                            if cj >= c0 and cj < c0 + P1_TILE_N:
                                s_tile[ir - r0, cj - c0] = Float32(pair_k)
                                live_flag = Int32(1)
            else:
                live_word = Int32(0)
                if not fine_list:
                    live_word = ld(mBm, bmb + Int64(qt64 >> 5))
                if live_word >> (qt64 & 31) & 1 != 0 and live_head:
                    if cutlass.const_expr(T > 4):
                        if (
                            tidx < P1_TILE_M
                            and c_rr[0] != Float32(0.0)
                            and c_ri[0] != 0
                            and c_ri[1] >= 0
                        ):
                            gx = cute.arch.fmax(
                                cute.arch.fmax(s_kbox[0] - c_rr[3], c_rr[3] - s_kbox[4]),
                                Float32(0.0),
                            )
                            gy = cute.arch.fmax(
                                cute.arch.fmax(s_kbox[1] - c_rr[4], c_rr[4] - s_kbox[5]),
                                Float32(0.0),
                            )
                            gz = cute.arch.fmax(
                                cute.arch.fmax(s_kbox[2] - c_rr[5], c_rr[5] - s_kbox[6]),
                                Float32(0.0),
                            )
                            box_empty = s_kbox[0] > s_kbox[4]
                            reject_x = (gx * gx) * (rc1 * rc1) >= Float32(1.0)
                            reject_y = (gy * gy) * (rc1 * rc1) >= Float32(1.0)
                            reject_z = (gz * gz) * (rc1 * rc1) >= Float32(1.0)
                            box_rc2 = rc1 * rc1
                            box_d2 = gx * gx + gy * gy + gz * gz
                            box_l2_safe = box_rc2 >= Float32(2.0**-96) and box_rc2 <= Float32(
                                2.0**96
                            )
                            reject_l2 = box_l2_safe and box_d2 * box_rc2 >= Float32(1.0001)
                            if box_empty or reject_x or reject_y or reject_z or reject_l2:
                                c_rr[0] = Float32(0.0)
                            else:
                                live_flag = Int32(1)
                    else:
                        live_flag = Int32(1)
            live_ballot = cute.arch.vote_ballot_sync(live_flag != 0)
            if lane == 0:
                s_wcnt[tidx // 32] = live_ballot
            cute.arch.barrier()
            live_any = Int32(0)
            for live_w in cutlass.range_constexpr(NTHR // 32):
                live_any = live_any | s_wcnt[live_w]
            active = live_any != 0 and live_head
            if active:
                if tidx < P1_TILE_M:
                    lv = Int32(0)
                    if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and (c_ri[1] >= 0):
                        lv = Int32(1)
                    s_live[tidx] = lv
                    s_lse[tidx] = c_rr[1]
                    s_del[tidx] = c_rr[2]
                    s_rsid[tidx] = c_ri[1] if lv != 0 else Int32(-1)
                    s_rpos[tidx, 0] = c_rr[3]
                    s_rpos[tidx, 1] = c_rr[4]
                    s_rpos[tidx, 2] = c_rr[5]
                cute.arch.cp_async_wait_group(0)
                kv_pend = Int32(0)
                cute.arch.barrier()
                acc_S = cute.make_rmem_tensor(
                    thr_sdp.partition_shape_C((P1_TILE_M, P1_TILE_N)), Float32
                )
                acc_S.fill(0.0)
                acc_dP = cute.make_rmem_tensor(
                    thr_sdp.partition_shape_C((P1_TILE_M, P1_TILE_N)), Float32
                )
                acc_dP.fill(0.0)
                nel = cute.size(acc_S)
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
                    offs.append(roff)
                    if idxf >= Float32(0.0):
                        cute.autovec_copy(
                            cute.make_tensor(
                                gptr(mRecA, roff * Int64(4), Float32, 8), cute.make_layout(2)
                            ),
                            recs[None, e],
                        )
                        fqs[e] = ld(mRecA, roff * Int64(4) + Int64(2))
                if not is_list:
                    gemm_ss(
                        tiled_mma_sdp,
                        acc_S,
                        tSrQ,
                        tSrK,
                        tSsQ[None, None, None, buf],
                        tSsK,
                        cp_QdO,
                        cp_KV,
                    )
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
                if is_list:
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        pv = recs[0, e]
                        dsv = pv * (acc_dP[e] + recs[1, e] - s_del[r])
                        acc_S[e] = pv
                        acc_dP[e] = dsv * fqs[e]
                        if s_tile[r, c] >= Float32(0.0):
                            st(mRecA, offs[e] * Int64(4) + Int64(2), dsv)
                else:
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        ok = s_live[r] != 0 and s_rsid[r] == s_csid[c]
                        pv = Float32(0.0)
                        dsv = Float32(0.0)
                        kcv = Float32(0.0)
                        if ok:
                            dx = s_rpos[r, 0] - s_cpos[c, 0]
                            dy = s_rpos[r, 1] - s_cpos[c, 1]
                            dz = s_rpos[r, 2] - s_cpos[c, 2]
                            d2 = dx * dx + dy * dy + dz * dz
                            if d2 * (rc1 * rc1) < Float32(1.0):
                                env, tim, l2x, l2i = env_d2(d2, rc1, l2rc1, a1, b1)
                                czl, cfq, cgd, cpt = cm_dense_pair(acc_S[e], d2, scale, c1, cm_rdl)
                                if env > Float32(0.0):
                                    pv = cute.math.exp2(
                                        ((czl + m1 * (Float32(1.0) - env)) - s_lse[r])
                                        * Float32(LOG2E),
                                        approx=True,
                                        ftz=True,
                                    )
                                dsz = pv * (acc_dP[e] - s_del[r])
                                if want_params != 0:
                                    dpa = dpa + dsz * tim
                                    dpb = dpb + dsz * (tim * l2x)
                                    dpc = dpc + dsz * (env * l2i)
                                    dpt = dpt + dsz * cpt
                                if want_geom != 0:
                                    if dsz != Float32(0.0) and d2 > Float32(1e-12):
                                        kcv = dsz * (
                                            kmab * tim * cute.math.rcp(d2, approx=True) + cgd
                                        )
                                dsv = dsz * cfq
                        acc_S[e] = pv
                        acc_dP[e] = dsv
                        if want_geom != 0:
                            s_tile[r, c] = kcv
                rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rP.store(acc_S.load().to(BFloat16))
                rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdS.store(acc_dP.load().to(BFloat16))
                resP = acc_S.load() - rP.load().to(Float32)
                resS = acc_dP.load() - rdS.load().to(Float32)
                rPm = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPm.store(resP.to(BFloat16))
                rdSm = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdSm.store(resS.to(BFloat16))
                rPl = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPl.store((resP - rPm.load().to(Float32)).to(BFloat16))
                rdSl = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdSl.store((resS - rdSm.load().to(Float32)).to(BFloat16))
                cute.copy(r2s, r2s.retile(rP), tPsP)
                cute.copy(r2s, r2s.retile(rdS), tdSsdS)
                cute.copy(r2s, r2s.retile(rPm), tPsPm)
                cute.copy(r2s, r2s.retile(rdSm), tdSsdSm)
                cute.copy(r2s, r2s.retile(rPl), tPsPl)
                cute.copy(r2s, r2s.retile(rdSl), tdSsdSl)
                cute.arch.barrier()
                gemm_ss(
                    tiled_mma_dkv,
                    acc_dV,
                    tdVrP,
                    tdVrdO,
                    tdVsPt,
                    tdVsdOt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                gemm_ss(
                    tiled_mma_dkv,
                    acc_dV,
                    tdVrP,
                    tdVrdO,
                    tdVsPmt,
                    tdVsdOt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                gemm_ss(
                    tiled_mma_dkv,
                    acc_dV,
                    tdVrP,
                    tdVrdO,
                    tdVsPlt,
                    tdVsdOt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                gemm_ss(
                    tiled_mma_dkv,
                    acc_dK,
                    tdKrdS,
                    tdKrQ,
                    tdKsdSt,
                    tdKsQt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                gemm_ss(
                    tiled_mma_dkv,
                    acc_dK,
                    tdKrdS,
                    tdKrQ,
                    tdKsdSmt,
                    tdKsQt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                gemm_ss(
                    tiled_mma_dkv,
                    acc_dK,
                    tdKrdS,
                    tdKrQ,
                    tdKsdSlt,
                    tdKsQt[None, None, None, buf],
                    cp_PdSt,
                    cp_QdOt,
                )
                acc_dQ = acc_dQb
                gemm_ss(tiled_mma_dq, acc_dQ, tdQrdS, tdQrK, tdQsdS, tdQsKt, cp_dS, cp_Kt)
                gemm_ss(tiled_mma_dq, acc_dQ, tdQrdS, tdQrK, tdQsdSm, tdQsKt, cp_dS, cp_Kt)
                gemm_ss(tiled_mma_dq, acc_dQ, tdQrdS, tdQrK, tdQsdSl, tdQsKt, cp_dS, cp_Kt)
                if not is_list and want_geom != 0:
                    if tidx < 2 * P1_TILE_M:
                        rw = tidx & (P1_TILE_M - 1)
                        ch = (tidx // P1_TILE_M) * (P1_TILE_N // 2)
                        sx = Float32(0.0)
                        sy = Float32(0.0)
                        sz = Float32(0.0)
                        prx = s_rpos[rw, 0]
                        pry = s_rpos[rw, 1]
                        prz = s_rpos[rw, 2]
                        for cc in cutlass.range_constexpr(P1_TILE_N // 2):
                            kc_ = s_tile[rw, ch + cc]
                            sx = sx + kc_ * (prx - s_cpos[ch + cc, 0])
                            sy = sy + kc_ * (pry - s_cpos[ch + cc, 1])
                            sz = sz + kc_ * (prz - s_cpos[ch + cc, 2])
                        if s_live[rw] != 0:
                            pb3 = (p64 * N64 + Int64(R0 + r0 + rw)) * Int64(3)
                            cute.arch.atomic_add(mDpos.iterator + pb3, sx)
                            cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(1)), sy)
                            cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(2)), sz)
                    elif tidx < 2 * P1_TILE_M + 2 * P1_TILE_N:
                        gc = tidx - 2 * P1_TILE_M
                        cc2 = gc & (P1_TILE_N - 1)
                        rh = (gc // P1_TILE_N) * (P1_TILE_M // 2)
                        pcx = s_cpos[cc2, 0]
                        pcy = s_cpos[cc2, 1]
                        pcz = s_cpos[cc2, 2]
                        for rr4 in cutlass.range_constexpr(P1_TILE_M // 2):
                            kc_ = s_tile[rh + rr4, cc2]
                            cdx = cdx + kc_ * (pcx - s_rpos[rh + rr4, 0])
                            cdy = cdy + kc_ * (pcy - s_rpos[rh + rr4, 1])
                            cdz = cdz + kc_ * (pcz - s_rpos[rh + rr4, 2])
            odd = lane & 1 != 0
            for m4 in cutlass.range_constexpr(cute.size(acc_dK) // 4):
                k0 = acc_dK[4 * m4] * scale
                k1 = acc_dK[4 * m4 + 1] * scale
                k2 = acc_dK[4 * m4 + 2] * scale
                k3 = acc_dK[4 * m4 + 3] * scale
                v0 = acc_dV[4 * m4]
                v1 = acc_dV[4 * m4 + 1]
                v2 = acc_dV[4 * m4 + 2]
                v3 = acc_dV[4 * m4 + 3]
                kp0 = cute.arch.shuffle_sync_bfly(k0 if odd else k2, 1)
                kp1 = cute.arch.shuffle_sync_bfly(k1 if odd else k3, 1)
                vp0 = cute.arch.shuffle_sync_bfly(v0 if odd else v2, 1)
                vp1 = cute.arch.shuffle_sync_bfly(v1 if odd else v3, 1)
                vk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                vv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                vk[0] = kp0 if odd else k0
                vk[1] = kp1 if odd else k1
                vk[2] = k2 if odd else kp0
                vk[3] = k3 if odd else kp1
                vv[0] = vp0 if odd else v0
                vv[1] = vp1 if odd else v1
                vv[2] = v2 if odd else vp0
                vv[3] = v3 if odd else vp1
                c = Int32(tdKcdK[4 * m4 + 2][0]) if odd else Int32(tdKcdK[4 * m4][0])
                dcol = Int32(tdKcdK[4 * m4 + 2][1]) - 2 if odd else Int32(tdKcdK[4 * m4][1])
                if c < clen:
                    jj = c0 + c
                    if cutlass.const_expr(KB > 1 and QS > 1):
                        jj = ld(mRun, map_base + Int64(kk * P1_TILE_N + c))
                    if QS == 1:
                        bk = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        bv = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        bk.store(vk.load().to(BFloat16))
                        bv.store(vv.load().to(BFloat16))
                        ko = dkb + Int64(jj) * Int64(sdk_n) + Int64(dcol)
                        vo = dvb + Int64(jj) * Int64(sdv_n) + Int64(dcol)
                        cute.autovec_copy(
                            bk, cute.make_tensor(gptr(mDk, ko, BFloat16, 8), cute.make_layout(4))
                        )
                        cute.autovec_copy(
                            bv, cute.make_tensor(gptr(mDv, vo, BFloat16, 8), cute.make_layout(4))
                        )
                    else:
                        wo = (hbc + Int64(jj)) * Int64(DH_) + Int64(dcol)
                        if (
                            vk[0] != Float32(0.0)
                            or vk[1] != Float32(0.0)
                            or vk[2] != Float32(0.0)
                            or vk[3] != Float32(0.0)
                        ):
                            cute.arch.atomic_add(gptr(mDkw, wo, Float32, 16), vk.load())
                        if (
                            vv[0] != Float32(0.0)
                            or vv[1] != Float32(0.0)
                            or vv[2] != Float32(0.0)
                            or vv[3] != Float32(0.0)
                        ):
                            cute.arch.atomic_add(gptr(mDvw, wo, Float32, 16), vv.load())
            cute.arch.cp_async_wait_group(0)
            if not is_list:
                if want_params != 0:
                    dpa = cute.arch.warp_reduction_sum(dpa)
                    dpb = cute.arch.warp_reduction_sum(dpb)
                    dpc = cute.arch.warp_reduction_sum(dpc)
                    dpt = cute.arch.warp_reduction_sum(dpt)
                    if lane == 0:
                        cute.arch.atomic_add(s_red.iterator, dpa)
                        cute.arch.atomic_add(s_red.iterator + 1, dpb)
                        cute.arch.atomic_add(s_red.iterator + 2, dpc)
                        cute.arch.atomic_add(s_red.iterator + 3, dpt)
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
                            mDpar.iterator + (p64 * Int64(6) + Int64(5)),
                            s_red[2] * (-m1 * Float32(LN2)),
                        )
                if want_geom != 0:
                    if tidx >= 2 * P1_TILE_M and tidx < 2 * P1_TILE_M + 2 * P1_TILE_N:
                        cc3 = (tidx - 2 * P1_TILE_M) & (P1_TILE_N - 1)
                        if cc3 < clen and (
                            cdx != Float32(0.0) or cdy != Float32(0.0) or cdz != Float32(0.0)
                        ):
                            pb4 = (p64 * N64 + Int64(c0 + cc3)) * Int64(3)
                            cute.arch.atomic_add(mDpos.iterator + pb4, cdx)
                            cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(1)), cdy)
                            cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(2)), cdz)
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()
    if tidx < P1_TILE_M:
        lv = Int32(0)
        if f_rr[0] != Float32(0.0) and f_ri[0] != 0 and f_ri[1] >= 0:
            lv = Int32(1)
        s_live[tidx] = lv
    cute.arch.barrier()
    odd = lane & 1 != 0
    for m4 in cutlass.range_constexpr(cute.size(acc_dQb) // 4):
        x0 = acc_dQb[4 * m4] * scale
        x1 = acc_dQb[4 * m4 + 1] * scale
        x2 = acc_dQb[4 * m4 + 2] * scale
        x3 = acc_dQb[4 * m4 + 3] * scale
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
        if DQ_KT == 1:
            if r0 + r < NR:
                bq4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                bq4.fill(0.0)
                if s_live[r] != 0:
                    bq4.store(v4.load().to(BFloat16))
                qout = (
                    p64 * Int64(sdq_p)
                    + h64 * Int64(sdq_h)
                    + Int64(r0 + r) * Int64(sdq_n)
                    + Int64(dcol)
                )
                cute.autovec_copy(
                    bq4, cute.make_tensor(gptr(mDq, qout, BFloat16, 8), cute.make_layout(4))
                )
        else:
            if s_live[r] != 0 and (
                v4[0] != Float32(0.0)
                or v4[1] != Float32(0.0)
                or v4[2] != Float32(0.0)
                or (v4[3] != Float32(0.0))
            ):
                qo = (hb + Int64(r0 + r)) * Int64(DH_) + Int64(dcol)
                cute.arch.atomic_add(gptr(mDqw, qo, Float32, 16), v4.load())


@cute.jit
def load_dense_query_tma(
    tma_q: cute.CopyAtom,
    tma_go: cute.CopyAtom,
    tq: cute.Tensor,
    tgo: cute.Tensor,
    sQ: cute.Tensor,
    sdO: cute.Tensor,
    qbar,
    r0: Int32,
    h: Int32,
):
    qwin = cute.domain_offset((r0, 0, h), tq)
    gowin = cute.domain_offset((r0, 0, h), tgo)
    gQ = cute.local_tile(qwin, (DENSE_TILE_M, DH_, 1), (0, 0, 0))
    gGo = cute.local_tile(gowin, (DENSE_TILE_M, DH_, 1), (0, 0, 0))
    tQsQ, tQgQ = cpasync.tma_partition(
        tma_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(gQ, 0, 3)
    )
    tGosGo, tGogGo = cpasync.tma_partition(
        tma_go, 0, cute.make_layout(1), cute.group_modes(sdO, 0, 3), cute.group_modes(gGo, 0, 3)
    )
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(qbar, 2 * DENSE_TILE_M * DH_ * 2)
    cute.copy(tma_q, tQgQ, tQsQ, tma_bar_ptr=qbar)
    cute.copy(tma_go, tGogGo, tGosGo, tma_bar_ptr=qbar)


@cute.jit
def attn_dense_wgtrans_body_small(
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
    mRowptr: cute.Tensor,
    mThb: cute.Tensor,
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mRecA: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    QS: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
    KCAP: Int32,
    NR: cutlass.Constexpr[int],
    R0: Int32,
    KT: cutlass.Constexpr[int],
    scale: Float32,
    want_geom: cutlass.Constexpr[bool],
    want_params: cutlass.Constexpr[bool],
    sq_p: cutlass.Constexpr[int],
    sq_h: cutlass.Constexpr[int],
    sq_n: Int32,
    sk_p: cutlass.Constexpr[int],
    sk_h: cutlass.Constexpr[int],
    sk_n: Int32,
    sv_p: cutlass.Constexpr[int],
    sv_h: cutlass.Constexpr[int],
    sv_n: Int32,
    sgo_p: cutlass.Constexpr[int],
    sgo_n: Int32,
    sgo_h: cutlass.Constexpr[int],
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
    tiled_mma_sdp: cute.TiledMma,
    tiled_mma_dkv: cute.TiledMma,
    tiled_mma_dq: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    OUT_QS: cutlass.Constexpr[int],
    tma_q: cute.CopyAtom | None,
    tma_go: cute.CopyAtom | None,
    tq: cute.Tensor | None,
    tgo: cute.Tensor | None,
    USE_TMA: cutlass.Constexpr[bool],
    CTA_KX: Int32,
    CTA_H: Int32,
    CTA_P: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    kx, h, p = CTA_KX, CTA_H, CTA_P
    NPART = min(QS, DENSE_QUERY_PARTS)
    kt = kx // NPART
    qs = kx - kt * NPART
    lane = cute.arch.lane_idx()
    N64 = Int64(N)
    NR64 = Int64(NR)
    p64 = Int64(p)
    h64 = Int64(h)
    KC64 = Int64(KCAP)
    is_list = False
    grp = Int32(1)
    if is_list:
        grp = Int32(0)
    wg_katom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, BFloat16)
    sQK_layout = cute.tile_to_shape(wg_katom, (DENSE_TILE_N, DH_), (0, 1))
    sQK1_layout = cute.tile_to_shape(wg_katom, (DENSE_TILE_M, DH_, 1), (0, 1, 2))
    sPS_atom = warpgroup.make_smem_layout_atom(
        warpgroup.SmemLayoutAtomKind.K_SW32
        if DENSE_TILE_N == 16
        else warpgroup.SmemLayoutAtomKind.K_SW64,
        BFloat16,
    )
    sPS_layout = cute.tile_to_shape(sPS_atom, (DENSE_TILE_M, DENSE_TILE_N), (0, 1))
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(
        BFloat16, sQK_layout.outer, byte_alignment=1024, swizzle=sQK_layout.inner
    )
    sV = smem.allocate_tensor(
        BFloat16, sQK_layout.outer, byte_alignment=1024, swizzle=sQK_layout.inner
    )
    sQraw = smem.allocate_tensor(
        BFloat16, cute.make_layout(DENSE_TILE_M * DH_), byte_alignment=1024
    )
    sQ = cute.make_tensor(cute.recast_ptr(sQraw.iterator, sQK1_layout.inner), sQK1_layout.outer)
    sdOraw = smem.allocate_tensor(
        BFloat16, cute.make_layout(DENSE_TILE_M * DH_), byte_alignment=1024
    )
    sdO = cute.make_tensor(cute.recast_ptr(sdOraw.iterator, sQK1_layout.inner), sQK1_layout.outer)
    sP = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sdS = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sPm = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sdSm = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sPl = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sdSl = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    s_tile = smem.allocate_tensor(
        Float32,
        cute.make_layout((DENSE_TILE_M, DENSE_TILE_N), stride=(DENSE_PIDX_RS, 1)),
        byte_alignment=16,
    )
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_del = smem.allocate_tensor(Float32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_live = smem.allocate_tensor(Int32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_rsid = smem.allocate_tensor(Int32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_csid = smem.allocate_tensor(Int32, cute.make_layout(DENSE_TILE_N), byte_alignment=16)
    s_rpos = smem.allocate_tensor(
        Float32, cute.make_layout((DENSE_TILE_M, 4), stride=(1, DENSE_TILE_M)), byte_alignment=16
    )
    s_cpos = smem.allocate_tensor(
        Float32, cute.make_layout((DENSE_TILE_N, 4), stride=(1, DENSE_TILE_N)), byte_alignment=16
    )
    s_red = smem.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
    s_wcnt = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_kbox = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
    if cutlass.const_expr(USE_TMA):
        qbar = smem.allocate_array(Int64, 1)
        if tidx < 32:
            cpasync.prefetch_descriptor(tma_q)
            cpasync.prefetch_descriptor(tma_go)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(qbar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
    qphase = Int32(0)
    c1 = Float32(1.0)
    a1 = Float32(0.0)
    b1 = Float32(0.0)
    m1 = Float32(0.0)
    cm_rdl = Float32(0.0)
    if not is_list:
        c1 = ld(mPar, Int64(4))
        a1 = ld(mPar, Int64(5))
        b1 = ld(mPar, Int64(6))
        m1 = ld(mPar, Int64(7))
        cm_rdl = cutoff_recip(mPar)
    c0 = kt * DENSE_TILE_N
    clen = N - c0
    if clen > DENSE_TILE_N:
        clen = Int32(DENSE_TILE_N)
    sQt = tview(sQ)
    sKt = tview(sK)
    sdOt = tview(sdO)
    sPt = tview(sP)
    sdSt = tview(sdS)
    sPmt = tview(sPm)
    sdSmt = tview(sdSm)
    sPlt = tview(sPl)
    sdSlt = tview(sdSl)
    thr_sdp = tiled_mma_sdp.get_slice(tidx)
    thr_dkv = tiled_mma_dkv.get_slice(tidx)
    thr_dq = tiled_mma_dq.get_slice(tidx)
    acc_dK = cute.make_rmem_tensor(thr_dkv.partition_shape_C((DH_, DENSE_TILE_N)), Float32)
    acc_dV = cute.make_rmem_tensor(thr_dkv.partition_shape_C((DH_, DENSE_TILE_N)), Float32)
    acc_dK.fill(0.0)
    acc_dV.fill(0.0)
    wg_base = cute.arch.make_warp_uniform(tidx // 128) * 128
    desc_sdp = tiled_mma_sdp.get_slice(wg_base)
    desc_dkv = tiled_mma_dkv.get_slice(wg_base)
    desc_dq = tiled_mma_dq.get_slice(wg_base)
    tSrQ = tiled_mma_sdp.make_fragment_A(desc_sdp.partition_A(sQ[None, None, 0]))
    tSrK = tiled_mma_sdp.make_fragment_B(desc_sdp.partition_B(sK))
    tdPrdO = tiled_mma_sdp.make_fragment_A(desc_sdp.partition_A(sdO[None, None, 0]))
    tdPrV = tiled_mma_sdp.make_fragment_B(desc_sdp.partition_B(sV))
    sdO_dkv = cute.local_tile(sdOt[None, None, 0], (DH_, DENSE_QUERY_M), (0, 0))
    sQ_dkv = cute.local_tile(sQt[None, None, 0], (DH_, DENSE_QUERY_M), (0, 0))
    tdVrdO = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sdO_dkv))
    tdKrQ = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sQ_dkv))
    tdVrP = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sPt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdVrPm = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sPmt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdVrPl = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sPlt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdKrdS = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sdSt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdKrdSm = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sdSmt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdKrdSl = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sdSlt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdQrdS = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdS))
    tdQrdSm = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdSm))
    tdQrdSl = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdSl))
    tdQrK = tiled_mma_dq.make_fragment_B(desc_dq.partition_B(sKt))
    r2s = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32),
        tiled_mma_sdp,
    ).get_slice(tidx)
    tPsP = r2s.partition_D(sP)
    tdSsdS = r2s.partition_D(sdS)
    tPsPm = r2s.partition_D(sPm)
    tdSsdSm = r2s.partition_D(sdSm)
    tPsPl = r2s.partition_D(sPl)
    tdSsdSl = r2s.partition_D(sdSl)
    cS = cute.make_identity_tensor((DENSE_TILE_M, DENSE_TILE_N))
    tScS = thr_sdp.partition_C(cS)
    cKV = cute.make_identity_tensor((DENSE_TILE_N, DH_))
    tdKcdK = thr_dkv.partition_C(cute.make_identity_tensor((DH_, DENSE_TILE_N)))
    cQ = cute.make_identity_tensor((DENSE_TILE_M, DH_))
    tdQcdQ = thr_dq.partition_C(cQ)
    gthr = gmem_copy.get_slice(tidx)
    tQcQ = gthr.partition_S(cQ)
    tKcK = gthr.partition_S(cKV)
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
    hbc = (p64 * Int64(H_) + h64) * N64
    hbl = (p64 * Int64(HL_) + h64) * NR64
    load_tile_async(gmem_copy, gthr, mK, kb + Int64(c0) * Int64(sk_n), sk_n, clen, tKsK, tKcK)
    load_tile_async(gmem_copy, gthr, mV, vb + Int64(c0) * Int64(sv_n), sv_n, clen, tVsV, tKcK)
    cute.arch.cp_async_commit_group()
    if not is_list and tidx < 32:
        j = c0 + tidx
        csd = Int32(-2)
        px = Float32(0.0)
        py = Float32(0.0)
        pz = Float32(0.0)
        if tidx < DENSE_TILE_N and j < N:
            rowc = p64 * N64 + Int64(j)
            if ld(mAmask, rowc) != 0:
                csd = ld(mSid, rowc)
                if csd < 0:
                    csd = Int32(-2)
            px = ld(mPos, rowc * Int64(3))
            py = ld(mPos, rowc * Int64(3) + Int64(1))
            pz = ld(mPos, rowc * Int64(3) + Int64(2))
        if tidx < DENSE_TILE_N:
            s_csid[tidx] = csd
            s_cpos[tidx, 0] = px
            s_cpos[tidx, 1] = py
            s_cpos[tidx, 2] = pz
        if cutlass.const_expr(QS > DENSE_AABB_MIN_QUERY_TILES):
            box_lo = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            box_hi = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            box_lo.fill(Float32.inf)
            box_hi.fill(-Float32.inf)
            if csd >= 0:
                box_lo[0] = px
                box_lo[1] = py
                box_lo[2] = pz
                box_hi[0] = px
                box_hi[1] = py
                box_hi[2] = pz
            for box_o in cutlass.range_constexpr(5):
                for box_a in cutlass.range_constexpr(3):
                    box_lo[box_a] = cute.arch.fmin(
                        box_lo[box_a], cute.arch.shuffle_sync_bfly(box_lo[box_a], 1 << box_o)
                    )
                    box_hi[box_a] = cute.arch.fmax(
                        box_hi[box_a], cute.arch.shuffle_sync_bfly(box_hi[box_a], 1 << box_o)
                    )
            if lane == 0:
                for box_a in cutlass.range_constexpr(3):
                    s_kbox[box_a] = box_lo[box_a]
                    s_kbox[4 + box_a] = box_hi[box_a]
    if not is_list and tidx < 4:
        s_red[tidx] = Float32(0.0)
    for e in cutlass.range_constexpr(DENSE_TILE_M * DENSE_TILE_N // NTHR):
        t_ = tidx + e * NTHR
        s_tile[t_ // DENSE_TILE_N, t_ % DENSE_TILE_N] = Float32(-1.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    dpc = Float32(0.0)
    dpt = Float32(0.0)
    rc1 = Float32(1.0)
    l2rc1 = Float32(0.0)
    kmab = Float32(0.0)
    if not is_list:
        rc1 = Float32(1.0) / c1
        l2rc1 = cute.math.log2(rc1, approx=False)
        kmab = m1 * b1 * a1
    cdx = Float32(0.0)
    cdy = Float32(0.0)
    cdz = Float32(0.0)
    _rk0 = Int32(0)
    _rk1 = Int32(0)
    gate_kt = kt * DENSE_TILE_N // TILE
    gate_KT = (N + TILE - 1) // TILE
    bmb = (p64 * Int64(2) + Int64(grp)) * Int64(gate_KT) * Int64(NWT) + Int64(gate_kt) * Int64(NWT)
    tbb = p64 * Int64(T)
    ptrbase = p64 * Int64((NR + 127) // 128 + 1)
    dense_csr_live = ld(mRowptr, ptrbase + Int64((NR + 127) // 128)) != ld(mRowptr, ptrbase)
    active = False
    _buf = Int32(0)
    prefetched_qt = Int32(-1)
    for qt_cur in cutlass.range(qs, QS, NPART):
        if cutlass.const_expr(USE_TMA):
            if prefetched_qt >= 0:
                cute.arch.mbarrier_wait(qbar, qphase)
                qphase = qphase ^ Int32(1)
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        q_preloaded = prefetched_qt == qt_cur
        prefetched_qt = Int32(-1)
        gate_qt = qt_cur // DENSE_QUERY_SUBTILES
        live_hw = ld(mThb, tbb + Int64(gate_qt))
        live_word = ld(mBm, bmb + Int64(gate_qt >> 5))
        live_head = live_hw >> h & 1 != 0
        active = dense_csr_live and live_word >> (gate_qt & 31) & 1 != 0 and live_head
        if active:
            r0 = qt_cur * DENSE_QUERY_M
            rlen = NR - r0
            if rlen > DENSE_QUERY_M:
                rlen = Int32(DENSE_QUERY_M)
            c_rr, c_ri = row_raw_dense(
                mHm,
                mAmask,
                mSid,
                mLse,
                mDelta,
                mPos,
                p64,
                NR64,
                NR,
                N64,
                R0,
                h64,
                hb,
                r0,
                tidx,
                not is_list,
            )
            box_live = True
            if cutlass.const_expr(QS > DENSE_AABB_MIN_QUERY_TILES):
                box_flag = Int32(0)
                if tidx < DENSE_TILE_M:
                    if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and c_ri[1] >= 0:
                        gx = cute.arch.fmax(
                            cute.arch.fmax(s_kbox[0] - c_rr[3], c_rr[3] - s_kbox[4]), Float32(0.0)
                        )
                        gy = cute.arch.fmax(
                            cute.arch.fmax(s_kbox[1] - c_rr[4], c_rr[4] - s_kbox[5]), Float32(0.0)
                        )
                        gz = cute.arch.fmax(
                            cute.arch.fmax(s_kbox[2] - c_rr[5], c_rr[5] - s_kbox[6]), Float32(0.0)
                        )
                        box_rc2 = rc1 * rc1
                        box_empty = s_kbox[0] > s_kbox[4]
                        reject_x = (gx * gx) * box_rc2 >= Float32(1.0)
                        reject_y = (gy * gy) * box_rc2 >= Float32(1.0)
                        reject_z = (gz * gz) * box_rc2 >= Float32(1.0)
                        box_d2 = gx * gx + gy * gy + gz * gz
                        box_l2_safe = box_rc2 >= Float32(2.0**-96) and box_rc2 <= Float32(2.0**96)
                        reject_l2 = box_l2_safe and box_d2 * box_rc2 >= Float32(1.0001)
                        if box_empty or reject_x or reject_y or reject_z or reject_l2:
                            c_rr[0] = Float32(0.0)
                        else:
                            box_flag = Int32(1)
                    box_ballot = cute.arch.vote_ballot_sync(box_flag != 0)
                    if lane == 0:
                        s_wcnt[tidx // 32] = box_ballot
                cute.arch.barrier()
                box_bits = Int32(0)
                for box_w in cutlass.range_constexpr((DENSE_TILE_M + 31) // 32):
                    box_bits = box_bits | s_wcnt[box_w]
                box_live = box_bits != 0
            if box_live:
                if not q_preloaded:
                    if cutlass.const_expr(USE_TMA):
                        if tidx < 32:
                            load_dense_query_tma(tma_q, tma_go, tq, tgo, sQ, sdO, qbar, r0, h)
                    else:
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
                        cute.arch.cp_async_commit_group()
                if tidx < DENSE_TILE_M:
                    lv = Int32(0)
                    if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and (c_ri[1] >= 0):
                        lv = Int32(1)
                    s_live[tidx] = lv
                    s_lse[tidx] = c_rr[1]
                    s_del[tidx] = c_rr[2]
                    s_rsid[tidx] = c_ri[1] if lv != 0 else Int32(-1)
                    s_rpos[tidx, 0] = c_rr[3]
                    s_rpos[tidx, 1] = c_rr[4]
                    s_rpos[tidx, 2] = c_rr[5]
                if cutlass.const_expr(USE_TMA):
                    if not q_preloaded:
                        cute.arch.mbarrier_wait(qbar, qphase)
                        qphase = qphase ^ Int32(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                acc_S = cute.make_rmem_tensor(
                    thr_sdp.partition_shape_C((DENSE_TILE_M, DENSE_TILE_N)), Float32
                )
                acc_S.fill(0.0)
                acc_dP = cute.make_rmem_tensor(
                    thr_sdp.partition_shape_C((DENSE_TILE_M, DENSE_TILE_N)), Float32
                )
                acc_dP.fill(0.0)
                cute.arch.fence_view_async_shared()
                tiled_mma_sdp.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.fence()
                cute.gemm(tiled_mma_sdp, acc_S, tSrQ, tSrK, acc_S)
                cute.gemm(tiled_mma_sdp, acc_dP, tdPrdO, tdPrV, acc_dP)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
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
                        offs.append(roff)
                        if idxf >= Float32(0.0):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mRecA, roff * Int64(4), Float32, 8), cute.make_layout(2)
                                ),
                                recs[None, e],
                            )
                            fqs[e] = ld(mRecA, roff * Int64(4) + Int64(2))
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        pv = recs[0, e]
                        dsv = pv * (acc_dP[e] + recs[1, e] - s_del[r])
                        acc_S[e] = pv
                        acc_dP[e] = dsv * fqs[e]
                        if s_tile[r, c] >= Float32(0.0):
                            st(mRecA, offs[e] * Int64(4) + Int64(2), dsv)
                else:
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        ok = s_live[r] != 0 and s_rsid[r] == s_csid[c]
                        pv = Float32(0.0)
                        dsv = Float32(0.0)
                        kcv = Float32(0.0)
                        if ok:
                            dx = s_rpos[r, 0] - s_cpos[c, 0]
                            dy = s_rpos[r, 1] - s_cpos[c, 1]
                            dz = s_rpos[r, 2] - s_cpos[c, 2]
                            d2 = dx * dx + dy * dy + dz * dz
                            if d2 * (rc1 * rc1) < Float32(1.0):
                                env, tim, l2x, l2i = env_d2(d2, rc1, l2rc1, a1, b1)
                                czl, cfq, cgd, cpt = cm_dense_pair(acc_S[e], d2, scale, c1, cm_rdl)
                                if env > Float32(0.0):
                                    pv = cute.math.exp2(
                                        ((czl + m1 * (Float32(1.0) - env)) - s_lse[r])
                                        * Float32(LOG2E),
                                        approx=True,
                                        ftz=True,
                                    )
                                dsz = pv * (acc_dP[e] - s_del[r])
                                if want_params != 0:
                                    dpa = dpa + dsz * tim
                                    dpb = dpb + dsz * (tim * l2x)
                                    dpc = dpc + dsz * (env * l2i)
                                    dpt = dpt + dsz * cpt
                                if want_geom != 0:
                                    if dsz != Float32(0.0) and d2 > Float32(1e-12):
                                        kcv = dsz * (
                                            kmab * tim * cute.math.rcp(d2, approx=True) + cgd
                                        )
                                dsv = dsz * cfq
                        acc_S[e] = pv
                        acc_dP[e] = dsv
                        if want_geom != 0:
                            s_tile[r, c] = kcv
                rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rP.store(acc_S.load().to(BFloat16))
                rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdS.store(acc_dP.load().to(BFloat16))
                resP = acc_S.load() - rP.load().to(Float32)
                resS = acc_dP.load() - rdS.load().to(Float32)
                rPm = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPm.store(resP.to(BFloat16))
                rdSm = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdSm.store(resS.to(BFloat16))
                rPl = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPl.store((resP - rPm.load().to(Float32)).to(BFloat16))
                rdSl = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdSl.store((resS - rdSm.load().to(Float32)).to(BFloat16))
                cute.copy(r2s, r2s.retile(rP), tPsP)
                cute.copy(r2s, r2s.retile(rdS), tdSsdS)
                cute.copy(r2s, r2s.retile(rPm), tPsPm)
                cute.copy(r2s, r2s.retile(rdSm), tdSsdSm)
                cute.copy(r2s, r2s.retile(rPl), tPsPl)
                cute.copy(r2s, r2s.retile(rdSl), tdSsdSl)
                cute.arch.fence_view_async_shared()
                cute.arch.barrier()
                acc_dQ = cute.make_rmem_tensor(
                    thr_dq.partition_shape_C((DENSE_TILE_M, DH_)), Float32
                )
                acc_dQ.fill(0.0)
                tiled_mma_dkv.set(warpgroup.Field.ACCUMULATE, True)
                tiled_mma_dq.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.fence()
                cute.gemm(tiled_mma_dkv, acc_dV, tdVrdO, tdVrP, acc_dV)
                cute.gemm(tiled_mma_dkv, acc_dV, tdVrdO, tdVrPm, acc_dV)
                cute.gemm(tiled_mma_dkv, acc_dV, tdVrdO, tdVrPl, acc_dV)
                warpgroup.commit_group()
                cute.gemm(tiled_mma_dkv, acc_dK, tdKrQ, tdKrdS, acc_dK)
                cute.gemm(tiled_mma_dkv, acc_dK, tdKrQ, tdKrdSm, acc_dK)
                cute.gemm(tiled_mma_dkv, acc_dK, tdKrQ, tdKrdSl, acc_dK)
                warpgroup.commit_group()
                cute.gemm(tiled_mma_dq, acc_dQ, tdQrdS, tdQrK, acc_dQ)
                cute.gemm(tiled_mma_dq, acc_dQ, tdQrdSm, tdQrK, acc_dQ)
                cute.gemm(tiled_mma_dq, acc_dQ, tdQrdSl, tdQrK, acc_dQ)
                warpgroup.commit_group()
                qnx = qt_cur + NPART
                qnx_live = False
                if qnx < QS and dense_csr_live:
                    qnx_gate = qnx // DENSE_QUERY_SUBTILES
                    qnx_hw = ld(mThb, tbb + Int64(qnx_gate))
                    qnx_bw = ld(mBm, bmb + Int64(qnx_gate >> 5))
                    qnx_live = (qnx_hw >> h) & Int32(1) != 0 and (
                        qnx_bw >> (qnx_gate & 31)
                    ) & Int32(1) != 0
                if qnx_live:
                    warpgroup.wait_group(1)
                    cute.arch.barrier()
                    qnx_r0 = qnx * DENSE_QUERY_M
                    qnx_len = NR - qnx_r0
                    if qnx_len > DENSE_QUERY_M:
                        qnx_len = Int32(DENSE_QUERY_M)
                    if cutlass.const_expr(USE_TMA):
                        if tidx < 32:
                            load_dense_query_tma(tma_q, tma_go, tq, tgo, sQ, sdO, qbar, qnx_r0, h)
                    else:
                        load_tile_async(
                            gmem_copy,
                            gthr,
                            mQ,
                            qb + Int64(qnx_r0) * Int64(sq_n),
                            sq_n,
                            qnx_len,
                            tQsQ[None, None, None, 0],
                            tQcQ,
                        )
                        load_tile_async(
                            gmem_copy,
                            gthr,
                            mGo,
                            gob + Int64(qnx_r0) * Int64(sgo_n),
                            sgo_n,
                            qnx_len,
                            tdOsdO[None, None, None, 0],
                            tQcQ,
                        )
                        cute.arch.cp_async_commit_group()
                    prefetched_qt = qnx
                if not is_list and want_geom != 0:
                    if tidx < 2 * DENSE_TILE_M:
                        rw = tidx & (DENSE_TILE_M - 1)
                        ch = (tidx // DENSE_TILE_M) * (DENSE_TILE_N // 2)
                        sx = Float32(0.0)
                        sy = Float32(0.0)
                        sz = Float32(0.0)
                        prx = s_rpos[rw, 0]
                        pry = s_rpos[rw, 1]
                        prz = s_rpos[rw, 2]
                        for cc in cutlass.range_constexpr(DENSE_TILE_N // 2):
                            kc_ = s_tile[rw, ch + cc]
                            sx = sx + kc_ * (prx - s_cpos[ch + cc, 0])
                            sy = sy + kc_ * (pry - s_cpos[ch + cc, 1])
                            sz = sz + kc_ * (prz - s_cpos[ch + cc, 2])
                        if s_live[rw] != 0:
                            pb3 = (p64 * N64 + Int64(R0 + r0 + rw)) * Int64(3)
                            cute.arch.atomic_add(mDpos.iterator + pb3, sx)
                            cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(1)), sy)
                            cute.arch.atomic_add(mDpos.iterator + (pb3 + Int64(2)), sz)
                    elif tidx < 2 * DENSE_TILE_M + 2 * DENSE_TILE_N:
                        gc = tidx - 2 * DENSE_TILE_M
                        cc2 = gc & (DENSE_TILE_N - 1)
                        rh = (gc // DENSE_TILE_N) * (DENSE_TILE_M // 2)
                        pcx = s_cpos[cc2, 0]
                        pcy = s_cpos[cc2, 1]
                        pcz = s_cpos[cc2, 2]
                        for rr4 in cutlass.range_constexpr(DENSE_TILE_M // 2):
                            kc_ = s_tile[rh + rr4, cc2]
                            cdx = cdx + kc_ * (pcx - s_rpos[rh + rr4, 0])
                            cdy = cdy + kc_ * (pcy - s_rpos[rh + rr4, 1])
                            cdz = cdz + kc_ * (pcz - s_rpos[rh + rr4, 2])
                warpgroup.wait_group(0)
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
                    if KT == 1:
                        if r < DENSE_QUERY_M and r0 + r < NR:
                            bq4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                            bq4.fill(0.0)
                            if s_live[r] != 0:
                                bq4.store(v4.load().to(BFloat16))
                            qout = (
                                p64 * Int64(sdq_p)
                                + h64 * Int64(sdq_h)
                                + Int64(r0 + r) * Int64(sdq_n)
                                + Int64(dcol)
                            )
                            cute.autovec_copy(
                                bq4,
                                cute.make_tensor(gptr(mDq, qout, BFloat16, 8), cute.make_layout(4)),
                            )
                    else:
                        if s_live[r] != 0 and (
                            v4[0] != Float32(0.0)
                            or v4[1] != Float32(0.0)
                            or v4[2] != Float32(0.0)
                            or (v4[3] != Float32(0.0))
                        ):
                            qo = (hb + Int64(r0 + r)) * Int64(DH_) + Int64(dcol)
                            cute.arch.atomic_add(gptr(mDqw, qo, Float32, 16), v4.load())
                if is_list:
                    for clear_e in cutlass.range_constexpr(DENSE_TILE_M * DENSE_TILE_N // NTHR):
                        clear_ix = tidx + clear_e * NTHR
                        s_tile[clear_ix // DENSE_TILE_N, clear_ix % DENSE_TILE_N] = Float32(-1.0)

    if KT == 1:
        if not active:
            zq4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            zq4.fill(0.0)
            for it in cutlass.range_constexpr(DENSE_TILE_M * DH_ // (4 * NTHR)):
                e4 = 4 * (tidx + it * NTHR)
                ir = qs * DENSE_QUERY_M + e4 // DH_
                dc = e4 % DH_
                if e4 // DH_ < DENSE_QUERY_M and ir < NR:
                    qo = (
                        p64 * Int64(sdq_p)
                        + h64 * Int64(sdq_h)
                        + Int64(ir) * Int64(sdq_n)
                        + Int64(dc)
                    )
                    cute.autovec_copy(
                        zq4, cute.make_tensor(gptr(mDq, qo, BFloat16, 8), cute.make_layout(4))
                    )
    if cutlass.const_expr(USE_TMA):
        if prefetched_qt >= 0:
            cute.arch.mbarrier_wait(qbar, qphase)
            qphase = qphase ^ Int32(1)
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()
    s_dk = cute.make_tensor(
        cute.recast_ptr(sQraw.iterator, dtype=Float32),
        cute.make_layout((DENSE_TILE_N, DH_), stride=(DH_, 1)),
    )
    s_dv = cute.make_tensor(
        cute.recast_ptr(sdOraw.iterator, dtype=Float32),
        cute.make_layout((DENSE_TILE_N, DH_), stride=(DH_, 1)),
    )
    for e in cutlass.range_constexpr(cute.size(acc_dK)):
        dc = tdKcdK[e][0]
        cc = tdKcdK[e][1]
        s_dk[cc, dc] = acc_dK[e] * scale
        s_dv[cc, dc] = acc_dV[e]
    cute.arch.barrier()
    for it in cutlass.range_constexpr(DENSE_TILE_N * DH_ // (4 * NTHR)):
        e4 = 4 * (tidx + it * NTHR)
        c = e4 // DH_
        dc = e4 % DH_
        vk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        vv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        cute.autovec_copy(
            cute.make_tensor(gptr(s_dk, Int64(c * DH_ + dc), Float32, 16), cute.make_layout(4)), vk
        )
        cute.autovec_copy(
            cute.make_tensor(gptr(s_dv, Int64(c * DH_ + dc), Float32, 16), cute.make_layout(4)), vv
        )
        if c < clen:
            jj = c0 + c
            if OUT_QS == 1:
                bk = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                bv = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                bk.store(vk.load().to(BFloat16))
                bv.store(vv.load().to(BFloat16))
                ko = dkb + Int64(jj) * Int64(sdk_n) + Int64(dc)
                vo = dvb + Int64(jj) * Int64(sdv_n) + Int64(dc)
                cute.autovec_copy(
                    bk, cute.make_tensor(gptr(mDk, ko, BFloat16, 8), cute.make_layout(4))
                )
                cute.autovec_copy(
                    bv, cute.make_tensor(gptr(mDv, vo, BFloat16, 8), cute.make_layout(4))
                )
            else:
                wo = (hbc + Int64(jj)) * Int64(DH_) + Int64(dc)
                if (
                    vk[0] != Float32(0.0)
                    or vk[1] != Float32(0.0)
                    or vk[2] != Float32(0.0)
                    or vk[3] != Float32(0.0)
                ):
                    cute.arch.atomic_add(gptr(mDkw, wo, Float32, 16), vk.load())
                if (
                    vv[0] != Float32(0.0)
                    or vv[1] != Float32(0.0)
                    or vv[2] != Float32(0.0)
                    or vv[3] != Float32(0.0)
                ):
                    cute.arch.atomic_add(gptr(mDvw, wo, Float32, 16), vv.load())
    cute.arch.cp_async_wait_group(0)
    if not is_list:
        if want_params != 0:
            dpa = cute.arch.warp_reduction_sum(dpa)
            dpb = cute.arch.warp_reduction_sum(dpb)
            dpc = cute.arch.warp_reduction_sum(dpc)
            dpt = cute.arch.warp_reduction_sum(dpt)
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
            if tidx >= 2 * DENSE_TILE_M and tidx < 2 * DENSE_TILE_M + 2 * DENSE_TILE_N:
                cc3 = (tidx - 2 * DENSE_TILE_M) & (DENSE_TILE_N - 1)
                if cc3 < clen and (
                    cdx != Float32(0.0) or cdy != Float32(0.0) or cdz != Float32(0.0)
                ):
                    pb4 = (p64 * N64 + Int64(c0 + cc3)) * Int64(3)
                    cute.arch.atomic_add(mDpos.iterator + pb4, cdx)
                    cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(1)), cdy)
                    cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(2)), cdz)


@cute.jit
def dense_next_bit(s_bits: cute.Tensor, t: Int32, NQW: cutlass.Constexpr[int]):
    start = t + Int32(1)
    res = Int32(NQW * 32)
    for w_ in cutlass.range(start >> 5, NQW):
        word = s_bits[w_]
        if w_ == (start >> 5):
            word = word & ~((Int32(1) << (start & Int32(31))) - Int32(1))
        if word != Int32(0) and res == Int32(NQW * 32):
            low = word & (Int32(0) - word)
            res = w_ * Int32(32) + cute.arch.popc(low - Int32(1))
    return res


@cute.jit
def attn_dense_wgtrans_body(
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
    mRowptr: cute.Tensor,
    mThb: cute.Tensor,
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mRecA: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mQbox: cute.Tensor,
    QS: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
    KCAP: Int32,
    NR: cutlass.Constexpr[int],
    R0: Int32,
    KT: cutlass.Constexpr[int],
    scale: Float32,
    want_geom: cutlass.Constexpr[bool],
    want_params: cutlass.Constexpr[bool],
    sq_p: cutlass.Constexpr[int],
    sq_h: cutlass.Constexpr[int],
    sq_n: Int32,
    sk_p: cutlass.Constexpr[int],
    sk_h: cutlass.Constexpr[int],
    sk_n: Int32,
    sv_p: cutlass.Constexpr[int],
    sv_h: cutlass.Constexpr[int],
    sv_n: Int32,
    sgo_p: cutlass.Constexpr[int],
    sgo_n: Int32,
    sgo_h: cutlass.Constexpr[int],
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
    tiled_mma_sdp: cute.TiledMma,
    tiled_mma_dkv: cute.TiledMma,
    tiled_mma_dq: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    OUT_QS: cutlass.Constexpr[int],
    tma_q: cute.CopyAtom | None,
    tma_go: cute.CopyAtom | None,
    tq: cute.Tensor | None,
    tgo: cute.Tensor | None,
    USE_TMA: cutlass.Constexpr[bool],
    CTA_KX: Int32,
    CTA_H: Int32,
    CTA_P: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    kx, h, p = CTA_KX, CTA_H, CTA_P
    NPART = min(QS, DENSE_QUERY_PARTS)
    kt = kx // NPART
    qs = kx - kt * NPART
    lane = cute.arch.lane_idx()
    N64 = Int64(N)
    NR64 = Int64(NR)
    p64 = Int64(p)
    h64 = Int64(h)
    KC64 = Int64(KCAP)
    is_list = False
    grp = Int32(1)
    if is_list:
        grp = Int32(0)
    wg_katom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, BFloat16)
    sQK_layout = cute.tile_to_shape(wg_katom, (DENSE_TILE_N, DH_), (0, 1))
    sQK1_layout = cute.tile_to_shape(wg_katom, (DENSE_TILE_M, DH_, 1), (0, 1, 2))
    sPS_atom = warpgroup.make_smem_layout_atom(
        warpgroup.SmemLayoutAtomKind.K_SW32
        if DENSE_TILE_N == 16
        else warpgroup.SmemLayoutAtomKind.K_SW64,
        BFloat16,
    )
    sPS_layout = cute.tile_to_shape(sPS_atom, (DENSE_TILE_M, DENSE_TILE_N), (0, 1))
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(
        BFloat16, sQK_layout.outer, byte_alignment=1024, swizzle=sQK_layout.inner
    )
    sV = smem.allocate_tensor(
        BFloat16, sQK_layout.outer, byte_alignment=1024, swizzle=sQK_layout.inner
    )
    sQraw = smem.allocate_tensor(
        BFloat16, cute.make_layout(DENSE_TILE_M * DH_), byte_alignment=1024
    )
    sQ = cute.make_tensor(cute.recast_ptr(sQraw.iterator, sQK1_layout.inner), sQK1_layout.outer)
    sdOraw = smem.allocate_tensor(
        BFloat16, cute.make_layout(DENSE_TILE_M * DH_), byte_alignment=1024
    )
    sdO = cute.make_tensor(cute.recast_ptr(sdOraw.iterator, sQK1_layout.inner), sQK1_layout.outer)
    sP = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sdS = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sPm = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sdSm = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sPl = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    sdSl = smem.allocate_tensor(
        BFloat16, sPS_layout.outer, byte_alignment=1024, swizzle=sPS_layout.inner
    )
    s_tile = smem.allocate_tensor(
        Float32,
        cute.make_layout((DENSE_TILE_M, DENSE_TILE_N), stride=(DENSE_PIDX_RS, 1)),
        byte_alignment=16,
    )
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_del = smem.allocate_tensor(Float32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_live = smem.allocate_tensor(Int32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_rsid = smem.allocate_tensor(Int32, cute.make_layout(DENSE_TILE_M), byte_alignment=16)
    s_csid = smem.allocate_tensor(Int32, cute.make_layout(DENSE_TILE_N), byte_alignment=16)
    s_rpos = smem.allocate_tensor(
        Float32, cute.make_layout((DENSE_TILE_M, 4), stride=(1, DENSE_TILE_M)), byte_alignment=16
    )
    s_cpos = smem.allocate_tensor(
        Float32, cute.make_layout((DENSE_TILE_N, 4), stride=(1, DENSE_TILE_N)), byte_alignment=16
    )
    s_red = smem.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
    s_wcnt = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    s_kbox = smem.allocate_tensor(Float32, cute.make_layout(8), byte_alignment=16)
    NQT_D = (QS + min(QS, DENSE_QUERY_PARTS) - 1) // min(QS, DENSE_QUERY_PARTS)
    NQW_D = (NQT_D + 31) // 32
    s_qbits = smem.allocate_tensor(Int32, cute.make_layout(NQW_D), byte_alignment=16)
    if cutlass.const_expr(USE_TMA):
        qbar = smem.allocate_array(Int64, 1)
        if tidx < 32:
            cpasync.prefetch_descriptor(tma_q)
            cpasync.prefetch_descriptor(tma_go)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(qbar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
    qphase = Int32(0)
    c1 = Float32(1.0)
    a1 = Float32(0.0)
    b1 = Float32(0.0)
    m1 = Float32(0.0)
    cm_rdl = Float32(0.0)
    if not is_list:
        c1 = ld(mPar, Int64(4))
        a1 = ld(mPar, Int64(5))
        b1 = ld(mPar, Int64(6))
        m1 = ld(mPar, Int64(7))
        cm_rdl = cutoff_recip(mPar)
    c0 = kt * DENSE_TILE_N
    clen = N - c0
    if clen > DENSE_TILE_N:
        clen = Int32(DENSE_TILE_N)
    sQt = tview(sQ)
    sKt = tview(sK)
    sdOt = tview(sdO)
    sPt = tview(sP)
    sdSt = tview(sdS)
    sPmt = tview(sPm)
    sdSmt = tview(sdSm)
    sPlt = tview(sPl)
    sdSlt = tview(sdSl)
    thr_sdp = tiled_mma_sdp.get_slice(tidx)
    thr_dkv = tiled_mma_dkv.get_slice(tidx)
    thr_dq = tiled_mma_dq.get_slice(tidx)
    acc_dK = cute.make_rmem_tensor(thr_dkv.partition_shape_C((DH_, DENSE_TILE_N)), Float32)
    acc_dV = cute.make_rmem_tensor(thr_dkv.partition_shape_C((DH_, DENSE_TILE_N)), Float32)
    acc_dK.fill(0.0)
    acc_dV.fill(0.0)
    wg_base = cute.arch.make_warp_uniform(tidx // 128) * 128
    desc_sdp = tiled_mma_sdp.get_slice(wg_base)
    desc_dkv = tiled_mma_dkv.get_slice(wg_base)
    desc_dq = tiled_mma_dq.get_slice(wg_base)
    tSrQ = tiled_mma_sdp.make_fragment_A(desc_sdp.partition_A(sQ[None, None, 0]))
    tSrK = tiled_mma_sdp.make_fragment_B(desc_sdp.partition_B(sK))
    tdPrdO = tiled_mma_sdp.make_fragment_A(desc_sdp.partition_A(sdO[None, None, 0]))
    tdPrV = tiled_mma_sdp.make_fragment_B(desc_sdp.partition_B(sV))
    sdO_dkv = cute.local_tile(sdOt[None, None, 0], (DH_, DENSE_QUERY_M), (0, 0))
    sQ_dkv = cute.local_tile(sQt[None, None, 0], (DH_, DENSE_QUERY_M), (0, 0))
    tdVrdO = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sdO_dkv))
    tdKrQ = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sQ_dkv))
    tdVrP = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sPt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdVrPm = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sPmt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdVrPl = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sPlt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdKrdS = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sdSt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdKrdSm = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sdSmt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdKrdSl = tiled_mma_dkv.make_fragment_B(
        desc_dkv.partition_B(cute.local_tile(sdSlt, (DENSE_TILE_N, DENSE_QUERY_M), (0, 0)))
    )
    tdQrdS = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdS))
    tdQrdSm = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdSm))
    tdQrdSl = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdSl))
    tdQrK = tiled_mma_dq.make_fragment_B(desc_dq.partition_B(sKt))
    r2s = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32),
        tiled_mma_sdp,
    ).get_slice(tidx)
    tPsP = r2s.partition_D(sP)
    tdSsdS = r2s.partition_D(sdS)
    tPsPm = r2s.partition_D(sPm)
    tdSsdSm = r2s.partition_D(sdSm)
    tPsPl = r2s.partition_D(sPl)
    tdSsdSl = r2s.partition_D(sdSl)
    cS = cute.make_identity_tensor((DENSE_TILE_M, DENSE_TILE_N))
    tScS = thr_sdp.partition_C(cS)
    cKV = cute.make_identity_tensor((DENSE_TILE_N, DH_))
    tdKcdK = thr_dkv.partition_C(cute.make_identity_tensor((DH_, DENSE_TILE_N)))
    cQ = cute.make_identity_tensor((DENSE_TILE_M, DH_))
    tdQcdQ = thr_dq.partition_C(cQ)
    gthr = gmem_copy.get_slice(tidx)
    tQcQ = gthr.partition_S(cQ)
    tKcK = gthr.partition_S(cKV)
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
    hbc = (p64 * Int64(H_) + h64) * N64
    hbl = (p64 * Int64(HL_) + h64) * NR64
    load_tile_async(gmem_copy, gthr, mK, kb + Int64(c0) * Int64(sk_n), sk_n, clen, tKsK, tKcK)
    load_tile_async(gmem_copy, gthr, mV, vb + Int64(c0) * Int64(sv_n), sv_n, clen, tVsV, tKcK)
    cute.arch.cp_async_commit_group()
    if not is_list and tidx < 32:
        j = c0 + tidx
        csd = Int32(-2)
        px = Float32(0.0)
        py = Float32(0.0)
        pz = Float32(0.0)
        if tidx < DENSE_TILE_N and j < N:
            rowc = p64 * N64 + Int64(j)
            if ld(mAmask, rowc) != 0:
                csd = ld(mSid, rowc)
                if csd < 0:
                    csd = Int32(-2)
            px = ld(mPos, rowc * Int64(3))
            py = ld(mPos, rowc * Int64(3) + Int64(1))
            pz = ld(mPos, rowc * Int64(3) + Int64(2))
        if tidx < DENSE_TILE_N:
            s_csid[tidx] = csd
            s_cpos[tidx, 0] = px
            s_cpos[tidx, 1] = py
            s_cpos[tidx, 2] = pz
        if cutlass.const_expr(QS > DENSE_AABB_MIN_QUERY_TILES):
            box_lo = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            box_hi = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            box_lo.fill(Float32.inf)
            box_hi.fill(-Float32.inf)
            if csd >= 0:
                box_lo[0] = px
                box_lo[1] = py
                box_lo[2] = pz
                box_hi[0] = px
                box_hi[1] = py
                box_hi[2] = pz
            for box_o in cutlass.range_constexpr(5):
                for box_a in cutlass.range_constexpr(3):
                    box_lo[box_a] = cute.arch.fmin(
                        box_lo[box_a], cute.arch.shuffle_sync_bfly(box_lo[box_a], 1 << box_o)
                    )
                    box_hi[box_a] = cute.arch.fmax(
                        box_hi[box_a], cute.arch.shuffle_sync_bfly(box_hi[box_a], 1 << box_o)
                    )
            if lane == 0:
                for box_a in cutlass.range_constexpr(3):
                    s_kbox[box_a] = box_lo[box_a]
                    s_kbox[4 + box_a] = box_hi[box_a]
    if not is_list and tidx < 4:
        s_red[tidx] = Float32(0.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    dpc = Float32(0.0)
    dpt = Float32(0.0)
    rc1 = Float32(1.0)
    l2rc1 = Float32(0.0)
    kmab = Float32(0.0)
    if not is_list:
        rc1 = Float32(1.0) / c1
        l2rc1 = cute.math.log2(rc1, approx=False)
        kmab = m1 * b1 * a1
    NEL_D = cute.size(tScS)
    NCS_D = NEL_D // 2
    cgeo = cute.make_rmem_tensor(cute.make_layout((3, NCS_D)), Float32)
    cgeo.fill(0.0)
    m_rr = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    m_rr.fill(0.0)
    m_ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    m_ri.fill(0)
    _cdx = Float32(0.0)
    _cdy = Float32(0.0)
    _cdz = Float32(0.0)
    _rk0 = Int32(0)
    _rk1 = Int32(0)
    gate_kt = kt * DENSE_TILE_N // TILE
    gate_KT = (N + TILE - 1) // TILE
    bmb = (p64 * Int64(2) + Int64(grp)) * Int64(gate_KT) * Int64(NWT) + Int64(gate_kt) * Int64(NWT)
    tbb = p64 * Int64(T)
    ptrbase = p64 * Int64((NR + 127) // 128 + 1)
    dense_csr_live = ld(mRowptr, ptrbase + Int64((NR + 127) // 128)) != ld(mRowptr, ptrbase)
    cute.arch.barrier()
    for tb_ in cutlass.range(0, NQW_D * 32, NTHR):
        t_ = tb_ + tidx
        qtf = qs + t_ * NPART
        qflag = Int32(0)
        if t_ < NQT_D and qtf < QS and dense_csr_live:
            gqf = qtf // DENSE_QUERY_SUBTILES
            hwf = ld(mThb, tbb + Int64(gqf))
            bwf = ld(mBm, bmb + Int64(gqf >> 5))
            if (hwf >> h) & Int32(1) != 0 and (bwf >> (gqf & 31)) & Int32(1) != 0:
                qflag = Int32(1)
                if cutlass.const_expr(QS > DENSE_AABB_MIN_QUERY_TILES):
                    qbo = (p64 * Int64(QS) + Int64(qtf)) * Int64(8)
                    qlx = ld(mQbox, qbo)
                    qly = ld(mQbox, qbo + Int64(1))
                    qlz = ld(mQbox, qbo + Int64(2))
                    qhx = ld(mQbox, qbo + Int64(4))
                    qhy = ld(mQbox, qbo + Int64(5))
                    qhz = ld(mQbox, qbo + Int64(6))
                    tgx = cute.arch.fmax(
                        cute.arch.fmax(s_kbox[0] - qhx, qlx - s_kbox[4]), Float32(0.0)
                    )
                    tgy = cute.arch.fmax(
                        cute.arch.fmax(s_kbox[1] - qhy, qly - s_kbox[5]), Float32(0.0)
                    )
                    tgz = cute.arch.fmax(
                        cute.arch.fmax(s_kbox[2] - qhz, qlz - s_kbox[6]), Float32(0.0)
                    )
                    trc2 = rc1 * rc1
                    t_empty = qlx > qhx or s_kbox[0] > s_kbox[4]
                    if (
                        t_empty
                        or (tgx * tgx) * trc2 >= Float32(1.0)
                        or (tgy * tgy) * trc2 >= Float32(1.0)
                        or (tgz * tgz) * trc2 >= Float32(1.0)
                    ):
                        qflag = Int32(0)
        qballot = cute.arch.vote_ballot_sync(qflag != 0)
        qw_ = (tb_ >> 5) + (tidx >> 5)
        if lane == 0 and qw_ < NQW_D:
            s_qbits[qw_] = qballot
    cute.arch.barrier()
    n_act = Int32(0)
    for w_ in cutlass.range(NQW_D):
        n_act = n_act + cute.arch.popc(s_qbits[w_])
    t_cur = dense_next_bit(s_qbits, Int32(-1), NQW_D)
    active = n_act > Int32(0)
    _buf = Int32(0)
    prefetched_qt = Int32(-1)
    for it_ in cutlass.range(n_act):
        qt_cur = qs + t_cur * NPART
        t_nx = dense_next_bit(s_qbits, t_cur, NQW_D)
        if cutlass.const_expr(USE_TMA):
            if prefetched_qt >= 0:
                cute.arch.mbarrier_wait(qbar, qphase)
                qphase = qphase ^ Int32(1)
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        q_preloaded = prefetched_qt == qt_cur
        prefetched_qt = Int32(-1)
        _gate_qt = qt_cur // DENSE_QUERY_SUBTILES
        if True:
            r0 = qt_cur * DENSE_QUERY_M
            rlen = NR - r0
            if rlen > DENSE_QUERY_M:
                rlen = Int32(DENSE_QUERY_M)
            if not q_preloaded:
                n_rr, n_ri = row_raw_dense(
                    mHm,
                    mAmask,
                    mSid,
                    mLse,
                    mDelta,
                    mPos,
                    p64,
                    NR64,
                    NR,
                    N64,
                    R0,
                    h64,
                    hb,
                    r0,
                    tidx,
                    not is_list,
                )
                for z_ in cutlass.range_constexpr(8):
                    m_rr[z_] = n_rr[z_]
                m_ri[0] = n_ri[0]
                m_ri[1] = n_ri[1]
            c_rr = m_rr
            c_ri = m_ri
            box_live = True
            if cutlass.const_expr(QS > DENSE_AABB_MIN_QUERY_TILES):
                box_flag = Int32(0)
                if tidx < DENSE_TILE_M:
                    if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and c_ri[1] >= 0:
                        gx = cute.arch.fmax(
                            cute.arch.fmax(s_kbox[0] - c_rr[3], c_rr[3] - s_kbox[4]), Float32(0.0)
                        )
                        gy = cute.arch.fmax(
                            cute.arch.fmax(s_kbox[1] - c_rr[4], c_rr[4] - s_kbox[5]), Float32(0.0)
                        )
                        gz = cute.arch.fmax(
                            cute.arch.fmax(s_kbox[2] - c_rr[5], c_rr[5] - s_kbox[6]), Float32(0.0)
                        )
                        box_rc2 = rc1 * rc1
                        box_empty = s_kbox[0] > s_kbox[4]
                        reject_x = (gx * gx) * box_rc2 >= Float32(1.0)
                        reject_y = (gy * gy) * box_rc2 >= Float32(1.0)
                        reject_z = (gz * gz) * box_rc2 >= Float32(1.0)
                        box_d2 = gx * gx + gy * gy + gz * gz
                        box_l2_safe = box_rc2 >= Float32(2.0**-96) and box_rc2 <= Float32(2.0**96)
                        reject_l2 = box_l2_safe and box_d2 * box_rc2 >= Float32(1.0001)
                        if box_empty or reject_x or reject_y or reject_z or reject_l2:
                            c_rr[0] = Float32(0.0)
                        else:
                            box_flag = Int32(1)
                    box_ballot = cute.arch.vote_ballot_sync(box_flag != 0)
                    if lane == 0:
                        s_wcnt[tidx // 32] = box_ballot
                cute.arch.barrier()
                box_bits = Int32(0)
                for box_w in cutlass.range_constexpr((DENSE_TILE_M + 31) // 32):
                    box_bits = box_bits | s_wcnt[box_w]
                box_live = box_bits != 0
            if box_live:
                if not q_preloaded:
                    if cutlass.const_expr(USE_TMA):
                        if tidx < 32:
                            load_dense_query_tma(tma_q, tma_go, tq, tgo, sQ, sdO, qbar, r0, h)
                    else:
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
                        cute.arch.cp_async_commit_group()
                if tidx < DENSE_TILE_M:
                    lv = Int32(0)
                    if c_rr[0] != Float32(0.0) and c_ri[0] != 0 and (c_ri[1] >= 0):
                        lv = Int32(1)
                    s_live[tidx] = lv
                    s_lse[tidx] = c_rr[1]
                    s_del[tidx] = c_rr[2]
                    s_rsid[tidx] = c_ri[1] if lv != 0 else Int32(-1)
                    s_rpos[tidx, 0] = c_rr[3]
                    s_rpos[tidx, 1] = c_rr[4]
                    s_rpos[tidx, 2] = c_rr[5]
                if cutlass.const_expr(USE_TMA):
                    if not q_preloaded:
                        cute.arch.mbarrier_wait(qbar, qphase)
                        qphase = qphase ^ Int32(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                acc_S = cute.make_rmem_tensor(
                    thr_sdp.partition_shape_C((DENSE_TILE_M, DENSE_TILE_N)), Float32
                )
                acc_S.fill(0.0)
                acc_dP = cute.make_rmem_tensor(
                    thr_sdp.partition_shape_C((DENSE_TILE_M, DENSE_TILE_N)), Float32
                )
                acc_dP.fill(0.0)
                cute.arch.fence_view_async_shared()
                tiled_mma_sdp.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.fence()
                cute.gemm(tiled_mma_sdp, acc_S, tSrQ, tSrK, acc_S)
                cute.gemm(tiled_mma_sdp, acc_dP, tdPrdO, tdPrV, acc_dP)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                nel = cute.size(acc_S)
                rgeo = cute.make_rmem_tensor(cute.make_layout((3, 2)), Float32)
                rgeo.fill(0.0)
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
                        offs.append(roff)
                        if idxf >= Float32(0.0):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mRecA, roff * Int64(4), Float32, 8), cute.make_layout(2)
                                ),
                                recs[None, e],
                            )
                            fqs[e] = ld(mRecA, roff * Int64(4) + Int64(2))
                    for e in cutlass.range_constexpr(nel):
                        r = tScS[e][0]
                        c = tScS[e][1]
                        pv = recs[0, e]
                        dsv = pv * (acc_dP[e] + recs[1, e] - s_del[r])
                        acc_S[e] = pv
                        acc_dP[e] = dsv * fqs[e]
                        if s_tile[r, c] >= Float32(0.0):
                            st(mRecA, offs[e] * Int64(4) + Int64(2), dsv)
                else:
                    rmr = cute.make_rmem_tensor(cute.make_layout((5, 2)), Float32)
                    rsr = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                    for rs_ in cutlass.range_constexpr(2):
                        rrow = tScS[2 * rs_][0]
                        rsr[rs_] = s_rsid[rrow]
                        rmr[0, rs_] = s_rpos[rrow, 0]
                        rmr[1, rs_] = s_rpos[rrow, 1]
                        rmr[2, rs_] = s_rpos[rrow, 2]
                        rmr[3, rs_] = s_lse[rrow]
                        rmr[4, rs_] = s_del[rrow]
                    cmr = cute.make_rmem_tensor(cute.make_layout((3, NCS_D)), Float32)
                    csr = cute.make_rmem_tensor(cute.make_layout(NCS_D), Int32)
                    for cs_ in cutlass.range_constexpr(NCS_D):
                        ccol = tScS[(cs_ & 1) + 4 * (cs_ >> 1)][1]
                        csr[cs_] = s_csid[ccol]
                        cmr[0, cs_] = s_cpos[ccol, 0]
                        cmr[1, cs_] = s_cpos[ccol, 1]
                        cmr[2, cs_] = s_cpos[ccol, 2]
                    for e in cutlass.range_constexpr(nel):
                        rs_ = (e >> 1) & 1
                        cs_ = (e & 1) + 2 * (e >> 2)
                        ok = rsr[rs_] == csr[cs_]
                        pv = Float32(0.0)
                        dsv = Float32(0.0)
                        if ok:
                            dx = rmr[0, rs_] - cmr[0, cs_]
                            dy = rmr[1, rs_] - cmr[1, cs_]
                            dz = rmr[2, rs_] - cmr[2, cs_]
                            d2 = dx * dx + dy * dy + dz * dz
                            if d2 * (rc1 * rc1) < Float32(1.0):
                                env, tim, l2x, l2i = env_d2(d2, rc1, l2rc1, a1, b1)
                                czl, cfq, cgd, cpt = cm_dense_pair(acc_S[e], d2, scale, c1, cm_rdl)
                                if env > Float32(0.0):
                                    pv = cute.math.exp2(
                                        ((czl + m1 * (Float32(1.0) - env)) - rmr[3, rs_])
                                        * Float32(LOG2E),
                                        approx=True,
                                        ftz=True,
                                    )
                                dsz = pv * (acc_dP[e] - rmr[4, rs_])
                                if want_params != 0:
                                    dpa = dpa + dsz * tim
                                    dpb = dpb + dsz * (tim * l2x)
                                    dpc = dpc + dsz * (env * l2i)
                                    dpt = dpt + dsz * cpt
                                if want_geom != 0:
                                    if dsz != Float32(0.0) and d2 > Float32(1e-12):
                                        kcv = dsz * (
                                            kmab * tim * cute.math.rcp(d2, approx=True) + cgd
                                        )
                                        rgeo[0, rs_] = rgeo[0, rs_] + kcv * dx
                                        rgeo[1, rs_] = rgeo[1, rs_] + kcv * dy
                                        rgeo[2, rs_] = rgeo[2, rs_] + kcv * dz
                                        cgeo[0, cs_] = cgeo[0, cs_] - kcv * dx
                                        cgeo[1, cs_] = cgeo[1, cs_] - kcv * dy
                                        cgeo[2, cs_] = cgeo[2, cs_] - kcv * dz
                                dsv = dsz * cfq
                        acc_S[e] = pv
                        acc_dP[e] = dsv
                rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rP.store(acc_S.load().to(BFloat16))
                rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdS.store(acc_dP.load().to(BFloat16))
                resP = acc_S.load() - rP.load().to(Float32)
                resS = acc_dP.load() - rdS.load().to(Float32)
                rPm = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPm.store(resP.to(BFloat16))
                rdSm = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdSm.store(resS.to(BFloat16))
                rPl = cute.make_rmem_tensor_like(acc_S, BFloat16)
                rPl.store((resP - rPm.load().to(Float32)).to(BFloat16))
                rdSl = cute.make_rmem_tensor_like(acc_dP, BFloat16)
                rdSl.store((resS - rdSm.load().to(Float32)).to(BFloat16))
                cute.copy(r2s, r2s.retile(rP), tPsP)
                cute.copy(r2s, r2s.retile(rdS), tdSsdS)
                cute.copy(r2s, r2s.retile(rPm), tPsPm)
                cute.copy(r2s, r2s.retile(rdSm), tdSsdSm)
                cute.copy(r2s, r2s.retile(rPl), tPsPl)
                cute.copy(r2s, r2s.retile(rdSl), tdSsdSl)
                cute.arch.fence_view_async_shared()
                cute.arch.barrier()
                acc_dQ = cute.make_rmem_tensor(
                    thr_dq.partition_shape_C((DENSE_TILE_M, DH_)), Float32
                )
                acc_dQ.fill(0.0)
                tiled_mma_dkv.set(warpgroup.Field.ACCUMULATE, True)
                tiled_mma_dq.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.fence()
                cute.gemm(tiled_mma_dkv, acc_dV, tdVrdO, tdVrP, acc_dV)
                cute.gemm(tiled_mma_dkv, acc_dV, tdVrdO, tdVrPm, acc_dV)
                cute.gemm(tiled_mma_dkv, acc_dV, tdVrdO, tdVrPl, acc_dV)
                warpgroup.commit_group()
                cute.gemm(tiled_mma_dkv, acc_dK, tdKrQ, tdKrdS, acc_dK)
                cute.gemm(tiled_mma_dkv, acc_dK, tdKrQ, tdKrdSm, acc_dK)
                cute.gemm(tiled_mma_dkv, acc_dK, tdKrQ, tdKrdSl, acc_dK)
                warpgroup.commit_group()
                cute.gemm(tiled_mma_dq, acc_dQ, tdQrdS, tdQrK, acc_dQ)
                cute.gemm(tiled_mma_dq, acc_dQ, tdQrdSm, tdQrK, acc_dQ)
                cute.gemm(tiled_mma_dq, acc_dQ, tdQrdSl, tdQrK, acc_dQ)
                warpgroup.commit_group()
                qnx = qs + t_nx * NPART
                qnx_live = t_nx < NQT_D
                if qnx_live:
                    warpgroup.wait_group(1)
                    cute.arch.barrier()
                    qnx_r0 = qnx * DENSE_QUERY_M
                    qnx_len = NR - qnx_r0
                    if qnx_len > DENSE_QUERY_M:
                        qnx_len = Int32(DENSE_QUERY_M)
                    if cutlass.const_expr(USE_TMA):
                        if tidx < 32:
                            load_dense_query_tma(tma_q, tma_go, tq, tgo, sQ, sdO, qbar, qnx_r0, h)
                    else:
                        load_tile_async(
                            gmem_copy,
                            gthr,
                            mQ,
                            qb + Int64(qnx_r0) * Int64(sq_n),
                            sq_n,
                            qnx_len,
                            tQsQ[None, None, None, 0],
                            tQcQ,
                        )
                        load_tile_async(
                            gmem_copy,
                            gthr,
                            mGo,
                            gob + Int64(qnx_r0) * Int64(sgo_n),
                            sgo_n,
                            qnx_len,
                            tdOsdO[None, None, None, 0],
                            tQcQ,
                        )
                        cute.arch.cp_async_commit_group()
                    x_rr, x_ri = row_raw_dense(
                        mHm,
                        mAmask,
                        mSid,
                        mLse,
                        mDelta,
                        mPos,
                        p64,
                        NR64,
                        NR,
                        N64,
                        R0,
                        h64,
                        hb,
                        qnx_r0,
                        tidx,
                        not is_list,
                    )
                    for z_ in cutlass.range_constexpr(8):
                        m_rr[z_] = x_rr[z_]
                    m_ri[0] = x_ri[0]
                    m_ri[1] = x_ri[1]
                    prefetched_qt = qnx
                if not is_list and want_geom != 0:
                    for rs_ in cutlass.range_constexpr(2):
                        for a_ in cutlass.range_constexpr(3):
                            gv_ = rgeo[a_, rs_]
                            gv_ = gv_ + cute.arch.shuffle_sync_bfly(gv_, 1)
                            gv_ = gv_ + cute.arch.shuffle_sync_bfly(gv_, 2)
                            rgeo[a_, rs_] = gv_
                    if lane & 3 == 0:
                        for rs_ in cutlass.range_constexpr(2):
                            rrow = tScS[2 * rs_][0]
                            if s_live[rrow] != 0:
                                pb3 = (p64 * N64 + Int64(R0 + r0 + rrow)) * Int64(3)
                                cute.arch.atomic_add(mDpos.iterator + pb3, rgeo[0, rs_])
                                cute.arch.atomic_add(
                                    mDpos.iterator + (pb3 + Int64(1)), rgeo[1, rs_]
                                )
                                cute.arch.atomic_add(
                                    mDpos.iterator + (pb3 + Int64(2)), rgeo[2, rs_]
                                )
                warpgroup.wait_group(0)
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
                    if KT == 1:
                        if r < DENSE_QUERY_M and r0 + r < NR:
                            bq4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                            bq4.fill(0.0)
                            if s_live[r] != 0:
                                bq4.store(v4.load().to(BFloat16))
                            qout = (
                                p64 * Int64(sdq_p)
                                + h64 * Int64(sdq_h)
                                + Int64(r0 + r) * Int64(sdq_n)
                                + Int64(dcol)
                            )
                            cute.autovec_copy(
                                bq4,
                                cute.make_tensor(gptr(mDq, qout, BFloat16, 8), cute.make_layout(4)),
                            )
                    else:
                        if s_live[r] != 0 and (
                            v4[0] != Float32(0.0)
                            or v4[1] != Float32(0.0)
                            or v4[2] != Float32(0.0)
                            or (v4[3] != Float32(0.0))
                        ):
                            qo = (hb + Int64(r0 + r)) * Int64(DH_) + Int64(dcol)
                            cute.arch.atomic_add(gptr(mDqw, qo, Float32, 16), v4.load())
                if is_list:
                    for clear_e in cutlass.range_constexpr(DENSE_TILE_M * DENSE_TILE_N // NTHR):
                        clear_ix = tidx + clear_e * NTHR
                        s_tile[clear_ix // DENSE_TILE_N, clear_ix % DENSE_TILE_N] = Float32(-1.0)

        t_cur = t_nx
    if KT == 1:
        if not active:
            zq4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            zq4.fill(0.0)
            for it in cutlass.range_constexpr(DENSE_TILE_M * DH_ // (4 * NTHR)):
                e4 = 4 * (tidx + it * NTHR)
                ir = qs * DENSE_QUERY_M + e4 // DH_
                dc = e4 % DH_
                if e4 // DH_ < DENSE_QUERY_M and ir < NR:
                    qo = (
                        p64 * Int64(sdq_p)
                        + h64 * Int64(sdq_h)
                        + Int64(ir) * Int64(sdq_n)
                        + Int64(dc)
                    )
                    cute.autovec_copy(
                        zq4, cute.make_tensor(gptr(mDq, qo, BFloat16, 8), cute.make_layout(4))
                    )
    if cutlass.const_expr(USE_TMA):
        if prefetched_qt >= 0:
            cute.arch.mbarrier_wait(qbar, qphase)
            qphase = qphase ^ Int32(1)
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()
    s_dk = cute.make_tensor(
        cute.recast_ptr(sQraw.iterator, dtype=Float32),
        cute.make_layout((DENSE_TILE_N, DH_), stride=(DH_, 1)),
    )
    s_dv = cute.make_tensor(
        cute.recast_ptr(sdOraw.iterator, dtype=Float32),
        cute.make_layout((DENSE_TILE_N, DH_), stride=(DH_, 1)),
    )
    for e in cutlass.range_constexpr(cute.size(acc_dK)):
        dc = tdKcdK[e][0]
        cc = tdKcdK[e][1]
        s_dk[cc, dc] = acc_dK[e] * scale
        s_dv[cc, dc] = acc_dV[e]
    cute.arch.barrier()
    for it in cutlass.range_constexpr(DENSE_TILE_N * DH_ // (4 * NTHR)):
        e4 = 4 * (tidx + it * NTHR)
        c = e4 // DH_
        dc = e4 % DH_
        vk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        vv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        cute.autovec_copy(
            cute.make_tensor(gptr(s_dk, Int64(c * DH_ + dc), Float32, 16), cute.make_layout(4)), vk
        )
        cute.autovec_copy(
            cute.make_tensor(gptr(s_dv, Int64(c * DH_ + dc), Float32, 16), cute.make_layout(4)), vv
        )
        if c < clen:
            jj = c0 + c
            if OUT_QS == 1:
                bk = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                bv = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                bk.store(vk.load().to(BFloat16))
                bv.store(vv.load().to(BFloat16))
                ko = dkb + Int64(jj) * Int64(sdk_n) + Int64(dc)
                vo = dvb + Int64(jj) * Int64(sdv_n) + Int64(dc)
                cute.autovec_copy(
                    bk, cute.make_tensor(gptr(mDk, ko, BFloat16, 8), cute.make_layout(4))
                )
                cute.autovec_copy(
                    bv, cute.make_tensor(gptr(mDv, vo, BFloat16, 8), cute.make_layout(4))
                )
            else:
                wo = (hbc + Int64(jj)) * Int64(DH_) + Int64(dc)
                if (
                    vk[0] != Float32(0.0)
                    or vk[1] != Float32(0.0)
                    or vk[2] != Float32(0.0)
                    or vk[3] != Float32(0.0)
                ):
                    cute.arch.atomic_add(gptr(mDkw, wo, Float32, 16), vk.load())
                if (
                    vv[0] != Float32(0.0)
                    or vv[1] != Float32(0.0)
                    or vv[2] != Float32(0.0)
                    or vv[3] != Float32(0.0)
                ):
                    cute.arch.atomic_add(gptr(mDvw, wo, Float32, 16), vv.load())
    cute.arch.cp_async_wait_group(0)
    if not is_list:
        if want_params != 0:
            dpa = cute.arch.warp_reduction_sum(dpa)
            dpb = cute.arch.warp_reduction_sum(dpb)
            dpc = cute.arch.warp_reduction_sum(dpc)
            dpt = cute.arch.warp_reduction_sum(dpt)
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
            for cs_ in cutlass.range_constexpr(NCS_D):
                for a_ in cutlass.range_constexpr(3):
                    gv_ = cgeo[a_, cs_]
                    gv_ = gv_ + cute.arch.shuffle_sync_bfly(gv_, 4)
                    gv_ = gv_ + cute.arch.shuffle_sync_bfly(gv_, 8)
                    gv_ = gv_ + cute.arch.shuffle_sync_bfly(gv_, 16)
                    cgeo[a_, cs_] = gv_
            if lane < 4:
                for cs_ in cutlass.range_constexpr(NCS_D):
                    ccol = tScS[(cs_ & 1) + 4 * (cs_ >> 1)][1]
                    if ccol < clen and (
                        cgeo[0, cs_] != Float32(0.0)
                        or cgeo[1, cs_] != Float32(0.0)
                        or cgeo[2, cs_] != Float32(0.0)
                    ):
                        pb4 = (p64 * N64 + Int64(c0 + ccol)) * Int64(3)
                        cute.arch.atomic_add(mDpos.iterator + pb4, cgeo[0, cs_])
                        cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(1)), cgeo[1, cs_])
                        cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(2)), cgeo[2, cs_])


@cute.kernel
def k_attn_p1_mixed(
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
    mRowptr: cute.Tensor,
    mThb: cute.Tensor,
    mNpair: cute.Tensor,
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mPcol: cute.Tensor,
    mRecA: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mQbox: cute.Tensor,
    QS: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
    KCAP: Int32,
    NR: cutlass.Constexpr[int],
    R0: Int32,
    KT: cutlass.Constexpr[int],
    scale: Float32,
    want_geom: cutlass.Constexpr[bool],
    want_params: cutlass.Constexpr[bool],
    sq_p: cutlass.Constexpr[int],
    sq_h: cutlass.Constexpr[int],
    sq_n: Int32,
    sk_p: cutlass.Constexpr[int],
    sk_h: cutlass.Constexpr[int],
    sk_n: Int32,
    sv_p: cutlass.Constexpr[int],
    sv_h: cutlass.Constexpr[int],
    sv_n: Int32,
    sgo_p: cutlass.Constexpr[int],
    sgo_n: Int32,
    sgo_h: cutlass.Constexpr[int],
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
    tiled_mma_sdp: cute.TiledMma,
    tiled_mma_dkv: cute.TiledMma,
    tiled_mma_dq: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    wg_sdp: cute.TiledMma,
    wg_dkv: cute.TiledMma,
    wg_dq: cute.TiledMma,
    wg_gmem_copy: cute.TiledCopy,
    tma_q: cute.CopyAtom | None,
    tma_go: cute.CopyAtom | None,
    tq: cute.Tensor | None,
    tgo: cute.Tensor | None,
    USE_TMA: cutlass.Constexpr[bool],
    KB: cutlass.Constexpr[int],
    LIST_PARTS: cutlass.Constexpr[int],
):
    cute.arch.griddepcontrol_wait()
    flat_x, _, p = cute.arch.block_idx()
    DKT = (N + DENSE_TILE_N - 1) // DENSE_TILE_N
    DQ_KT = max(KT, DKT)
    LIST_CTAS = QS * LIST_PARTS if KB > 1 and QS > 1 else ((KT + KB - 1) // KB) * QS
    DQS = (NR + DENSE_QUERY_M - 1) // DENSE_QUERY_M
    DPARTS = min(DQS, DENSE_QUERY_PARTS)
    DENSE_CTAS = DKT * DPARTS
    LIST_ALL = LIST_CTAS * HL_
    if flat_x < LIST_ALL:
        h = flat_x // LIST_CTAS
        kx = flat_x - h * LIST_CTAS
        attn_mma_list_body(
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
            mRowptr,
            mThb,
            mNpair,
            mNrun,
            mRun,
            mPcol,
            mRecA,
            mDqw,
            mDq,
            mDk,
            mDv,
            mDpar,
            mDpos,
            mDkw,
            mDvw,
            QS,
            N,
            T,
            NWT,
            KCAP,
            NR,
            R0,
            DQ_KT,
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
            sdq_p,
            sdq_h,
            sdq_n,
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
            kx,
            h,
            p,
            KB,
            LIST_PARTS,
        )
    else:
        dense_x = flat_x - LIST_ALL
        dense_h = dense_x // DENSE_CTAS
        h = dense_h + HL_
        kx = dense_x - dense_h * DENSE_CTAS
        if kx < DKT * DPARTS:
            dense_partition_live = True
            if cutlass.const_expr(QS > 1 and KT > 1):
                lane = cute.arch.lane_idx()
                kt = kx // DPARTS
                qs = kx - kt * DPARTS
                p64 = Int64(p)
                ptrbase = p64 * Int64((NR + 127) // 128 + 1)
                dense_partition_live = ld(mRowptr, ptrbase + Int64((NR + 127) // 128)) != ld(
                    mRowptr, ptrbase
                )
                if dense_partition_live:
                    tbb = p64 * Int64(T)
                    bmb = (p64 * Int64(2) + Int64(1)) * Int64((N + TILE - 1) // TILE) * Int64(
                        NWT
                    ) + Int64(kt * DENSE_TILE_N // TILE) * Int64(NWT)
                    hit = Int32(0)
                    for qt in cutlass.range(qs + lane * DPARTS, DQS, 32 * DPARTS):
                        gate_qt = qt // DENSE_QUERY_SUBTILES
                        hw = ld(mThb, tbb + Int64(gate_qt))
                        bw = ld(mBm, bmb + Int64(gate_qt >> 5))
                        if (hw >> h) & Int32(1) != 0 and (bw >> (gate_qt & 31)) & Int32(1) != 0:
                            hit = Int32(1)
                    dense_partition_live = cute.arch.vote_ballot_sync(hit != 0) != 0
            if dense_partition_live:
                if cutlass.const_expr(DQS > DENSE_AABB_MIN_QUERY_TILES):
                    attn_dense_wgtrans_body(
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
                        mRowptr,
                        mThb,
                        mNpair,
                        mNrun,
                        mRun,
                        mPcol,
                        mRecA,
                        mDqw,
                        mDq,
                        mDk,
                        mDv,
                        mDpar,
                        mDpos,
                        mDkw,
                        mDvw,
                        mQbox,
                        DQS,
                        N,
                        T,
                        NWT,
                        KCAP,
                        NR,
                        R0,
                        DQ_KT,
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
                        sdq_p,
                        sdq_h,
                        sdq_n,
                        sdk_p,
                        sdk_h,
                        sdk_n,
                        sdv_p,
                        sdv_h,
                        sdv_n,
                        wg_sdp,
                        wg_dkv,
                        wg_dq,
                        wg_gmem_copy,
                        QS,
                        tma_q,
                        tma_go,
                        tq,
                        tgo,
                        USE_TMA,
                        kx,
                        h,
                        p,
                    )
                else:
                    attn_dense_wgtrans_body_small(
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
                        mRowptr,
                        mThb,
                        mNpair,
                        mNrun,
                        mRun,
                        mPcol,
                        mRecA,
                        mDqw,
                        mDq,
                        mDk,
                        mDv,
                        mDpar,
                        mDpos,
                        mDkw,
                        mDvw,
                        DQS,
                        N,
                        T,
                        NWT,
                        KCAP,
                        NR,
                        R0,
                        DQ_KT,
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
                        sdq_p,
                        sdq_h,
                        sdq_n,
                        sdk_p,
                        sdk_h,
                        sdk_n,
                        sdv_p,
                        sdv_h,
                        sdv_n,
                        wg_sdp,
                        wg_dkv,
                        wg_dq,
                        wg_gmem_copy,
                        QS,
                        tma_q,
                        tma_go,
                        tq,
                        tgo,
                        USE_TMA,
                        kx,
                        h,
                        p,
                    )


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
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    QS: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    NWT: cutlass.Constexpr[int],
    KCAP: Int32,
    NR: cutlass.Constexpr[int],
    R0: Int32,
    KT: cutlass.Constexpr[int],
    scale: Float32,
    want_geom: cutlass.Constexpr[bool],
    want_params: cutlass.Constexpr[bool],
    sq_p: cutlass.Constexpr[int],
    sq_h: cutlass.Constexpr[int],
    sq_n: Int32,
    sk_p: cutlass.Constexpr[int],
    sk_h: cutlass.Constexpr[int],
    sk_n: Int32,
    sv_p: cutlass.Constexpr[int],
    sv_h: cutlass.Constexpr[int],
    sv_n: Int32,
    sgo_p: cutlass.Constexpr[int],
    sgo_n: Int32,
    sgo_h: cutlass.Constexpr[int],
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
    tiled_mma_sdp: cute.TiledMma,
    tiled_mma_dkv: cute.TiledMma,
    tiled_mma_dq: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    SPEC: cutlass.Constexpr[bool] = False,
):
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    kx, hy, p = cute.arch.block_idx()
    h = hy + HL_ if hy < H_ - HL_ else hy - (H_ - HL_)
    qs = kx // KT
    kt = kx - qs * KT
    lane = cute.arch.lane_idx()
    N64 = Int64(N)
    NR64 = Int64(NR)
    p64 = Int64(p)
    h64 = Int64(h)
    KC64 = Int64(KCAP)
    is_list = h < HL_
    grp = Int32(1)
    if is_list:
        grp = Int32(0)
    wg_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, BFloat16)
    sQK_layout = cute.tile_to_shape(wg_atom, (TILE, DH_), (0, 1))
    sQK1_layout = cute.tile_to_shape(wg_atom, (TILE, DH_, 1), (0, 1, 2))
    sPS_layout = cute.tile_to_shape(wg_atom, (TILE, TILE), (0, 1))
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(
        BFloat16, sQK_layout.outer, byte_alignment=1024, swizzle=sQK_layout.inner
    )
    sQ = smem.allocate_tensor(
        BFloat16, sQK1_layout.outer, byte_alignment=1024, swizzle=sQK1_layout.inner
    )
    sdO = smem.allocate_tensor(
        BFloat16, sQK1_layout.outer, byte_alignment=1024, swizzle=sQK1_layout.inner
    )
    s_ps_alias = smem.allocate_tensor(
        BFloat16, cute.make_layout(4 * TILE * TILE), byte_alignment=1024
    )
    sP = cute.make_tensor(cute.recast_ptr(s_ps_alias.iterator, sPS_layout.inner), sPS_layout.outer)
    sdS = cute.make_tensor(
        cute.recast_ptr(s_ps_alias.iterator + TILE * TILE, sPS_layout.inner), sPS_layout.outer
    )
    sPm = cute.make_tensor(
        cute.recast_ptr(s_ps_alias.iterator + 2 * TILE * TILE, sPS_layout.inner), sPS_layout.outer
    )
    sdSm = cute.make_tensor(
        cute.recast_ptr(s_ps_alias.iterator + 3 * TILE * TILE, sPS_layout.inner), sPS_layout.outer
    )
    s_pair = cute.make_tensor(
        cute.recast_ptr(s_ps_alias.iterator, dtype=Float32),
        cute.make_layout((TILE, TILE), stride=(PIDX_RS, 1)),
    )
    s_alias = smem.allocate_tensor(
        BFloat16, cute.make_layout(_ATTN_ALIAS_BYTES // 2), byte_alignment=1024
    )
    sV = cute.make_tensor(cute.recast_ptr(s_alias.iterator, sQK_layout.inner), sQK_layout.outer)
    sPl = cute.make_tensor(cute.recast_ptr(s_alias.iterator, sPS_layout.inner), sPS_layout.outer)
    sdSl = cute.make_tensor(
        cute.recast_ptr(s_alias.iterator + TILE * TILE, sPS_layout.inner), sPS_layout.outer
    )
    _s_tile = cute.make_tensor(
        cute.recast_ptr(s_alias.iterator, dtype=Float32),
        cute.make_layout((TILE, TILE), stride=(PIDX_RS, 1)),
    )
    s_lse = smem.allocate_tensor(Float32, cute.make_layout(TILE), byte_alignment=16)
    s_del = smem.allocate_tensor(Float32, cute.make_layout(TILE), byte_alignment=16)
    s_live = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_rsid = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_csid = smem.allocate_tensor(Int32, cute.make_layout(TILE), byte_alignment=16)
    s_rpos = smem.allocate_tensor(
        Float32, cute.make_layout((TILE, 4), stride=(4, 1)), byte_alignment=16
    )
    s_cpos = smem.allocate_tensor(
        Float32, cute.make_layout((TILE, 4), stride=(4, 1)), byte_alignment=16
    )
    s_red = smem.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
    s_wcnt = smem.allocate_tensor(Int32, cute.make_layout(NTHR // 32), byte_alignment=16)
    bmb = (p64 * Int64(2) + Int64(grp)) * Int64(KT) * Int64(NWT) + Int64(kt) * Int64(NWT)
    tbb = p64 * Int64(T)
    if cutlass.const_expr(SPEC):
        sp_thr = gmem_copy.get_slice(tidx)
        sp_c = sp_thr.partition_S(cute.make_identity_tensor((TILE, DH_)))
        sp_c0 = kt * TILE
        sp_cl = N - sp_c0
        if sp_cl > TILE:
            sp_cl = Int32(TILE)
        load_tile_async(
            gmem_copy,
            sp_thr,
            mK,
            p64 * Int64(sk_p) + h64 * Int64(sk_h) + Int64(sp_c0) * Int64(sk_n),
            sk_n,
            sp_cl,
            sp_thr.partition_D(sK),
            sp_c,
        )
        load_tile_async(
            gmem_copy,
            sp_thr,
            mV,
            p64 * Int64(sv_p) + h64 * Int64(sv_h) + Int64(sp_c0) * Int64(sv_n),
            sv_n,
            sp_cl,
            sp_thr.partition_D(sV),
            sp_c,
        )
        sp_r0 = qs * TILE
        sp_rl = NR - sp_r0
        if sp_rl > TILE:
            sp_rl = Int32(TILE)
        load_tile_async(
            gmem_copy,
            sp_thr,
            mQ,
            p64 * Int64(sq_p) + h64 * Int64(sq_h) + Int64(sp_r0) * Int64(sq_n),
            sq_n,
            sp_rl,
            sp_thr.partition_D(sQ)[None, None, None, 0],
            sp_c,
        )
        load_tile_async(
            gmem_copy,
            sp_thr,
            mGo,
            p64 * Int64(sgo_p) + h64 * Int64(sgo_h) + Int64(sp_r0) * Int64(sgo_n),
            sgo_n,
            sp_rl,
            sp_thr.partition_D(sdO)[None, None, None, 0],
            sp_c,
        )
        cute.arch.cp_async_commit_group()
    live_re, live_rn = run_raw(mNrun, mRun, mNpair, p64, NR64, NR, qs * TILE, tidx, is_list)
    live_hw = ld(mThb, tbb + Int64(qs))
    live_word = Int32(0)
    if not is_list:
        live_word = ld(mBm, bmb + Int64(qs >> 5))
    live_flag = Int32(0)
    if is_list:
        if live_rn[0] > RT:
            if live_rn[1] > 0:
                live_flag = Int32(1)
        else:
            sub = tidx & 3
            for live_q in cutlass.range_constexpr(RT // 4):
                live_e = 4 * sub + live_q
                if live_e < live_rn[0] and live_re[live_q] >> 16 == kt:
                    live_flag = Int32(1)
    live_any = Int32(0)
    sid_hash = Int32(0)
    if not is_list:
        if tidx < TILE:
            sk_ir = qs * TILE + tidx
            sk_rs = Int32(-1)
            if sk_ir < NR:
                sk_hm = ld(mHm, (p64 * NR64 + Int64(sk_ir)) * Int64(H_) + h64)
                sk_cr = p64 * N64 + Int64(R0 + sk_ir)
                sk_am = ld(mAmask, sk_cr)
                sk_sd = ld(mSid, sk_cr)
                if sk_hm != Float32(0.0) and sk_am != 0 and sk_sd >= 0:
                    sk_rs = sk_sd
            if sk_rs >= 0:
                sid_hash = Int32(1) << (sk_rs & Int32(31))
        elif tidx < 2 * TILE:
            sk_jc = kt * TILE + tidx - TILE
            sk_cs = Int32(-2)
            if sk_jc < N:
                sk_rc = p64 * N64 + Int64(sk_jc)
                if ld(mAmask, sk_rc) != 0:
                    sk_cs = ld(mSid, sk_rc)
                    if sk_cs < 0:
                        sk_cs = Int32(-2)
            if sk_cs >= 0:
                sid_hash = Int32(1) << (sk_cs & Int32(31))
    live_head = live_hw >> h & 1 != 0
    dense_cand = (not is_list) and live_word >> (qs & 31) & 1 != 0 and live_head
    if dense_cand:
        for hash_o in cutlass.range_constexpr(5):
            sid_hash = sid_hash | cute.arch.shuffle_sync_bfly(sid_hash, 1 << hash_o)
        if lane == 0:
            s_wcnt[tidx // 32] = sid_hash
        cute.arch.barrier()
        row_hash = s_wcnt[0] | s_wcnt[1]
        col_hash = s_wcnt[2] | s_wcnt[3]
        live_any = row_hash & col_hash
    if is_list:
        live_ballot = cute.arch.vote_ballot_sync(live_flag != 0)
        if lane == 0:
            s_wcnt[tidx // 32] = live_ballot
        cute.arch.barrier()
        for live_w in cutlass.range_constexpr(NTHR // 32):
            live_any = live_any | s_wcnt[live_w]
    active = live_any != 0 and live_head
    if active:
        c1 = Float32(1.0)
        a1 = Float32(0.0)
        b1 = Float32(0.0)
        m1 = Float32(0.0)
        cm_rdl = Float32(0.0)
        if not is_list:
            c1 = ld(mPar, Int64(4))
            a1 = ld(mPar, Int64(5))
            b1 = ld(mPar, Int64(6))
            m1 = ld(mPar, Int64(7))
            cm_rdl = cutoff_recip(mPar)
        c0 = kt * TILE
        clen = N - c0
        if clen > TILE:
            clen = Int32(TILE)
        sQt = tview(sQ)
        sKt = tview(sK)
        sdOt = tview(sdO)
        sPt = tview(sP)
        sdSt = tview(sdS)
        sPmt = tview(sPm)
        sdSmt = tview(sdSm)
        sPlt = tview(sPl)
        sdSlt = tview(sdSl)
        thr_sdp = tiled_mma_sdp.get_slice(tidx)
        thr_dkv = tiled_mma_dkv.get_slice(tidx)
        thr_dq = tiled_mma_dq.get_slice(tidx)
        wg_base = cute.arch.make_warp_uniform(tidx // 128) * 128
        desc_sdp = tiled_mma_sdp.get_slice(wg_base)
        desc_dkv = tiled_mma_dkv.get_slice(wg_base)
        desc_dq = tiled_mma_dq.get_slice(wg_base)
        tSrQ = tiled_mma_sdp.make_fragment_A(desc_sdp.partition_A(sQ[None, None, 0]))
        tSrK = tiled_mma_sdp.make_fragment_B(desc_sdp.partition_B(sK))
        tdPrdO = tiled_mma_sdp.make_fragment_A(desc_sdp.partition_A(sdO[None, None, 0]))
        tdPrV = tiled_mma_sdp.make_fragment_B(desc_sdp.partition_B(sV))
        tdVrP = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sPt))
        tdVrPm = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sPmt))
        tdVrPl = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sPlt))
        tdVrdO = tiled_mma_dkv.make_fragment_B(desc_dkv.partition_B(sdOt[None, None, 0]))
        tdKrdS = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sdSt))
        tdKrdSm = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sdSmt))
        tdKrdSl = tiled_mma_dkv.make_fragment_A(desc_dkv.partition_A(sdSlt))
        tdKrQ = tiled_mma_dkv.make_fragment_B(desc_dkv.partition_B(sQt[None, None, 0]))
        tdQrdS = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdS))
        tdQrdSm = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdSm))
        tdQrdSl = tiled_mma_dq.make_fragment_A(desc_dq.partition_A(sdSl))
        tdQrK = tiled_mma_dq.make_fragment_B(desc_dq.partition_B(sKt))
        r2s = cute.make_tiled_copy_C(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32),
            tiled_mma_sdp,
        ).get_slice(tidx)
        tPsP = r2s.partition_D(sP)
        tdSsdS = r2s.partition_D(sdS)
        tPsPm = r2s.partition_D(sPm)
        tdSsdSm = r2s.partition_D(sdSm)
        tPsPl = r2s.partition_D(sPl)
        tdSsdSl = r2s.partition_D(sdSl)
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
        hbc = (p64 * Int64(H_) + h64) * N64
        hbl = (p64 * Int64(HL_) + h64) * NR64
        if cutlass.const_expr(not SPEC):
            load_tile_async(
                gmem_copy, gthr, mK, kb + Int64(c0) * Int64(sk_n), sk_n, clen, tKsK, tQcQ
            )
            load_tile_async(
                gmem_copy, gthr, mV, vb + Int64(c0) * Int64(sv_n), sv_n, clen, tVsV, tQcQ
            )
            cute.arch.cp_async_commit_group()
        if not is_list and tidx < TILE:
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
        if not is_list and tidx < 4:
            s_red[tidx] = Float32(0.0)
        dpa = Float32(0.0)
        dpb = Float32(0.0)
        dpc = Float32(0.0)
        dpt = Float32(0.0)
        rc1 = Float32(1.0)
        l2rc1 = Float32(0.0)
        kmab = Float32(0.0)
        if not is_list:
            rc1 = Float32(1.0) / c1
            l2rc1 = cute.math.log2(rc1, approx=False)
            kmab = m1 * b1 * a1
        cdx = Float32(0.0)
        cdy = Float32(0.0)
        cdz = Float32(0.0)
        rk0 = Int32(0)
        rk1 = Int32(0)
        _buf = Int32(0)
        r0 = qs * TILE
        c_rr, c_ri = row_raw(
            mHm,
            mAmask,
            mSid,
            mLse,
            mDelta,
            mPos,
            p64,
            NR64,
            NR,
            N64,
            R0,
            h64,
            hb,
            r0,
            tidx,
            not is_list,
        )
        c_re = live_re
        c_rn = live_rn
        rlen = NR - r0
        if rlen > TILE:
            rlen = Int32(TILE)
        if cutlass.const_expr(not SPEC):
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
            cute.arch.cp_async_commit_group()
        pf_cj = cute.make_rmem_tensor(cute.make_layout(SCAT_PF), Int32)
        pf_cj.fill(-1)
        pf_rk0 = Int32(0)
        pf_rk1 = Int32(0)
        if cutlass.const_expr(True):
            if is_list:
                pf_ib = r0 + (tidx >> 2)
                pf_rk0, pf_rk1 = run_bounds(c_re, c_rn, kt, tidx & 3)
                if pf_ib < NR:
                    pf_row = (p64 * NR64 + Int64(pf_ib)) * KC64
                    for u in cutlass.range_constexpr(SCAT_PF):
                        pf_kk = pf_rk0 + (tidx & 3) + 4 * u
                        if pf_kk < pf_rk1:
                            pf_cj[u] = ld(mPcol, pf_row + Int64(pf_kk))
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
        if is_list:
            for e in cutlass.range_constexpr(TILE * TILE // NTHR):
                t_ = tidx + e * NTHR
                s_pair[t_ // TILE, t_ % TILE] = Float32(-1.0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        acc_S = cute.make_rmem_tensor(thr_sdp.partition_shape_C((TILE, TILE)), Float32)
        acc_S.fill(0.0)
        acc_dP = cute.make_rmem_tensor(thr_sdp.partition_shape_C((TILE, TILE)), Float32)
        acc_dP.fill(0.0)
        tiled_mma_sdp.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.fence()
        if not is_list:
            cute.gemm(tiled_mma_sdp, acc_S, tSrQ, tSrK, acc_S)
        cute.gemm(tiled_mma_sdp, acc_dP, tdPrdO, tdPrV, acc_dP)
        warpgroup.commit_group()
        nel = cute.size(acc_S)
        if is_list:
            rr = tidx >> 2
            sub = tidx & 3
            ib = r0 + rr
            rk0 = pf_rk0
            rk1 = pf_rk1
            if ib < NR:
                rowb = p64 * NR64 + Int64(ib)
                if cutlass.const_expr(True):
                    for u in cutlass.range_constexpr(SCAT_PF):
                        cj = pf_cj[u]
                        if cj >= c0 and cj < c0 + TILE:
                            s_pair[rr, cj - c0] = Float32(rk0 + sub + 4 * u)
                    for kk in cutlass.range(rk0 + sub + 4 * SCAT_PF, rk1, 4):
                        cj = ld(mPcol, rowb * KC64 + Int64(kk))
                        if cj >= c0 and cj < c0 + TILE:
                            s_pair[rr, cj - c0] = Float32(kk)
                else:
                    for kk in cutlass.range(rk0 + sub, rk1, 4, unroll=4):
                        cj = ld(mPcol, rowb * KC64 + Int64(kk))
                        if cj >= c0 and cj < c0 + TILE:
                            s_pair[rr, cj - c0] = Float32(kk)
            cute.arch.barrier()
            recs = cute.make_rmem_tensor(cute.make_layout((2, nel)), Float32)
            recs.fill(0.0)
            fqs = cute.make_rmem_tensor(cute.make_layout(nel), Float32)
            fqs.fill(0.0)
            offs = []
            for e in cutlass.range_constexpr(nel):
                r = tScS[e][0]
                c = tScS[e][1]
                idxf = s_pair[r, c]
                roff = (hbl + Int64(r0 + r)) * KC64 + Int64(Int32(idxf))
                offs.append(roff)
                if idxf >= Float32(0.0):
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mRecA, roff * Int64(4), Float32, 8), cute.make_layout(2)
                        ),
                        recs[None, e],
                    )
                    fqs[e] = ld(mRecA, roff * Int64(4) + Int64(2))
            warpgroup.wait_group(0)
            for e in cutlass.range_constexpr(nel):
                r = tScS[e][0]
                c = tScS[e][1]
                pv = recs[0, e]
                dsv = pv * (acc_dP[e] + recs[1, e] - s_del[r])
                acc_S[e] = pv
                acc_dP[e] = dsv * fqs[e]
                if s_pair[r, c] >= Float32(0.0):
                    st(mRecA, offs[e] * Int64(4) + Int64(2), dsv)
        else:
            warpgroup.wait_group(0)
            rgeo = cute.make_rmem_tensor(cute.make_layout((3, 2)), Float32)
            rgeo.fill(0.0)
            for e in cutlass.range_constexpr(nel):
                r = tScS[e][0]
                c = tScS[e][1]
                ok = s_live[r] != 0 and s_rsid[r] == s_csid[c]
                pv = Float32(0.0)
                dsv = Float32(0.0)
                kcv = Float32(0.0)
                if ok:
                    dx = s_rpos[r, 0] - s_cpos[c, 0]
                    dy = s_rpos[r, 1] - s_cpos[c, 1]
                    dz = s_rpos[r, 2] - s_cpos[c, 2]
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 * (rc1 * rc1) < Float32(1.0):
                        env, tim, l2x, l2i = env_d2(d2, rc1, l2rc1, a1, b1)
                        czl, cfq, cgd, cpt = cm_dense_pair(acc_S[e], d2, scale, c1, cm_rdl)
                        if env > Float32(0.0):
                            pv = cute.math.exp2(
                                ((czl + m1 * (Float32(1.0) - env)) - s_lse[r]) * Float32(LOG2E),
                                approx=True,
                                ftz=True,
                            )
                        dsz = pv * (acc_dP[e] - s_del[r])
                        if want_params != 0:
                            dpa = dpa + dsz * tim
                            dpb = dpb + dsz * (tim * l2x)
                            dpc = dpc + dsz * (env * l2i)
                            dpt = dpt + dsz * cpt
                        if want_geom != 0:
                            if dsz != Float32(0.0) and d2 > Float32(1e-12):
                                kcv = dsz * (kmab * tim * cute.math.rcp(d2, approx=True) + cgd)
                                row_slot = (e >> 1) & 1
                                rgeo[0, row_slot] = rgeo[0, row_slot] + kcv * dx
                                rgeo[1, row_slot] = rgeo[1, row_slot] + kcv * dy
                                rgeo[2, row_slot] = rgeo[2, row_slot] + kcv * dz
                        dsv = dsz * cfq
                acc_S[e] = pv
                acc_dP[e] = dsv
                if want_geom != 0:
                    s_pair[r, c] = kcv
            if want_geom != 0:
                for row_slot in cutlass.range_constexpr(2):
                    for row_axis in cutlass.range_constexpr(3):
                        row_value = rgeo[row_axis, row_slot]
                        row_value = row_value + cute.arch.shuffle_sync_bfly(row_value, 1)
                        row_value = row_value + cute.arch.shuffle_sync_bfly(row_value, 2)
                        rgeo[row_axis, row_slot] = row_value
                if lane & 3 == 0:
                    for row_slot in cutlass.range_constexpr(2):
                        row_index = tScS[2 * row_slot][0]
                        if s_live[row_index] != 0:
                            pb3 = (p64 * N64 + Int64(R0 + r0 + row_index)) * Int64(3)
                            cute.arch.atomic_add(mDpos.iterator + pb3, rgeo[0, row_slot])
                            cute.arch.atomic_add(
                                mDpos.iterator + (pb3 + Int64(1)), rgeo[1, row_slot]
                            )
                            cute.arch.atomic_add(
                                mDpos.iterator + (pb3 + Int64(2)), rgeo[2, row_slot]
                            )
            cute.arch.barrier()
        if not is_list and want_geom != 0:
            if tidx >= 2 * TILE:
                cc2 = tidx & TILE - 1
                rh = (tidx - 2 * TILE >> 6) * (TILE // 2)
                pcx = s_cpos[cc2, 0]
                pcy = s_cpos[cc2, 1]
                pcz = s_cpos[cc2, 2]
                for rr4 in cutlass.range_constexpr(TILE // 2):
                    kc_ = s_pair[rh + rr4, cc2]
                    cdx = cdx + kc_ * (pcx - s_rpos[rh + rr4, 0])
                    cdy = cdy + kc_ * (pcy - s_rpos[rh + rr4, 1])
                    cdz = cdz + kc_ * (pcz - s_rpos[rh + rr4, 2])
        cute.arch.barrier()
        rP = cute.make_rmem_tensor_like(acc_S, BFloat16)
        rP.store(acc_S.load().to(BFloat16))
        rdS = cute.make_rmem_tensor_like(acc_dP, BFloat16)
        rdS.store(acc_dP.load().to(BFloat16))
        resP = acc_S.load() - rP.load().to(Float32)
        resS = acc_dP.load() - rdS.load().to(Float32)
        rPm = cute.make_rmem_tensor_like(acc_S, BFloat16)
        rPm.store(resP.to(BFloat16))
        rdSm = cute.make_rmem_tensor_like(acc_dP, BFloat16)
        rdSm.store(resS.to(BFloat16))
        rPl = cute.make_rmem_tensor_like(acc_S, BFloat16)
        rPl.store((resP - rPm.load().to(Float32)).to(BFloat16))
        rdSl = cute.make_rmem_tensor_like(acc_dP, BFloat16)
        rdSl.store((resS - rdSm.load().to(Float32)).to(BFloat16))
        cute.copy(r2s, r2s.retile(rP), tPsP)
        cute.copy(r2s, r2s.retile(rdS), tdSsdS)
        cute.copy(r2s, r2s.retile(rPm), tPsPm)
        cute.copy(r2s, r2s.retile(rdSm), tdSsdSm)
        cute.copy(r2s, r2s.retile(rPl), tPsPl)
        cute.copy(r2s, r2s.retile(rdSl), tdSsdSl)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        acc_dK = cute.make_rmem_tensor(thr_dkv.partition_shape_C((TILE, DH_)), Float32)
        acc_dV = cute.make_rmem_tensor(thr_dkv.partition_shape_C((TILE, DH_)), Float32)
        acc_dK.fill(0.0)
        acc_dV.fill(0.0)
        tiled_mma_dkv.set(warpgroup.Field.ACCUMULATE, True)
        tiled_mma_dq.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.fence()
        cute.gemm(tiled_mma_dkv, acc_dV, tdVrP, tdVrdO, acc_dV)
        cute.gemm(tiled_mma_dkv, acc_dV, tdVrPm, tdVrdO, acc_dV)
        cute.gemm(tiled_mma_dkv, acc_dV, tdVrPl, tdVrdO, acc_dV)
        warpgroup.commit_group()
        cute.gemm(tiled_mma_dkv, acc_dK, tdKrdS, tdKrQ, acc_dK)
        cute.gemm(tiled_mma_dkv, acc_dK, tdKrdSm, tdKrQ, acc_dK)
        cute.gemm(tiled_mma_dkv, acc_dK, tdKrdSl, tdKrQ, acc_dK)
        warpgroup.commit_group()
        warpgroup.wait_group(1)
        odd = lane & 1 != 0
        for m4 in cutlass.range_constexpr(cute.size(acc_dV) // 4):
            v0 = acc_dV[4 * m4]
            v1 = acc_dV[4 * m4 + 1]
            v2 = acc_dV[4 * m4 + 2]
            v3 = acc_dV[4 * m4 + 3]
            vp0 = cute.arch.shuffle_sync_bfly(v0 if odd else v2, 1)
            vp1 = cute.arch.shuffle_sync_bfly(v1 if odd else v3, 1)
            vv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            vv[0] = vp0 if odd else v0
            vv[1] = vp1 if odd else v1
            vv[2] = v2 if odd else vp0
            vv[3] = v3 if odd else vp1
            c = Int32(tdKcdK[4 * m4 + 2][0]) if odd else Int32(tdKcdK[4 * m4][0])
            dcol = Int32(tdKcdK[4 * m4 + 2][1]) - 2 if odd else Int32(tdKcdK[4 * m4][1])
            if c < clen:
                jj = c0 + c
                if QS == 1:
                    bv = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                    bv.store(vv.load().to(BFloat16))
                    vo = dvb + Int64(jj) * Int64(sdv_n) + Int64(dcol)
                    cute.autovec_copy(
                        bv, cute.make_tensor(gptr(mDv, vo, BFloat16, 8), cute.make_layout(4))
                    )
                else:
                    wo = (hbc + Int64(jj)) * Int64(DH_) + Int64(dcol)
                    if (
                        vv[0] != Float32(0.0)
                        or vv[1] != Float32(0.0)
                        or vv[2] != Float32(0.0)
                        or vv[3] != Float32(0.0)
                    ):
                        cute.arch.atomic_add(gptr(mDvw, wo, Float32, 16), vv.load())
        acc_dQ = cute.make_rmem_tensor(thr_dq.partition_shape_C((TILE, DH_)), Float32)
        acc_dQ.fill(0.0)
        warpgroup.fence()
        cute.gemm(tiled_mma_dq, acc_dQ, tdQrdS, tdQrK, acc_dQ)
        cute.gemm(tiled_mma_dq, acc_dQ, tdQrdSm, tdQrK, acc_dQ)
        cute.gemm(tiled_mma_dq, acc_dQ, tdQrdSl, tdQrK, acc_dQ)
        warpgroup.commit_group()
        warpgroup.wait_group(1)
        odd = lane & 1 != 0
        for m4 in cutlass.range_constexpr(cute.size(acc_dK) // 4):
            k0 = acc_dK[4 * m4] * scale
            k1 = acc_dK[4 * m4 + 1] * scale
            k2 = acc_dK[4 * m4 + 2] * scale
            k3 = acc_dK[4 * m4 + 3] * scale
            kp0 = cute.arch.shuffle_sync_bfly(k0 if odd else k2, 1)
            kp1 = cute.arch.shuffle_sync_bfly(k1 if odd else k3, 1)
            vk = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            vk[0] = kp0 if odd else k0
            vk[1] = kp1 if odd else k1
            vk[2] = k2 if odd else kp0
            vk[3] = k3 if odd else kp1
            c = Int32(tdKcdK[4 * m4 + 2][0]) if odd else Int32(tdKcdK[4 * m4][0])
            dcol = Int32(tdKcdK[4 * m4 + 2][1]) - 2 if odd else Int32(tdKcdK[4 * m4][1])
            if c < clen:
                jj = c0 + c
                if QS == 1:
                    bk = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                    bk.store(vk.load().to(BFloat16))
                    ko = dkb + Int64(jj) * Int64(sdk_n) + Int64(dcol)
                    cute.autovec_copy(
                        bk, cute.make_tensor(gptr(mDk, ko, BFloat16, 8), cute.make_layout(4))
                    )
                else:
                    wo = (hbc + Int64(jj)) * Int64(DH_) + Int64(dcol)
                    if (
                        vk[0] != Float32(0.0)
                        or vk[1] != Float32(0.0)
                        or vk[2] != Float32(0.0)
                        or vk[3] != Float32(0.0)
                    ):
                        cute.arch.atomic_add(gptr(mDkw, wo, Float32, 16), vk.load())
        warpgroup.wait_group(0)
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
            if KT == 1:
                if r0 + r < NR:
                    bq4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                    bq4.fill(0.0)
                    if s_live[r] != 0:
                        bq4.store(v4.load().to(BFloat16))
                    qout = (
                        p64 * Int64(sdq_p)
                        + h64 * Int64(sdq_h)
                        + Int64(r0 + r) * Int64(sdq_n)
                        + Int64(dcol)
                    )
                    cute.autovec_copy(
                        bq4, cute.make_tensor(gptr(mDq, qout, BFloat16, 8), cute.make_layout(4))
                    )
            else:
                if s_live[r] != 0 and (
                    v4[0] != Float32(0.0)
                    or v4[1] != Float32(0.0)
                    or v4[2] != Float32(0.0)
                    or (v4[3] != Float32(0.0))
                ):
                    qo = (hb + Int64(r0 + r)) * Int64(DH_) + Int64(dcol)
                    cute.arch.atomic_add(gptr(mDqw, qo, Float32, 16), v4.load())
        cute.arch.cp_async_wait_group(0)
        if not is_list:
            if want_params != 0:
                dpa = cute.arch.warp_reduction_sum(dpa)
                dpb = cute.arch.warp_reduction_sum(dpb)
                dpc = cute.arch.warp_reduction_sum(dpc)
                dpt = cute.arch.warp_reduction_sum(dpt)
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
                        mDpar.iterator + (p64 * Int64(6) + Int64(5)),
                        s_red[2] * (-m1 * Float32(LN2)),
                    )
            if want_geom != 0:
                if tidx >= 2 * TILE:
                    cc3 = tidx & TILE - 1
                    if cc3 < clen and (
                        cdx != Float32(0.0) or cdy != Float32(0.0) or cdz != Float32(0.0)
                    ):
                        pb4 = (p64 * N64 + Int64(c0 + cc3)) * Int64(3)
                        cute.arch.atomic_add(mDpos.iterator + pb4, cdx)
                        cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(1)), cdy)
                        cute.arch.atomic_add(mDpos.iterator + (pb4 + Int64(2)), cdz)
    else:
        if KT == 1:
            zq4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            zq4.fill(0.0)
            for it in cutlass.range_constexpr(TILE * DH_ // (4 * NTHR)):
                e4 = 4 * (tidx + it * NTHR)
                ir = qs * TILE + e4 // DH_
                dc = e4 % DH_
                if ir < NR:
                    qo = (
                        p64 * Int64(sdq_p)
                        + h64 * Int64(sdq_h)
                        + Int64(ir) * Int64(sdq_n)
                        + Int64(dc)
                    )
                    cute.autovec_copy(
                        zq4, cute.make_tensor(gptr(mDq, qo, BFloat16, 8), cute.make_layout(4))
                    )
        if QS == 1:
            zb = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            zb.fill(0.0)
            for it in cutlass.range_constexpr(TILE * DH_ // (4 * NTHR)):
                e4 = 4 * (tidx + it * NTHR)
                jc = kt * TILE + e4 // DH_
                dc = e4 % DH_
                if jc < N:
                    ko = (
                        p64 * Int64(sdk_p)
                        + h64 * Int64(sdk_h)
                        + Int64(jc) * Int64(sdk_n)
                        + Int64(dc)
                    )
                    vo = (
                        p64 * Int64(sdv_p)
                        + h64 * Int64(sdv_h)
                        + Int64(jc) * Int64(sdv_n)
                        + Int64(dc)
                    )
                    cute.autovec_copy(
                        zb, cute.make_tensor(gptr(mDk, ko, BFloat16, 8), cute.make_layout(4))
                    )
                    cute.autovec_copy(
                        zb, cute.make_tensor(gptr(mDv, vo, BFloat16, 8), cute.make_layout(4))
                    )
    if cutlass.const_expr(SPEC):
        cute.arch.cp_async_wait_group(0)


LG_W = 72
LG_S = 76
_LB_SMEM_FIXED = HL_ * 20 * GW * 4 + HL_ * NB_ * GW * (2 + 4) + 4 * GW * 4
_LB_SMEM_PER_SLOT = (CV_S + LG_S + 1) * GW * 4
_LB_SMEM_BS8 = _LB_SMEM_FIXED + 8 * _LB_SMEM_PER_SLOT
_LB_SMEM_BS16 = _LB_SMEM_FIXED + 16 * _LB_SMEM_PER_SLOT
_LB_SMEM_FULL = _LB_SMEM_FIXED + 32 * _LB_SMEM_PER_SLOT
_LB_SMEM_COMP = _LB_SMEM_FULL
_VH_SMEM_BYTES = {
    "k_prep": 0,
    "k_gate": HL_ * 20 * 4
    + (CSB_ + 4) * 4
    + 2 * RT * 4
    + SR * SCAP * 4
    + SCAP * 4
    + SG_W * GT * 4
    + GT * 4
    + 32 * 4
    + 32 * GWS * 4
    + 4 * NWG * 4
    + 9 * 16,
    "k_attn_mma": 2 * P1_TILE_N * DH_ * 2
    + 2 * P1_TILE_M * DH_ * 2
    + 6 * P1_TILE_M * P1_TILE_N * 2
    + (((P1_TILE_M - 1) * P1_PIDX_RS + P1_TILE_N) * 4 + 15) // 16 * 16
    + (4 * P1_TILE_M + P1_TILE_N) * 4
    + (P1_TILE_M + P1_TILE_N) * 4 * 4
    + 4 * 4
    + NTHR // 32 * 4
    + 8 * 4,
    "k_attn": 3 * TILE * DH_ * 2
    + 4 * TILE * TILE * 2
    + _ATTN_ALIAS_BYTES
    + 5 * TILE * 4
    + 2 * TILE * 4 * 4
    + 4 * 4
    + NTHR // 32 * 4,
    "k_lbwd": _LB_SMEM_FULL,
}
_VH_SMEM_BYTES["k_attn_mma"] += (P1_KEY_GROUP_MAX + 4) * 4
_VH_SMEM_BYTES["k_attn_dense_wgtrans"] = (
    8
    + 2 * DENSE_TILE_N * DH_ * 2
    + 2 * DENSE_TILE_M * DH_ * 2
    + 6 * DENSE_TILE_M * DENSE_TILE_N * 2
    + (((DENSE_TILE_M - 1) * DENSE_PIDX_RS + DENSE_TILE_N) * 4 + 15) // 16 * 16
    + (4 * DENSE_TILE_M + DENSE_TILE_N) * 4
    + (DENSE_TILE_M + DENSE_TILE_N) * 4 * 4
    + 4 * 4
    + NTHR // 32 * 4
    + 8 * 4
)
_VH_SMEM_BYTES["k_attn_p1_mixed"] = max(
    _VH_SMEM_BYTES["k_attn_mma"], _VH_SMEM_BYTES["k_attn_dense_wgtrans"]
)
_VH_SMEM_LIMIT = 232448
if not (all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values())):
    raise AssertionError(f"varhead: static smem over budget {_VH_SMEM_BYTES}")
LB_MIN_BLOCKS = 2 if LB_DBUF else (3 if 3 * _LB_SMEM_COMP <= _VH_SMEM_LIMIT else 2)


@cute.kernel
def k_lbwd(
    mRowptr: cute.Tensor,
    mThb: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mDD: cute.Tensor,
    mNin: cute.Tensor,
    mSw: cute.Tensor,
    mRecA: cute.Tensor,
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
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    N: cutlass.Constexpr[int],
    KCAP: Int32,
    CS: Int32,
    NC: cutlass.Constexpr[int],
    R0: Int32,
    lc: Float32,
    cb: Float32,
    want_geom: cutlass.Constexpr[bool],
    want_params: cutlass.Constexpr[bool],
    NRB: cutlass.Constexpr[int],
    QS: cutlass.Constexpr[int],
    sgq_p: cutlass.Constexpr[int],
    sgq_n: Int32,
    sgq_h: cutlass.Constexpr[int],
    sgk_p: cutlass.Constexpr[int],
    sgk_n: Int32,
    sgk_h: cutlass.Constexpr[int],
    sdq_p: cutlass.Constexpr[int],
    sdq_h: cutlass.Constexpr[int],
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
    compress_gq: cutlass.Constexpr[bool],
    NBP: cutlass.Constexpr[int] = 1,
    BS: cutlass.Constexpr[int] = 32,
):
    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(compress_gq):
        cute.arch.griddepcontrol_launch_dependents()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    tidx, _, _ = cute.arch.thread_idx()
    bx, p, _ = cute.arch.block_idx()
    p64 = Int64(p)
    N64 = Int64(N)
    KC64 = Int64(KCAP)
    smem = cutlass.utils.SmemAllocator()
    s_dd = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * 20, GW), stride=(1, HL_ * 20)), byte_alignment=16
    )
    s_gq = smem.allocate_tensor(
        BFloat16, cute.make_layout((HL_ * NB_, GW), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_dgq = smem.allocate_tensor(
        Float32, cute.make_layout((HL_ * NB_, GW), stride=(1, HL_ * NB_)), byte_alignment=16
    )
    s_c = smem.allocate_tensor(
        Float32, cute.make_layout((CV_W, BS, GW), stride=(1, CV_S, CV_S * BS)), byte_alignment=16
    )
    s_g = smem.allocate_tensor(
        Float32, cute.make_layout((LG_W, BS, GW), stride=(1, LG_S, LG_S * BS)), byte_alignment=16
    )
    s_j = smem.allocate_tensor(Int32, cute.make_layout((BS, GW), stride=(1, BS)), byte_alignment=16)
    s_dp = smem.allocate_tensor(
        Float32, cute.make_layout((4, GW), stride=(1, 4)), byte_alignment=16
    )
    if bx < NRB * NBP:
        rbk = bx % NRB
        bp = bx // NRB
        c0 = ld(mPar, Int64(0))
        a0 = ld(mPar, Int64(1))
        b0 = ld(mPar, Int64(2))
        m = ld(mPar, Int64(3))
        cm_rdl = cutoff_recip(mPar)
        cm_rh = Int64(cute.size(mNin)) * Int64(KCAP) * Int64(4 * HL_)
        cm_th = Int64(cute.size(mNin)) * Int64(KCAP) * Int64(5 * HL_)
        shw = lc * Float32(0.25)
        rsig = Float32(2.0) / shw
        dpa = Float32(0.0)
        dpb = Float32(0.0)
        dpc = Float32(0.0)
        dpt = Float32(0.0)
        i = rbk * GW + wi
        if i < N:
            row = p64 * N64 + Int64(i)
            hmv = Float32(0.0)
            if lane < HL_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
            lbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
            crow = p64 * Int64(NC) + Int64(R0 + i)
            am = ld(mAmask, crow)
            sd = ld(mSid, crow)
            if not (am != 0 and sd >= 0):
                lbits = Int32(0)
            nin = ld(mNin, row)
            if lbits == 0:
                nin = Int32(0)
            if nin <= BS * bp:
                lbits = Int32(0)
            if lbits != 0:
                ddr = []
                for t in cutlass.range_constexpr(0, HL_ * 20, 32):
                    e = t + lane
                    v = Float32(0.0)
                    if e < HL_ * 20:
                        hh = e // 20
                        cc = e - hh * 20
                        if cc < NCHAN:
                            v = ld(mDD, (row * Int64(HL_) + Int64(hh)) * Int64(CD_) + Int64(cc))
                    ddr.append(v)
                g2s = []
                for h in cutlass.range_constexpr(HL_):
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
                    g2s.append(g2)
                for t in cutlass.range_constexpr(0, HL_ * 20, 32):
                    e = t + lane
                    if e < HL_ * 20:
                        hh = e // 20
                        s_dd[e, wi] = ddr[t // 32] if lbits >> hh & 1 != 0 else Float32(0.0)
                for h in cutlass.range_constexpr(HL_):
                    g2 = g2s[h]
                    s_gq[h * NB_ + 2 * lane, wi] = g2[0]
                    s_gq[h * NB_ + 2 * lane + 1, wi] = g2[1]
                    s_dgq[h * NB_ + 2 * lane, wi] = Float32(0.0)
                    s_dgq[h * NB_ + 2 * lane + 1, wi] = Float32(0.0)
            cute.arch.sync_warp()
            base = row * Int64(CS)
            for l0 in cutlass.range(BS * bp, nin, BS * NBP):
                lv = l0 + lane
                coff = base + Int64(lv)
                off = coff
                nb = nin - l0
                if nb > BS:
                    nb = Int32(BS)
                inb = lane < BS and lv < nin
                j = Int32(-1)
                d = Float32(0.0)
                rx = Float32(0.0)
                ry = Float32(0.0)
                rz = Float32(0.0)
                k = Int32(0)
                ax = Float32(0.0)
                ay = Float32(0.0)
                az = Float32(0.0)
                sv = cute.make_rmem_tensor(cute.make_layout(SWW), Float32)
                sv.fill(0.0)
                if inb:
                    cute.autovec_copy(
                        cute.make_tensor(
                            gptr(mSw, coff * Int64(SWW), Float32, 16), cute.make_layout(SWW)
                        ),
                        sv,
                    )
                    raw_l = Int32(sv[HL_ + 1])
                    off = base + Int64(raw_l)
                    j = ld(mCol, off)
                    d = ld(mDist, off)
                    rx = ld(mDisp, off * Int64(3))
                    ry = ld(mDisp, off * Int64(3) + Int64(1))
                    rz = ld(mDisp, off * Int64(3) + Int64(2))
                    ax = ld(mDndAcc, off * Int64(3))
                    ay = ld(mDndAcc, off * Int64(3) + Int64(1))
                    az = ld(mDndAcc, off * Int64(3) + Int64(2))
                    k = Int32(sv[HL_ + 2])
                gx = Float32(0.0)
                gy = Float32(0.0)
                gz = Float32(0.0)
                cv = cute.make_rmem_tensor(cute.make_layout(CV_W), Float32)
                cv.fill(0.0)
                gg = cute.make_rmem_tensor(cute.make_layout(LG_W), Float32)
                gg.fill(0.0)
                invd = cute.math.rcp(
                    d if d > Float32(1e-06) else Float32(1e-06), approx=True, ftz=True
                )
                if inb:
                    x = sv[HL_]
                    edd = sv[HL_ + 3]
                    edc = Float32(0.0)
                    eda = Float32(0.0)
                    edb = Float32(0.0)
                    env_live = x != Float32(NEG)
                    if cutlass.const_expr(want_params):
                        env, edd, edc, eda, edb = env_full(d, c0, a0, b0)
                        env_live = env > Float32(0.0)
                    if env_live:
                        recs = []
                        lnds = []
                        cxv = cute.make_rmem_tensor(cute.make_layout(HL_), Float32)
                        cxv.fill(0.0)
                        cm_tp = cut_taper(d, c0, cm_rdl)[1]
                        cm_T = Float32(-1.0)
                        cm_rt = Float32(0.0)
                        cm_r0 = (p64 * N64 + Int64(i)) * KC64 + Int64(k)
                        if cm_tp != Float32(0.0):
                            cm_T = ld(mRecA, cm_th + cm_r0 * Int64(2))
                            cm_rt = ld(mRecA, cm_th + cm_r0 * Int64(2) + Int64(1))
                            for h in cutlass.range_constexpr(HL_):
                                cm_rh_ = (
                                    cm_rh
                                    + ((p64 * Int64(HL_) + Int64(h)) * N64 + Int64(i)) * KC64
                                    + Int64(k)
                                )
                                cxv[h] = ld(mRecA, cm_rh_)
                        for h in cutlass.range_constexpr(HL_):
                            roff = ((p64 * Int64(HL_) + Int64(h)) * N64 + Int64(i)) * KC64 + Int64(
                                k
                            )
                            rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mRecA, roff * Int64(4), Float32, 16), cute.make_layout(4)
                                ),
                                rec,
                            )
                            recs.append(rec)
                            lnds.append(rec[3])
                        cm_ti = cut_taper(d, c0, cm_rdl)[0]
                        cm_ext = Float32(0.0)
                        f = monomials(-rx, -ry, -rz, cb)
                        tsum = Float32(0.0)
                        dt = cute.make_rmem_tensor(cute.make_layout(NCHAN), Float32)
                        dt.fill(0.0)
                        for h in cutlass.range_constexpr(HL_):
                            if lbits >> h & 1 != 0:
                                rec = recs[h]
                                s = sv[h]
                                sc, scg = gate_soft_pair(s)
                                pi = cute.math.exp2(
                                    (x + cm_ti * sc - lnds[h]) * Float32(LOG2E),
                                    approx=True,
                                    ftz=True,
                                )
                                ddh = cute.make_rmem_tensor(cute.make_layout(20), Float32)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_dd, Int64(wi * HL_ * 20 + h * 20), Float32, 16),
                                        cute.make_layout(20),
                                    ),
                                    ddh,
                                )
                                eL = Float32(0.0)
                                for c in cutlass.range_constexpr(NCHAN):
                                    eL = eL + ddh[c] * f[c]
                                cm_fl = Float32(0.0) if lnds[h] < m else Float32(1.0)
                                tl = pi * (rec[2] * cm_fl + rec[0] * (eL - rec[1]))
                                tsum = tsum + tl
                                cv[h] = tl * cm_ti * scg
                                cm_ext = cm_ext + tl * sc
                                if cm_ti == cm_T:
                                    cm_ext = cm_ext + rec[2] * cxv[h] * cm_rt
                                if want_geom != 0:
                                    pp = pi * rec[0]
                                    for c in cutlass.range_constexpr(NCHAN):
                                        dt[c] = dt[c] + pp * ddh[c]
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
                        for a in cutlass.range_constexpr(16):
                            gg[16 + 3 * a] = G[a][0]
                            gg[17 + 3 * a] = G[a][1]
                            gg[18 + 3 * a] = G[a][2]
                    for r in cutlass.range_constexpr(4):
                        z = (d - shw * Float32(0.5 + r)) * rsig
                        shv = cute.math.exp2(Float32(-0.5 * LOG2E) * z * z, approx=True, ftz=True)
                        gg[64 + r] = shv
                        gg[68 + r] = -shv * z * rsig
                if lane < BS:
                    cute.autovec_copy(
                        cv,
                        cute.make_tensor(
                            gptr(s_c, Int64((wi * BS + lane) * CV_S), Float32, 16),
                            cute.make_layout(CV_W),
                        ),
                    )
                    cute.autovec_copy(
                        gg,
                        cute.make_tensor(
                            gptr(s_g, Int64((wi * BS + lane) * LG_S), Float32, 16),
                            cute.make_layout(LG_W),
                        ),
                    )
                    s_j[lane, wi] = j if j >= 0 else Int32(0)
                cute.arch.sync_warp()
                lb_group = lane >> 4
                lb_dim = lane & 15
                lb_f0 = lb_dim * 4
                lb_shell = lb_dim >> 2
                lb_a0 = (lb_dim & 3) * 4
                TT = min(8, BS // 2)
                SB = (BS + 15) // 16
                geom_own = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                geom_own.fill(0.0)
                for sb in cutlass.range_constexpr(SB):
                    tb = 16 * sb
                    if tb < nb:
                        jv = []
                        ph = cute.make_rmem_tensor(
                            cute.make_layout((4, TT), stride=(1, 4)), Float32
                        )
                        for tt in cutlass.range_constexpr(TT):
                            t = tb + lb_group + 2 * tt
                            jv.append(s_j[t, wi])
                            shv = s_g[64 + lb_shell, t, wi]
                            for ff in cutlass.range_constexpr(4):
                                ph[ff, tt] = shv * s_g[lb_a0 + ff, t, wi]
                        gt = cute.make_rmem_tensor(
                            cute.make_layout((4, TT), stride=(1, 4)), Float32
                        )
                        gt.fill(0.0)
                        gkr = []
                        gnx = []
                        qnx = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        for tt in cutlass.range_constexpr(TT):
                            gkr.append(
                                p64 * Int64(sgk_p) + Int64(lb_f0) + Int64(jv[tt]) * Int64(sgk_n)
                            )
                            if cutlass.const_expr(LB_DBUF or not compress_gq):
                                gn4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(mGk, gkr[tt], BFloat16, 8), cute.make_layout(4)
                                    ),
                                    gn4,
                                )
                                gnx.append(gn4)
                        if cutlass.const_expr(LB_DBUF and compress_gq):
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(s_gq, Int64(wi * HL_ * NB_ + lb_f0), BFloat16, 8),
                                    cute.make_layout(4),
                                ),
                                qnx,
                            )
                        for h in cutlass.range(HL_):
                            g4s = []
                            if cutlass.const_expr(LB_DBUF or not compress_gq):
                                for tt in cutlass.range_constexpr(TT):
                                    gc4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                                    gc4.store(gnx[tt].load())
                                    g4s.append(gc4)
                                if h + 1 < HL_:
                                    hnx = Int64(h + 1) * Int64(sgk_h)
                                    for tt in cutlass.range_constexpr(TT):
                                        cute.autovec_copy(
                                            cute.make_tensor(
                                                gptr(mGk, gkr[tt] + hnx, BFloat16, 8),
                                                cute.make_layout(4),
                                            ),
                                            gnx[tt],
                                        )
                            else:
                                hcur = Int64(h) * Int64(sgk_h)
                                for tt in cutlass.range_constexpr(TT):
                                    gc4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(mGk, gkr[tt] + hcur, BFloat16, 8),
                                            cute.make_layout(4),
                                        ),
                                        gc4,
                                    )
                                    g4s.append(gc4)
                            q4b = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                            if cutlass.const_expr(LB_DBUF and compress_gq):
                                q4b.store(qnx.load())
                                if h + 1 < HL_:
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(
                                                s_gq,
                                                Int64(wi * HL_ * NB_ + (h + 1) * NB_ + lb_f0),
                                                BFloat16,
                                                8,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        qnx,
                                    )
                            if lbits >> h & 1 != 0:
                                q4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                if cutlass.const_expr(not (LB_DBUF and compress_gq)):
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(
                                                s_gq,
                                                Int64(wi * HL_ * NB_ + h * NB_ + lb_f0),
                                                BFloat16,
                                                8,
                                            ),
                                            cute.make_layout(4),
                                        ),
                                        q4b,
                                    )
                                for ff in cutlass.range_constexpr(4):
                                    q4[ff] = Float32(q4b[ff])
                                dq4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                dq4.fill(0.0)
                                for tt in cutlass.range_constexpr(TT):
                                    t = tb + lb_group + 2 * tt
                                    ch = s_c[h, t, wi]
                                    for ff in cutlass.range_constexpr(4):
                                        gkf = Float32(g4s[tt][ff])
                                        dq4[ff] = dq4[ff] + ch * gkf * ph[ff, tt]
                                        gt[ff, tt] = gt[ff, tt] + ch * q4[ff] * gkf
                                    if ch != Float32(0.0):
                                        dkb = (p64 * Int64(NC) + Int64(jv[tt])) * Int64(
                                            HL_ * NB_
                                        ) + Int64(h * NB_ + lb_f0)
                                        va = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                        for ff in cutlass.range_constexpr(4):
                                            va[ff] = ch * q4[ff] * ph[ff, tt]
                                        cute.arch.atomic_add(
                                            gptr(mDgk, dkb, Float32, 16), va.load()
                                        )
                                for ff in cutlass.range_constexpr(4):
                                    qsum = dq4[ff] + cute.arch.shuffle_sync_bfly(dq4[ff], 16)
                                    if lb_group == 0:
                                        s_dgq[h * NB_ + lb_f0 + ff, wi] = (
                                            s_dgq[h * NB_ + lb_f0 + ff, wi] + qsum
                                        )
                        if want_geom != 0:
                            va_ = []
                            vb_ = []
                            for tt in cutlass.range_constexpr(TT):
                                t = tb + lb_group + 2 * tt
                                shd = s_g[68 + lb_shell, t, wi]
                                shv = s_g[64 + lb_shell, t, wi]
                                vr = []
                                vy = []
                                for fp in cutlass.range_constexpr(2):
                                    a = lb_a0 + 2 * fp
                                    g0 = gt[2 * fp, tt]
                                    g1 = gt[2 * fp + 1, tt]
                                    vr.append((g0 * s_g[a, t, wi] + g1 * s_g[a + 1, t, wi]) * shd)
                                    vy.append(
                                        (g0 * s_g[17 + 3 * a, t, wi] + g1 * s_g[20 + 3 * a, t, wi])
                                        * shv
                                    )
                                va_.append(vr[0] + vr[1])
                                vb_.append(vy[0] + vy[1])
                            for pad_tt in cutlass.range_constexpr(TT, 8):
                                va_.append(Float32(0.0))
                                vb_.append(Float32(0.0))
                            for tt in cutlass.range_constexpr(TT):
                                t = tb + lb_group + 2 * tt
                                shv = s_g[64 + lb_shell, t, wi]
                                vx = []
                                vz = []
                                for fp in cutlass.range_constexpr(2):
                                    a = lb_a0 + 2 * fp
                                    g0 = gt[2 * fp, tt]
                                    g1 = gt[2 * fp + 1, tt]
                                    vx.append(
                                        (g0 * s_g[16 + 3 * a, t, wi] + g1 * s_g[19 + 3 * a, t, wi])
                                        * shv
                                    )
                                    vz.append(
                                        (g0 * s_g[18 + 3 * a, t, wi] + g1 * s_g[21 + 3 * a, t, wi])
                                        * shv
                                    )
                                va_.append(vx[0] + vx[1])
                                vb_.append(vz[0] + vz[1])
                            for pad_tt in cutlass.range_constexpr(TT, 8):
                                va_.append(Float32(0.0))
                                vb_.append(Float32(0.0))
                            ra = treduce16(va_, lb_dim)
                            rb_ = treduce16(vb_, lb_dim)
                            geom_src = (lane & 1) * 16 + ((lane & 15) >> 1)
                            geom_mm = cute.arch.shuffle_sync(ra, geom_src)
                            geom_wx = cute.arch.shuffle_sync(ra, geom_src + 8)
                            geom_wy = cute.arch.shuffle_sync(rb_, geom_src)
                            geom_wz = cute.arch.shuffle_sync(rb_, geom_src + 8)
                            if lane >= tb and lane < tb + 16:
                                geom_own[0] = geom_mm
                                geom_own[1] = geom_wx
                                geom_own[2] = geom_wy
                                geom_own[3] = geom_wz
                if inb:
                    if want_geom != 0 and d > Float32(0.0):
                        mm = geom_own[0]
                        wx = geom_own[1]
                        wy = geom_own[2]
                        wz = geom_own[3]
                        ux = -rx * invd
                        uy = -ry * invd
                        uz = -rz * invd
                        uw = ux * wx + uy * wy + uz * wz
                        gx = gx + (mm * rx - (wx - ux * uw)) * invd
                        gy = gy + (mm * ry - (wy - uy * uw)) * invd
                        gz = gz + (mm * rz - (wz - uz * uw)) * invd
                    do = off * Int64(3)
                    if want_geom != 0:
                        st(mDnd, do, ax if gx == Float32(0.0) else ax + gx)
                        st(mDnd, do + Int64(1), ay if gy == Float32(0.0) else ay + gy)
                        st(mDnd, do + Int64(2), az if gz == Float32(0.0) else az + gz)
                    else:
                        st(mDnd, do, ax)
                        st(mDnd, do + Int64(1), ay)
                        st(mDnd, do + Int64(2), az)
                cute.arch.sync_warp()
            if lbits != 0:
                for h in cutlass.range_constexpr(HL_):
                    v2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    v2[0] = s_dgq[h * NB_ + 2 * lane, wi]
                    v2[1] = s_dgq[h * NB_ + 2 * lane + 1, wi]
                    cute.arch.atomic_add(
                        gptr(
                            mDgq,
                            (row * Int64(HL_) + Int64(h)) * Int64(NB_) + Int64(2 * lane),
                            Float32,
                            8,
                        ),
                        v2.load(),
                    )
        if want_params != 0:
            dpa = cute.arch.warp_reduction_sum(dpa)
            dpb = cute.arch.warp_reduction_sum(dpb)
            dpc = cute.arch.warp_reduction_sum(dpc)
            dpt = cute.arch.warp_reduction_sum(dpt)
            if lane == 0:
                s_dp[0, wi] = dpa
                s_dp[1, wi] = dpb
                s_dp[2, wi] = dpc
                s_dp[3, wi] = dpt
        cute.arch.barrier()
        if want_params != 0:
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
        i = (bx - NRB * NBP) * GW + wi
        if (
            (not compress_gq and NC > min(P1_TILE_N, DENSE_TILE_N)) or (compress_gq and NC > TILE)
        ) and i < N:
            row = p64 * N64 + Int64(i)
            hmv = Float32(0.0)
            if lane < H_:
                hmv = ld(mHm, row * Int64(H_) + Int64(lane))
            hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
            crow = p64 * Int64(NC) + Int64(R0 + i)
            am = ld(mAmask, crow)
            sd = ld(mSid, crow)
            if not (am != 0 and sd >= 0):
                hbits = Int32(0)
            for hg in cutlass.range_constexpr(0, H_, CVG):
                v4s = []
                for hq in cutlass.range_constexpr(CVG):
                    v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    v4.fill(0.0)
                    if hbits >> (hg + hq) & 1 != 0:
                        qoff = ((p64 * Int64(H_) + Int64(hg + hq)) * N64 + Int64(i)) * Int64(
                            DH_
                        ) + Int64(4 * lane)
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mDqw, qoff, Float32, 16), cute.make_layout(4)), v4
                        )
                    v4s.append(v4)
                for hq in cutlass.range_constexpr(CVG):
                    h = hg + hq
                    b4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                    b4.store(v4s[hq].load().to(BFloat16))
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
        if i < NC:
            colw = p64 * Int64(NC) + Int64(i)
            if QS > 1:
                pk_bits = Int32(-1)
                if cutlass.const_expr((N + TILE - 1) // TILE <= 32):
                    pk_bits = Int32(0)
                    for pq in cutlass.range_constexpr((N + TILE - 1) // TILE):
                        pk_bits = pk_bits | ld(
                            mThb, p64 * Int64((N + TILE - 1) // TILE) + Int64(pq)
                        )
                if ld(mRowptr, p64 * Int64((N + 127) // 128 + 1) + Int64((N + 127) // 128)) == ld(
                    mRowptr, p64 * Int64((N + 127) // 128 + 1)
                ):
                    pk_bits = pk_bits & Int32((1 << HL_) - 1)
                for hg in cutlass.range_constexpr(0, H_, CVG):
                    kws = []
                    for hq in cutlass.range_constexpr(CVG):
                        woff = ((p64 * Int64(H_) + Int64(hg + hq)) * Int64(NC) + Int64(i)) * Int64(
                            DH_
                        ) + Int64(4 * lane)
                        k4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        k4.fill(0.0)
                        w4.fill(0.0)
                        if pk_bits >> (hg + hq) & 1 != 0:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mDkw, woff, Float32, 16), cute.make_layout(4)
                                ),
                                k4,
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    gptr(mDvw, woff, Float32, 16), cute.make_layout(4)
                                ),
                                w4,
                            )
                        kws.append(k4)
                        kws.append(w4)
                    for hq in cutlass.range_constexpr(CVG):
                        h = hg + hq
                        bk4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        bv4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                        bk4.store(kws[2 * hq].load().to(BFloat16))
                        bv4.store(kws[2 * hq + 1].load().to(BFloat16))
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
                po = colw * Int64(3) + Int64(lane)
                if want_geom != 0:
                    pa = ld(mDposAcc, po)
                    pg = ld(mDpos, po)
                    st(mDposOut, po, pa if pg == Float32(0.0) else pa + pg)
                else:
                    st(mDposOut, po, ld(mDposAcc, po))


@cute.kernel
def k_finish(
    mRowptr: cute.Tensor,
    mThb: cute.Tensor,
    mHm: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mNin: cute.Tensor,
    mDnd: cute.Tensor,
    mDndAcc: cute.Tensor,
    mDqw: cute.Tensor,
    mDq: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    NR: cutlass.Constexpr[int],
    NC: cutlass.Constexpr[int],
    CS: Int32,
    R0: Int32,
    want_geom: cutlass.Constexpr[bool],
    QS: cutlass.Constexpr[int],
    sdq_p: cutlass.Constexpr[int],
    sdq_h: cutlass.Constexpr[int],
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    bx, p, _ = cute.arch.block_idx()
    hg0 = (bx % (H_ // CVG)) * CVG
    bx = bx // (H_ // CVG)
    p64 = Int64(p)
    NR64 = Int64(NR)
    i = bx * GW + wi
    if NC > TILE and i < NR:
        row = p64 * NR64 + Int64(i)
        hmv = Float32(0.0)
        if lane < H_:
            hmv = ld(mHm, row * Int64(H_) + Int64(lane))
        hbits = cute.arch.vote_ballot_sync(hmv != Float32(0.0))
        crow = p64 * Int64(NC) + Int64(R0 + i)
        am = ld(mAmask, crow)
        sd = ld(mSid, crow)
        if not (am != 0 and sd >= 0):
            hbits = Int32(0)
        for hg_off in cutlass.range_constexpr(1):
            hg = hg0
            v4s = []
            for hq in cutlass.range_constexpr(CVG):
                v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                v4.fill(0.0)
                if hbits >> (hg + hq) & 1 != 0:
                    qoff = ((p64 * Int64(H_) + Int64(hg + hq)) * NR64 + Int64(i)) * Int64(
                        DH_
                    ) + Int64(4 * lane)
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mDqw, qoff, Float32, 16), cute.make_layout(4)), v4
                    )
                v4s.append(v4)
            for hq in cutlass.range_constexpr(CVG):
                h = hg + hq
                b4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                b4.store(v4s[hq].load().to(BFloat16))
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
    if i < NC:
        colw = p64 * Int64(NC) + Int64(i)
        if QS > 1:
            pk_bits = Int32(-1)
            if cutlass.const_expr((NR + TILE - 1) // TILE <= 32):
                pk_bits = Int32(0)
                for pq in cutlass.range_constexpr((NR + TILE - 1) // TILE):
                    pk_bits = pk_bits | ld(mThb, p64 * Int64((NR + TILE - 1) // TILE) + Int64(pq))
            if ld(mRowptr, p64 * Int64((NR + 127) // 128 + 1) + Int64((NR + 127) // 128)) == ld(
                mRowptr, p64 * Int64((NR + 127) // 128 + 1)
            ):
                pk_bits = pk_bits & Int32((1 << HL_) - 1)
            for hg_off in cutlass.range_constexpr(1):
                hg = hg0
                kws = []
                for hq in cutlass.range_constexpr(CVG):
                    woff = ((p64 * Int64(H_) + Int64(hg + hq)) * Int64(NC) + Int64(i)) * Int64(
                        DH_
                    ) + Int64(4 * lane)
                    k4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    w4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    k4.fill(0.0)
                    w4.fill(0.0)
                    if pk_bits >> (hg + hq) & 1 != 0:
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mDkw, woff, Float32, 16), cute.make_layout(4)), k4
                        )
                        cute.autovec_copy(
                            cute.make_tensor(gptr(mDvw, woff, Float32, 16), cute.make_layout(4)), w4
                        )
                    kws.append(k4)
                    kws.append(w4)
                for hq in cutlass.range_constexpr(CVG):
                    h = hg + hq
                    bk4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                    bv4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
                    bk4.store(kws[2 * hq].load().to(BFloat16))
                    bv4.store(kws[2 * hq + 1].load().to(BFloat16))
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
        if lane < 3 and hg0 == 0:
            po = colw * Int64(3) + Int64(lane)
            if want_geom != 0:
                pa = ld(mDposAcc, po)
                pg = ld(mDpos, po)
                st(mDposOut, po, pa if pg == Float32(0.0) else pa + pg)
            else:
                st(mDposOut, po, ld(mDposAcc, po))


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
    mNrun: cute.Tensor,
    mRun: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mSlotK: cute.Tensor,
    mQbox: cute.Tensor,
    P: Int32,
    N: cutlass.Constexpr[int],
    KCAP: Int32,
    CS: Int32,
    NR: cutlass.Constexpr[int],
    R0: Int32,
    scale: Float32,
    lc: Float32,
    cb: Float32,
    want_geom: cutlass.Constexpr[bool],
    want_params: cutlass.Constexpr[bool],
    QS: Int32,
    W: Int32,
    sq_p: cutlass.Constexpr[int],
    sq_h: cutlass.Constexpr[int],
    sq_n: Int32,
    sk_p: cutlass.Constexpr[int],
    sk_h: cutlass.Constexpr[int],
    sk_n: Int32,
    sv_p: cutlass.Constexpr[int],
    sv_h: cutlass.Constexpr[int],
    sv_n: Int32,
    sgo_p: cutlass.Constexpr[int],
    sgo_n: Int32,
    sgo_h: cutlass.Constexpr[int],
    sgq_p: cutlass.Constexpr[int],
    sgq_n: Int32,
    sgq_h: cutlass.Constexpr[int],
    sgk_p: cutlass.Constexpr[int],
    sgk_n: Int32,
    sgk_h: cutlass.Constexpr[int],
    sdq_p: cutlass.Constexpr[int],
    sdq_h: cutlass.Constexpr[int],
    sdq_n: Int32,
    sdk_p: cutlass.Constexpr[int],
    sdk_h: cutlass.Constexpr[int],
    sdk_n: Int32,
    sdv_p: cutlass.Constexpr[int],
    sdv_h: cutlass.Constexpr[int],
    sdv_n: Int32,
    stream: cuda.CUstream,
    LBS_BS: cutlass.Constexpr[int] = 32,
    SINGLE_PACK: cutlass.Constexpr[bool] = False,
    WAVE_ROWS: cutlass.Constexpr[int] = 0,
    DENSE_USE_TMA: cutlass.Constexpr[bool] = True,
):
    QT = (NR + TILE - 1) // TILE
    gate_gws = GWS if ((SINGLE_PACK and NR <= WAVE_ROWS) or HL_ <= GATE_GWS2_HL) else 1
    QS = QT
    KT = (N + TILE - 1) // TILE
    NWT = (QT + 31) // 32
    ngb = (NR + GW - 1) // GW
    nfb = (max(N, NR) + GW - 1) // GW
    gate_trim1 = bool(
        SINGLE_PACK and gate_gws == 1 and 32 * GH >= GATE_WIDE_THREADS and NR > 8 * WAVE_ROWS
    )
    gate_hsplit = bool(
        SINGLE_PACK
        and GATE_FUSE_INIT
        and GH % 2 == 0
        and (
            (gate_gws == GWS and 2 * NR <= WAVE_ROWS)
            or (gate_gws == 1 and NR <= 2 * WAVE_ROWS and HL_ <= 8)
        )
    )
    k_gate(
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
        mDelta,
        mDqw,
        mNpair,
        mNin,
        mNrun,
        mRun,
        mPcol,
        mSw,
        mRecA,
        mDnd,
        mDndAcc,
        mSlotK,
        mDgq,
        mDgk,
        mDpos,
        mDpar,
        mDkw,
        mDvw,
        mRowptr,
        mCols,
        mThb,
        W,
        NR,
        KT,
        NWT,
        KCAP,
        CS,
        N,
        R0,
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
        GATE_FUSE_INIT or not SINGLE_PACK,
        gate_gws,
        SINGLE_PACK,
        gate_hsplit,
        gate_trim1,
    ).launch(
        grid=(NR if ((GATE_FUSE_INIT or not SINGLE_PACK) and not gate_hsplit) else 2 * NR, P, 1),
        block=(32 * GH * gate_gws, 1, 1),
        stream=stream,
        min_blocks_per_mp=(GATE_MINB_WIDE if gate_trim1 else 1)
        if SINGLE_PACK
        else (GATE_MINB_WIDE if 32 * GH * gate_gws >= GATE_WIDE_THREADS else GATE_MINB),
    )
    MAP_QS = (NR + P1_TILE_M - 1) // P1_TILE_M
    MAP_KT = (N + P1_TILE_N - 1) // P1_TILE_N
    MAP_KB = max(
        1, min(P1_KEY_GROUP_MAX, MAP_KT, (MAP_KT * MAP_QS * H_) // (8 * max(WAVE_ROWS, 1)))
    )
    SPARSE_MAP = SINGLE_PACK and ATTN_MMA_SINGLE and MAP_KB > 1 and MAP_QS > 1
    LM_MAP = SINGLE_PACK and QT > 4 and not SPARSE_MAP
    LM_BOX = (
        SINGLE_PACK
        and ATTN_MMA_SINGLE
        and (NR + DENSE_QUERY_M - 1) // DENSE_QUERY_M > DENSE_AABB_MIN_QUERY_TILES
    )
    if cutlass.const_expr(SPARSE_MAP):
        k_sparsemap(
            mNpair, mPcol, mNrun, mRun, mAmask, mSid, mPos, mQbox, NR, N, KCAP, R0, LM_BOX
        ).launch(grid=(MAP_QS, 1, 1), block=(NTHR, 1, 1), stream=stream, use_pdl=True)
    if cutlass.const_expr((LM_MAP or LM_BOX) and not SPARSE_MAP):
        lm_grid = ((NR + 7) // 8 if LM_MAP else 0) + (
            ((NR + DENSE_QUERY_M - 1) // DENSE_QUERY_M + 7) // 8 if LM_BOX else 0
        )
        k_listmap(
            mNpair,
            mNrun,
            mRun,
            mPcol,
            mBm,
            mRowptr,
            mAmask,
            mSid,
            mPos,
            mQbox,
            NR,
            N,
            KCAP,
            KT,
            NWT,
            R0,
            LM_MAP,
            LM_BOX,
        ).launch(grid=(lm_grid, P, 1), block=(256, 1, 1), stream=stream, use_pdl=True)
    gmem_copy = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        ),
        cute.make_ordered_layout((NTHR // 8, 8), order=(1, 0)),
        cute.make_layout((1, 8)),
    )
    if cutlass.const_expr(SINGLE_PACK and ATTN_MMA_SINGLE):
        QS = (NR + P1_TILE_M - 1) // P1_TILE_M
        KT_P1 = (N + P1_TILE_N - 1) // P1_TILE_N
        P1_KB = max(1, min(P1_KEY_GROUP_MAX, KT_P1, (KT_P1 * QS * H_) // (8 * max(WAVE_ROWS, 1))))
        tiled_mma_sdp = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (P1_TILE_M // 16, 128 // P1_TILE_M, 1),
            permutation_mnk=(P1_TILE_M, P1_TILE_N, 16),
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
        wg_gmem_copy = gmem_copy
        if cutlass.const_expr(DENSE_TILE_N == 16):
            wg_gmem_copy = cute.make_tiled_copy_tv(
                cute.make_copy_atom(
                    cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                    BFloat16,
                    num_bits_per_copy=128,
                ),
                cute.make_ordered_layout((16, NTHR // 16), order=(1, 0)),
                cute.make_layout((1, 8)),
            )
        tma_q, tma_go, tq, tgo = None, None, None, None
        if cutlass.const_expr(DENSE_USE_TMA):
            q_tma_view = cute.make_tensor(
                mQ.iterator,
                cute.make_layout(
                    (NR, DH_, H_), stride=(cute.assume(Int64(sq_n), divby=8), 1, sq_h)
                ),
            )
            go_tma_view = cute.make_tensor(
                mGo.iterator,
                cute.make_layout(
                    (NR, DH_, H_), stride=(cute.assume(Int64(sgo_n), divby=8), 1, sgo_h)
                ),
            )
            q_tma_layout = cute.tile_to_shape(
                warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, BFloat16),
                (DENSE_TILE_M, DH_, 1),
                (0, 1, 2),
            )
            tma_q, tq = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), q_tma_view, q_tma_layout, (DENSE_TILE_M, DH_, 1)
            )
            tma_go, tgo = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), go_tma_view, q_tma_layout, (DENSE_TILE_M, DH_, 1)
            )
        wg_sdp = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, DENSE_TILE_N // 2, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            ),
            (1, 2, 1),
        )
        wg_dkv = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, DENSE_TILE_N, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            ),
            (2, 1, 1),
        )
        wg_dq = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, 64, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            ),
            (1, 2, 1),
        )
        P1_LIST_PARTS = max(
            1,
            min((KT_P1 + P1_KB - 1) // P1_KB, (2 * max(WAVE_ROWS, 1) + QS * HL_ - 1) // (QS * HL_)),
        )
        P1_LIST_CTAS = (
            QS * P1_LIST_PARTS if P1_KB > 1 and QS > 1 else ((KT_P1 + P1_KB - 1) // P1_KB) * QS
        )
        P1_DENSE_CTAS = ((N + DENSE_TILE_N - 1) // DENSE_TILE_N) * min(
            (NR + DENSE_QUERY_M - 1) // DENSE_QUERY_M, DENSE_QUERY_PARTS
        )
        k_attn_p1_mixed(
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
            mRowptr,
            mThb,
            mNpair,
            mNrun,
            mRun,
            mPcol,
            mRecA,
            mDqw,
            mDq,
            mDk,
            mDv,
            mDpar,
            mDpos,
            mDkw,
            mDvw,
            mQbox,
            QS,
            N,
            QT,
            NWT,
            KCAP,
            NR,
            R0,
            KT_P1,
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
            sdq_p,
            sdq_h,
            sdq_n,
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
            wg_sdp,
            wg_dkv,
            wg_dq,
            wg_gmem_copy,
            tma_q,
            tma_go,
            tq,
            tgo,
            DENSE_USE_TMA,
            P1_KB,
            P1_LIST_PARTS,
        ).launch(
            grid=((P1_LIST_CTAS + P1_DENSE_CTAS) * HL_, 1, P),
            block=(NTHR, 1, 1),
            stream=stream,
            min_blocks_per_mp=2,
            use_pdl=True,
            smem_merge_branch_allocs=True,
        )
    else:
        tiled_mma_sdp = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, 32, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            ),
            (1, 2, 1),
        )
        tiled_mma_dkv = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, 64, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            ),
            (1, 2, 1),
        )
        tiled_mma_dq = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                BFloat16,
                Float32,
                (64, 64, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            ),
            (1, 2, 1),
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
            mDq,
            mDk,
            mDv,
            mDpar,
            mDpos,
            mDkw,
            mDvw,
            QS,
            N,
            QT,
            NWT,
            KCAP,
            NR,
            R0,
            KT,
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
            sdq_p,
            sdq_h,
            sdq_n,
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
            SINGLE_PACK,
        ).launch(
            grid=(KT * QS, H_, P),
            block=(NTHR, 1, 1),
            stream=stream,
            min_blocks_per_mp=1 if SINGLE_PACK else 2,
            use_pdl=True,
        )
    lb_cap = LB_NBP_BS8 if LBS_BS == LB_BS_LATENCY else LB_NBP_SINGLE
    lb_nbp = (
        LB_NBP_FULL
        if (SINGLE_PACK and LBS_BS == LB_BS_WIDE)
        else max(LB_NBP_SMALL, min(lb_cap, (2 * WAVE_ROWS - nfb) // ngb))
    )
    if SINGLE_PACK:
        k_lbwd(
            mRowptr,
            mThb,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mAmask,
            mSid,
            mPar,
            mHm,
            mDD,
            mNin,
            mSw,
            mRecA,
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
            mDpos,
            mDposAcc,
            mDposOut,
            NR,
            KCAP,
            CS,
            N,
            R0,
            lc,
            cb,
            want_geom,
            want_params,
            ngb,
            QS,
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
            False,
            lb_nbp,
            LBS_BS,
        ).launch(
            grid=(lb_nbp * ngb + nfb, P, 1), block=(32 * GW, 1, 1), stream=stream, use_pdl=True
        )
    else:
        k_lbwd(
            mRowptr,
            mThb,
            mDisp,
            mDist,
            mCol,
            mGq,
            mGk,
            mAmask,
            mSid,
            mPar,
            mHm,
            mDD,
            mNin,
            mSw,
            mRecA,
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
            mDpos,
            mDposAcc,
            mDposOut,
            NR,
            KCAP,
            CS,
            N,
            R0,
            lc,
            cb,
            want_geom,
            want_params,
            ngb,
            QS,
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
            True,
            LB_NBP,
            LBS_BS,
        ).launch(
            grid=(LB_NBP * ngb, P, 1),
            block=(32 * GW, 1, 1),
            stream=stream,
            min_blocks_per_mp=2
            if (LB_DBUF and LBS_BS == LB_BS_WIDE)
            else (3 if 3 * (_LB_SMEM_FIXED + LBS_BS * _LB_SMEM_PER_SLOT) <= _VH_SMEM_LIMIT else 2),
            use_pdl=True,
        )
        k_finish(
            mRowptr,
            mThb,
            mHm,
            mAmask,
            mSid,
            mNin,
            mDnd,
            mDndAcc,
            mDqw,
            mDq,
            mDkw,
            mDvw,
            mDk,
            mDv,
            mDpos,
            mDposAcc,
            mDposOut,
            NR,
            N,
            CS,
            R0,
            want_geom,
            QS,
            sdq_p,
            sdq_h,
            sdq_n,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
        ).launch(grid=(nfb * (H_ // CVG), P, 1), block=(32 * GW, 1, 1), stream=stream, use_pdl=True)


_COMPILED = {}
_NT = 45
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
    Int32,
    Float32,
    Float32,
    Int32,
    Int32,
    Int32,
    Float32,
    Float32,
    Int32,
    Int32,
    Float32,
    Float32,
    Int16,
    Float32,
]
_ALIGN16 = frozenset(
    (0, 1, 2, 6, 7, 15, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 32, 33, 37, 38, 41, 42, 44)
)
_NSTRIDES = 27


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


_RUNTIME_STRIDE_INDICES = (2, 5, 8, 10, 13, 16, 20, 23, 26)
_CONST_STRIDE_INDICES = tuple(i for i in range(_NSTRIDES) if i not in _RUNTIME_STRIDE_INDICES)


_SM_COUNT = {}


def _sm_count(dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SM_COUNT.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT[idx] = n
    return n


def _get_compiled(bs, N, NR, strides, single_pack, want_geom, want_params, wave_rows):
    N, NR = int(N), int(NR)
    strides = tuple(int(x) for x in strides)
    if len(strides) != _NSTRIDES:
        raise ValueError("invalid stride metadata")
    fixed_strides = tuple(strides[i] for i in _CONST_STRIDE_INDICES)
    use_tma = False
    cache_key = (
        bs,
        N,
        NR,
        fixed_strides,
        bool(single_pack),
        bool(want_geom),
        bool(want_params),
        int(wave_rows),
        use_tma,
    )
    fn = _COMPILED.get(cache_key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, 16 if i in _ALIGN16 else 4) for i, d in enumerate(_DTS)]
        compile_strides = tuple(
            Int32(8) if i in _RUNTIME_STRIDE_INDICES else strides[i] for i in range(_NSTRIDES)
        )
        fn = cute.compile(
            host,
            *fakes,
            Int32(1),
            N,
            Int32(1),
            Int32(32),
            NR,
            Int32(0),
            Float32(1.0),
            Float32(6.0),
            Float32(1.0),
            bool(want_geom),
            bool(want_params),
            Int32(1),
            Int32(4),
            *compile_strides,
            make_fake_stream(),
            bs,
            bool(single_pack),
            int(wave_rows),
            use_tma,
            options="--enable-tvm-ffi",
        )
        _COMPILED[cache_key] = fn
    return fn


_MAX_FLAT_EXTENT = (1 << 31) - 1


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


def _module_for(H, HL):
    """One kernel source specialised to the head geometry."""
    if (H, HL) == (H_, HL_):
        return _vh_sys.modules[__name__]
    path = _vh_os.path.abspath(__file__)
    stem = _vh_os.path.splitext(_vh_os.path.basename(path))[0]
    tag = _vh_hashlib.sha1(path.encode(), usedforsecurity=False).hexdigest()[:10]
    name = f"_sm90bwd_{stem}_{tag}_h{H}_hl{HL}"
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


_CM_DELTA_CONST = (
    0.5  # the compile-time taper width of this kernel (run refuses another process value)
)


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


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
    d_nbr_disp_acc,
    dpos_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
):
    if q.dim() != 4 or gq.dim() != 4:
        raise ValueError("q must be (P, H, NR, DH) and gq (P, NR, HL, NB)")
    H, HL = varhead_check(q.shape[1], gq.shape[2], q.shape[3])
    C = int(nbr_dist.shape[-1])
    if C < 32 or C % 32 != 0 or C > 8192:
        raise ValueError(f"slot capacity C must be a multiple of 32 in [32, 8192], got {C}")
    NR, N, r0 = int(q.shape[2]), int(k.shape[2]), int(row0)
    if r0 < 0 or r0 + NR > N:
        raise ValueError(
            f"rows [row0, row0 + NR) = [{r0}, {r0 + NR}) must lie inside the N = {N} columns"
        )
    dl = _cutoff_delta()
    if dl != _CM_DELTA_CONST:
        raise RuntimeError(
            f"list_attn_bwd_bf16_reach (reach): the taper width is the compile-time constant 0.5, got attn_cutoff_delta={dl}"
        )
    mod = _module_for(H, HL)
    return mod._run_impl(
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
        d_nbr_disp_acc,
        dpos_acc,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos,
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
    row0,
    o32,
    lse,
    go,
    dD,
    d_nbr_disp_acc,
    dpos_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
):
    P, H, NR, Dh = q.shape
    N = int(k.shape[2])
    C = int(nbr_dist.shape[2])
    if (
        H != H_
        or Dh != DH_
        or gq.shape[2] != HL_
        or (gq.shape[3] != NB_)
        or C > CSB_
        or (dD.shape[3] != CD_)
    ):
        raise ValueError("fixed-axis shape mismatch")
    if params.numel() < 8:
        raise ValueError("params must contain the two envelope parameter groups")
    if P == 0 or N == 0 or NR == 0:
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
    QT = (NR + TILE - 1) // TILE
    KT = (N + TILE - 1) // TILE
    NWT = (QT + 31) // 32
    KCAP = min(C, N)
    i16, i32, f32 = (torch.int16, torch.int32, torch.float32)
    bm = torch.empty(P * 2 * KT * NWT, dtype=i32, device=dev)
    thb = torch.empty(P * QT, dtype=i32, device=dev)
    delta = torch.empty(P * H_ * NR, dtype=f32, device=dev)
    dqw = torch.empty(P * H_ * NR * DH_, dtype=f32, device=dev)
    npair = torch.empty(P * NR, dtype=i32, device=dev)
    nin = torch.empty(P * NR, dtype=i32, device=dev)
    pcol = torch.empty(P * NR * KCAP, dtype=i32, device=dev)
    sw = torch.empty(P * NR * C * SWW, dtype=f32, device=dev)
    reca = torch.empty(P * NR * KCAP * (5 * HL_ + 2), dtype=f32, device=dev)
    nrun = torch.empty(P * NR, dtype=i32, device=dev)
    union_words = ((NR + P1_TILE_M - 1) // P1_TILE_M) * min(N, P1_TILE_M * KCAP) if P == 1 else 0
    runt = torch.empty(P * NR * RT + union_words, dtype=i32, device=dev)
    dkw = torch.empty(P * H_ * N * DH_, dtype=f32, device=dev)
    dvw = torch.empty(P * H_ * N * DH_, dtype=f32, device=dev)
    _nsm = _sm_count(dev)
    _gate_gws = GWS if ((P == 1 and NR <= _nsm) or HL_ <= GATE_GWS2_HL) else 1
    _gate_hsplit = bool(
        P == 1
        and GATE_FUSE_INIT
        and GH % 2 == 0
        and (
            (_gate_gws == GWS and 2 * NR <= _nsm)
            or (_gate_gws == 1 and NR <= 2 * _nsm and HL_ <= 8)
        )
    )
    slotk = torch.empty(P * NR * C if _gate_hsplit else 1, dtype=i16, device=dev)
    qbox = torch.empty(
        P * ((NR + DENSE_QUERY_M - 1) // DENSE_QUERY_M) * 8 if P == 1 else 8, dtype=f32, device=dev
    )
    dposw = torch.empty(P * N * 3, dtype=f32, device=dev)
    qs = QT
    for nm, t in (
        ("d_nbr_disp", d_nbr_disp),
        ("d_nbr_disp_acc", d_nbr_disp_acc),
        ("dgq", dgq),
        ("dgk", dgk),
        ("o32", o32),
    ):
        if t.data_ptr() & 15:
            raise ValueError(f"{nm} must be 16-byte aligned")
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    c = _contig
    fv_ = _flat_view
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
        fv_(dposw),
        c("dpos_acc", dpos_acc),
        c("dpos", dpos),
        fv_(bm),
        fv_(thb),
        fv_(delta),
        fv_(dqw),
        fv_(npair),
        fv_(nin),
        fv_(pcol),
        fv_(sw),
        fv_(reca),
        fv_(nrun),
        fv_(runt),
        fv_(dkw),
        fv_(dvw),
        fv_(slotk),
        fv_(qbox),
        int(P),
        int(N),
        int(KCAP),
        int(C),
        int(NR),
        int(row0),
        float(scale),
        float(list_cutoff),
        float(dv_cubic_scale),
        int(want_geom != 0),
        int(want_params != 0),
        int(qs),
        int(tile_cols.shape[-1]),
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
    runtime_args = (
        args[:_NT]
        + (args[_NT], args[_NT + 2], args[_NT + 3])
        + args[_NT + 5 : _NT + 9]
        + args[_NT + 11 : _NT + 13]
        + tuple(strides[i] for i in _RUNTIME_STRIDE_INDICES)
        + (args[-1],)
    )
    _lb_bs = LB_BS_WIDE if (P > 1 and C >= LB_WIDE_MIN_CAP) else LB_BS_SMALL
    _lb_ngb = (NR + GW - 1) // GW
    _lb_nfb = (max(N, NR) + GW - 1) // GW
    _lb_room = (2 * _nsm - _lb_nfb) // _lb_ngb
    if P == 1 and _lb_room > LB_NBP_SINGLE:
        _lb_bs = LB_BS_LATENCY
    if P == 1 and _lb_room <= LB_NBP_FULL:
        _lb_bs = LB_BS_WIDE
    if P > 1 and C <= 3 * LB_BS_LATENCY * LB_NBP:
        _lb_bs = LB_BS_LATENCY
    _get_compiled(_lb_bs, N, NR, strides, P == 1, want_geom != 0, want_params != 0, _nsm)(
        *runtime_args
    )
