# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync
from cutlass.experimental import primitives as prims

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
CD_ = 24
NB_ = 64
NCHAN = 19
HARD = -10000.0
CLAMP = 10.0
RAD_CLAMP_SOFT_KNEE = 9.0  # the soft-clamp knee (checked against gate_clamp.KNEE at load)
_GC_A = 9.0
_GC_W = 1.0
_GC_K = -2.0 * 1.4426950408889634 / _GC_W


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
SWW = 4 * ((HL_ + 1 + 3) // 4)
RT = 16
NEG = -1e30
THB_SHIFT = 0 if H_ <= 32 else HL_
THB_LO_RECT = max(THB_SHIFT, HL_)


def _vh_bit32(b):
    return 1 << b if b < 31 else -(1 << 31)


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
def atomic_add3(m: cute.Tensor, base: Int64, x: Float32, y: Float32, z: Float32):
    v2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    if (base & Int64(1)) == Int64(0):
        v2[0] = x
        v2[1] = y
        cute.arch.atomic_add(gptr(m, base, Float32, 8), v2.load())
        cute.arch.atomic_add(m.iterator + base + Int64(2), z)
    else:
        cute.arch.atomic_add(m.iterator + base, x)
        v2[0] = y
        v2[1] = z
        cute.arch.atomic_add(gptr(m, base + Int64(1), Float32, 8), v2.load())


@cute.jit
def cut_cap2(xA: Float32, xB: Float32):
    axA = cute.arch.fmax(xA, -xA)
    axB = cute.arch.fmax(xB, -xB)
    upA = axA > Float32(_CM_KNEE)
    upB = axB > Float32(_CM_KNEE)
    cA = xA
    cB = xB
    gA = Float32(1.0)
    gB = Float32(1.0)
    if upA or upB:
        a2 = cute.arch.sub_packed_f32x2((axA, axB), (Float32(_CM_KNEE), Float32(_CM_KNEE)))
        k2 = cute.arch.mul_packed_f32x2(a2, (Float32(_CM_K), Float32(_CM_K)))
        eA = cute.math.exp2(k2[0], approx=True, ftz=True)
        eB = cute.math.exp2(k2[1], approx=True, ftz=True)
        o2 = cute.arch.add_packed_f32x2((Float32(1.0), Float32(1.0)), (eA, eB))
        rA = cute.math.rcp(o2[0], approx=True, ftz=True)
        rB = cute.math.rcp(o2[1], approx=True, ftz=True)
        m2 = cute.arch.sub_packed_f32x2((Float32(1.0), Float32(1.0)), (eA, eB))
        q2 = cute.arch.mul_packed_f32x2(m2, (rA, rB))
        y2 = cute.arch.fma_packed_f32x2(
            (Float32(_CM_W), Float32(_CM_W)), q2, (Float32(_CM_KNEE), Float32(_CM_KNEE))
        )
        r2 = cute.arch.mul_packed_f32x2((rA, rB), (rA, rB))
        e4 = cute.arch.mul_packed_f32x2((Float32(4.0), Float32(4.0)), (eA, eB))
        g2 = cute.arch.mul_packed_f32x2(e4, r2)
        if upA:
            cA = y2[0] if xA >= Float32(0.0) else -y2[0]
            gA = g2[0]
        if upB:
            cB = y2[1] if xB >= Float32(0.0) else -y2[1]
            gB = g2[1]
    return (cA, gA, cB, gB)


@cute.jit
def cm_dense_pair2(
    sA: Float32,
    sB: Float32,
    dl2,
    d2A: Float32,
    d2B: Float32,
    scale: Float32,
    c1: Float32,
    rdl: Float32,
):
    rdA = cute.math.rsqrt(dl2[0], approx=True, ftz=True)
    rdB = cute.math.rsqrt(dl2[1], approx=True, ftz=True)
    dd = cute.arch.mul_packed_f32x2((d2A, d2B), (rdA, rdB))
    dm = cute.arch.sub_packed_f32x2(dd, (c1, c1))
    uA = cute.arch.fmin(cute.arch.fmax(dm[0] * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    uB = cute.arch.fmin(cute.arch.fmax(dm[1] * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    w2 = cute.arch.fma_packed_f32x2(
        (Float32(-2.0), Float32(-2.0)), (uA, uB), (Float32(3.0), Float32(3.0))
    )
    uu = cute.arch.mul_packed_f32x2((uA, uB), (uA, uB))
    uw = cute.arch.mul_packed_f32x2(uu, w2)
    t2 = cute.arch.sub_packed_f32x2((Float32(1.0), Float32(1.0)), uw)
    om = cute.arch.sub_packed_f32x2((Float32(1.0), Float32(1.0)), (uA, uB))
    k6 = Float32(-6.0) * rdl
    tu = cute.arch.mul_packed_f32x2((k6, k6), (uA, uB))
    tp2 = cute.arch.mul_packed_f32x2(tu, om)
    x2 = cute.arch.mul_packed_f32x2((sA, sB), (scale, scale))
    cxA, gA, cxB, gB = cut_cap2(x2[0], x2[1])
    tpc = cute.arch.mul_packed_f32x2(tp2, (cxA, cxB))
    tc = cute.arch.mul_packed_f32x2(t2, (cxA, cxB))
    cz = cute.arch.mul_packed_f32x2(tc, (Float32(1.4426950408889634), Float32(1.4426950408889634)))
    cf = cute.arch.mul_packed_f32x2(t2, (gA, gB))
    cg = cute.arch.mul_packed_f32x2(tpc, (rdA, rdB))
    return (cz, cf, cg, tpc)


if not (H_ - HL_ == HL_):
    raise AssertionError(
        "varhead: list_fwd_six_term_dense uses HL_ as the dense-head count (1:1 split)"
    )
if not (H_ - THB_SHIFT <= 32):
    raise AssertionError("varhead: tile head bitmap must fit one Int32 word")

PD_KB = 16
PD_LIVE = -5e29
PD_DBG = 0
PDSG = 2


@cute.jit
def pd_or(f: cute.Tensor, n: cutlass.Constexpr[int]):
    r = f[0]
    for e in cutlass.range_constexpr(1, n):
        r = r | f[e]
    return r


@cute.jit
def gptr32(t: cute.Tensor, off, align: cutlass.Constexpr[int]):
    return cute.make_ptr(Float32, (t.iterator + off).toint(), t.memspace, assumed_align=align)


@cute.jit
def pd_quad2(
    mDBand: cute.Tensor,
    bo,
    bq: cute.Tensor,
    c2: Float32,
    cx: Float32,
    dd: Float32,
    nl: Float32,
    ap: Float32,
    at: Float32,
    ok,
):
    w0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    w1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for k in cutlass.range_constexpr(4):
        t = bq[2 * k]
        ek = cute.math.exp2(t * c2 + bq[2 * k + 1] + nl, approx=True, ftz=True)
        ap = ap + ek
        at = at + t * ek
        wv = dd * ek
        if cutlass.const_expr(k < 2):
            w0[2 * k] = wv * cx
            w0[2 * k + 1] = wv * Float32(LN2)
        else:
            w1[2 * k - 4] = wv * cx
            w1[2 * k - 3] = wv * Float32(LN2)
    l0 = bq[1] > Float32(PD_LIVE)
    lvb = Int32(1) if l0 else Int32(0)
    l3 = Int32(1) if (ok and bq[7] > Float32(PD_LIVE)) else Int32(0)
    if ok and l0:
        cute.arch.atomic_add(gptr32(mDBand, bo, 16), w0.load())
    if ok and bq[5] > Float32(PD_LIVE):
        cute.arch.atomic_add(gptr32(mDBand, bo + 4, 16), w1.load())
    return (ap, at, lvb, l3)


@cute.kernel
def k_prep(
    mHm: cute.Tensor,
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mBm: cute.Tensor,
    mThb: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    mBox: cute.Tensor,
    mGo: cute.Tensor,
    mO: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mDpos: cute.Tensor,
    mDpar: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    P: Int32,
    N,
    T: Int32,
    NWT: Int32,
    nA: Int32,
    nB: Int32,
    sgo_p,
    sgo_n,
    sgo_h,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    NSPLIT: Int32,
    HLMUL: Int32,
    NR,
    row0,
    W,
    RECT: cutlass.Constexpr[bool],
    WANT_GEOM: cutlass.Constexpr[bool],
    DPOS_TAIL: cutlass.Constexpr[bool],
    LATEW: cutlass.Constexpr[bool] = False,
    PERIODIC: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(LATEW):
        cute.arch.griddepcontrol_launch_dependents()
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    N64 = Int64(N)
    if bx < nA:
        u = bx * 4 + wi
        if u < P * T:
            p = u // T
            t = u - p * T
            bits = Int32(0)
            lo = [Float32(3e38), Float32(3e38), Float32(3e38)]
            hi = [Float32(-3e38), Float32(-3e38), Float32(-3e38)]
            for rr in cutlass.range_constexpr(2):
                i = t * TILE + rr * 32 + lane
                if i < N:
                    if cutlass.const_expr(RECT):
                        ir = i - row0
                        if ir >= 0 and ir < NR:
                            rbr = (Int64(p) * Int64(NR) + Int64(ir)) * Int64(H_)
                            for h in cutlass.range_constexpr(THB_LO_RECT, H_):
                                if ld(mHm, rbr + Int64(h)) != Float32(0.0):
                                    bits = bits | Int32(_vh_bit32(h - THB_SHIFT))
                    else:
                        rb = (Int64(p) * N64 + Int64(i)) * Int64(H_)
                        for h in cutlass.range_constexpr(THB_SHIFT, H_):
                            if ld(mHm, rb + Int64(h)) != Float32(0.0):
                                bits = bits | Int32(_vh_bit32(h - THB_SHIFT))
                    if cutlass.const_expr(not PERIODIC):
                        rw = Int64(p) * N64 + Int64(i)
                        if ld(mAmask, rw) != 0 and ld(mSid, rw) >= 0:
                            for c3 in cutlass.range_constexpr(3):
                                pc = ld(mPos, rw * Int64(3) + Int64(c3))
                                lo[c3] = cute.arch.fmin(lo[c3], pc)
                                hi[c3] = cute.arch.fmax(hi[c3], pc)
            for o in cutlass.range_constexpr(5):
                bits = bits | cute.arch.shuffle_sync_bfly(bits, 1 << o)
                if cutlass.const_expr(not PERIODIC):
                    for c3 in cutlass.range_constexpr(3):
                        lo[c3] = cute.arch.fmin(lo[c3], cute.arch.shuffle_sync_bfly(lo[c3], 1 << o))
                        hi[c3] = cute.arch.fmax(hi[c3], cute.arch.shuffle_sync_bfly(hi[c3], 1 << o))
            if lane == 0:
                if cutlass.const_expr(RECT):
                    tq = t - row0 // TILE
                    TQr = cute.ceil_div(NR, TILE)
                    if tq >= 0 and tq < TQr:
                        st(mThb, Int64(p) * Int64(TQr) + Int64(tq), bits)
                else:
                    st(mThb, Int64(u), bits)
                if cutlass.const_expr(not RECT):
                    if bits != 0:
                        prims.atomicrmw(
                            prims.AtomicOp.OR,
                            gptr(mBm, Int64(p) * Int64(2) * Int64(T) * Int64(NWT), Int32, 4),
                            Int32(bits),
                        )
                if cutlass.const_expr(not PERIODIC):
                    for c3 in cutlass.range_constexpr(3):
                        st(mBox, Int64(u) * Int64(8) + Int64(c3), lo[c3])
                        st(mBox, Int64(u) * Int64(8) + Int64(4 + c3), hi[c3])
    elif bx < nA + nB:
        if cutlass.const_expr(RECT):
            if bx == nA and tidx == 0:
                TRr = Int32(cute.ceil_div(NR, 128))
                TQr = Int32(cute.ceil_div(NR, TILE))
                T2c = Int32(cute.ceil_div(N, 128))
                for pb in cutlass.range(P):
                    pb64 = Int64(pb)
                    hbits = Int32(0)
                    for ir in cutlass.range(NR):
                        hmrow = (pb64 * Int64(NR) + Int64(ir)) * Int64(H_)
                        for h in cutlass.range_constexpr(THB_LO_RECT, H_):
                            if ld(mHm, hmrow + Int64(h)) != Float32(0.0):
                                hbits = hbits | Int32(_vh_bit32(h - THB_SHIFT))
                    st(mBm, pb64 * Int64(2) * Int64(T) * Int64(NWT), hbits)
                    fbase = Int64(P) * Int64(2) * Int64(T) * Int64(NWT) + pb64 * Int64(T2c)
                    lbase = (
                        Int64(P) * Int64(2) * Int64(T) * Int64(NWT)
                        + Int64(P) * Int64(T2c)
                        + pb64 * Int64(T2c + 1)
                    )
                    for a in cutlass.range(TRr):
                        e0 = ld(mRowptr, pb64 * Int64(TRr + 1) + Int64(a))
                        e1 = ld(mRowptr, pb64 * Int64(TRr + 1) + Int64(a + 1))
                        for e in cutlass.range(e0, e1):
                            b = ld(mCols, pb64 * Int64(W) + Int64(e))
                            if b >= 0 and b < T2c:
                                if ld(mBm, fbase + Int64(b)) == Int32(0):
                                    slot = ld(mBm, lbase)
                                    st(mBm, lbase, slot + Int32(1))
                                    st(mBm, lbase + Int64(1) + Int64(slot), b)
                                    st(mBm, fbase + Int64(b), Int32(1))
                                for qq in cutlass.range_constexpr(2):
                                    qt = 2 * a + qq
                                    if qt < TQr:
                                        for kk in cutlass.range_constexpr(2):
                                            kt = 2 * b + kk
                                            if kt < T:
                                                off = (
                                                    (pb64 * Int64(2) + Int64(1)) * Int64(T)
                                                    + Int64(kt)
                                                ) * Int64(NWT) + Int64(qt >> 5)
                                                st(mBm, off, ld(mBm, off) | (Int32(1) << (qt & 31)))
        else:
            TRr = cute.ceil_div(N, 128)
            TQr = T
            ub = (bx - nA) * 4 + wi
            if ub < P * TRr:
                pb = ub // TRr
                a = ub - pb * TRr
                pb64 = Int64(pb)
                T2c = cute.ceil_div(N, 128)
                e0 = ld(mRowptr, pb64 * Int64(TRr + 1) + Int64(a))
                e1 = ld(mRowptr, pb64 * Int64(TRr + 1) + Int64(a + 1))
                for e in cutlass.range(e0 + lane, e1, 32):
                    b = ld(mCols, pb64 * Int64(W) + Int64(e))
                    if b >= 0 and b < T2c:
                        fbase = Int64(P) * Int64(2) * Int64(T) * Int64(NWT) + pb64 * Int64(T2c)
                        old_b = cute.arch.atomic_or(mBm.iterator + fbase + Int64(b), Int32(1))
                        if old_b == Int32(0):
                            lbase = (
                                Int64(P) * Int64(2) * Int64(T) * Int64(NWT)
                                + Int64(P) * Int64(T2c)
                                + pb64 * Int64(T2c + 1)
                            )
                            slot = cute.arch.atomic_add(mBm.iterator + lbase, Int32(1))
                            st(mBm, lbase + Int64(1) + Int64(slot), b)
                        for qq in cutlass.range_constexpr(2):
                            qt = 2 * a + qq
                            if qt < TQr:
                                for kk in cutlass.range_constexpr(2):
                                    kt = 2 * b + kk
                                    if kt < T:
                                        off = (
                                            (pb64 * Int64(2) + Int64(1)) * Int64(T) + Int64(kt)
                                        ) * Int64(NWT) + Int64(qt >> 5)
                                        cute.arch.atomic_or(
                                            mBm.iterator + off, Int32(1) << (qt & 31)
                                        )
    elif cutlass.const_expr(RECT):
        nrb = cute.ceil_div(NR, 4)
        du = bx - nA - nB
        nDr = nrb * P * HLMUL
        if du < nDr:
            rb = du % nrb
            if HLMUL == 1:
                p1 = du // nrb
                for hd in cutlass.range_constexpr(HL_):
                    dense_delta_zero_body(
                        mGo,
                        mO,
                        mHm,
                        mDelta,
                        mDqw,
                        mDpos,
                        mDpar,
                        mDkw,
                        mDvw,
                        mDk,
                        mDv,
                        P,
                        N,
                        rb,
                        p1,
                        Int32(hd),
                        sgo_p,
                        sgo_n,
                        sgo_h,
                        sdk_p,
                        sdk_h,
                        sdk_n,
                        sdv_p,
                        sdv_h,
                        sdv_n,
                        NSPLIT,
                        NR,
                        True,
                        WANT_GEOM,
                        DPOS_TAIL,
                    )
            else:
                hp = du // nrb
                p2 = hp % P
                hd2 = hp // P
                dense_delta_zero_body(
                    mGo,
                    mO,
                    mHm,
                    mDelta,
                    mDqw,
                    mDpos,
                    mDpar,
                    mDkw,
                    mDvw,
                    mDk,
                    mDv,
                    P,
                    N,
                    rb,
                    p2,
                    hd2,
                    sgo_p,
                    sgo_n,
                    sgo_h,
                    sdk_p,
                    sdk_h,
                    sdk_n,
                    sdv_p,
                    sdv_h,
                    sdv_n,
                    NSPLIT,
                    NR,
                    True,
                    WANT_GEOM,
                    DPOS_TAIL,
                )
        else:
            zb = du - nDr
            gxz, _, _ = cute.arch.grid_dim()
            nzw = (gxz - nA - nB - nDr) * 4
            gw = zb * 4 + wi
            ncol = Int64(P) * N64
            if Int64(gw) < ncol:
                z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                z8.fill(0.0)
                itn = Int32((ncol - Int64(gw) + Int64(nzw) - Int64(1)) // Int64(nzw))
                for itz in cutlass.range(itn):
                    cz = Int64(gw) + Int64(itz) * Int64(nzw)
                    pz = cz // N64
                    nz = cz - pz * N64
                    dkz = pz * Int64(sdk_p) + Int64(HL_) * Int64(sdk_h) + nz * Int64(sdk_n)
                    dvz = pz * Int64(sdv_p) + Int64(HL_) * Int64(sdv_h) + nz * Int64(sdv_n)
                    for qz in cutlass.range_constexpr((HL_ * (DH_ // 8) + 31) // 32):
                        chz = qz * 32 + lane
                        if chz < HL_ * (DH_ // 8):
                            hz = chz // (DH_ // 8)
                            cz8 = (chz - hz * (DH_ // 8)) * 8
                            cute.autovec_copy(
                                z8,
                                cute.make_tensor(
                                    gptr(
                                        mDk,
                                        dkz + Int64(hz) * Int64(sdk_h) + Int64(cz8),
                                        BFloat16,
                                        16,
                                    ),
                                    cute.make_layout(8),
                                ),
                            )
                            cute.autovec_copy(
                                z8,
                                cute.make_tensor(
                                    gptr(
                                        mDv,
                                        dvz + Int64(hz) * Int64(sdv_h) + Int64(cz8),
                                        BFloat16,
                                        16,
                                    ),
                                    cute.make_layout(8),
                                ),
                            )
    else:
        nrb = cute.ceil_div(N, 4)
        du = bx - nA - nB
        rb = du % nrb
        if HLMUL == 1:
            p1 = du // nrb
            for hd in cutlass.range_constexpr(HL_):
                dense_delta_zero_body(
                    mGo,
                    mO,
                    mHm,
                    mDelta,
                    mDqw,
                    mDpos,
                    mDpar,
                    mDkw,
                    mDvw,
                    mDk,
                    mDv,
                    P,
                    N,
                    rb,
                    p1,
                    Int32(hd),
                    sgo_p,
                    sgo_n,
                    sgo_h,
                    sdk_p,
                    sdk_h,
                    sdk_n,
                    sdv_p,
                    sdv_h,
                    sdv_n,
                    NSPLIT,
                    NR,
                    False,
                    WANT_GEOM,
                    DPOS_TAIL,
                )
        else:
            hp = du // nrb
            p2 = hp % P
            hd2 = hp // P
            dense_delta_zero_body(
                mGo,
                mO,
                mHm,
                mDelta,
                mDqw,
                mDpos,
                mDpar,
                mDkw,
                mDvw,
                mDk,
                mDv,
                P,
                N,
                rb,
                p2,
                hd2,
                sgo_p,
                sgo_n,
                sgo_h,
                sdk_p,
                sdk_h,
                sdk_n,
                sdv_p,
                sdv_h,
                sdv_n,
                NSPLIT,
                NR,
                False,
                WANT_GEOM,
                DPOS_TAIL,
            )
    if cutlass.const_expr(LATEW):
        gxw, _, _ = cute.arch.grid_dim()
        if bx == gxw - 1:
            cute.arch.griddepcontrol_wait()


@cute.jit
def dense_delta_zero_body(
    mGo: cute.Tensor,
    mO: cute.Tensor,
    mHm: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mDpos: cute.Tensor,
    mDpar: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    P: Int32,
    N,
    rb: Int32,
    p: Int32,
    hd: Int32,
    sgo_p,
    sgo_n,
    sgo_h,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    NSPLIT: Int32,
    NR,
    RECT: cutlass.Constexpr[bool],
    WANT_GEOM: cutlass.Constexpr[bool],
    DPOS_TAIL: cutlass.Constexpr[bool],
):
    lane = cute.arch.lane_idx()
    wi = cute.arch.warp_idx()
    i = rb * 4 + wi
    h = HL_ + hd
    NRk = N
    if cutlass.const_expr(RECT):
        NRk = NR
    if i < NRk and hd < HL_:
        p64 = Int64(p)
        row = p64 * Int64(NRk) + Int64(i)
        hm = ld(mHm, row * Int64(H_) + Int64(h))
        z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        z4.fill(0.0)
        if cutlass.const_expr(WANT_GEOM and DPOS_TAIL):
            if hm != Float32(0.0) and lane < 4:
                qheads = HL_ if cutlass.const_expr(RECT) else H_
                tail = Int64(P) * Int64(qheads) * Int64(NRk) * Int64(DH_)
                to = (
                    tail
                    + ((p64 * Int64(HL_) + Int64(hd)) * Int64(NRk) + Int64(i)) * Int64(4)
                    + Int64(lane)
                )
                st(mDqw, to, Float32(0.0))
        acc = Float32(0.0)
        if hm != Float32(0.0):
            off = (
                p64 * Int64(sgo_p)
                + Int64(i) * Int64(sgo_n)
                + Int64(h) * Int64(sgo_h)
                + Int64(4 * lane)
            )
            oo = (row * Int64(H_) + Int64(h)) * Int64(DH_) + Int64(4 * lane)
            g4 = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            cute.autovec_copy(
                cute.make_tensor(gptr(mGo, off, BFloat16, 8), cute.make_layout(4)), g4
            )
            cute.autovec_copy(cute.make_tensor(gptr(mO, oo, Float32, 16), cute.make_layout(4)), o4)
            acc = (
                Float32(g4[0]) * o4[0]
                + Float32(g4[1]) * o4[1]
                + (Float32(g4[2]) * o4[2] + Float32(g4[3]) * o4[3])
            ) * hm
            acc = cute.arch.warp_reduction_sum(acc)
            if cutlass.const_expr(RECT):
                qo = ((p64 * Int64(HL_) + Int64(hd)) * Int64(NR) + Int64(i)) * Int64(DH_) + Int64(
                    4 * lane
                )
            else:
                qo = ((p64 * Int64(H_) + Int64(h)) * Int64(N) + Int64(i)) * Int64(DH_) + Int64(
                    4 * lane
                )
            if cutlass.const_expr(not RECT):
                if N <= BK:
                    if lane == 0:
                        st(mDqw, qo, Float32(0.0))
                else:
                    cute.autovec_copy(
                        z4, cute.make_tensor(gptr(mDqw, qo, Float32, 16), cute.make_layout(4))
                    )
            else:
                cute.autovec_copy(
                    z4, cute.make_tensor(gptr(mDqw, qo, Float32, 16), cute.make_layout(4))
                )
        if lane == 0:
            if cutlass.const_expr(RECT):
                st(mDelta, (p64 * Int64(HL_) + Int64(hd)) * Int64(NR) + Int64(i), acc)
            else:
                st(mDelta, (p64 * Int64(H_) + Int64(h)) * Int64(N) + Int64(i), acc)
        if cutlass.const_expr(not RECT):
            if NSPLIT > 1:
                ko = ((p64 * Int64(HL_) + Int64(hd)) * Int64(N) + Int64(i)) * Int64(DH_) + Int64(
                    4 * lane
                )
                cute.autovec_copy(
                    z4, cute.make_tensor(gptr(mDkw, ko, Float32, 16), cute.make_layout(4))
                )
                cute.autovec_copy(
                    z4, cute.make_tensor(gptr(mDvw, ko, Float32, 16), cute.make_layout(4))
                )
            if hd == 0 and lane < 3:
                st(mDpos, row * Int64(3) + Int64(lane), Float32(0.0))
    if rb == 0 and p >= 0 and (hd == 0) and (wi == 0) and (lane < 3):
        st(mDpar, Int64(p) * Int64(6) + Int64(3 + lane), Float32(0.0))


@cute.jit
def dense_cast_body(
    mDqw: cute.Tensor,
    mHm: cute.Tensor,
    mDq: cute.Tensor,
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    mBm: cute.Tensor,
    T: Int32,
    NWT: Int32,
    TLM: Int32,
    scale: Float32,
    P: Int32,
    N,
    row0,
    sdq_p,
    sdq_h,
    sdq_n,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    NSPLIT: Int32,
    NR,
    RECT: cutlass.Constexpr[bool],
    WANT_GEOM: cutlass.Constexpr[bool],
    DPOS_TAIL: cutlass.Constexpr[bool],
    bx: Int32,
    p: Int32,
    tidx: Int32,
    EPI_NT: Int32,
    EPI_H: cutlass.Constexpr[int],
    EPI_HL: cutlass.Constexpr[int],
    EPI_SHIFT: cutlass.Constexpr[int],
):
    x = bx * EPI_NT + tidx
    NRk = N
    if cutlass.const_expr(RECT):
        NRk = NR
    total8 = EPI_HL * NRk * (DH_ // 8)
    if x < total8:
        c8 = x % (DH_ // 8) * 8
        r = x // (DH_ // 8)
        h = EPI_HL + r // NRk
        n = r - (h - EPI_HL) * NRk
        p64 = Int64(p)
        f8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        f8.fill(0.0)
        dq_store = True
        if ld(mHm, (p64 * Int64(NRk) + Int64(n)) * Int64(EPI_H) + Int64(h)) != Float32(0.0):
            if cutlass.const_expr(RECT):
                src = ((p64 * Int64(EPI_HL) + Int64(h - EPI_HL)) * Int64(NR) + Int64(n)) * Int64(
                    DH_
                ) + Int64(c8)
                cute.autovec_copy(
                    cute.make_tensor(gptr(mDqw, src, Float32, 16), cute.make_layout(8)), f8
                )
            else:
                src = ((p64 * Int64(EPI_H) + Int64(h)) * Int64(N) + Int64(n)) * Int64(DH_) + Int64(
                    c8
                )
                if N <= BK:
                    dq_store = ld(mDqw, src - Int64(c8)) == Float32(0.0)
                else:
                    cute.autovec_copy(
                        cute.make_tensor(gptr(mDqw, src, Float32, 16), cute.make_layout(8)), f8
                    )
        if dq_store:
            b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            b8.store((f8.load() * scale).to(BFloat16))
            dst = p64 * Int64(sdq_p) + Int64(h) * Int64(sdq_h) + Int64(n) * Int64(sdq_n) + Int64(c8)
            cute.autovec_copy(
                b8, cute.make_tensor(gptr(mDq, dst, BFloat16, 16), cute.make_layout(8))
            )
        if cutlass.const_expr(not RECT):
            if NSPLIT > 1:
                src2 = ((p64 * Int64(EPI_HL) + Int64(h - EPI_HL)) * Int64(N) + Int64(n)) * Int64(
                    DH_
                ) + Int64(c8)
                fk8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                fv8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                cute.autovec_copy(
                    cute.make_tensor(gptr(mDkw, src2, Float32, 16), cute.make_layout(8)), fk8
                )
                cute.autovec_copy(
                    cute.make_tensor(gptr(mDvw, src2, Float32, 16), cute.make_layout(8)), fv8
                )
                bk8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                bv8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                bk8.store(fk8.load().to(BFloat16))
                bv8.store(fv8.load().to(BFloat16))
                dko = (
                    p64 * Int64(sdk_p)
                    + Int64(h) * Int64(sdk_h)
                    + Int64(n) * Int64(sdk_n)
                    + Int64(c8)
                )
                dvo = (
                    p64 * Int64(sdv_p)
                    + Int64(h) * Int64(sdv_h)
                    + Int64(n) * Int64(sdv_n)
                    + Int64(c8)
                )
                cute.autovec_copy(
                    bk8, cute.make_tensor(gptr(mDk, dko, BFloat16, 16), cute.make_layout(8))
                )
                cute.autovec_copy(
                    bv8, cute.make_tensor(gptr(mDv, dvo, BFloat16, 16), cute.make_layout(8))
                )
            elif P == 1:
                thb_h = h - EPI_SHIFT
                dead = Int32(1) - (ld(mBm, p64 * Int64(2) * Int64(T) * Int64(NWT)) >> thb_h & 1)
                if TLM != 0:
                    NKTc = cute.ceil_div(N, BK)
                    if (
                        ld(
                            mBm,
                            Int64(P) * Int64(2) * Int64(T) * Int64(NWT)
                            + p64 * Int64(NKTc)
                            + Int64(n // BK),
                        )
                        == 0
                    ):
                        dead = Int32(1)
                if dead != 0:
                    z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    z8.fill(0.0)
                    dko = (
                        p64 * Int64(sdk_p)
                        + Int64(h) * Int64(sdk_h)
                        + Int64(n) * Int64(sdk_n)
                        + Int64(c8)
                    )
                    dvo = (
                        p64 * Int64(sdv_p)
                        + Int64(h) * Int64(sdv_h)
                        + Int64(n) * Int64(sdv_n)
                        + Int64(c8)
                    )
                    cute.autovec_copy(
                        z8, cute.make_tensor(gptr(mDk, dko, BFloat16, 16), cute.make_layout(8))
                    )
                    cute.autovec_copy(
                        z8, cute.make_tensor(gptr(mDv, dvo, BFloat16, 16), cute.make_layout(8))
                    )
    if x < N:
        p64 = Int64(p)
        atom = p64 * Int64(N) + Int64(x)
        dp = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        dp.fill(0.0)
        if cutlass.const_expr(WANT_GEOM and DPOS_TAIL):
            local = x
            in_rows = True
            if cutlass.const_expr(RECT):
                local = x - row0
                in_rows = x >= row0 and local < NR
            if in_rows:
                qheads = EPI_HL if cutlass.const_expr(RECT) else EPI_H
                tail = Int64(P) * Int64(qheads) * Int64(NRk) * Int64(DH_)
                hmrow = (p64 * Int64(NRk) + Int64(local)) * Int64(EPI_H) + Int64(EPI_HL)
                for hd in cutlass.range_constexpr(EPI_HL):
                    if ld(mHm, hmrow + Int64(hd)) != Float32(0.0):
                        off = tail + (
                            (p64 * Int64(EPI_HL) + Int64(hd)) * Int64(NRk) + Int64(local)
                        ) * Int64(4)
                        for cm in cutlass.range_constexpr(3):
                            dp[cm] = dp[cm] + ld(mDqw, off + Int64(cm))
        for cm in cutlass.range_constexpr(3):
            po = atom * Int64(3) + Int64(cm)
            st(mDposOut, po, ld(mDposAcc, po) + (ld(mDpos, po) + dp[cm]))


@cute.kernel
def k_cast_dense_dq(
    mDqw: cute.Tensor,
    mHm: cute.Tensor,
    mDq: cute.Tensor,
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    mBm: cute.Tensor,
    T: Int32,
    NWT: Int32,
    TLM: Int32,
    scale: Float32,
    P: Int32,
    N,
    row0,
    sdq_p,
    sdq_h,
    sdq_n,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    NSPLIT: Int32,
    NR,
    RECT: cutlass.Constexpr[bool],
    WANT_GEOM: cutlass.Constexpr[bool],
    DPOS_TAIL: cutlass.Constexpr[bool],
):
    cute.arch.griddepcontrol_wait()
    bx, p, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    dense_cast_body(
        mDqw,
        mHm,
        mDq,
        mDpos,
        mDposAcc,
        mDposOut,
        mBm,
        T,
        NWT,
        TLM,
        scale,
        P,
        N,
        row0,
        sdq_p,
        sdq_h,
        sdq_n,
        mDkw,
        mDvw,
        mDk,
        mDv,
        sdk_p,
        sdk_h,
        sdk_n,
        sdv_p,
        sdv_h,
        sdv_n,
        NSPLIT,
        NR,
        RECT,
        WANT_GEOM,
        DPOS_TAIL,
        bx,
        p,
        tidx,
        NTHR,
        H_,
        HL_,
        THB_SHIFT,
    )


import cutlass.utils.blackwell_helpers as sm100_utils  # noqa: E402
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05  # noqa: E402

BK = 128
RZ_BLOCKS = 0
BQ = 64
TM_S = 0
TM_DP = 64
TM_DQ = 128
TM_DV = 256
TM_DK = 384
NTA = 512
SBT = 80
NKB_SH = 3
KV_RS = DH_ + 4
WQ = 1
RM0 = NTA - BQ
DP0 = NTA - BQ * 5
_VH_SMEM_BYTES = {
    "k_prep": 0,
    "k_dense_delta_zero": 0,
    "k_cast_dense_dq": 0,
    "k_dattn": 2 * BK * DH_ * 2
    + 2 * BQ * DH_ * 2 * 2
    + 2 * BK * BQ * 2
    + BQ * DH_ * 4
    + 2 * BQ * 8 * 4
    + 2 * BQ * 4
    + 4 * BQ * 4 * 4
    + (NTA + 4) * 4
    + NTA // 32 * 4
    + 4 * 4
    + 4 * 4
    + 4 * 8
    + BK * 4 * 4
    + SBT * BQ * 4
    + SBT * BQ // 32 * 4
    + 8 * (BK >> NKB_SH) * 4
    + 2 * BQ * 4
    + BQ * 4,
}
_VH_SMEM_LIMIT = 232448
if not (all(b <= _VH_SMEM_LIMIT for b in _VH_SMEM_BYTES.values())):
    raise AssertionError(f"varhead: static smem over budget {_VH_SMEM_BYTES}")
if not (2 * BK * KV_RS * 4 <= 2 * BK * DH_ * 2 + 2 * BQ * DH_ * 2 * 2 + 2 * BK * BQ * 2):
    raise AssertionError("split-K staging must fit over the K / V / Q / dO / P / dS tiles")
if not (TM_DK + DH_ <= 512):
    raise AssertionError("varhead: k_dattn TMEM columns (head-independent)")


def smem_atom():
    return cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_ordered_layout((8, 64), order=(1, 0))
    )


@cute.jit
def load_rows_async(
    gmem_copy: cute.TiledCopy,
    gthr,
    mX: cute.Tensor,
    xb,
    rs: Int32,
    nrows: Int32,
    tXsX: cute.Tensor,
    tXcX: cute.Tensor,
    ROWS: cutlass.Constexpr[int],
):
    gX = cute.make_tensor(
        gptr(mX, xb, BFloat16, 16),
        cute.make_layout((ROWS, DH_), stride=(cute.assume(rs, divby=8), 1)),
    )
    tXgX = gthr.partition_S(gX)
    for mm in cutlass.range_constexpr(cute.size(tXsX.shape[1])):
        if tXcX[0, mm, 0][0] < nrows:
            cute.copy(gmem_copy, tXgX[None, mm, None], tXsX[None, mm, None])
        else:
            tXsX[None, mm, None].fill(0.0)


@cute.jit
def red8(v, lane: Int32):
    b4 = lane & 16 != 0
    w = []
    for k in cutlass.range_constexpr(4):
        snd = v[k] if b4 else v[k + 4]
        kp = v[k + 4] if b4 else v[k]
        w.append(kp + cute.arch.shuffle_sync_bfly(snd, 16))
    b3 = lane & 8 != 0
    x = []
    for k in cutlass.range_constexpr(2):
        snd = w[k] if b3 else w[k + 2]
        kp = w[k + 2] if b3 else w[k]
        x.append(kp + cute.arch.shuffle_sync_bfly(snd, 8))
    b2 = lane & 4 != 0
    snd = x[0] if b2 else x[1]
    kp = x[1] if b2 else x[0]
    y = kp + cute.arch.shuffle_sync_bfly(snd, 4)
    y = y + cute.arch.shuffle_sync_bfly(y, 2)
    y = y + cute.arch.shuffle_sync_bfly(y, 1)
    return y


@cute.jit
def dq_issue_g(
    mDqw: cute.Tensor,
    s_dq: cute.Tensor,
    s_dqrow: cute.Tensor,
    hb,
    tidx_: Int32,
    DBG: cutlass.Constexpr[int],
):
    tidx = tidx_ - 32 * WQ
    if tidx >= 0 and tidx < 32 and cutlass.const_expr(DBG & 1 == 0):
        g0 = s_dqrow[0]
        if g0 >= 0 and s_dqrow[BQ - 1] - g0 == BQ - 1:
            if tidx == 0:
                prims.cp_reduce_async_bulk_global_shared_cta(
                    gptr(mDqw, (hb + Int64(g0)) * Int64(DH_), Float32, 16),
                    s_dq.iterator,
                    BQ * DH_ * 4,
                    type=prims.CpReduceType.F32,
                )
        else:
            for hh in cutlass.range_constexpr(BQ // 32):
                r = tidx + 32 * hh
                g = s_dqrow[r]
                gp = Int32(-2)
                if tidx > 0:
                    gp = s_dqrow[r - 1]
                ci = Int32(0)
                if g >= 0 and gp >= 0 and (gp == g - 1):
                    ci = Int32(1)
                cmask = cute.arch.vote_ballot_sync(ci != 0)
                if g >= 0 and ci == 0:
                    rl = Int32(1)
                    if tidx < 31:
                        above = ~cmask & Int32(-2) << tidx
                        if above == 0:
                            rl = Int32(32) - tidx
                        else:
                            rl = cute.arch.popc((above & -above) - 1) - tidx
                    prims.cp_reduce_async_bulk_global_shared_cta(
                        gptr(mDqw, (hb + Int64(g)) * Int64(DH_), Float32, 16),
                        s_dq.iterator + r * DH_,
                        rl * (DH_ * 4),
                        type=prims.CpReduceType.F32,
                    )
        cute.arch.cp_async_bulk_commit_group()


@cute.jit
def dq_store_direct(
    mDq: cute.Tensor,
    mDqw: cute.Tensor,
    s_dq: cute.Tensor,
    s_dqrow: cute.Tensor,
    hb,
    dqb,
    sdq_n,
    scale: Float32,
    tidx: Int32,
    DBG: cutlass.Constexpr[int],
):
    if cutlass.const_expr(DBG & 1 == 0):
        for x in cutlass.range(tidx, BQ * (DH_ // 8), NTA):
            r = x // (DH_ // 8)
            c8 = (x % (DH_ // 8)) * 8
            g = s_dqrow[r]
            if g >= 0:
                f8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        gptr(s_dq, Int64(r * DH_ + c8), Float32, 16), cute.make_layout(8)
                    ),
                    f8,
                )
                b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                b8.store((f8.load() * scale).to(BFloat16))
                dst = dqb + Int64(g) * Int64(sdq_n) + Int64(c8)
                cute.autovec_copy(
                    b8, cute.make_tensor(gptr(mDq, dst, BFloat16, 16), cute.make_layout(8))
                )
                if c8 == 0:
                    st(mDqw, (hb + Int64(g)) * Int64(DH_), Float32(1.0))


@cute.jit
def load_chunk_gather(
    gmem_copy: cute.TiledCopy,
    gthr,
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    qb,
    gob,
    sq_n,
    sgo_n,
    s_rows: cute.Tensor,
    base: Int32,
    nr: Int32,
    tQs: cute.Tensor,
    tOs: cute.Tensor,
    tQc: cute.Tensor,
):
    rl = Int32(tQc[0, 0, 0][0])
    ix = base + rl
    if ix < nr:
        g = Int64(s_rows[ix]) - Int64(rl)
        gQ = cute.make_tensor(
            gptr(mQ, qb + g * Int64(sq_n), BFloat16, 16),
            cute.make_layout((BQ, DH_), stride=(cute.assume(sq_n, divby=8), 1)),
        )
        gO = cute.make_tensor(
            gptr(mGo, gob + g * Int64(sgo_n), BFloat16, 16),
            cute.make_layout((BQ, DH_), stride=(cute.assume(sgo_n, divby=8), 1)),
        )
        cute.copy(gmem_copy, gthr.partition_S(gQ), tQs)
        cute.copy(gmem_copy, gthr.partition_S(gO), tOs)
    else:
        tQs.fill(0.0)
        tOs.fill(0.0)


@cute.kernel
def k_dattn(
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
    mDqw: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mBox: cute.Tensor,
    mPdLb: cute.Tensor,
    mPdBand: cute.Tensor,
    mPdCnt: cute.Tensor,
    mDLb: cute.Tensor,
    mDBand: cute.Tensor,
    P: Int32,
    N,
    T: Int32,
    NWT: Int32,
    NKT: Int32,
    NKL: Int32,
    TLM: Int32,
    NSPLIT: Int32,
    NR,
    row0,
    scale: Float32,
    NRT,
    NCT,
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
    mma_s: cute.TiledMma,
    mma_kv: cute.TiledMma,
    mma_q: cute.TiledMma,
    gmem_copy: cute.TiledCopy,
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    DBG: cutlass.Constexpr[int] = 0,
    SBT_: cutlass.Constexpr[int] = 32,
    NKB_: cutlass.Constexpr[int] = 5,
    RECT: cutlass.Constexpr[bool] = False,
    DPOS_TAIL: cutlass.Constexpr[bool] = False,
    EARLYT: cutlass.Constexpr[bool] = False,
    XLATE: cutlass.Constexpr[bool] = False,
    PERIODIC: cutlass.Constexpr[bool] = False,
    PD_I32: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(XLATE):
        cute.arch.griddepcontrol_launch_dependents()
    else:
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(EARLYT):
            cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bx, hd, p = cute.arch.block_idx()
    if cutlass.const_expr(PERIODIC):
        hd, bx, p = cute.arch.block_idx()
    kt = bx % NKL
    sp = bx // NKL
    tl_ok = Int32(1)
    if cutlass.const_expr(RECT and not PERIODIC):
        tlb = (
            Int64(P) * Int64(2) * Int64(T) * Int64(NWT)
            + Int64(P) * Int64(NKT)
            + Int64(p) * Int64(NKT + 1)
        )
        tl_cnt = ld(mBm, tlb)
        kt = Int32(0)
        sp = Int32(0)
        tl_ok = Int32(0)
        if bx < tl_cnt:
            kt = ld(mBm, tlb + Int64(1) + Int64(bx))
            tl_ok = Int32(1)
    else:
        if cutlass.const_expr(not RECT) and TLM != 0:
            tlb = (
                Int64(P) * Int64(2) * Int64(T) * Int64(NWT)
                + Int64(P) * Int64(NKT)
                + Int64(p) * Int64(NKT + 1)
            )
            tl_cnt = ld(mBm, tlb)
            li = kt
            kt = Int32(0)
            tl_ok = Int32(0)
            if li < tl_cnt:
                kt = ld(mBm, tlb + Int64(1) + Int64(li))
                tl_ok = Int32(1)
    h = hd + HL_
    thb_h = h
    if cutlass.const_expr(THB_SHIFT != 0):
        thb_h = hd
    wi = cute.arch.warp_idx()
    lane = cute.arch.lane_idx()
    quad = wi % 4
    ch = wi // 4
    N64 = Int64(N)
    p64 = Int64(p)
    h64 = Int64(h)
    c0 = Int64(kt) * Int64(BK)
    clen = Int64(N) - c0
    if clen > BK:
        clen = Int64(BK)
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(
        BFloat16, cute.tile_to_shape(smem_atom(), (BK, DH_), (0, 1)), byte_alignment=1024
    )
    sV = smem.allocate_tensor(
        BFloat16, cute.tile_to_shape(smem_atom(), (BK, DH_), (0, 1)), byte_alignment=1024
    )
    sQ = smem.allocate_tensor(
        BFloat16, cute.tile_to_shape(smem_atom(), (BQ, DH_, 2), (0, 1, 2)), byte_alignment=1024
    )
    sdO = smem.allocate_tensor(
        BFloat16, cute.tile_to_shape(smem_atom(), (BQ, DH_, 2), (0, 1, 2)), byte_alignment=1024
    )
    sP = smem.allocate_tensor(BFloat16, cute.make_layout(BK * BQ), byte_alignment=1024)
    sdS = smem.allocate_tensor(BFloat16, cute.make_layout(BK * BQ), byte_alignment=1024)
    s_dq = smem.allocate_tensor(Float32, cute.make_layout(BQ * DH_), byte_alignment=16)
    s_rf = smem.allocate_tensor(Float32, cute.make_layout(2 * BQ * 8), byte_alignment=16)
    s_rsid = smem.allocate_tensor(Int32, cute.make_layout(2 * BQ), byte_alignment=16)
    s_rd = smem.allocate_tensor(
        Float32, cute.make_layout((4, BQ, 4), stride=(BQ * 4, 4, 1)), byte_alignment=16
    )
    s_items = smem.allocate_tensor(Int32, cute.make_layout(NTA + 4), byte_alignment=16)
    s_wcnt = smem.allocate_tensor(Int32, cute.make_layout(NTA // 32), byte_alignment=16)
    s_red = smem.allocate_tensor(Float32, cute.make_layout(4), byte_alignment=16)
    s_tm = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    s_mb = smem.allocate_tensor(Int64, cute.make_layout(4), byte_alignment=16)
    s_kp = smem.allocate_tensor(
        Float32, cute.make_layout((BK, 4), stride=(4, 1)), byte_alignment=16
    )
    s_rows = smem.allocate_tensor(Int32, cute.make_layout(SBT_ * BQ), byte_alignment=16)
    s_wc4 = smem.allocate_tensor(Int32, cute.make_layout(SBT_ * BQ // 32), byte_alignment=16)
    s_kb = smem.allocate_tensor(Float32, cute.make_layout(8 * (BK >> NKB_)), byte_alignment=16)
    s_rg = smem.allocate_tensor(Int32, cute.make_layout(2 * BQ), byte_alignment=16)
    s_dqrow = smem.allocate_tensor(Int32, cute.make_layout(BQ), byte_alignment=16)
    hany = ld(mBm, Int64(p) * Int64(2) * Int64(T) * Int64(NWT)) >> thb_h & 1
    if cutlass.const_expr(RECT and not PERIODIC):
        hany = (
            hany
            & ld(
                mBm, Int64(P) * Int64(2) * Int64(T) * Int64(NWT) + Int64(p) * Int64(NKT) + Int64(kt)
            )
            & tl_ok
        )
    else:
        hany = hany & tl_ok
    if hany == 0:
        if cutlass.const_expr(DBG & 16 == 0):
            if cutlass.const_expr(not RECT):
                if NSPLIT == 1 and P != 1:
                    dkz = Int64(p) * Int64(sdk_p) + Int64(h) * Int64(sdk_h)
                    dvz = Int64(p) * Int64(sdv_p) + Int64(h) * Int64(sdv_h)
                    for zt in cutlass.range(tidx, clen * (DH_ // 8), NTA):
                        zr = zt // (DH_ // 8)
                        zc = (zt - zr * (DH_ // 8)) * 8
                        z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        z8.fill(0.0)
                        cute.autovec_copy(
                            z8,
                            cute.make_tensor(
                                gptr(
                                    mDk,
                                    dkz + Int64(c0 + zr) * Int64(sdk_n) + Int64(zc),
                                    BFloat16,
                                    16,
                                ),
                                cute.make_layout(8),
                            ),
                        )
                        cute.autovec_copy(
                            z8,
                            cute.make_tensor(
                                gptr(
                                    mDv,
                                    dvz + Int64(c0 + zr) * Int64(sdv_n) + Int64(zc),
                                    BFloat16,
                                    16,
                                ),
                                cute.make_layout(8),
                            ),
                        )
    else:
        if wi == 0:
            cute.arch.alloc_tmem(512, s_tm.iterator)
        if tidx == 0:
            cute.arch.mbarrier_init(s_mb.iterator, 1)
            cute.arch.mbarrier_init(s_mb.iterator + 1, 1)
            cute.arch.mbarrier_init(s_mb.iterator + 2, 1)
        if tidx < 4:
            s_red[tidx] = Float32(0.0)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, s_tm.iterator)
        if wi == 0:
            cute.arch.relinquish_tmem_alloc_permit()
        la_s = sm100_utils.make_smem_layout_a(mma_s, (BK, BQ, DH_), BFloat16, 1)
        lb_s = sm100_utils.make_smem_layout_b(mma_s, (BK, BQ, DH_), BFloat16, 2)
        la_kv = sm100_utils.make_smem_layout_a(mma_kv, (BK, DH_, BQ), BFloat16, 1)
        lb_kv = sm100_utils.make_smem_layout_b(mma_kv, (BK, DH_, BQ), BFloat16, 2)
        la_q = sm100_utils.make_smem_layout_a(mma_q, (DH_, BQ, BK), BFloat16, 1)
        lb_q = sm100_utils.make_smem_layout_b(mma_q, (DH_, BQ, BK), BFloat16, 1)
        fA_K = mma_s.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(sK.iterator, la_s.inner, dtype=BFloat16), la_s.outer)
        )
        fA_V = mma_s.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(sV.iterator, la_s.inner, dtype=BFloat16), la_s.outer)
        )
        fB_Q = mma_s.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(sQ.iterator, lb_s.inner, dtype=BFloat16), lb_s.outer)
        )
        fB_dO = mma_s.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(sdO.iterator, lb_s.inner, dtype=BFloat16), lb_s.outer)
        )
        fA_P = mma_kv.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(sP.iterator, la_kv.inner, dtype=BFloat16), la_kv.outer)
        )
        fA_dS = mma_kv.make_fragment_A(
            cute.make_tensor(
                cute.recast_ptr(sdS.iterator, la_kv.inner, dtype=BFloat16), la_kv.outer
            )
        )
        fB_dOm = mma_kv.make_fragment_B(
            cute.make_tensor(
                cute.recast_ptr(sdO.iterator, lb_kv.inner, dtype=BFloat16), lb_kv.outer
            )
        )
        fB_Qm = mma_kv.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(sQ.iterator, lb_kv.inner, dtype=BFloat16), lb_kv.outer)
        )
        fA_Km = mma_q.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(sK.iterator, la_q.inner, dtype=BFloat16), la_q.outer)
        )
        fB_dSm = mma_q.make_fragment_B(
            cute.make_tensor(cute.recast_ptr(sdS.iterator, lb_q.inner, dtype=BFloat16), lb_q.outer)
        )
        accS_f = mma_s.make_fragment_C(mma_s.partition_shape_C((BK, BQ)))
        accKV_f = mma_kv.make_fragment_C(mma_kv.partition_shape_C((BK, DH_)))
        accQ_f = mma_q.make_fragment_C(mma_q.partition_shape_C((DH_, BQ)))
        tS = cute.make_tensor(tmem_ptr, accS_f.layout)
        tdP = cute.make_tensor(tmem_ptr + 64, accS_f.layout)
        tS1 = cute.make_tensor(tmem_ptr + 128, accS_f.layout)
        tdP1 = cute.make_tensor(tmem_ptr + 192, accS_f.layout)
        tdQ = cute.make_tensor(tmem_ptr, accQ_f.layout)
        tdQ1 = cute.make_tensor(tmem_ptr + 128, accQ_f.layout)
        tdV = cute.make_tensor(tmem_ptr + TM_DV, accKV_f.layout)
        tdK = cute.make_tensor(tmem_ptr + TM_DK, accKV_f.layout)
        ld32 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), Float32)
        epiS = ((cute.size(tS, mode=[0, 0]), cute.size(tS, mode=[0, 1]) // 4),)
        tldS = tcgen05.make_tmem_copy(ld32, cute.zipped_divide(tS, epiS)[None, 0])
        thr_ldS = tldS.get_slice(tidx % 128)
        tLS_c = thr_ldS.partition_D(
            cute.zipped_divide(
                mma_s.get_slice(0).partition_C(cute.make_identity_tensor((BK, BQ))), epiS
            )
        )[None, None, ch]
        _tLS_s = thr_ldS.partition_S(cute.zipped_divide(tS, epiS))[None, None, ch]
        _tLdP_s = thr_ldS.partition_S(cute.zipped_divide(tdP, epiS))[None, None, ch]
        if cutlass.const_expr(PERIODIC):
            ld8 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32)
            epiS8 = ((cute.size(tS, mode=[0, 0]), cute.size(tS, mode=[0, 1]) // 8),)
            tldS8 = tcgen05.make_tmem_copy(ld8, cute.zipped_divide(tS, epiS8)[None, 0])
            thr_ldS8 = tldS8.get_slice(tidx % 128)
            tLS8_c = thr_ldS8.partition_D(
                cute.zipped_divide(
                    mma_s.get_slice(0).partition_C(cute.make_identity_tensor((BK, BQ))), epiS8
                )
            )[None, None, 0]
        _tLS_s1 = thr_ldS.partition_S(cute.zipped_divide(tS1, epiS))[None, None, ch]
        _tLdP_s1 = thr_ldS.partition_S(cute.zipped_divide(tdP1, epiS))[None, None, ch]
        epiQ = ((cute.size(tdQ, mode=[0, 0]), cute.size(tdQ, mode=[0, 1]) // 4),)
        tldQ = tcgen05.make_tmem_copy(ld32, cute.zipped_divide(tdQ, epiQ)[None, 0])
        thr_ldQ = tldQ.get_slice(tidx % 128)
        tLQ_c = thr_ldQ.partition_D(
            cute.zipped_divide(
                mma_q.get_slice(0).partition_C(cute.make_identity_tensor((DH_, BQ))), epiQ
            )
        )[None, None, ch]
        _tLQ_s = thr_ldQ.partition_S(cute.zipped_divide(tdQ, epiQ))[None, None, ch]
        _tLQ_s1 = thr_ldQ.partition_S(cute.zipped_divide(tdQ1, epiQ))[None, None, ch]
        ld64 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), Float32)
        epiKV = ((cute.size(tdV, mode=[0, 0]), cute.size(tdV, mode=[0, 1]) // 2),)
        tldKV = tcgen05.make_tmem_copy(ld64, cute.zipped_divide(tdV, epiKV)[None, 0])
        thr_ldKV = tldKV.get_slice(tidx % 128)
        tLKV_c = thr_ldKV.partition_D(
            cute.zipped_divide(
                mma_kv.get_slice(0).partition_C(cute.make_identity_tensor((BK, DH_))), epiKV
            )
        )
        tLV_s = thr_ldKV.partition_S(cute.zipped_divide(tdV, epiKV))
        tLK_s = thr_ldKV.partition_S(cute.zipped_divide(tdK, epiKV))
        gthr = gmem_copy.get_slice(tidx)
        cK = cute.make_identity_tensor((BK, DH_))
        cQ = cute.make_identity_tensor((BQ, DH_))
        tKcK = gthr.partition_S(cK)
        tQcQ = gthr.partition_S(cQ)
        tKsK = gthr.partition_D(sK)
        tVsV = gthr.partition_D(sV)
        tQsQ = gthr.partition_D(sQ)
        tdOsdO = gthr.partition_D(sdO)
        qb = p64 * Int64(sq_p) + h64 * Int64(sq_h)
        kb = p64 * Int64(sk_p) + h64 * Int64(sk_h)
        vb = p64 * Int64(sv_p) + h64 * Int64(sv_h)
        gob = p64 * Int64(sgo_p) + h64 * Int64(sgo_h)
        dkb = p64 * Int64(sdk_p) + h64 * Int64(sdk_h)
        dvb = p64 * Int64(sdv_p) + h64 * Int64(sdv_h)
        if cutlass.const_expr(not DPOS_TAIL):
            load_rows_async(
                gmem_copy, gthr, mK, kb + Int64(c0) * Int64(sk_n), sk_n, clen, tKsK, tKcK, BK
            )
            load_rows_async(
                gmem_copy, gthr, mV, vb + Int64(c0) * Int64(sv_n), sv_n, clen, tVsV, tKcK, BK
            )
            cute.arch.cp_async_commit_group()
        hb = (p64 * Int64(H_) + h64) * N64
        hbw = hb
        NRk = N
        if cutlass.const_expr(RECT):
            hb = (p64 * Int64(H_) + h64) * Int64(NR)
            hbw = (p64 * Int64(HL_) + Int64(hd)) * Int64(NR)
            NRk = NR
        qheads = HL_ if cutlass.const_expr(RECT) else H_
        dpos_tail = Int64(P) * Int64(qheads) * Int64(NRk) * Int64(DH_) + (
            p64 * Int64(HL_) + Int64(hd)
        ) * Int64(NRk * 4)
        c1 = Float32(0.0)
        a1 = Float32(0.0)
        b1 = Float32(0.0)
        m1 = Float32(0.0)
        rc1 = Float32(0.0)
        l2rc1 = Float32(0.0)
        _rc1sq = Float32(0.0)
        c1sq = Float32(0.0)
        kmab = Float32(0.0)
        m1l2 = Float32(0.0)
        nm1l2 = Float32(0.0)
        a1m2 = Float32(0.0)
        ha2 = Float32(0.0)
        al2rc1 = Float32(0.0)
        b1m1 = Float32(0.0)
        l2rc1x2 = Float32(0.0)
        if cutlass.const_expr(not PERIODIC):
            c1 = ld(mPar, Int64(4))
            a1 = ld(mPar, Int64(5))
            b1 = ld(mPar, Int64(6))
            m1 = ld(mPar, Int64(7))
            rc1 = Float32(1.0) / c1
            l2rc1 = cute.math.log2(rc1, approx=False)
            _rc1sq = rc1 * rc1
            c1sq = c1 * c1
            kmab = m1 * b1 * a1
            m1l2 = m1 * Float32(LOG2E)
            nm1l2 = -m1l2
            a1m2 = a1 - Float32(2.0)
            ha2 = Float32(0.5) * a1m2
            al2rc1 = a1 * l2rc1
            b1m1 = b1 - Float32(1.0)
            l2rc1x2 = Float32(2.0) * l2rc1
        cm_dl = Float32(CM_DELTA)
        cm_rdl = Float32(1.0) / cm_dl
        dpt = Float32(0.0)
        jl = Int32(tLS_c[0][0])
        jg = c0 + jl
        pd_mc = Int32(0)
        pd_jok = False
        pd_rb = Int64(0)
        pd_jgc = Int64(0)
        PD_IT = Int32 if cutlass.const_expr(PD_I32) else Int64
        if cutlass.const_expr(PERIODIC):
            pd_mc = ld(mPdCnt, p64)
            if pd_mc > Int32(PD_KB):
                pd_mc = Int32(PD_KB)
            pd_jok = jg < N
            pd_rb = PD_IT(p) * PD_IT(NRT)
            pd_jgc = PD_IT(jg) if jg < N else PD_IT(N) - PD_IT(1)
        csid = Int32(-2)
        cpx = Float32(0.0)
        cpy = Float32(0.0)
        cpz = Float32(0.0)
        if cutlass.const_expr(not PERIODIC):
            if jg < N:
                rowc = p64 * N64 + Int64(jg)
                if ld(mAmask, rowc) != 0:
                    csid = ld(mSid, rowc)
                    if csid < 0:
                        csid = Int32(-2)
                cpx = ld(mPos, rowc * Int64(3))
                cpy = ld(mPos, rowc * Int64(3) + Int64(1))
                cpz = ld(mPos, rowc * Int64(3) + Int64(2))
        cdx = Float32(0.0)
        cdy = Float32(0.0)
        cdz = Float32(0.0)
        cdx2 = Float32(0.0)
        cdy2 = Float32(0.0)
        cdz2 = Float32(0.0)
        ncpx = -cpx
        ncpy = -cpy
        ncpz = -cpz
        dpa = Float32(0.0)
        dpb = Float32(0.0)
        dpc = Float32(0.0)
        kt0 = 2 * kt
        kt1 = 2 * kt + 1
        bmb0 = (p64 * Int64(2) + Int64(1)) * Int64(T) * Int64(NWT) + Int64(kt0) * Int64(NWT)
        bmb1 = (p64 * Int64(2) + Int64(1)) * Int64(T) * Int64(NWT) + Int64(kt1) * Int64(NWT)
        tbb = p64 * Int64(T)
        TQk = T
        thbb = tbb
        qbb = tbb
        if cutlass.const_expr(RECT):
            TQk = cute.ceil_div(NR, TILE)
            thbb = p64 * Int64(TQk)
            qbb = tbb + Int64(row0 // TILE)
        nwin = cute.ceil_div(TQk, NTA)
        klx = Float32(0.0)
        kly = Float32(0.0)
        klz = Float32(0.0)
        khx = Float32(0.0)
        khy = Float32(0.0)
        khz = Float32(0.0)
        cut2 = Float32(0.0)
        if cutlass.const_expr(not PERIODIC):
            kb0 = (tbb + Int64(kt0)) * Int64(8)
            klx = ld(mBox, kb0)
            kly = ld(mBox, kb0 + Int64(1))
            klz = ld(mBox, kb0 + Int64(2))
            khx = ld(mBox, kb0 + Int64(4))
            khy = ld(mBox, kb0 + Int64(5))
            khz = ld(mBox, kb0 + Int64(6))
            if kt1 < T:
                kb1 = (tbb + Int64(kt1)) * Int64(8)
                klx = cute.arch.fmin(klx, ld(mBox, kb1))
                kly = cute.arch.fmin(kly, ld(mBox, kb1 + Int64(1)))
                klz = cute.arch.fmin(klz, ld(mBox, kb1 + Int64(2)))
                khx = cute.arch.fmax(khx, ld(mBox, kb1 + Int64(4)))
                khy = cute.arch.fmax(khy, ld(mBox, kb1 + Int64(5)))
                khz = cute.arch.fmax(khz, ld(mBox, kb1 + Int64(6)))
            cut2 = c1 * c1 * Float32(1.0001)
        lmask_lt = ~(Int32(-1) << lane)
        nproc = Int32(0)
        kvl = Int32(0)
        if cutlass.const_expr(not DPOS_TAIL):
            kvl = Int32(1)
        kv_pend = Int32(0)
        ph_kv = Int32(0)
        ph_s = Int32(0)
        ph_o = Int32(0)
        buf = Int32(0)
        tb = Int32(0)
        dq_pend = Int32(0)
        if cutlass.const_expr(not PERIODIC):
            if tidx < BK:
                jg2 = c0 + tidx
                kpx = Float32(3e38)
                kpy = Float32(3e38)
                kpz = Float32(3e38)
                if jg2 < N:
                    rowk = p64 * N64 + Int64(jg2)
                    if cutlass.const_expr(not DPOS_TAIL):
                        kam_ = ld(mAmask, rowk)
                        ksd_ = ld(mSid, rowk)
                        kx_ = ld(mPos, rowk * Int64(3))
                        ky_ = ld(mPos, rowk * Int64(3) + Int64(1))
                        kz_ = ld(mPos, rowk * Int64(3) + Int64(2))
                        if kam_ != 0 and ksd_ >= 0:
                            kpx = kx_
                            kpy = ky_
                            kpz = kz_
                    else:
                        if ld(mAmask, rowk) != 0 and ld(mSid, rowk) >= 0:
                            kpx = ld(mPos, rowk * Int64(3))
                            kpy = ld(mPos, rowk * Int64(3) + Int64(1))
                            kpz = ld(mPos, rowk * Int64(3) + Int64(2))
                s_kp[tidx, 0] = kpx
                s_kp[tidx, 1] = kpy
                s_kp[tidx, 2] = kpz
            cute.arch.barrier()
            if wi < 4:
                kq_ = wi * 32 + lane
                lo3 = [s_kp[kq_, 0], s_kp[kq_, 1], s_kp[kq_, 2]]
                klive = lo3[0] < Float32(1e38)
                hi3 = [
                    lo3[0] if klive else Float32(-3e38),
                    lo3[1] if klive else Float32(-3e38),
                    lo3[2] if klive else Float32(-3e38),
                ]
                for o in cutlass.range_constexpr(NKB_):
                    for c3 in cutlass.range_constexpr(3):
                        lo3[c3] = cute.arch.fmin(
                            lo3[c3], cute.arch.shuffle_sync_bfly(lo3[c3], 1 << o)
                        )
                        hi3[c3] = cute.arch.fmax(
                            hi3[c3], cute.arch.shuffle_sync_bfly(hi3[c3], 1 << o)
                        )
                if lane & (1 << NKB_) - 1 == 0:
                    kbi = kq_ >> NKB_
                    for c3 in cutlass.range_constexpr(3):
                        s_kb[kbi * 8 + c3] = lo3[c3]
                        s_kb[kbi * 8 + 4 + c3] = hi3[c3]
            cute.arch.barrier()
        for win in cutlass.range(nwin):
            qtw = win * NTA + tidx
            fl = Int32(0)
            if qtw < TQk:
                if cutlass.const_expr(PERIODIC):
                    if ld(mThb, thbb + Int64(qtw)) >> thb_h & 1 != 0:
                        fl = Int32(1)
                else:
                    wordw = ld(mBm, bmb0 + Int64(qtw >> 5))
                    wordw1 = Int32(0)
                    if kt1 < T:
                        wordw1 = ld(mBm, bmb1 + Int64(qtw >> 5))
                    thw_ = Int32(0)
                    qlx = Float32(0.0)
                    qly = Float32(0.0)
                    qlz = Float32(0.0)
                    qhx = Float32(0.0)
                    qhy = Float32(0.0)
                    qhz = Float32(0.0)
                    qb8 = (qbb + Int64(qtw)) * Int64(8)
                    if cutlass.const_expr(not DPOS_TAIL):
                        thw_ = ld(mThb, thbb + Int64(qtw))
                        qlx = ld(mBox, qb8)
                        qly = ld(mBox, qb8 + Int64(1))
                        qlz = ld(mBox, qb8 + Int64(2))
                        qhx = ld(mBox, qb8 + Int64(4))
                        qhy = ld(mBox, qb8 + Int64(5))
                        qhz = ld(mBox, qb8 + Int64(6))
                    wordw = wordw | wordw1
                    if wordw >> (qtw & 31) & 1 != 0:
                        if cutlass.const_expr(DPOS_TAIL):
                            thw_ = ld(mThb, thbb + Int64(qtw))
                        if thw_ >> thb_h & 1 != 0:
                            if cutlass.const_expr(DPOS_TAIL):
                                qlx = ld(mBox, qb8)
                                qly = ld(mBox, qb8 + Int64(1))
                                qlz = ld(mBox, qb8 + Int64(2))
                                qhx = ld(mBox, qb8 + Int64(4))
                                qhy = ld(mBox, qb8 + Int64(5))
                                qhz = ld(mBox, qb8 + Int64(6))
                            gx = cute.arch.fmax(cute.arch.fmax(qlx - khx, klx - qhx), Float32(0.0))
                            gy = cute.arch.fmax(cute.arch.fmax(qly - khy, kly - qhy), Float32(0.0))
                            gz = cute.arch.fmax(cute.arch.fmax(qlz - khz, klz - qhz), Float32(0.0))
                            if gx * gx + gy * gy + gz * gz < cut2:
                                fk = Int32(0)
                                if cutlass.const_expr(DPOS_TAIL):
                                    for b4 in cutlass.range_constexpr(BK >> NKB_):
                                        ex = cute.arch.fmax(
                                            cute.arch.fmax(
                                                qlx - s_kb[b4 * 8 + 4], s_kb[b4 * 8] - qhx
                                            ),
                                            Float32(0.0),
                                        )
                                        ey = cute.arch.fmax(
                                            cute.arch.fmax(
                                                qly - s_kb[b4 * 8 + 5], s_kb[b4 * 8 + 1] - qhy
                                            ),
                                            Float32(0.0),
                                        )
                                        ez = cute.arch.fmax(
                                            cute.arch.fmax(
                                                qlz - s_kb[b4 * 8 + 6], s_kb[b4 * 8 + 2] - qhz
                                            ),
                                            Float32(0.0),
                                        )
                                        if ex * ex + ey * ey + ez * ez < cut2 and fk == 0:
                                            for ko in cutlass.range_constexpr(1 << NKB_):
                                                if fk == 0:
                                                    kk = (b4 << NKB_) + ko
                                                    kpx_ = s_kp[kk, 0]
                                                    kpy_ = s_kp[kk, 1]
                                                    kpz_ = s_kp[kk, 2]
                                                    epx = cute.arch.fmax(
                                                        cute.arch.fmax(qlx - kpx_, kpx_ - qhx),
                                                        Float32(0.0),
                                                    )
                                                    epy = cute.arch.fmax(
                                                        cute.arch.fmax(qly - kpy_, kpy_ - qhy),
                                                        Float32(0.0),
                                                    )
                                                    epz = cute.arch.fmax(
                                                        cute.arch.fmax(qlz - kpz_, kpz_ - qhz),
                                                        Float32(0.0),
                                                    )
                                                    if epx * epx + epy * epy + epz * epz < cut2:
                                                        fk = Int32(1)
                                else:
                                    kk = Int32(0)
                                    while kk < BK and fk == 0:
                                        kpx_ = s_kp[kk, 0]
                                        kpy_ = s_kp[kk, 1]
                                        kpz_ = s_kp[kk, 2]
                                        ex = cute.arch.fmax(
                                            cute.arch.fmax(qlx - kpx_, kpx_ - qhx), Float32(0.0)
                                        )
                                        ey = cute.arch.fmax(
                                            cute.arch.fmax(qly - kpy_, kpy_ - qhy), Float32(0.0)
                                        )
                                        ez = cute.arch.fmax(
                                            cute.arch.fmax(qlz - kpz_, kpz_ - qhz), Float32(0.0)
                                        )
                                        if ex * ex + ey * ey + ez * ez < cut2:
                                            fk = Int32(1)
                                        kk = kk + 1
                                fl = fk
            balw = cute.arch.vote_ballot_sync(fl != 0)
            if lane == 0:
                s_wcnt[wi] = cute.arch.popc(balw)
            cute.arch.barrier()
            woff = Int32(0)
            tot = Int32(0)
            for w in cutlass.range_constexpr(NTA // 32):
                cw = s_wcnt[w]
                woff = woff + (cw if w < wi else Int32(0))
                tot = tot + cw
            if fl != 0:
                s_items[woff + cute.arch.popc(balw & lmask_lt)] = Int32(qtw)
            if tidx == 0:
                s_items[tot] = Int32(T)
            cute.arch.barrier()
            nit = tot
            for sb0 in cutlass.range(0, nit, SBT_):
                gis = []
                gfls = []
                for kx in cutlass.range_constexpr(SBT_ * BQ // NTA):
                    li = kx * NTA + tidx
                    ti = sb0 + li // BQ
                    tv = ti < nit
                    gi = s_items[ti if tv else sb0] * BQ + li % BQ
                    gv = tv and gi < NRk
                    rowg = p64 * N64 + Int64(gi if gv else Int32(0))
                    hrowg = rowg
                    if cutlass.const_expr(RECT):
                        hrowg = p64 * Int64(NR) + Int64(gi if gv else Int32(0))
                        rowg = rowg + Int64(row0)
                    hm_ = ld(mHm, hrowg * Int64(H_) + h64)
                    if cutlass.const_expr(PERIODIC):
                        okg = gv and hm_ != Float32(0.0)
                        gfls.append(Int32(1) if okg else Int32(0))
                    else:
                        am_ = ld(mAmask, rowg)
                        sd_ = ld(mSid, rowg)
                        gpx = ld(mPos, rowg * Int64(3))
                        gpy = ld(mPos, rowg * Int64(3) + Int64(1))
                        gpz = ld(mPos, rowg * Int64(3) + Int64(2))
                        fb = Int32(0)
                        for b4 in cutlass.range_constexpr(BK >> NKB_):
                            ex = cute.arch.fmax(
                                cute.arch.fmax(s_kb[b4 * 8] - gpx, gpx - s_kb[b4 * 8 + 4]),
                                Float32(0.0),
                            )
                            ey = cute.arch.fmax(
                                cute.arch.fmax(s_kb[b4 * 8 + 1] - gpy, gpy - s_kb[b4 * 8 + 5]),
                                Float32(0.0),
                            )
                            ez = cute.arch.fmax(
                                cute.arch.fmax(s_kb[b4 * 8 + 2] - gpz, gpz - s_kb[b4 * 8 + 6]),
                                Float32(0.0),
                            )
                            fb = Int32(1) if ex * ex + ey * ey + ez * ez < cut2 else fb
                        okg = gv and am_ != 0 and (sd_ >= 0) and (hm_ != Float32(0.0))
                        gfls.append(fb if okg else Int32(0))
                    gis.append(gi)
                bals = []
                for kx in cutlass.range_constexpr(SBT_ * BQ // NTA):
                    balg = cute.arch.vote_ballot_sync(gfls[kx] != 0)
                    bals.append(balg)
                    if lane == 0:
                        s_wc4[kx * (NTA // 32) + wi] = cute.arch.popc(balg)
                cute.arch.barrier()
                nr = Int32(0)
                for kx in cutlass.range_constexpr(SBT_ * BQ // NTA):
                    woffg = Int32(0)
                    totg = Int32(0)
                    for w in cutlass.range_constexpr(NTA // 32):
                        cw = s_wc4[kx * (NTA // 32) + w]
                        woffg = woffg + (cw if w < wi else Int32(0))
                        totg = totg + cw
                    if gfls[kx] != 0:
                        s_rows[nr + woffg + cute.arch.popc(bals[kx] & lmask_lt)] = gis[kx]
                    nr = nr + totg
                cute.arch.barrier()
                nch = cute.ceil_div(nr, BQ)
                it0 = nch * sp // NSPLIT
                it1 = nch * (sp + 1) // NSPLIT
                rr = cute.make_rmem_tensor(cute.make_layout(5), Float32)
                rr.fill(0.0)
                ri = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                ri[0] = Int32(-1)
                ri[1] = Int32(-1)
                if it1 > it0:
                    if kvl == 0:
                        load_rows_async(
                            gmem_copy,
                            gthr,
                            mK,
                            kb + Int64(c0) * Int64(sk_n),
                            sk_n,
                            clen,
                            tKsK,
                            tKcK,
                            BK,
                        )
                        load_rows_async(
                            gmem_copy,
                            gthr,
                            mV,
                            vb + Int64(c0) * Int64(sv_n),
                            sv_n,
                            clen,
                            tVsV,
                            tKcK,
                            BK,
                        )
                        kvl = Int32(1)
                    load_chunk_gather(
                        gmem_copy,
                        gthr,
                        mQ,
                        mGo,
                        qb,
                        gob,
                        sq_n,
                        sgo_n,
                        s_rows,
                        it0 * BQ,
                        nr,
                        tQsQ[None, None, None, buf],
                        tdOsdO[None, None, None, buf],
                        tQcQ,
                    )
                    ix0 = it0 * BQ + (tidx - RM0)
                    if tidx >= RM0 and ix0 < nr:
                        i0 = s_rows[ix0]
                        row = p64 * N64 + Int64(i0)
                        prow = row
                        if cutlass.const_expr(RECT):
                            prow = row + Int64(row0)
                        rr[0] = ld(mLse, hb + Int64(i0))
                        rr[1] = ld(mDelta, hbw + Int64(i0))
                        if cutlass.const_expr(not PERIODIC):
                            rr[2] = ld(mPos, prow * Int64(3))
                            rr[3] = ld(mPos, prow * Int64(3) + Int64(1))
                            rr[4] = ld(mPos, prow * Int64(3) + Int64(2))
                            ri[0] = ld(mSid, prow)
                        ri[1] = i0
                cute.arch.cp_async_commit_group()
                if it1 > it0:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier()
                    if wi == 0 and cutlass.const_expr(DBG & 8 == 0):
                        tSw = cute.make_tensor(tmem_ptr + tb * 128, accS_f.layout)
                        tdPw = cute.make_tensor(tmem_ptr + (tb * 128 + 64), accS_f.layout)
                        for k in cutlass.range_constexpr(DH_ // 16):
                            mma_s.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                mma_s, tSw, fA_K[None, None, k, 0], fB_Q[None, None, k, buf], tSw
                            )
                        for k in cutlass.range_constexpr(DH_ // 16):
                            mma_s.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                mma_s, tdPw, fA_V[None, None, k, 0], fB_dO[None, None, k, buf], tdPw
                            )
                    if wi == 0:
                        with cute.arch.elect_one():
                            tcgen05.commit(s_mb.iterator)
                for it in cutlass.range(it0, it1):
                    hasn = it + 1 < it1
                    rfo = (it & 1) * (BQ * 8)
                    rso = (it & 1) * BQ
                    if tidx >= RM0:
                        tq = tidx - RM0
                        if cutlass.const_expr(PERIODIC):
                            s_rf[rfo + 4 * BQ + tq] = Float32(0.0) - rr[0] * Float32(LOG2E)
                        else:
                            s_rf[rfo + tq] = rr[2]
                            s_rf[rfo + BQ + tq] = rr[3]
                            s_rf[rfo + 2 * BQ + tq] = rr[4]
                            s_rf[rfo + 3 * BQ + tq] = ri[0].bitcast(Float32)
                            s_rf[rfo + 4 * BQ + tq] = m1l2 - rr[0] * Float32(LOG2E)
                        s_rf[rfo + 5 * BQ + tq] = rr[1]
                        if cutlass.const_expr(not PERIODIC):
                            s_rsid[rso + tq] = ri[0]
                        s_rg[rso + tq] = ri[1]
                    if kv_pend != 0:
                        cute.arch.mbarrier_wait(s_mb.iterator + 2, ph_kv)
                        ph_kv = ph_kv ^ 1
                        kv_pend = Int32(0)
                    rr.fill(0.0)
                    ri[0] = Int32(-1)
                    ri[1] = Int32(-1)
                    if hasn:
                        load_chunk_gather(
                            gmem_copy,
                            gthr,
                            mQ,
                            mGo,
                            qb,
                            gob,
                            sq_n,
                            sgo_n,
                            s_rows,
                            (it + 1) * BQ,
                            nr,
                            tQsQ[None, None, None, 1 - buf],
                            tdOsdO[None, None, None, 1 - buf],
                            tQcQ,
                        )
                        ix1 = (it + 1) * BQ + (tidx - RM0)
                        if tidx >= RM0 and ix1 < nr:
                            i1 = s_rows[ix1]
                            row1 = p64 * N64 + Int64(i1)
                            prow1 = row1
                            if cutlass.const_expr(RECT):
                                prow1 = row1 + Int64(row0)
                            rr[0] = ld(mLse, hb + Int64(i1))
                            rr[1] = ld(mDelta, hbw + Int64(i1))
                            if cutlass.const_expr(not PERIODIC):
                                rr[2] = ld(mPos, prow1 * Int64(3))
                                rr[3] = ld(mPos, prow1 * Int64(3) + Int64(1))
                                rr[4] = ld(mPos, prow1 * Int64(3) + Int64(2))
                                ri[0] = ld(mSid, prow1)
                            ri[1] = i1
                    cute.arch.cp_async_commit_group()
                    cute.arch.barrier()
                    if dq_pend != 0:
                        if cutlass.const_expr(not RECT):
                            if NKT == 1:
                                dq_store_direct(
                                    mDq,
                                    mDqw,
                                    s_dq,
                                    s_dqrow,
                                    hbw,
                                    p64 * Int64(sdq_p) + h64 * Int64(sdq_h),
                                    sdq_n,
                                    scale,
                                    tidx,
                                    DBG,
                                )
                            else:
                                dq_issue_g(mDqw, s_dq, s_dqrow, hbw, tidx, DBG)
                        else:
                            dq_issue_g(mDqw, s_dq, s_dqrow, hbw, tidx, DBG)
                        dq_pend = Int32(0)
                    cute.arch.mbarrier_wait(s_mb.iterator, ph_s)
                    ph_s = ph_s ^ 1
                    vS = cute.make_rmem_tensor(tLS_c.shape, Float32)
                    vdP = cute.make_rmem_tensor(tLS_c.shape, Float32)
                    tSr = cute.make_tensor(tmem_ptr + tb * 128, accS_f.layout)
                    tdPr = cute.make_tensor(tmem_ptr + (tb * 128 + 64), accS_f.layout)
                    if cutlass.const_expr(not PERIODIC):
                        cute.copy(
                            tldS,
                            thr_ldS.partition_S(cute.zipped_divide(tSr, epiS))[None, None, ch],
                            vS,
                        )
                        cute.copy(
                            tldS,
                            thr_ldS.partition_S(cute.zipped_divide(tdPr, epiS))[None, None, ch],
                            vdP,
                        )
                        cute.arch.fence_view_async_tmem_load()
                    nel = cute.size(vS)
                    for g in cutlass.range_constexpr(nel // 8):
                        if cutlass.const_expr(PERIODIC):
                            vS8 = cute.make_rmem_tensor(tLS8_c.shape, Float32)
                            vdP8 = cute.make_rmem_tensor(tLS8_c.shape, Float32)
                            cute.copy(
                                tldS8,
                                thr_ldS8.partition_S(cute.zipped_divide(tSr, epiS8))[
                                    None, None, 2 * ch + g
                                ],
                                vS8,
                            )
                            cute.copy(
                                tldS8,
                                thr_ldS8.partition_S(cute.zipped_divide(tdPr, epiS8))[
                                    None, None, 2 * ch + g
                                ],
                                vdP8,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            for e8 in cutlass.range_constexpr(8):
                                vS[g * 8 + e8] = vS8[e8]
                                vdP[g * 8 + e8] = vdP8[e8]
                        cg = Int32(tLS_c[g * 8][1])
                        if cutlass.const_expr(PERIODIC):
                            for sg in cutlass.range_constexpr(8 // PDSG):
                                c4 = cg + sg * PDSG
                                rg4 = cute.make_rmem_tensor(cute.make_layout(PDSG), Int32)
                                nl4 = cute.make_rmem_tensor(cute.make_layout(PDSG), Float32)
                                dl4 = cute.make_rmem_tensor(cute.make_layout(PDSG), Float32)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_rg, rso + c4, Int32, 4 * PDSG),
                                        cute.make_layout(PDSG),
                                    ),
                                    rg4,
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_rf, rfo + 4 * BQ + c4, Float32, 4 * PDSG),
                                        cute.make_layout(PDSG),
                                    ),
                                    nl4,
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_rf, rfo + 5 * BQ + c4, Float32, 4 * PDSG),
                                        cute.make_layout(PDSG),
                                    ),
                                    dl4,
                                )
                                f_of = cute.make_rmem_tensor(cute.make_layout(PDSG), PD_IT)
                                f_lb = cute.make_rmem_tensor(cute.make_layout(PDSG), Float32)
                                f_ap = cute.make_rmem_tensor(cute.make_layout(PDSG), Float32)
                                f_at = cute.make_rmem_tensor(cute.make_layout(PDSG), Float32)
                                f_lv = cute.make_rmem_tensor(cute.make_layout(PDSG), Int32)
                                f_l3 = cute.make_rmem_tensor(cute.make_layout(PDSG), Int32)
                                f_cp = cute.make_rmem_tensor(cute.make_layout(PDSG), Float32)
                                f_cx = cute.make_rmem_tensor(cute.make_layout(PDSG), Float32)
                                f_bq = []
                                for e4 in cutlass.range_constexpr(PDSG):
                                    igv = rg4[e4]
                                    of_ = (pd_rb + PD_IT(igv if igv >= 0 else Int32(0))) * PD_IT(
                                        NCT
                                    ) + pd_jgc
                                    f_of[e4] = of_
                                    f_lb[e4] = prims.load_ext(
                                        gptr32(mPdLb, of_, 4),
                                        dtype=Float32,
                                        cache_modifier=prims.LoadCacheModifier.CG,
                                    )
                                    bq = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                    bv8 = prims.load_ext(
                                        gptr32(mPdBand, of_ * PD_IT(2 * PD_KB), 32),
                                        dtype=Float32,
                                        count=8,
                                        cache_modifier=prims.LoadCacheModifier.CG,
                                    )
                                    for e8b in cutlass.range_constexpr(8):
                                        bq[e8b] = bv8[e8b]
                                    f_bq.append(bq)
                                cxa, cpa, cxb, cpb = cut_cap2(
                                    vS[g * 8 + sg * PDSG] * scale, vS[g * 8 + sg * PDSG + 1] * scale
                                )
                                f_cx[0], f_cp[0] = cxa, cpa
                                f_cx[1], f_cp[1] = cxb, cpb
                                for e4 in cutlass.range_constexpr(PDSG):
                                    e8 = sg * PDSG + e4
                                    okp = pd_jok and rg4[e4] >= 0
                                    cxe, _cpe = f_cx[e4], f_cp[e4]
                                    c2e = cxe * Float32(LOG2E)
                                    nle = nl4[e4]
                                    dde = vdP[g * 8 + e8] - dl4[e4]
                                    lbv = f_lb[e4]
                                    ec = cute.math.exp2(c2e + lbv + nle, approx=True, ftz=True)
                                    if okp and lbv > Float32(PD_LIVE):
                                        cute.arch.atomic_add(
                                            gptr32(mDLb, f_of[e4], 4), Float32(LN2) * dde * ec
                                        )
                                    ap, at, lvb, l3 = pd_quad2(
                                        mDBand,
                                        f_of[e4] * PD_IT(2 * PD_KB),
                                        f_bq[e4],
                                        c2e,
                                        cxe,
                                        dde,
                                        nle,
                                        ec,
                                        ec,
                                        okp,
                                    )
                                    f_ap[e4] = ap
                                    f_at[e4] = at
                                    f_lv[e4] = lvb | (
                                        Int32(1) if lbv > Float32(PD_LIVE) else Int32(0)
                                    )
                                    f_l3[e4] = l3 if okp else Int32(0)
                                pq = Int32(1)
                                pmore = Int32(0)
                                if pd_mc > 4:
                                    if cute.arch.vote_any_sync(pd_or(f_l3, PDSG) != 0):
                                        pmore = Int32(1)
                                while pmore != 0:
                                    anyl = Int32(0)
                                    f_bqn = []
                                    f_bon = cute.make_rmem_tensor(cute.make_layout(PDSG), PD_IT)
                                    for e4 in cutlass.range_constexpr(PDSG):
                                        bqx = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                        bqx.fill(0.0)
                                        bo_ = f_of[e4] * PD_IT(2 * PD_KB) + PD_IT(8) * PD_IT(pq)
                                        f_bon[e4] = bo_
                                        if f_l3[e4] != 0:
                                            bv8x = prims.load_ext(
                                                gptr32(mPdBand, bo_, 32),
                                                dtype=Float32,
                                                count=8,
                                                cache_modifier=prims.LoadCacheModifier.CG,
                                            )
                                            for e8b in cutlass.range_constexpr(8):
                                                bqx[e8b] = bv8x[e8b]
                                        f_bqn.append(bqx)
                                    for e4 in cutlass.range_constexpr(PDSG):
                                        if f_l3[e4] != 0:
                                            e8 = sg * PDSG + e4
                                            cxe = f_cx[e4]
                                            ap1, at1, lv1, l3n = pd_quad2(
                                                mDBand,
                                                f_bon[e4],
                                                f_bqn[e4],
                                                cxe * Float32(LOG2E),
                                                cxe,
                                                vdP[g * 8 + e8] - dl4[e4],
                                                nl4[e4],
                                                f_ap[e4],
                                                f_at[e4],
                                                True,
                                            )
                                            f_ap[e4] = ap1
                                            f_at[e4] = at1
                                            f_l3[e4] = l3n
                                            if l3n != 0:
                                                anyl = Int32(1)
                                    pq = pq + 1
                                    pmore = Int32(0)
                                    if pq * 4 < pd_mc:
                                        if cute.arch.vote_any_sync(anyl != 0):
                                            pmore = Int32(1)
                                for e4 in cutlass.range_constexpr(PDSG):
                                    e8 = sg * PDSG + e4
                                    dsv = (vdP[g * 8 + e8] - dl4[e4]) * f_at[e4] * f_cp[e4]
                                    hv = cute.math.exp2(
                                        Float32(HARD * LOG2E) + nl4[e4], approx=True, ftz=True
                                    )
                                    pv = f_ap[e4] if f_lv[e4] != 0 else hv
                                    okp = pd_jok and rg4[e4] >= 0
                                    vS[g * 8 + e8] = pv if okp else Float32(0.0)
                                    vdP[g * 8 + e8] = dsv if okp else Float32(0.0)
                        else:
                            act = Int32(0)
                            rxs = []
                            rys = []
                            rzs = []
                            for e8 in cutlass.range_constexpr(8):
                                rxs.append(Float32(0.0))
                                rys.append(Float32(0.0))
                                rzs.append(Float32(0.0))
                            gx8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            gy8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            gz8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            gs8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            for m4 in cutlass.range_constexpr(2):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_rf, rfo + cg + 4 * m4, Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(gx8.iterator + 4 * m4, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_rf, rfo + BQ + cg + 4 * m4, Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(gy8.iterator + 4 * m4, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_rf, rfo + 2 * BQ + cg + 4 * m4, Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(gz8.iterator + 4 * m4, cute.make_layout(4)),
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        gptr(s_rf, rfo + 3 * BQ + cg + 4 * m4, Float32, 16),
                                        cute.make_layout(4),
                                    ),
                                    cute.make_tensor(gs8.iterator + 4 * m4, cute.make_layout(4)),
                                )
                            for m2 in cutlass.range_constexpr(4):
                                eA = g * 8 + 2 * m2
                                eB = eA + 1
                                cA = cg + 2 * m2
                                gs = (gs8[2 * m2], gs8[2 * m2 + 1])
                                ex2 = cute.arch.add_packed_f32x2(
                                    (gx8[2 * m2], gx8[2 * m2 + 1]), (ncpx, ncpx)
                                )
                                ey2 = cute.arch.add_packed_f32x2(
                                    (gy8[2 * m2], gy8[2 * m2 + 1]), (ncpy, ncpy)
                                )
                                ez2 = cute.arch.add_packed_f32x2(
                                    (gz8[2 * m2], gz8[2 * m2 + 1]), (ncpz, ncpz)
                                )
                                e22 = cute.arch.fma_packed_f32x2(
                                    ez2,
                                    ez2,
                                    cute.arch.fma_packed_f32x2(
                                        ey2, ey2, cute.arch.mul_packed_f32x2(ex2, ex2)
                                    ),
                                )
                                okA2 = gs[0].bitcast(Int32) == csid and e22[0] < c1sq
                                okB2 = gs[1].bitcast(Int32) == csid and e22[1] < c1sq
                                pair_act = cute.arch.vote_any_sync(okA2 or okB2)
                                if pair_act:
                                    act = Int32(1)
                                    gl = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                    gd = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(s_rf, rfo + 4 * BQ + cA, Float32, 8),
                                            cute.make_layout(2),
                                        ),
                                        gl,
                                    )
                                    cute.autovec_copy(
                                        cute.make_tensor(
                                            gptr(s_rf, rfo + 5 * BQ + cA, Float32, 8),
                                            cute.make_layout(2),
                                        ),
                                        gd,
                                    )
                                    plA = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                    plB = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                    plA[0] = gl[0]
                                    plB[0] = gl[1]
                                    plA[1] = gd[0]
                                    plB[1] = gd[1]
                                    d2A = e22[0]
                                    d2B = e22[1]
                                    dl2 = cute.arch.add_packed_f32x2(
                                        (d2A, d2B), (Float32(1e-30), Float32(1e-30))
                                    )
                                    if cutlass.const_expr(WANT_GEOM and (not WANT_PARAMS)):
                                        zA = d2A > Float32(1e-12)
                                        zB = d2B > Float32(1e-12)
                                        lgA = cute.math.log2(dl2[0], approx=True, ftz=True)
                                        lgB = cute.math.log2(dl2[1], approx=True, ftz=True)
                                        l2x2 = (lgA, lgB)
                                        ua2 = cute.arch.fma_packed_f32x2(
                                            (ha2, ha2), (lgA, lgB), (al2rc1, al2rc1)
                                        )
                                        uA = cute.math.exp2(ua2[0], approx=True, ftz=True)
                                        uB = cute.math.exp2(ua2[1], approx=True, ftz=True)
                                        t2 = cute.arch.mul_packed_f32x2((uA, uB), (d2A, d2B))
                                        tA = t2[0]
                                        tB = t2[1]
                                    else:
                                        zA = d2A > Float32(1e-12)
                                        zB = d2B > Float32(1e-12)
                                        lgA = cute.math.log2(
                                            d2A if zA else Float32(1.0), approx=True, ftz=True
                                        )
                                        lgB = cute.math.log2(
                                            d2B if zB else Float32(1.0), approx=True, ftz=True
                                        )
                                        l2x2 = cute.arch.fma_packed_f32x2(
                                            (Float32(0.5), Float32(0.5)), (lgA, lgB), (l2rc1, l2rc1)
                                        )
                                        uA = Float32(0.0)
                                        uB = Float32(0.0)
                                        tA = Float32(0.0)
                                        tB = Float32(0.0)
                                        if cutlass.const_expr(WANT_GEOM):
                                            ua2 = cute.arch.fma_packed_f32x2(
                                                (a1m2, a1m2), l2x2, (l2rc1x2, l2rc1x2)
                                            )
                                            uA = cute.math.exp2(ua2[0], approx=True, ftz=True)
                                            uB = cute.math.exp2(ua2[1], approx=True, ftz=True)
                                            uA = uA if zA else Float32(0.0)
                                            uB = uB if zB else Float32(0.0)
                                            t2 = cute.arch.mul_packed_f32x2((uA, uB), (d2A, d2B))
                                            tA = t2[0]
                                            tB = t2[1]
                                        else:
                                            ea2 = cute.arch.mul_packed_f32x2((a1, a1), l2x2)
                                            tA = (
                                                cute.math.exp2(ea2[0], approx=True, ftz=True)
                                                if zA
                                                else Float32(0.0)
                                            )
                                            tB = (
                                                cute.math.exp2(ea2[1], approx=True, ftz=True)
                                                if zB
                                                else Float32(0.0)
                                            )
                                    in2 = cute.arch.fma_packed_f32x2(
                                        (Float32(-1.0), Float32(-1.0)),
                                        (tA, tB),
                                        (Float32(1.0), Float32(1.0)),
                                    )
                                    inA = cute.arch.fmax(in2[0], Float32(0.0))
                                    inB = cute.arch.fmax(in2[1], Float32(0.0))
                                    liA = cute.math.log2(inA, approx=True, ftz=True)
                                    liB = cute.math.log2(inB, approx=True, ftz=True)
                                    ip2 = cute.arch.mul_packed_f32x2((b1m1, b1m1), (liA, liB))
                                    ipA = cute.math.exp2(ip2[0], approx=True, ftz=True)
                                    ipB = cute.math.exp2(ip2[1], approx=True, ftz=True)
                                    env2 = cute.arch.mul_packed_f32x2((ipA, ipB), (inA, inB))
                                    q2 = cute.arch.fma_packed_f32x2(
                                        (nm1l2, nm1l2), env2, (plA[0], plB[0])
                                    )
                                    cz2, cf2, cg2, cp2 = cm_dense_pair2(
                                        vS[eA], vS[eB], dl2, d2A, d2B, scale, c1, cm_rdl
                                    )
                                    ar2 = cute.arch.add_packed_f32x2(cz2, q2)
                                    peA = cute.math.exp2(ar2[0], approx=True, ftz=True)
                                    peB = cute.math.exp2(ar2[1], approx=True, ftz=True)
                                    pvA = peA if okA2 else Float32(0.0)
                                    pvB = peB if okB2 else Float32(0.0)
                                    dd2 = cute.arch.fma_packed_f32x2(
                                        (Float32(-1.0), Float32(-1.0)),
                                        (plA[1], plB[1]),
                                        (vdP[eA], vdP[eB]),
                                    )
                                    ds2 = cute.arch.mul_packed_f32x2((pvA, pvB), dd2)
                                    vS[eA] = pvA
                                    vS[eB] = pvB
                                    fd2 = cute.arch.mul_packed_f32x2(ds2, cf2)
                                    vdP[eA] = fd2[0]
                                    vdP[eB] = fd2[1]
                                    if cutlass.const_expr(WANT_PARAMS):
                                        tim2 = cute.arch.mul_packed_f32x2((tA, tB), (ipA, ipB))
                                        dpa = dpa + ds2[0] * tim2[0]
                                        dpa = dpa + ds2[1] * tim2[1]
                                        dpb = dpb + ds2[0] * (tim2[0] * l2x2[0])
                                        dpb = dpb + ds2[1] * (tim2[1] * l2x2[1])
                                        dpc = dpc + ds2[0] * (
                                            env2[0] * (liA if inA > Float32(0.0) else Float32(0.0))
                                        )
                                        dpc = dpc + ds2[1] * (
                                            env2[1] * (liB if inB > Float32(0.0) else Float32(0.0))
                                        )
                                        dpt = dpt + ds2[0] * cp2[0]
                                        dpt = dpt + ds2[1] * cp2[1]
                                    if cutlass.const_expr(WANT_GEOM):
                                        kg2 = cute.arch.fma_packed_f32x2(
                                            (kmab, kmab),
                                            cute.arch.mul_packed_f32x2((uA, uB), (ipA, ipB)),
                                            cg2,
                                        )
                                        kr2 = cute.arch.mul_packed_f32x2(ds2, kg2)
                                        kcA = kr2[0]
                                        kcB = kr2[1]
                                        rx2 = cute.arch.mul_packed_f32x2((kcA, kcB), ex2)
                                        ry2 = cute.arch.mul_packed_f32x2((kcA, kcB), ey2)
                                        rz2 = cute.arch.mul_packed_f32x2((kcA, kcB), ez2)
                                        rxs[2 * m2] = rx2[0]
                                        rxs[2 * m2 + 1] = rx2[1]
                                        rys[2 * m2] = ry2[0]
                                        rys[2 * m2 + 1] = ry2[1]
                                        rzs[2 * m2] = rz2[0]
                                        rzs[2 * m2 + 1] = rz2[1]
                                        cxp = cute.arch.fma_packed_f32x2(
                                            (Float32(-1.0), Float32(-1.0)), rx2, (cdx, cdx2)
                                        )
                                        cyp = cute.arch.fma_packed_f32x2(
                                            (Float32(-1.0), Float32(-1.0)), ry2, (cdy, cdy2)
                                        )
                                        czp = cute.arch.fma_packed_f32x2(
                                            (Float32(-1.0), Float32(-1.0)), rz2, (cdz, cdz2)
                                        )
                                        cdx = cxp[0]
                                        cdx2 = cxp[1]
                                        cdy = cyp[0]
                                        cdy2 = cyp[1]
                                        cdz = czp[0]
                                        cdz2 = czp[1]
                                else:
                                    vS[eA] = Float32(0.0)
                                    vS[eB] = Float32(0.0)
                                    vdP[eA] = Float32(0.0)
                                    vdP[eB] = Float32(0.0)
                            if cutlass.const_expr(WANT_GEOM):
                                sx = Float32(0.0)
                                sy = Float32(0.0)
                                sz = Float32(0.0)
                                if act and cutlass.const_expr(DBG & 4 == 0):
                                    sx = red8(rxs, lane)
                                    sy = red8(rys, lane)
                                    sz = red8(rzs, lane)
                                if lane & 3 == 0:
                                    cw_ = cg + (lane >> 2 & 7)
                                    s_rd[quad, cw_, 0] = sx
                                    s_rd[quad, cw_, 1] = sy
                                    s_rd[quad, cw_, 2] = sz
                        soff = jl * BQ + ((cg >> 3 ^ jl & 7) << 3)
                        fp8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        fd8 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        for e8 in cutlass.range_constexpr(8):
                            fp8[e8] = vS[g * 8 + e8]
                            fd8[e8] = vdP[g * 8 + e8]
                        bp = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        bd = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        bp.store(fp8.load().to(BFloat16))
                        bd.store(fd8.load().to(BFloat16))
                        cute.autovec_copy(
                            bp, cute.make_tensor(gptr(sP, soff, BFloat16, 16), cute.make_layout(8))
                        )
                        cute.autovec_copy(
                            bd, cute.make_tensor(gptr(sdS, soff, BFloat16, 16), cute.make_layout(8))
                        )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.fence_view_async_shared()
                    if tidx >= 32 * WQ and tidx < 32 * WQ + 32:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier()
                    if wi == 0 and cutlass.const_expr(DBG & 8 == 0 and DBG & 32 == 0):
                        tdQw = cute.make_tensor(tmem_ptr + tb * 128, accQ_f.layout)
                        for k in cutlass.range_constexpr(BK // 16):
                            mma_q.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                mma_q, tdQw, fA_Km[None, None, k, 0], fB_dSm[None, None, k, 0], tdQw
                            )
                    if wi == 0 and cutlass.const_expr(DBG & 32 == 0):
                        with cute.arch.elect_one():
                            tcgen05.commit(s_mb.iterator + 1)
                    if wi == 0 and cutlass.const_expr(DBG & 8 == 0):
                        for k in cutlass.range_constexpr(BQ // 16):
                            if cutlass.const_expr(k == 0):
                                mma_kv.set(tcgen05.Field.ACCUMULATE, nproc > 0)
                            else:
                                mma_kv.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                mma_kv, tdV, fA_P[None, None, k, 0], fB_dOm[None, None, k, buf], tdV
                            )
                        for k in cutlass.range_constexpr(BQ // 16):
                            if cutlass.const_expr(k == 0):
                                mma_kv.set(tcgen05.Field.ACCUMULATE, nproc > 0)
                            else:
                                mma_kv.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                mma_kv, tdK, fA_dS[None, None, k, 0], fB_Qm[None, None, k, buf], tdK
                            )
                    if cutlass.const_expr(DBG & 32 == 0):
                        if wi == 0:
                            with cute.arch.elect_one():
                                tcgen05.commit(s_mb.iterator + 2)
                        kv_pend = Int32(1)
                    if hasn:
                        if wi == 0 and cutlass.const_expr(DBG & 8 == 0):
                            tSn = cute.make_tensor(tmem_ptr + (1 - tb) * 128, accS_f.layout)
                            tdPn = cute.make_tensor(tmem_ptr + ((1 - tb) * 128 + 64), accS_f.layout)
                            for k in cutlass.range_constexpr(DH_ // 16):
                                mma_s.set(tcgen05.Field.ACCUMULATE, k != 0)
                                cute.gemm(
                                    mma_s,
                                    tSn,
                                    fA_K[None, None, k, 0],
                                    fB_Q[None, None, k, 1 - buf],
                                    tSn,
                                )
                            for k in cutlass.range_constexpr(DH_ // 16):
                                mma_s.set(tcgen05.Field.ACCUMULATE, k != 0)
                                cute.gemm(
                                    mma_s,
                                    tdPn,
                                    fA_V[None, None, k, 0],
                                    fB_dO[None, None, k, 1 - buf],
                                    tdPn,
                                )
                        if wi == 0:
                            with cute.arch.elect_one():
                                tcgen05.commit(s_mb.iterator)
                    nproc = nproc + 1
                    if cutlass.const_expr(WANT_GEOM):
                        if cutlass.const_expr(DPOS_TAIL):
                            if tidx >= DP0 and tidx < DP0 + BQ:
                                qr = tidx - DP0
                                dp4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                                for cm in cutlass.range_constexpr(3):
                                    dp4[cm] = (
                                        s_rd[0, qr, cm]
                                        + s_rd[1, qr, cm]
                                        + (s_rd[2, qr, cm] + s_rd[3, qr, cm])
                                    )
                                dp4[3] = Float32(0.0)
                                if s_rsid[rso + qr] >= 0 and (
                                    dp4[0] != Float32(0.0)
                                    or dp4[1] != Float32(0.0)
                                    or dp4[2] != Float32(0.0)
                                ):
                                    cute.arch.atomic_add(
                                        gptr(
                                            mDqw, dpos_tail + Int64(s_rg[rso + qr] * 4), Float32, 16
                                        ),
                                        dp4.load(),
                                    )
                        elif tidx >= DP0 and tidx < DP0 + BQ:
                            qr = tidx - DP0
                            sx = s_rd[0, qr, 0] + s_rd[1, qr, 0] + (s_rd[2, qr, 0] + s_rd[3, qr, 0])
                            sy = s_rd[0, qr, 1] + s_rd[1, qr, 1] + (s_rd[2, qr, 1] + s_rd[3, qr, 1])
                            sz = s_rd[0, qr, 2] + s_rd[1, qr, 2] + (s_rd[2, qr, 2] + s_rd[3, qr, 2])
                            if s_rsid[rso + qr] >= 0 and (
                                sx != Float32(0.0) or sy != Float32(0.0) or sz != Float32(0.0)
                            ):
                                dprow = p64 * N64 + Int64(s_rg[rso + qr])
                                if cutlass.const_expr(RECT):
                                    dprow = dprow + Int64(row0)
                                atomic_add3(mDpos, dprow * Int64(3), sx, sy, sz)
                    cute.arch.mbarrier_wait(s_mb.iterator + 1, ph_o)
                    ph_o = ph_o ^ 1
                    vq = cute.make_rmem_tensor(tLQ_c.shape, Float32)
                    tdQr = cute.make_tensor(tmem_ptr + tb * 128, accQ_f.layout)
                    cute.copy(
                        tldQ,
                        thr_ldQ.partition_S(cute.zipped_divide(tdQr, epiQ))[None, None, ch],
                        vq,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    for e in cutlass.range_constexpr(cute.size(vq)):
                        s_dq[Int32(tLQ_c[e][1]) * DH_ + Int32(tLQ_c[e][0])] = vq[e]
                    cute.arch.fence_view_async_shared()
                    if tidx < BQ:
                        s_dqrow[tidx] = s_rg[rso + tidx]
                    dq_pend = Int32(1)
                    buf = 1 - buf
                    tb = 1 - tb
        cute.arch.barrier()
        if dq_pend != 0:
            if cutlass.const_expr(not RECT):
                if NKT == 1:
                    dq_store_direct(
                        mDq,
                        mDqw,
                        s_dq,
                        s_dqrow,
                        hbw,
                        p64 * Int64(sdq_p) + h64 * Int64(sdq_h),
                        sdq_n,
                        scale,
                        tidx,
                        DBG,
                    )
                else:
                    dq_issue_g(mDqw, s_dq, s_dqrow, hbw, tidx, DBG)
            else:
                dq_issue_g(mDqw, s_dq, s_dqrow, hbw, tidx, DBG)
        cute.arch.cp_async_wait_group(0)
        if tidx >= 32 * WQ and tidx < 32 * WQ + 32:
            cute.arch.cp_async_bulk_wait_group(0)
        if kv_pend != 0:
            cute.arch.mbarrier_wait(s_mb.iterator + 2, ph_kv)
        isk = wi // 4 & 1 != 0
        half = wi // 8
        if True:
            vt = cute.make_rmem_tensor(tLKV_c[None, None, half].shape, Float32)
            if nproc > 0:
                if isk:
                    cute.copy(tldKV, tLK_s[None, None, half], vt)
                else:
                    cute.copy(tldKV, tLV_s[None, None, half], vt)
                cute.arch.fence_view_async_tmem_load()
            else:
                vt.fill(0.0)
            key = Int32(tLKV_c[None, None, half][0][0])
            if NSPLIT > 1:
                if key < clen and nproc > 0 and cutlass.const_expr(DBG & 16 == 0):
                    srow = (Int32(BK) if isk else Int32(0)) + key
                    for u in cutlass.range_constexpr(cute.size(vt) // 4):
                        dcol = Int32(tLKV_c[None, None, half][4 * u][1])
                        f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for e4 in cutlass.range_constexpr(4):
                            f4[e4] = vt[4 * u + e4] * (scale if isk else Float32(1.0))
                        cute.autovec_copy(
                            f4,
                            cute.make_tensor(
                                gptr(sK, Int64(srow * KV_RS + dcol), Float32, 16),
                                cute.make_layout(4),
                            ),
                        )
            elif key < clen and cutlass.const_expr(DBG & 16 == 0):
                for u in cutlass.range_constexpr(cute.size(vt) // 8):
                    dcol = Int32(tLKV_c[None, None, half][8 * u][1])
                    b8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    if isk:
                        for e8 in cutlass.range_constexpr(8):
                            b8[e8] = BFloat16(vt[8 * u + e8] * scale)
                        cute.autovec_copy(
                            b8,
                            cute.make_tensor(
                                gptr(
                                    mDk,
                                    dkb + Int64(c0 + key) * Int64(sdk_n) + Int64(dcol),
                                    BFloat16,
                                    16,
                                ),
                                cute.make_layout(8),
                            ),
                        )
                    else:
                        for e8 in cutlass.range_constexpr(8):
                            b8[e8] = BFloat16(vt[8 * u + e8])
                        cute.autovec_copy(
                            b8,
                            cute.make_tensor(
                                gptr(
                                    mDv,
                                    dvb + Int64(c0 + key) * Int64(sdv_n) + Int64(dcol),
                                    BFloat16,
                                    16,
                                ),
                                cute.make_layout(8),
                            ),
                        )
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if NSPLIT > 1 and nproc > 0 and tidx < 2 * BK and cutlass.const_expr(DBG & 16 == 0):
            kr = tidx % BK
            if kr < clen:
                wrow2 = ((p64 * Int64(HL_) + Int64(hd)) * N64 + Int64(c0 + kr)) * Int64(DH_)
                if tidx >= BK:
                    prims.cp_reduce_async_bulk_global_shared_cta(
                        gptr(mDkw, wrow2, Float32, 16),
                        gptr(sK, Int64(tidx * KV_RS), Float32, 16),
                        DH_ * 4,
                        type=prims.CpReduceType.F32,
                    )
                else:
                    prims.cp_reduce_async_bulk_global_shared_cta(
                        gptr(mDvw, wrow2, Float32, 16),
                        gptr(sK, Int64(tidx * KV_RS), Float32, 16),
                        DH_ * 4,
                        type=prims.CpReduceType.F32,
                    )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        if cutlass.const_expr(WANT_PARAMS):
            dpa = cute.arch.warp_reduction_sum(dpa)
            dpb = cute.arch.warp_reduction_sum(dpb)
            dpc = cute.arch.warp_reduction_sum(dpc)
            dpt = cute.arch.warp_reduction_sum(dpt)
            if lane == 0:
                cute.arch.atomic_add(s_red.iterator, dpa)
                cute.arch.atomic_add(s_red.iterator + 1, dpb)
                cute.arch.atomic_add(s_red.iterator + 2, dpc)
                cute.arch.atomic_add(s_red.iterator + 3, dpt)
        if cutlass.const_expr(WANT_PARAMS):
            cute.arch.barrier()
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
        if cutlass.const_expr(WANT_GEOM):
            cdx = cdx + cdx2
            cdy = cdy + cdy2
            cdz = cdz + cdz2
            if jg < N and (cdx != Float32(0.0) or cdy != Float32(0.0) or cdz != Float32(0.0)):
                pb4 = (p64 * N64 + Int64(jg)) * Int64(3)
                atomic_add3(mDpos, pb4, cdx, cdy, cdz)
        if wi == 0:
            cute.arch.dealloc_tmem(tmem_ptr, 512)
    if cutlass.const_expr(XLATE):
        gxx, gyx, gzx = cute.arch.grid_dim()
        if bx == gxx - 1 and hd == gyx - 1 and p == gzx - 1:
            cute.arch.griddepcontrol_wait()


@cute.jit
def host(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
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
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    mDposAcc: cute.Tensor,
    mDposOut: cute.Tensor,
    mBm: cute.Tensor,
    mThb: cute.Tensor,
    mDelta: cute.Tensor,
    mDqw: cute.Tensor,
    mDkw: cute.Tensor,
    mDvw: cute.Tensor,
    mBox: cute.Tensor,
    P: Int32,
    N,
    NSPLIT: Int32,
    HLMUL: Int32,
    NR,
    row0,
    W,
    NKL: Int32,
    TLM: Int32,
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
    sdk_p,
    sdk_h,
    sdk_n,
    sdv_p,
    sdv_h,
    sdv_n,
    stream: cuda.CUstream,
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
    SBT_: cutlass.Constexpr[int],
    NKB_: cutlass.Constexpr[int],
    RECT: cutlass.Constexpr[bool],
    DPOS_TAIL: cutlass.Constexpr[bool],
    stage: cutlass.Constexpr[int] = 0,
    dgrp: cutlass.Constexpr[int] = 0,
):
    T = cute.ceil_div(N, TILE)
    NWT = cute.ceil_div(T, 32)
    T2 = cute.ceil_div(N, 128)
    nA = cute.ceil_div(P * T, 4)
    nB = cute.ceil_div(P * T2, 4)
    nD = cute.ceil_div(N, 4) * P * HLMUL
    NCAST = N
    if cutlass.const_expr(RECT):
        NWT = cute.ceil_div(cute.ceil_div(NR, TILE), 32)
        nB = cute.ceil_div(P * cute.ceil_div(NR, 128), 4)
        nD = cute.ceil_div(NR, 4) * P * HLMUL + RZ_BLOCKS
        NCAST = NR
    if cutlass.const_expr(stage != 2 and (dgrp == 0 or dgrp == 1)):
        k_prep(
            mHm,
            mRowptr,
            mCols,
            mBm,
            mThb,
            mAmask,
            mSid,
            mPos,
            mBox,
            mGo,
            mO,
            mDelta,
            mDqw,
            mDpos,
            mDpar,
            mDkw,
            mDvw,
            mDk,
            mDv,
            P,
            N,
            T,
            NWT,
            nA,
            nB,
            sgo_p,
            sgo_n,
            sgo_h,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            NSPLIT,
            HLMUL,
            NR,
            row0,
            W,
            RECT,
            WANT_GEOM,
            DPOS_TAIL,
            dgrp == 1,
            False,
        ).launch(grid=(nA + nB + nD, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)

    mma_s = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        Float32,
        tcgen05.CtaGroup.ONE,
        (BK, BQ),
    )
    mma_kv = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.K,
        OperandMajorMode.MN,
        Float32,
        tcgen05.CtaGroup.ONE,
        (BK, DH_),
    )
    mma_q = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.MN,
        OperandMajorMode.MN,
        Float32,
        tcgen05.CtaGroup.ONE,
        (DH_, BQ),
    )
    gmem_copy = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        ),
        cute.make_ordered_layout((NTA // 8, 8), order=(1, 0)),
        cute.make_layout((1, 8)),
    )
    NKT = cute.ceil_div(N, BK)
    if cutlass.const_expr(stage != 2 and (dgrp == 0 or dgrp == 2)):
        k_dattn(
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
            mDqw,
            mDk,
            mDv,
            mDpar,
            mDpos,
            mDkw,
            mDvw,
            mBox,
            mPar,
            mPar,
            mBm,
            mDelta,
            mDelta,
            P,
            N,
            T,
            NWT,
            NKT,
            NKL,
            TLM,
            NSPLIT,
            NR,
            row0,
            scale,
            N,
            N,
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
            mma_s,
            mma_kv,
            mma_q,
            gmem_copy,
            WANT_GEOM,
            WANT_PARAMS,
            0,
            SBT_,
            NKB_,
            RECT,
            DPOS_TAIL,
            stage == 1,
            dgrp == 2,
        ).launch(
            grid=((cutlass.min(NKT, W) if cutlass.const_expr(RECT) else NKL * NSPLIT), HL_, P),
            block=(NTA, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    cast_work = cutlass.max(HL_ * NCAST * (DH_ // 8), N)
    if cutlass.const_expr(stage != 1 and (dgrp == 0 or dgrp == 3)):
        k_cast_dense_dq(
            mDqw,
            mHm,
            mDq,
            mDpos,
            mDposAcc,
            mDposOut,
            mBm,
            T,
            NWT,
            TLM,
            scale,
            P,
            N,
            row0,
            sdq_p,
            sdq_h,
            sdq_n,
            mDkw,
            mDvw,
            mDk,
            mDv,
            sdk_p,
            sdk_h,
            sdk_n,
            sdv_p,
            sdv_h,
            sdv_n,
            NSPLIT,
            NR,
            RECT,
            WANT_GEOM,
            DPOS_TAIL,
        ).launch(
            grid=(cute.ceil_div(cast_work, NTHR), P, 1),
            block=(NTHR, 1, 1),
            stream=stream,
            use_pdl=True,
        )


_COMPILED = {}
_DTS = [
    BFloat16,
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
    BFloat16,
    BFloat16,
    BFloat16,
    Float32,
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
]
_ALIGN16 = frozenset((0, 1, 2, 10, 12, 13, 14, 15, 17, 18, 19, 23, 24, 25, 26))
_NSTRIDES = 21


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _get_compiled(
    want_geom=True, want_params=False, large=False, rect=False, stage=0, wide=False, dgrp=0
):
    wide = bool(wide or rect)
    key = (bool(want_geom), bool(want_params), bool(large), bool(rect), int(stage), wide, int(dgrp))
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(d, 16 if i in _ALIGN16 else 4) for i, d in enumerate(_DTS)]
        IT = Int64 if wide else Int32
        fn = cute.compile(
            host,
            *fakes,
            Int32(1),
            IT(1),
            Int32(1),
            Int32(1),
            IT(1),
            IT(0),
            IT(1),
            Int32(1),
            Int32(0),
            Float32(1.0),
            *[IT(8)] * _NSTRIDES,
            make_fake_stream(),
            bool(want_geom),
            bool(want_params),
            64 if large else 32,
            5,
            bool(rect),
            bool(large),
            int(stage),
            int(dgrp),
            options="--enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


_I32_MAX = (1 << 31) - 1


def _flat_view(t):
    return t.as_strided((t.numel(),), (1,))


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
    sts = tuple(0 if sz == 1 else int(s_) for sz, s_ in zip(t.shape[:-1], st_[:-1]))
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


_ROW_TILE = 128


def _alloc_ws_rect(P, N, NR, dev, defer_zero=False):
    T = (N + TILE - 1) // TILE
    TQ = (NR + TILE - 1) // TILE
    NWQ = (TQ + 31) // 32
    NKT = (N + BK - 1) // BK
    i32, f32 = (torch.int32, torch.float32)
    bm = (torch.empty if defer_zero else torch.zeros)(
        P * 2 * T * NWQ + P * NKT + P * (NKT + 1), dtype=i32, device=dev
    )
    thb = torch.empty(P * TQ, dtype=i32, device=dev)
    box = torch.empty(P * T * 8, dtype=f32, device=dev)
    delta = torch.empty(P * HL_ * NR, dtype=f32, device=dev)
    dqw = torch.empty(
        P * HL_ * NR * DH_ + (P * HL_ * NR * 4 if N >= 4096 else 0), dtype=f32, device=dev
    )
    dkw = torch.empty(16, dtype=f32, device=dev)
    dvw = torch.empty(16, dtype=f32, device=dev)
    return (bm, thb, box, delta, dqw, dkw, dvw, 1)


def _rect_ws_ok(ws, P, N, NR):
    T = (N + TILE - 1) // TILE
    TQ = (NR + TILE - 1) // TILE
    NWQ = (TQ + 31) // 32
    NKT = (N + BK - 1) // BK
    bm, thb, box, delta, dqw, dkw, dvw, nsplit = ws
    return (
        nsplit == 1
        and bm.numel() == P * 2 * T * NWQ + P * NKT + P * (NKT + 1)
        and (thb.numel() == P * TQ)
        and (box.numel() == P * T * 8)
        and (delta.numel() == P * HL_ * NR)
        and (dqw.numel() == P * HL_ * NR * DH_ + (P * HL_ * NR * 4 if N >= 4096 else 0))
    )


def _rect_check(P, NR, N, r0, tile_rowptr, tile_cols):
    if r0 < 0 or r0 % _ROW_TILE or NR < 1 or (r0 + NR > N):
        raise ValueError(
            f"rectangular dense path: row0 {r0} must be a non-negative multiple of {_ROW_TILE} with row0 + NR ({NR}) <= N ({N})"
        )
    TR = (NR + _ROW_TILE - 1) // _ROW_TILE
    if tile_rowptr.dim() != 2 or tuple(tile_rowptr.shape) != (P, TR + 1):
        raise ValueError(
            f"tile_rowptr must be (P, TR + 1) = ({P}, {TR + 1}), got {tuple(tile_rowptr.shape)}"
        )
    if tile_cols.dim() != 2 or int(tile_cols.shape[0]) != P:
        raise ValueError(f"tile_cols must be (P, W) with P = {P}, got {tuple(tile_cols.shape)}")


def _alloc_ws_raw(P, N, dev, NR=None, row0=0, defer_zero=False):
    if NR is None:
        NR = N
    if NR != N or row0 != 0:
        return _alloc_ws_rect(P, N, NR, dev, defer_zero)
    T = (N + TILE - 1) // TILE
    NWT = (T + 31) // 32
    i32, f32 = (torch.int32, torch.float32)
    NKT = (N + BK - 1) // BK
    bm = (torch.empty if defer_zero else torch.zeros)(
        P * 2 * T * NWT + P * NKT + P * (NKT + 1), dtype=i32, device=dev
    )
    thb = torch.empty(P * T, dtype=i32, device=dev)
    box = torch.empty(P * T * 8, dtype=f32, device=dev)
    delta = torch.empty(P * H_ * N, dtype=f32, device=dev)
    dqw = torch.empty(
        P * H_ * N * DH_ + (P * HL_ * N * 4 if N >= 4096 else 0), dtype=f32, device=dev
    )
    nsm = _num_sms(dev)
    units = (N + BK - 1) // BK * HL_ * P
    nsplit, best = (1, units / (nsm * ((units + nsm - 1) // nsm)))
    if best < 0.75:
        for s_ in (2, 3, 4):
            u_ = units * s_
            eff = u_ / (nsm * ((u_ + nsm - 1) // nsm))
            if eff > best + 0.03:
                nsplit, best = (s_, eff)
    nkv = P * HL_ * N * DH_ if nsplit > 1 else 16
    dkw = torch.empty(nkv, dtype=f32, device=dev)
    dvw = torch.empty(nkv, dtype=f32, device=dev)
    return (bm, thb, box, delta, dqw, dkw, dvw, nsplit)


def _alloc_ws(P, N, dev, NR=None, row0=0, defer_zero=False):
    return _alloc_ws_raw(P, N, dev, NR, row0, defer_zero)


@_varhead_entry
def prealloc(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, *rest, row0=0, defer_zero=False):
    P, H, NR, Dh = q.shape
    if H != H_ or Dh != DH_:
        raise ValueError("fixed-axis shape mismatch")
    N = int(k.shape[2])
    return (
        _alloc_ws(P, N, q.device, NR, int(row0), defer_zero)
        if P > 0 and N > 0 and (NR > 0)
        else None
    )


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
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    dpos_acc=None,
    dpos_out=None,
    ws=None,
    row0=0,
    stage=0,
    dgrp=0,
):
    P, H, NR, Dh = q.shape
    if H != H_ or Dh != DH_:
        raise ValueError("fixed-axis shape mismatch")
    N = int(k.shape[2])
    r0 = int(row0)
    rect = NR != N or r0 != 0
    if P == 0 or N == 0 or NR == 0:
        return
    if dpos_acc is None or dpos_out is None:
        raise ValueError("dense path requires dpos_acc and dpos_out epilogue tensors")
    if rect:
        _rect_check(P, NR, N, r0, tile_rowptr, tile_cols)
    dev = q.device
    bf = torch.bfloat16
    fq, (sq_p, sq_h, sq_n) = _strided("q", q, bf)
    fk, (sk_p, sk_h, sk_n) = _strided("k", k, bf)
    fv, (sv_p, sv_h, sv_n) = _strided("v", v, bf)
    fgo, (sgo_p, sgo_n, sgo_h) = _strided("go", go, bf)
    fdq, (sdq_p, sdq_h, sdq_n) = _strided("dq", dq, bf)
    fdk, (sdk_p, sdk_h, sdk_n) = _strided("dk", dk, bf)
    fdv, (sdv_p, sdv_h, sdv_n) = _strided("dv", dv, bf)
    if ws is None:
        ws = _alloc_ws(P, N, dev, NR, r0)
    if rect and (not _rect_ws_ok(ws, P, N, NR)):
        raise ValueError(
            "rectangular dense path: workspace does not match (P, N, NR); use prealloc(..., row0=row0)"
        )
    bm, thb, box, delta, dqw, dkw, dvw, nsplit = ws
    if o32.data_ptr() & 15:
        raise ValueError("o32 must be 16-byte aligned")
    stream = cuda.CUstream(int(torch.cuda.current_stream(dev).cuda_stream))
    c = _contig
    fv_ = _flat_view
    W = int(tile_cols.shape[-1]) if tile_cols.dim() >= 1 else 0
    NKT_ = (N + BK - 1) // BK
    tlm = 1 if (not rect and P == 1 and W < NKT_) else 0
    nkl = max(1, min(NKT_, W)) if tlm else NKT_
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
    wide = rect or max(N, NR, r0, W, *strides) > _I32_MAX
    args = (
        fq,
        fk,
        fv,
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
        fdq,
        fdk,
        fdv,
        c("dparams", dparams),
        c("dpos_grad", dpos),
        c("dpos_acc", dpos_acc),
        c("dpos_out", dpos_out),
        fv_(bm),
        fv_(thb),
        fv_(delta),
        fv_(dqw),
        fv_(dkw),
        fv_(dvw),
        fv_(box),
        int(P),
        int(N),
        int(nsplit),
        1 if (NR + 3) // 4 * P >= 768 else HL_,
        int(NR),
        r0,
        W,
        nkl,
        tlm,
        float(scale),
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
        stream,
    )
    _get_compiled(want_geom != 0, want_params != 0, N >= 4096, rect, stage, wide, dgrp)(*args)
